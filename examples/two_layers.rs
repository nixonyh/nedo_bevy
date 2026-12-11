//! Runs the authors' Two layers scene and saves every tenth step.
//!
//! Usage: two_layers --frames N [--profile] [--scene PATH] [--output
//! PATH]
//!
//! With `--profile` every step records each phase in its own timed
//! pass.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use nedo_bevy::gpu::garment::{GarmentInputs, GpuGarment, Step};
use nedo_bevy::gpu::{Gpu, GpuTimer, percentile};
use nedo_bevy::output::{Tensor, write, xyz};
use nedo_bevy::scene::ClothScene;
use nedo_bevy::weights::Weights;
use safetensors::Dtype;

const MAX_FRAMES: usize = 4040;
const SAVE_STRIDE: usize = 10;

fn main() {
    let mut frames = None;
    let mut scene_path =
        PathBuf::from("research/data/two_layers.safetensors");
    let mut output =
        PathBuf::from("research/out/two_layers/rollout.safetensors");
    let mut profile = false;
    let mut drape = false;
    let mut jump = false;
    let mut iterations = 15;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--frames" => {
                frames =
                    args.next().and_then(|v| v.parse::<usize>().ok())
            }
            "--scene" => {
                scene_path =
                    PathBuf::from(args.next().expect("scene path"))
            }
            "--output" => {
                output =
                    PathBuf::from(args.next().expect("output path"))
            }
            "--profile" => profile = true,
            "--sphere" => drape = true,
            "--jump" => jump = true,
            "--iterations" => {
                iterations = args
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
                    .expect("iterations")
            }
            _ => panic!("unknown argument {arg}"),
        }
    }
    let frames = frames.expect("--frames N is required");
    assert!(
        (1..=MAX_FRAMES).contains(&frames),
        "--frames must be 1..={MAX_FRAMES}"
    );

    let scene = if drape {
        ClothScene::sphere(1, iterations)
    } else if jump {
        ClothScene::jump(&scene_path).expect("scene loads")
    } else {
        ClothScene::two_layers(&scene_path).expect("scene loads")
    };
    let n = scene.vertices();
    let cloth = &scene.cloth;
    let physics = cloth.physics;
    let gpu = Gpu::headless().expect("GPU available");
    let built = Instant::now();
    let garment = GpuGarment::new(
        &gpu.device,
        &Weights::released(),
        GarmentInputs {
            cloth,
            positions: &scene.positions,
            velocities: &scene.velocities,
            body_frames: &scene.body_frames,
            body_triangles: &scene.body_triangles,
            config: scene.config,
            spheres: 0,
            soft_pins: &[],
            external_body: false,
        },
    );
    println!(
        "{}: {n} vertices, {} faces, {} edges, {} hinges; body {} \
         vertices, {} faces; setup {:.2} s",
        gpu.adapter_info.name,
        cloth.faces.len(),
        cloth.edges.len(),
        cloth.hinges.len(),
        scene.body_frames[0].len(),
        scene.body_triangles.len(),
        built.elapsed().as_secs_f64()
    );

    let timer = GpuTimer::new(&gpu.device, 1);
    let phase_timer =
        GpuTimer::new(&gpu.device, garment.profile_passes());
    let mut phases =
        vec![Vec::<f64>::new(); GpuGarment::PHASES.len()];
    let dt = physics.dt;
    let mut gpu_ms = Vec::with_capacity(frames);
    let mut wall_ms = Vec::with_capacity(frames);
    let mut saved =
        vec![xyz(&gpu.read::<[f32; 4]>(&garment.state, 0, n))];
    let mut saved_steps = vec![0u32];
    let started = Instant::now();
    for frame in 0..frames {
        let start = Instant::now();
        garment.set_step(
            &gpu.queue,
            Step::at(&scene.body_times, frame as f64 * dt, dt),
        );
        let mut encoder =
            gpu.device.create_command_encoder(&Default::default());
        if profile && frame > 0 {
            garment.record_profiled_step(&mut encoder, &phase_timer);
            phase_timer.resolve(&mut encoder);
        } else {
            garment.record_timed_step(
                &mut encoder,
                &timer,
                frame == 0,
            );
            timer.resolve(&mut encoder);
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.wait();
        wall_ms.push(start.elapsed().as_secs_f64() * 1e3);
        if profile && frame > 0 {
            let times = phase_timer.read(&gpu);
            let mut sums = vec![0.0; phases.len()];
            for (i, t) in times.iter().enumerate() {
                if let Some(p) = garment.profile_phase(i) {
                    sums[p] += t;
                }
            }
            for (p, sum) in sums.into_iter().enumerate() {
                phases[p].push(sum);
            }
            gpu_ms.push(times.iter().sum::<f64>());
        } else {
            gpu_ms.push(timer.read(&gpu)[0]);
        }
        // Saving reads back outside the step.
        if (frame + 1) % SAVE_STRIDE == 0 || frame + 1 == frames {
            saved.push(xyz(&gpu.read::<[f32; 4]>(
                &garment.state,
                0,
                n,
            )));
            saved_steps.push((frame + 1) as u32);
        }
    }
    let total = started.elapsed().as_secs_f64();
    let flags =
        gpu.read::<u32>(&garment.atomics, garment.flag_offset(), 16);
    let counters = GpuGarment::counters(&flags);
    let mut rows = Vec::new();
    for (start, count, cap) in garment.row_layout() {
        let counts = gpu.read::<u32>(&garment.pairs, start, count);
        let max = counts.iter().copied().max().unwrap_or(0);
        let sum = counts
            .iter()
            .map(|&c| u64::from(c.min(cap)))
            .sum::<u64>();
        rows.push((max, sum, cap));
    }

    let mut sorted = gpu_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let mut wall = wall_ms.clone();
    wall.sort_by(f64::total_cmp);
    println!(
        "{frames} steps in {total:.2} s; GPU ms per step p10 {:.3} \
         median {:.3} p90 {:.3} mean {:.3}; wall median {:.3}",
        percentile(&sorted, 0.1),
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.9),
        gpu_ms.iter().sum::<f64>() / frames as f64,
        percentile(&wall, 0.5),
    );
    println!("{counters:?}");
    if profile {
        let search_timer = GpuTimer::new(
            &gpu.device,
            1 + GpuGarment::SEARCH_PASSES.len() as u32,
        );
        let mut sums = vec![0.0; 1 + GpuGarment::SEARCH_PASSES.len()];
        for _ in 0..10 {
            let mut encoder = gpu
                .device
                .create_command_encoder(&Default::default());
            garment
                .record_profiled_search(&mut encoder, &search_timer);
            search_timer.resolve(&mut encoder);
            gpu.queue.submit([encoder.finish()]);
            gpu.wait();
            for (sum, t) in
                sums.iter_mut().zip(search_timer.read(&gpu))
            {
                *sum += t / 10.0;
            }
        }
        println!("one forced search, mean of 10, ms:");
        for (name, t) in ["arm"]
            .iter()
            .chain(GpuGarment::SEARCH_PASSES.iter())
            .zip(&sums)
        {
            println!("  {name:<14} {t:7.3}");
        }
        println!("phases, mean ms per step:");
        for (name, samples) in GpuGarment::PHASES.iter().zip(&phases)
        {
            println!(
                "  {name:<16} {:7.3}",
                samples.iter().sum::<f64>()
                    / samples.len().max(1) as f64
            );
        }
    }
    for (name, (max, sum, cap)) in
        ["vertex rows", "face rows", "edge rows"].iter().zip(&rows)
    {
        println!(
            "  {name}: longest {max} of {cap}, {sum} entries at the \
             last search"
        );
    }
    let last = saved.last().expect("saved frame");
    let finite = last.iter().all(|c| c.is_finite());
    let lowest =
        last.chunks(3).map(|p| p[1]).fold(f32::INFINITY, f32::min);
    println!("final state finite: {finite}; lowest y {lowest:.4}");

    let saved_flat =
        saved.iter().flatten().copied().collect::<Vec<_>>();
    let triangles =
        cloth.faces.iter().flatten().copied().collect::<Vec<_>>();
    let entries = [
        (
            "positions",
            Tensor::new(
                Dtype::F32,
                &[saved.len(), n, 3],
                &saved_flat,
            ),
        ),
        (
            "steps",
            Tensor::new(
                Dtype::U32,
                &[saved_steps.len()],
                &saved_steps,
            ),
        ),
        (
            "faces",
            Tensor::new(
                Dtype::U32,
                &[cloth.faces.len(), 3],
                &triangles,
            ),
        ),
        ("components", Tensor::new(Dtype::U32, &[n], &scene.layers)),
        (
            "step_ms",
            Tensor::new(Dtype::F64, &[gpu_ms.len()], &gpu_ms),
        ),
        ("flags", Tensor::new(Dtype::U32, &[16], &flags)),
    ];
    let metadata = HashMap::from([
        ("frames".to_owned(), frames.to_string()),
        ("dt".to_owned(), dt.to_string()),
        ("save_stride".to_owned(), SAVE_STRIDE.to_string()),
        ("adapter".to_owned(), gpu.adapter_info.name.clone()),
    ]);
    write(&output, &entries, metadata).expect("write rollout");
    println!("wrote {}", output.display());
}
