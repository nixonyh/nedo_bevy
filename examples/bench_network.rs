//! Times five network calls on the Two layers garment graph.
//!
//! Usage: bench_network --frames N [--scene PATH | --sheet SIDE]

use std::path::PathBuf;
use std::time::Instant;

use nedo_bevy::cloth::ClothModel;
use nedo_bevy::gpu::network::{GpuNetwork, Precision, STAGES, vec4s};
use nedo_bevy::gpu::{Gpu, GpuTimer, percentile};
use nedo_bevy::graph::MeshGraph;
use nedo_bevy::scene::TwoLayers;
use nedo_bevy::weights::Weights;

const CALLS: u32 = 5;
const MAX_FRAMES: usize = 300;

fn main() {
    let mut frames = None;
    let mut scene =
        PathBuf::from("research/data/two_layers.safetensors");
    let mut sheet = None;
    let mut precision = Precision::Full;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--frames" => {
                frames =
                    args.next().and_then(|v| v.parse::<usize>().ok())
            }
            "--scene" => {
                scene =
                    PathBuf::from(args.next().expect("scene path"))
            }
            "--half" => precision = Precision::Half,
            "--sheet" => {
                sheet =
                    args.next().and_then(|v| v.parse::<usize>().ok())
            }
            _ => panic!("unknown argument {arg}"),
        }
    }
    let frames = frames.expect("--frames N is required");
    assert!(
        (1..=MAX_FRAMES).contains(&frames),
        "--frames must be 1..={MAX_FRAMES}"
    );

    let (positions, triangles) = match sheet {
        Some(side) => {
            let cloth = ClothModel::hanging_sheet(side);
            let rest = cloth
                .rest
                .iter()
                .map(|p| p.map(|c| c as f32))
                .collect::<Vec<_>>();
            (rest, cloth.faces)
        }
        None => {
            let scene = TwoLayers::load(&scene).expect("scene loads");
            (scene.positions, scene.triangles)
        }
    };
    let n = positions.len();
    let graph = MeshGraph::from_triangles(&triangles, n);
    let gpu = Gpu::headless().expect("GPU available");
    assert!(gpu.has_timestamps(), "timestamp queries unavailable");
    println!(
        "{} ({:?}): {n} vertices, {} triangles, max degree {}",
        gpu.adapter_info.name,
        gpu.adapter_info.backend,
        triangles.len(),
        graph.max_degree()
    );
    let net = GpuNetwork::new(
        &gpu.device,
        &Weights::released(),
        &graph,
        &vec![false; n],
        precision,
        None,
    );

    // Deterministic gradient: gravity plus a smooth per-vertex
    // pattern.
    let gradient = positions
        .iter()
        .map(|p| {
            [
                (p[0] * 37.0).sin(),
                9.81 + (p[1] * 23.0).cos(),
                (p[2] * 29.0).sin(),
            ]
        })
        .collect::<Vec<_>>();
    gpu.queue.write_buffer(
        &net.gradient,
        0,
        bytemuck::cast_slice::<[f32; 4], u8>(&vec4s(&gradient)),
    );

    let timer = GpuTimer::new(&gpu.device, CALLS);
    let mut wall = Vec::with_capacity(frames);
    let mut gpu_total = Vec::with_capacity(frames);
    let mut per_call = Vec::with_capacity(frames * CALLS as usize);
    for frame in 0..frames + 3 {
        let start = Instant::now();
        let mut encoder =
            gpu.device.create_command_encoder(&Default::default());
        for call in 0..CALLS {
            let mut pass = encoder.begin_compute_pass(
                &wgpu::ComputePassDescriptor {
                    label: Some("network"),
                    timestamp_writes: Some(timer.writes(call)),
                },
            );
            net.record(&mut pass);
        }
        timer.resolve(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait();
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        let calls = timer.read(&gpu);
        // The first three frames warm up the pipelines.
        if frame >= 3 {
            wall.push(elapsed);
            gpu_total.push(calls.iter().sum::<f64>());
            per_call.extend(calls);
        }
    }
    for samples in [&mut wall, &mut gpu_total, &mut per_call] {
        samples.sort_by(f64::total_cmp);
    }
    let row = |label: &str, s: &[f64]| {
        println!(
            "{label:<28} p10 {:7.3}  median {:7.3}  p90 {:7.3}  ms",
            percentile(s, 0.1),
            percentile(s, 0.5),
            percentile(s, 0.9)
        );
    };
    println!("{frames} frames of {CALLS} calls");
    row("wall, five calls + wait", &wall);
    row("GPU, five calls", &gpu_total);
    row("GPU, one call", &per_call);

    // One frame with every stage in its own timed pass.
    let stages =
        GpuTimer::new(&gpu.device, STAGES.len() as u32 * CALLS);
    let mut encoder =
        gpu.device.create_command_encoder(&Default::default());
    for call in 0..CALLS {
        for (stage, _) in STAGES.iter().enumerate() {
            let index = call * STAGES.len() as u32 + stage as u32;
            let mut pass = encoder.begin_compute_pass(
                &wgpu::ComputePassDescriptor {
                    label: Some("stage"),
                    timestamp_writes: Some(stages.writes(index)),
                },
            );
            net.record_stage(&mut pass, stage);
        }
    }
    stages.resolve(&mut encoder);
    gpu.queue.submit([encoder.finish()]);
    gpu.wait();
    let times = stages.read(&gpu);
    println!("stages, sum over five calls:");
    for (stage, name) in STAGES.iter().enumerate() {
        let total = times
            .iter()
            .skip(stage)
            .step_by(STAGES.len())
            .sum::<f64>();
        println!("  {name:<8} {total:7.3} ms");
    }
}
