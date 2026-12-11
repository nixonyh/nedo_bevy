//! Drops the 32 x 32 hanging sheet of paper Fig. 29 for `--frames`
//! steps, then records every iterate of one more step for
//! `tools/analysis/sheet_convergence.py`.
//!
//! Usage: hanging_sheet --frames N [--size METRES] [--reset-history]
//! [--output PATH]

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use nedo_bevy::cloth::ClothModel;
use nedo_bevy::gpu::solver::{GpuSolver, Region};
use nedo_bevy::gpu::{Gpu, GpuTimer, percentile};
use nedo_bevy::weights::Weights;
use safetensors::{Dtype, View};

const SIDE: usize = 32;
const ITERATIONS: usize = 30;
const MAX_FRAMES: usize = 300;

struct Tensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for &Tensor {
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> std::borrow::Cow<'_, [u8]> {
        std::borrow::Cow::Borrowed(&self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn tensor<T: bytemuck::Pod>(
    dtype: Dtype,
    shape: &[usize],
    data: &[T],
) -> Tensor {
    Tensor {
        dtype,
        shape: shape.to_vec(),
        data: bytemuck::cast_slice::<T, u8>(data).to_vec(),
    }
}

fn xyz(rows: &[[f32; 4]]) -> Vec<f32> {
    rows.iter()
        .flat_map(|r| [r[0], r[1], r[2]])
        .collect::<Vec<_>>()
}

fn main() {
    let mut frames = None;
    let mut output =
        PathBuf::from("research/out/hanging_sheet.safetensors");
    let mut size = 1.0;
    let mut reset_history = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--frames" => {
                frames =
                    args.next().and_then(|v| v.parse::<usize>().ok())
            }
            "--size" => {
                size = args
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                    .expect("size in metres")
            }
            "--reset-history" => reset_history = true,
            "--output" => {
                output =
                    PathBuf::from(args.next().expect("output path"))
            }
            _ => panic!("unknown argument {arg}"),
        }
    }
    let frames = frames.expect("--frames N is required");
    assert!(
        frames <= MAX_FRAMES,
        "--frames must be at most {MAX_FRAMES}"
    );

    let cloth = ClothModel::hanging_square(SIDE, size);
    let n = cloth.vertices();
    let rest = cloth
        .rest
        .iter()
        .map(|p| p.map(|c| c as f32))
        .collect::<Vec<_>>();
    let gpu = Gpu::headless().expect("GPU available");
    let solver = GpuSolver::new(
        &gpu.device,
        &Weights::released(),
        &cloth,
        &rest,
        &vec![[0.0; 3]; n],
        ITERATIONS,
    );
    println!(
        "{}: {n} vertices, {} faces, {} hinges, {frames} steps of \
         {ITERATIONS} iterations",
        gpu.adapter_info.name,
        cloth.faces.len(),
        cloth.hinges.len()
    );

    let timer = GpuTimer::new(&gpu.device, 1);
    let mut gpu_ms = Vec::with_capacity(frames);
    let mut wall_ms = Vec::with_capacity(frames);
    let mut lowest = Vec::with_capacity(frames);
    for _ in 0..frames {
        let start = Instant::now();
        let mut encoder =
            gpu.device.create_command_encoder(&Default::default());
        solver.record_step(&mut encoder.begin_compute_pass(
            &wgpu::ComputePassDescriptor {
                label: Some("step"),
                timestamp_writes: Some(timer.writes(0)),
            },
        ));
        timer.resolve(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait();
        wall_ms.push(start.elapsed().as_secs_f64() * 1e3);
        gpu_ms.push(timer.read(&gpu)[0]);
        // Measurement only, outside the step.
        let positions = gpu.read::<[f32; 4]>(&solver.state, 0, n);
        lowest.push(
            positions
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min),
        );
    }
    if frames > 0 {
        let mut sorted = gpu_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let mut wall = wall_ms.clone();
        wall.sort_by(f64::total_cmp);
        println!(
            "GPU ms per step: p10 {:.3} median {:.3} p90 {:.3}; \
             wall median {:.3}",
            percentile(&sorted, 0.1),
            percentile(&sorted, 0.5),
            percentile(&sorted, 0.9),
            percentile(&wall, 0.5),
        );
        for step in
            [0, frames / 4, frames / 2, 3 * frames / 4, frames - 1]
        {
            println!(
                "  after step {:3}: lowest y {:+.4} m",
                step + 1,
                lowest[step]
            );
        }
    }

    // The test step, with every iterate captured on the GPU.
    if reset_history {
        solver.network.reset_history(&gpu.queue);
    }
    let before = gpu.read::<[f32; 4]>(&solver.state, 0, 2 * n);
    let bytes = (n * 16 * (ITERATIONS + 1)) as u64;
    let capture = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("iterates"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut encoder =
        gpu.device.create_command_encoder(&Default::default());
    solver.record_step_captured(&mut encoder, &capture);
    gpu.queue.submit([encoder.finish()]);
    gpu.wait();
    let iterates =
        gpu.read::<[f32; 4]>(&capture, 0, n * (ITERATIONS + 1));
    let inertial = gpu.read::<[f32; 4]>(
        &solver.state,
        (solver.offset(Region::Inertial) / 16) as usize,
        n,
    );
    let log_scale = gpu.read::<f32>(&solver.network.scratch, 4, 3);

    let faces =
        cloth.faces.iter().flatten().copied().collect::<Vec<_>>();
    let pinned = cloth
        .pinned
        .iter()
        .map(|&p| u8::from(p))
        .collect::<Vec<_>>();
    let rest64 =
        cloth.rest.iter().flatten().copied().collect::<Vec<_>>();
    let entries = [
        ("rest", tensor(Dtype::F64, &[n, 3], &rest64)),
        (
            "faces",
            tensor(Dtype::U32, &[cloth.faces.len(), 3], &faces),
        ),
        ("pinned", tensor(Dtype::U8, &[n], &pinned)),
        (
            "positions",
            tensor(Dtype::F32, &[n, 3], &xyz(&before[..n])),
        ),
        (
            "velocities",
            tensor(Dtype::F32, &[n, 3], &xyz(&before[n..])),
        ),
        ("inertial", tensor(Dtype::F32, &[n, 3], &xyz(&inertial))),
        (
            "iterates",
            tensor(
                Dtype::F32,
                &[ITERATIONS + 1, n, 3],
                &xyz(&iterates),
            ),
        ),
        ("log_scale", tensor(Dtype::F32, &[3], &log_scale)),
        ("step_ms", tensor(Dtype::F64, &[gpu_ms.len()], &gpu_ms)),
    ];
    let metadata = HashMap::from([
        ("frames".to_owned(), frames.to_string()),
        ("size".to_owned(), size.to_string()),
        (
            "reset_history".to_owned(),
            u8::from(reset_history).to_string(),
        ),
        ("density".to_owned(), cloth.material.density.to_string()),
        ("tri_ke".to_owned(), cloth.material.tri_ke.to_string()),
        ("tri_ka".to_owned(), cloth.material.tri_ka.to_string()),
        ("edge_ke".to_owned(), cloth.material.edge_ke.to_string()),
        ("dt".to_owned(), cloth.physics.dt.to_string()),
        ("gravity".to_owned(), cloth.physics.gravity.to_string()),
    ]);
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).expect("output directory");
    }
    safetensors::serialize_to_file(
        entries.iter().map(|(name, t)| (*name, t)),
        Some(metadata),
        &output,
    )
    .expect("write output");
    println!("wrote {}", output.display());
}
