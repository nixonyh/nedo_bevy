//! Compares the WGSL energy gradient with the f64 CPU gradient. All
//! GPU work runs from one test so jobs never overlap.

use nedo_bevy::cloth::ClothModel;
use nedo_bevy::cpu::energy::gradient;
use nedo_bevy::gpu::Gpu;
use nedo_bevy::gpu::solver::{GpuSolver, Region};
use nedo_bevy::weights::Weights;

fn noise(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

pub fn gradient_matches_cpu(gpu: &Gpu) {
    let cloth = ClothModel::hanging_sheet(16);
    let mut seed = 0x2545f4914f6cdd1d;
    let x = cloth
        .rest
        .iter()
        .map(|p| {
            [
                p[0] * 0.95 + 0.01 * noise(&mut seed),
                0.03 * noise(&mut seed),
                p[2] * 1.02 + 0.01 * noise(&mut seed),
            ]
        })
        .collect::<Vec<_>>();
    let inertial = x
        .iter()
        .map(|p| {
            [p[0] + 0.005 * noise(&mut seed), p[1] - 0.001, p[2]]
        })
        .collect::<Vec<_>>();
    let to_f32 = |v: &[[f64; 3]]| {
        v.iter().map(|p| p.map(|c| c as f32)).collect::<Vec<_>>()
    };
    let x32 = to_f32(&x);
    let inertial32 = to_f32(&inertial);
    let n = cloth.vertices();
    let solver = GpuSolver::new(
        &gpu.device,
        &Weights::released(),
        &cloth,
        &x32,
        &vec![[0.0; 3]; n],
        1,
    );
    let vec4s = |v: &[[f32; 3]]| {
        v.iter()
            .map(|p| [p[0], p[1], p[2], 0.0])
            .collect::<Vec<_>>()
    };
    gpu.queue.write_buffer(
        &solver.state,
        solver.offset(Region::Inertial),
        bytemuck::cast_slice::<[f32; 4], u8>(&vec4s(&inertial32)),
    );
    let mut encoder =
        gpu.device.create_command_encoder(&Default::default());
    solver.record_gradient(
        &mut encoder.begin_compute_pass(&Default::default()),
    );
    gpu.queue.submit([encoder.finish()]);
    gpu.wait();
    let actual = gpu.read::<[f32; 4]>(&solver.network.gradient, 0, n);
    // Compare at the f32 positions the GPU saw.
    let expected = gradient(
        &cloth,
        &x32.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>(),
        &inertial32
            .iter()
            .map(|p| p.map(f64::from))
            .collect::<Vec<_>>(),
    );
    let scale = expected
        .iter()
        .flatten()
        .fold(0.0f64, |m, g| m.max(g.abs()));
    let worst = actual
        .iter()
        .zip(&expected)
        .flat_map(|(a, e)| {
            (0..3).map(move |k| (f64::from(a[k]) - e[k]).abs())
        })
        .fold(0.0f64, f64::max);
    println!(
        "largest GPU gradient error {worst:.3e}, largest component \
         {scale:.3e}"
    );
    assert!(worst < 1e-4 * scale, "{worst:e} vs {scale:e}");
}
