//! GPU checks. They run from one test so GPU jobs never overlap.

mod garment;
mod network;
mod solver;

use nedo_bevy::gpu::Gpu;

#[test]
fn gpu_matches_cpu() {
    let gpu = Gpu::headless().expect("GPU available");
    network::network_matches_cpu(&gpu);
    solver::gradient_matches_cpu(&gpu);
    garment::two_layers_matches_cpu(&gpu);
}
