//! GPU checks. They run from one test so GPU jobs never overlap.

mod garment;
mod network;
mod solver;
mod worn;

use nedo_bevy::gpu::Gpu;

#[test]
fn gpu_matches_cpu() {
    let gpu = Gpu::headless().expect("GPU available");
    network::network_matches_cpu(&gpu);
    solver::gradient_matches_cpu(&gpu);
    worn::cloth_rests_on_a_sphere(&gpu);
    worn::pinned_cloth_rides_along(&gpu);
    garment::two_layers_matches_cpu(&gpu);
}
