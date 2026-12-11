//! Checks the f64 energy gradient against central finite differences.

use nedo_bevy::cloth::ClothModel;
use nedo_bevy::cpu::energy::{energy, gradient};

/// Deterministic values in [-1, 1).
fn noise(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

#[test]
fn gradient_matches_finite_differences() {
    let cloth = ClothModel::hanging_sheet(8);
    let mut seed = 0x9e3779b97f4a7c15;
    // Crumple the sheet so every term, including compression, is
    // active.
    let x = cloth
        .rest
        .iter()
        .map(|p| {
            [
                p[0] * 0.9 + 0.02 * noise(&mut seed),
                0.05 * noise(&mut seed),
                p[2] * 1.05 + 0.02 * noise(&mut seed),
            ]
        })
        .collect::<Vec<_>>();
    let inertial = x
        .iter()
        .map(|p| [p[0] + 0.01 * noise(&mut seed), p[1] - 0.003, p[2]])
        .collect::<Vec<_>>();
    let analytic = gradient(&cloth, &x, &inertial);
    let h = 1e-6;
    let mut worst = 0.0f64;
    let scale = analytic
        .iter()
        .flatten()
        .fold(0.0f64, |m, g| m.max(g.abs()));
    for v in 0..x.len() {
        for axis in 0..3 {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus[v][axis] += h;
            minus[v][axis] -= h;
            let numeric = (energy(&cloth, &plus, &inertial).total()
                - energy(&cloth, &minus, &inertial).total())
                / (2.0 * h);
            worst = worst.max((numeric - analytic[v][axis]).abs());
        }
    }
    println!(
        "largest gradient error {worst:.3e}, largest component \
         {scale:.3e}"
    );
    assert!(worst < 1e-6 * scale, "{worst:e} vs {scale:e}");
}
