// GELU with erf from Abramowitz and Stegun, 7.1.25, within 2.5e-5.
fn gelu4(x: real4) -> real4 {
    let a = abs(x) * 0.7071068;
    let t = 1.0 / (1.0 + 0.47047 * a);
    let tail = t * (0.3480242 + t * (-0.0958798 + t * 0.7478556)) * exp(-a * a);
    return 0.5 * (x + abs(x) * (1.0 - tail));
}
