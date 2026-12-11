//! Contact-free incremental potential in f64, following upstream
//! `nedo/energy/kernels.py`.

use crate::cloth::{ClothModel, add, cross, dot, norm, scale, sub};

/// Energy terms of one evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Terms {
    pub inertia: f64,
    pub stretching: f64,
    pub bending: f64,
    pub gravity: f64,
}

impl Terms {
    pub fn total(&self) -> f64 {
        self.inertia + self.stretching + self.bending + self.gravity
    }
}

/// Energy of `x` given the inertial target.
pub fn energy(
    cloth: &ClothModel,
    x: &[[f64; 3]],
    inertial: &[[f64; 3]],
) -> Terms {
    let mut terms = Terms::default();
    let dt = cloth.physics.dt;
    for (i, &m) in cloth.mass.iter().enumerate() {
        let d = sub(x[i], inertial[i]);
        terms.inertia += m * dot(d, d) / (2.0 * dt * dt);
        terms.gravity += cloth.physics.gravity * m * x[i][1];
    }
    for f in 0..cloth.faces.len() {
        terms.stretching += stretching(cloth, x, f, None);
    }
    for h in 0..cloth.hinges.len() {
        terms.bending += bending(cloth, x, h, None);
    }
    terms
}

/// Gradient of [`energy`] with respect to `x`.
pub fn gradient(
    cloth: &ClothModel,
    x: &[[f64; 3]],
    inertial: &[[f64; 3]],
) -> Vec<[f64; 3]> {
    let dt = cloth.physics.dt;
    let mut g = cloth
        .mass
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            let mut total =
                scale(sub(x[i], inertial[i]), m / (dt * dt));
            total[1] += cloth.physics.gravity * m;
            total
        })
        .collect::<Vec<_>>();
    for f in 0..cloth.faces.len() {
        stretching(cloth, x, f, Some(&mut g));
    }
    for h in 0..cloth.hinges.len() {
        bending(cloth, x, h, Some(&mut g));
    }
    g
}

/// Stretching energy of face `f`; adds its gradient when given.
pub fn stretching(
    cloth: &ClothModel,
    x: &[[f64; 3]],
    f: usize,
    gradient: Option<&mut Vec<[f64; 3]>>,
) -> f64 {
    let [i, j, k] = cloth.faces[f].map(|v| v as usize);
    let [dm00, dm01, dm10, dm11] = cloth.dm_inverse[f];
    let area = cloth.area[f];
    let mu = cloth.material.tri_ke;
    let bulk = cloth.material.bulk();
    let slope = cloth.material.slope();
    let a = sub(x[j], x[i]);
    let b = sub(x[k], x[i]);
    let f0 = add(scale(a, dm00), scale(b, dm10));
    let f1 = add(scale(a, dm01), scale(b, dm11));
    let c = cross(f0, f1);
    let determinant = dot(c, c);
    let ratio = determinant.max(1e-20).sqrt();
    let invariant = dot(f0, f0) + dot(f1, f1);
    let mut density = 0.5 * mu * (invariant - 2.0 * ratio)
        + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0);
    if determinant < 1e-20 {
        density += slope * (determinant - 1e-20);
    }
    if let Some(g) = gradient {
        let derivative = if determinant < 1e-20 {
            slope
        } else {
            (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
        };
        let p0 = scale(
            add(scale(f0, mu), scale(cross(f1, c), 2.0 * derivative)),
            area,
        );
        let p1 = scale(
            add(scale(f1, mu), scale(cross(c, f0), 2.0 * derivative)),
            area,
        );
        let g1 = add(scale(p0, dm00), scale(p1, dm01));
        let g2 = add(scale(p0, dm10), scale(p1, dm11));
        g[i] = sub(sub(g[i], g1), g2);
        g[j] = add(g[j], g1);
        g[k] = add(g[k], g2);
    }
    area * density
}

/// Bending energy of hinge `h`; adds its gradient when given.
pub fn bending(
    cloth: &ClothModel,
    x: &[[f64; 3]],
    h: usize,
    gradient: Option<&mut Vec<[f64; 3]>>,
) -> f64 {
    let ids = cloth.hinges[h].map(|v| v as usize);
    let [x0, x1, x2, x3] = ids.map(|v| x[v]);
    let weight = cloth.bending_weight[h];
    let a = sub(x2, x0);
    let b = sub(x3, x0);
    let c = sub(x3, x1);
    let d = sub(x2, x1);
    let first = cross(a, b);
    let second = cross(c, d);
    let edge = sub(x3, x2);
    let al = norm(first);
    let bl = norm(second);
    let el = norm(edge);
    if al < 1e-6 || bl < 1e-6 || el < 1e-6 {
        return 0.0;
    }
    let n1 = scale(first, 1.0 / al);
    let n2 = scale(second, 1.0 / bl);
    let tangent = scale(edge, 1.0 / el);
    let nc = cross(n1, n2);
    let cosine = dot(n1, n2);
    let sine = dot(tangent, nc);
    let angle = sine.atan2(cosine);
    if let Some(g) = gradient {
        let s = weight * angle / (cosine * cosine + sine * sine);
        let dc = -sine * s;
        let ds = cosine * s;
        let normal_derivative = |n: [f64; 3], l: f64, v: [f64; 3]| {
            scale(sub(v, scale(n, dot(n, v))), 1.0 / l)
        };
        let g1 = normal_derivative(
            n1,
            al,
            add(scale(n2, dc), scale(cross(n2, tangent), ds)),
        );
        let g2 = normal_derivative(
            n2,
            bl,
            add(scale(n1, dc), scale(cross(tangent, n1), ds)),
        );
        let ge = normal_derivative(tangent, el, scale(nc, ds));
        let ga = cross(b, g1);
        let gb = cross(g1, a);
        let gc = cross(d, g2);
        let gd = cross(g2, c);
        let gi = scale(add(ga, gb), -1.0);
        let gj = scale(add(gc, gd), -1.0);
        let gk = sub(add(ga, gd), ge);
        let gl = add(add(gb, gc), ge);
        for (v, gv) in ids.into_iter().zip([gi, gj, gk, gl]) {
            g[v] = add(g[v], gv);
        }
    }
    0.5 * weight * angle * angle
}
