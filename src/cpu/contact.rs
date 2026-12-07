//! Contact and friction terms in f64, following upstream
//! `nedo/energy/contact.py` and `kernels.py`.

use crate::cloth::{add, cross, dot, norm, scale, sub};

/// Contact settings, upstream `PhysicsConfig` and `Material`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactConfig {
    pub body_radius: f64,
    pub body_stiffness: f64,
    pub body_friction: f64,
    pub cloth_radius: f64,
    pub cloth_stiffness: f64,
    pub cloth_friction: f64,
    /// `friction_eps * dt`.
    pub friction_epsilon: f64,
    pub edge_epsilon: f64,
}

/// Penalty `k (r - d)^3 / (3 r)` and its load for distance `d`.
pub fn contact_potential(
    distance: f64,
    radius: f64,
    stiffness: f64,
) -> (f64, f64) {
    let penetration = (radius - distance).max(0.0);
    let load = stiffness * (penetration / radius) * penetration;
    (load * penetration / 3.0, load)
}

/// Smoothed Coulomb friction work and its gradient for a relative
/// displacement.
pub fn friction_work(
    relative: [f64; 3],
    normal: [f64; 3],
    load: f64,
    epsilon: f64,
) -> (f64, [f64; 3]) {
    let tangent = sub(relative, scale(normal, dot(relative, normal)));
    let distance = norm(tangent);
    let ratio = (distance / epsilon).min(1.0);
    let mut value = load * (distance - epsilon / 3.0);
    let mut derivative = load;
    if distance < epsilon {
        value = load * distance * ratio * (1.0 - ratio / 3.0);
        derivative = load * ratio * (2.0 - ratio);
    }
    let mut gradient = [0.0; 3];
    if distance > 0.0 {
        gradient = scale(tangent, derivative / distance);
        gradient =
            sub(gradient, scale(normal, dot(gradient, normal)));
    }
    (value, gradient)
}

/// Closest point on a triangle and its barycentric weights.
pub fn triangle_closest_point(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    p: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let normal = cross(ab, ac);
    let area_sq = dot(normal, normal);
    if area_sq > 0.0 {
        let v = dot(cross(sub(p, a), ac), normal) / area_sq;
        let w = dot(cross(ab, sub(p, a)), normal) / area_sq;
        let u = 1.0 - v - w;
        if u.min(v).min(w) >= 0.0 {
            return (
                add(a, add(scale(ab, v), scale(ac, w))),
                [u, v, w],
            );
        }
    }
    let vertices = [a, b, c];
    let mut closest = a;
    let mut bary = [1.0, 0.0, 0.0];
    let mut best = dot(sub(p, a), sub(p, a));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let edge = sub(vertices[j], vertices[i]);
        let length_sq = dot(edge, edge);
        if length_sq > 0.0 {
            let t = (dot(sub(p, vertices[i]), edge) / length_sq)
                .clamp(0.0, 1.0);
            let point = add(vertices[i], scale(edge, t));
            let distance = dot(sub(p, point), sub(p, point));
            if distance < best {
                best = distance;
                closest = point;
                bary = [0.0; 3];
                bary[i] = 1.0 - t;
                bary[j] = t;
            }
        }
    }
    (closest, bary)
}

/// Parameters `(s, t)` of the closest points of segments `p1 q1` and
/// `p2 q2`, as Warp's `closest_point_edge_edge`.
pub fn closest_point_edge_edge(
    p1: [f64; 3],
    q1: [f64; 3],
    p2: [f64; 3],
    q2: [f64; 3],
    epsilon: f64,
) -> (f64, f64) {
    let d1 = sub(q1, p1);
    let d2 = sub(q2, p2);
    let r = sub(p1, p2);
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    if a <= epsilon && e <= epsilon {
        return (0.0, 0.0);
    }
    if a <= epsilon {
        return (0.0, (f / e).clamp(0.0, 1.0));
    }
    let c = dot(d1, r);
    if e <= epsilon {
        return ((-c / a).clamp(0.0, 1.0), 0.0);
    }
    let b = dot(d1, d2);
    let denom = a * e - b * b;
    let mut s = if denom != 0.0 {
        ((b * f - c * e) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((b - c) / a).clamp(0.0, 1.0);
    }
    (s, t)
}

/// Energy and gradient of body contact and friction at one vertex
/// with one contact plane.
pub fn body_terms(
    x: [f64; 3],
    current: [f64; 3],
    point: [f64; 3],
    motion: [f64; 3],
    normal: [f64; 3],
    config: &ContactConfig,
) -> (f64, [f64; 3]) {
    let gap = dot(sub(x, point), normal);
    let (value, load) = contact_potential(
        gap,
        config.body_radius,
        config.body_stiffness,
    );
    if load <= 0.0 {
        return (0.0, [0.0; 3]);
    }
    let relative = sub(sub(x, current), motion);
    let (work, slip) = friction_work(
        relative,
        normal,
        config.body_friction * load,
        config.friction_epsilon,
    );
    (value + work, add(scale(normal, -load), slip))
}

/// Energy and per-corner gradients of one cloth pair given the four
/// vertex ids, their weights and the separation vector.
fn cloth_terms(
    separation: [f64; 3],
    ids: [usize; 4],
    weights: [f64; 4],
    x: &[[f64; 3]],
    current: &[[f64; 3]],
    config: &ContactConfig,
) -> Option<(f64, [[f64; 3]; 4])> {
    let distance = norm(separation);
    if !distance.is_finite() || distance >= config.cloth_radius {
        return None;
    }
    let (value, mut load) = contact_potential(
        distance,
        config.cloth_radius,
        config.cloth_stiffness,
    );
    let mut normal = [0.0; 3];
    if distance > 0.0 {
        normal = scale(separation, 1.0 / distance);
    } else {
        load = 0.0;
    }
    let mut relative = [0.0; 3];
    for corner in 0..4 {
        relative = add(
            relative,
            scale(
                sub(x[ids[corner]], current[ids[corner]]),
                weights[corner],
            ),
        );
    }
    let (work, slip) = friction_work(
        relative,
        normal,
        config.cloth_friction * load,
        config.friction_epsilon,
    );
    let force = add(scale(normal, -load), slip);
    Some((value + work, weights.map(|w| scale(force, w))))
}

/// Energy and gradients of a vertex-triangle pair.
pub fn vt_terms(
    vertex: usize,
    face: [u32; 3],
    x: &[[f64; 3]],
    current: &[[f64; 3]],
    config: &ContactConfig,
) -> Option<(f64, [usize; 4], [[f64; 3]; 4])> {
    let ids = [
        vertex,
        face[0] as usize,
        face[1] as usize,
        face[2] as usize,
    ];
    let (closest, bary) = triangle_closest_point(
        x[ids[1]], x[ids[2]], x[ids[3]], x[ids[0]],
    );
    let separation = sub(x[ids[0]], closest);
    let weights = [1.0, -bary[0], -bary[1], -bary[2]];
    cloth_terms(separation, ids, weights, x, current, config)
        .map(|(value, gradient)| (value, ids, gradient))
}

/// Energy and gradients of an edge-edge pair.
pub fn ee_terms(
    first: [u32; 2],
    second: [u32; 2],
    x: &[[f64; 3]],
    current: &[[f64; 3]],
    config: &ContactConfig,
) -> Option<(f64, [usize; 4], [[f64; 3]; 4])> {
    let ids = [
        first[0] as usize,
        first[1] as usize,
        second[0] as usize,
        second[1] as usize,
    ];
    let [a, b, c, d] = ids.map(|v| x[v]);
    let (s, t) =
        closest_point_edge_edge(a, b, c, d, config.edge_epsilon);
    let separation =
        sub(add(a, scale(sub(b, a), s)), add(c, scale(sub(d, c), t)));
    let weights = [1.0 - s, s, t - 1.0, -t];
    cloth_terms(separation, ids, weights, x, current, config)
        .map(|(value, gradient)| (value, ids, gradient))
}

/// Distance from a point to a triangle.
pub fn point_triangle_distance(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> f64 {
    let (closest, _) = triangle_closest_point(a, b, c, p);
    norm(sub(p, closest))
}

/// Distance between two segments.
pub fn segment_distance(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
    epsilon: f64,
) -> f64 {
    let (s, t) = closest_point_edge_edge(a, b, c, d, epsilon);
    norm(sub(
        add(a, scale(sub(b, a), s)),
        add(c, scale(sub(d, c), t)),
    ))
}
