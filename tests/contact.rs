//! Checks the f64 contact gradients against central finite
//! differences on two overlapping sheets above a body plane. Friction
//! is lagged as upstream: its gradient holds the normal, load and
//! weights fixed, so it is checked on its own.

use nedo_bevy::cloth::ClothModel;
use nedo_bevy::cpu::contact::{
    ContactConfig, body_terms, ee_terms, friction_work,
    point_triangle_distance, segment_distance, vt_terms,
};

fn noise(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

const CONFIG: ContactConfig = ContactConfig {
    body_radius: 0.005,
    body_stiffness: 2000.0,
    body_friction: 0.0,
    cloth_radius: 0.002,
    cloth_stiffness: 1000.0,
    cloth_friction: 0.0,
    friction_epsilon: 0.01 / 300.0,
    edge_epsilon: 1e-5,
};

struct Setup {
    faces: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
    vt: Vec<(usize, usize)>,
    ee: Vec<(usize, usize)>,
    current: Vec<[f64; 3]>,
    plane: ([f64; 3], [f64; 3], [f64; 3]),
}

impl Setup {
    fn energy(&self, x: &[[f64; 3]]) -> f64 {
        let mut total = 0.0;
        let (point, motion, normal) = self.plane;
        for (v, p) in x.iter().enumerate() {
            total += body_terms(
                *p,
                self.current[v],
                point,
                motion,
                normal,
                &CONFIG,
            )
            .0;
        }
        for &(v, f) in &self.vt {
            total +=
                vt_terms(v, self.faces[f], x, &self.current, &CONFIG)
                    .map_or(0.0, |t| t.0);
        }
        for &(a, b) in &self.ee {
            total += ee_terms(
                self.edges[a],
                self.edges[b],
                x,
                &self.current,
                &CONFIG,
            )
            .map_or(0.0, |t| t.0);
        }
        total
    }

    fn gradient(&self, x: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let mut g = vec![[0.0; 3]; x.len()];
        let (point, motion, normal) = self.plane;
        for (v, p) in x.iter().enumerate() {
            let (_, gv) = body_terms(
                *p,
                self.current[v],
                point,
                motion,
                normal,
                &CONFIG,
            );
            for k in 0..3 {
                g[v][k] += gv[k];
            }
        }
        let mut scatter = |ids: [usize; 4], grads: [[f64; 3]; 4]| {
            for (v, gv) in ids.into_iter().zip(grads) {
                for k in 0..3 {
                    g[v][k] += gv[k];
                }
            }
        };
        for &(v, f) in &self.vt {
            if let Some((_, ids, grads)) =
                vt_terms(v, self.faces[f], x, &self.current, &CONFIG)
            {
                scatter(ids, grads);
            }
        }
        for &(a, b) in &self.ee {
            if let Some((_, ids, grads)) = ee_terms(
                self.edges[a],
                self.edges[b],
                x,
                &self.current,
                &CONFIG,
            ) {
                scatter(ids, grads);
            }
        }
        g
    }
}

#[test]
fn contact_gradient_matches_finite_differences() {
    // Two 6 x 6 sheets 1.2 mm apart, 3 mm above a body plane at y =
    // 0.
    let sheet = ClothModel::hanging_square(6, 0.02);
    let n = sheet.vertices();
    let mut seed = 0x853c49e6748fea9b;
    let mut x = Vec::new();
    for layer in 0..2 {
        for p in &sheet.rest {
            x.push([
                p[0] + 0.0007 * noise(&mut seed)
                    + 0.001 * layer as f64,
                0.003
                    + 0.0012 * layer as f64
                    + 0.0004 * noise(&mut seed),
                p[2] + 0.0007 * noise(&mut seed),
            ]);
        }
    }
    let current = x
        .iter()
        .map(|p| {
            [
                p[0] - 0.0004 * noise(&mut seed),
                p[1],
                p[2] + 0.00002 * noise(&mut seed),
            ]
        })
        .collect::<Vec<_>>();
    let mut faces = sheet.faces.clone();
    faces.extend(sheet.faces.iter().map(|f| f.map(|v| v + n as u32)));
    let mut edges = sheet.edges.clone();
    edges.extend(sheet.edges.iter().map(|e| e.map(|v| v + n as u32)));
    let mut vt = Vec::new();
    for v in 0..2 * n {
        for (f, face) in faces.iter().enumerate() {
            let [a, b, c] = face.map(|i| x[i as usize]);
            if !face.contains(&(v as u32))
                && point_triangle_distance(x[v], a, b, c) < 0.008
            {
                vt.push((v, f));
            }
        }
    }
    let mut ee = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        for (j, o) in edges.iter().enumerate().skip(i + 1) {
            let shared = e.iter().any(|v| o.contains(v));
            let [a, b] = e.map(|v| x[v as usize]);
            let [c, d] = o.map(|v| x[v as usize]);
            if !shared && segment_distance(a, b, c, d, 1e-5) < 0.008 {
                ee.push((i, j));
            }
        }
    }
    let setup = Setup {
        faces,
        edges,
        vt,
        ee,
        current,
        plane: (
            [0.0, 0.0, 0.0],
            [0.0002, 0.0, -0.0001],
            [0.0, 1.0, 0.0],
        ),
    };
    let analytic = setup.gradient(&x);
    let scale = analytic
        .iter()
        .flatten()
        .fold(0.0f64, |m, g| m.max(g.abs()));
    let h = 1e-8;
    let mut worst = 0.0f64;
    for v in 0..x.len() {
        for axis in 0..3 {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus[v][axis] += h;
            minus[v][axis] -= h;
            let numeric = (setup.energy(&plus)
                - setup.energy(&minus))
                / (2.0 * h);
            worst = worst.max((numeric - analytic[v][axis]).abs());
        }
    }
    println!(
        "{} vt and {} ee pairs; largest gradient error {worst:.3e}, \
         largest component {scale:.3e}",
        setup.vt.len(),
        setup.ee.len()
    );
    assert!(scale > 0.1, "contact is active");
    assert!(worst < 1e-5 * scale, "{worst:e} vs {scale:e}");
}

#[test]
fn friction_gradient_matches_finite_differences() {
    let normal = [0.36, 0.48, 0.8];
    let load = 3.0;
    let epsilon = 0.01 / 300.0;
    let mut worst = 0.0f64;
    // Inside and outside the smoothing radius.
    for relative in [[1e-5, -2e-5, 4e-6], [2e-4, -1e-4, 5e-5]] {
        let (_, analytic) =
            friction_work(relative, normal, load, epsilon);
        let h = 1e-11;
        for axis in 0..3 {
            let mut plus = relative;
            let mut minus = relative;
            plus[axis] += h;
            minus[axis] -= h;
            let numeric =
                (friction_work(plus, normal, load, epsilon).0
                    - friction_work(minus, normal, load, epsilon).0)
                    / (2.0 * h);
            worst = worst.max((numeric - analytic[axis]).abs());
        }
    }
    println!(
        "largest friction gradient error {worst:.3e} for load {load}"
    );
    assert!(worst < 1e-5 * load, "{worst:e}");
}
