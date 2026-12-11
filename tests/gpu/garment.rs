//! Checks the garment passes on the Two layers state against the CPU:
//! the pair search, the body contact planes and the full gradient.

use std::collections::BTreeSet;
use std::path::Path;

use nedo_bevy::cloth::{
    ClothModel, Material, Physics, add, cross, dot, norm, scale, sub,
};
use nedo_bevy::cpu::contact::{
    ContactConfig, body_terms, ee_terms, triangle_closest_point,
    vt_terms,
};
use nedo_bevy::cpu::detect::detect;
use nedo_bevy::cpu::energy::gradient;
use nedo_bevy::gpu::Gpu;
use nedo_bevy::gpu::garment::{
    GarmentConfig, GarmentInputs, GpuGarment, Step,
};
use nedo_bevy::scene::TwoLayers;
use nedo_bevy::weights::Weights;

const X: usize = 0;
const INERTIAL: usize = 2;
const REFERENCE: usize = 4;
const PLANE_POINT: usize = 5;
const PLANE_NORMAL: usize = 7;
const PLANE_MOTION: usize = 6;

fn f64s(rows: &[[f32; 4]]) -> Vec<[f64; 3]> {
    rows.iter()
        .map(|r| [r[0], r[1], r[2]].map(f64::from))
        .collect::<Vec<_>>()
}

/// Parity of crossings of a ray with the triangles, by brute force.
fn crossings(
    p: [f64; 3],
    ray: [f64; 3],
    points: &[[f64; 3]],
    faces: &[[u32; 3]],
) -> usize {
    let mut hits = 0;
    for f in faces {
        let [a, b, c] = f.map(|v| points[v as usize]);
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let h = cross(ray, e2);
        let det = dot(e1, h);
        if det.abs() < 1e-14 {
            continue;
        }
        let s = sub(p, a);
        let u = dot(s, h) / det;
        let q = cross(s, e1);
        let v = dot(ray, q) / det;
        let t = dot(e2, q) / det;
        if (0.0..=1.0).contains(&u)
            && v >= 0.0
            && u + v <= 1.0
            && t > 0.0
        {
            hits += 1;
        }
    }
    hits % 2
}

pub fn two_layers_matches_cpu(gpu: &Gpu) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("research/data/two_layers.safetensors");
    if !path.exists() {
        println!(
            "skipping the Two layers check: {} is missing",
            path.display()
        );
        return;
    }
    let scene = TwoLayers::load(&path).expect("scene loads");
    let n = scene.rest.len();
    let material = Material {
        density: 0.25,
        tri_ke: 15.0,
        tri_ka: 25.0,
        edge_ke: 0.0005,
    };
    let cloth = ClothModel::new(
        scene
            .rest
            .iter()
            .map(|p| p.map(f64::from))
            .collect::<Vec<_>>(),
        scene.triangles.clone(),
        vec![false; n],
        material,
        Physics::default(),
    );
    let config = GarmentConfig::two_layers();
    let garment = GpuGarment::new(
        &gpu.device,
        &Weights::released(),
        GarmentInputs {
            cloth: &cloth,
            positions: &scene.positions,
            velocities: &scene.velocities,
            body_frames: &scene.body_frames,
            body_triangles: &scene.body_triangles,
            config,
            spheres: 0,
            soft_pins: &[],
            external_body: false,
        },
    );
    let dt = cloth.physics.dt;
    let step = Step::at(&scene.body_times, 0.0, dt);
    garment.set_step(&gpu.queue, step);
    let x = scene
        .positions
        .iter()
        .map(|p| p.map(f64::from))
        .collect::<Vec<_>>();
    let inertial = x
        .iter()
        .zip(&scene.velocities)
        .map(|(p, v)| add(*p, scale(v.map(f64::from), dt)))
        .collect::<Vec<_>>();
    let inertial_rows = inertial
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32, 0.0])
        .collect::<Vec<_>>();
    gpu.queue.write_buffer(
        &garment.state,
        garment.region(INERTIAL),
        bytemuck::cast_slice::<[f32; 4], u8>(&inertial_rows),
    );
    let mut encoder =
        gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass =
            encoder.begin_compute_pass(&Default::default());
        garment.record_search_now(&mut pass);
        garment.record_body(&mut pass);
        garment.record_gradient(&mut pass);
    }
    gpu.queue.submit([encoder.finish()]);
    gpu.wait();
    let read_region = |index: usize| {
        f64s(&gpu.read::<[f32; 4]>(
            &garment.state,
            (garment.region(index) / 16) as usize,
            n,
        ))
    };

    // Pair search.
    let reference = read_region(REFERENCE);
    assert_eq!(reference, read_region(X));
    let cpu = detect(
        &reference,
        &cloth.faces,
        &cloth.edges,
        f64::from(config.query_radius),
        1e-5,
    );
    let mut gpu_rows = Vec::new();
    for (start, count, cap) in garment.row_layout() {
        let counts = gpu.read::<u32>(&garment.pairs, start, count);
        let targets = gpu.read::<u32>(
            &garment.pairs,
            start + count,
            count * cap as usize,
        );
        assert!(counts.iter().all(|&c| c <= cap), "row overflow");
        gpu_rows.push(
            counts
                .iter()
                .enumerate()
                .map(|(r, &c)| {
                    targets[r * cap as usize
                        ..r * cap as usize + c as usize]
                        .iter()
                        .copied()
                        .collect::<BTreeSet<_>>()
                })
                .collect::<Vec<_>>(),
        );
    }
    for (name, gpu_side, cpu_side) in [
        ("vertex", &gpu_rows[0], &cpu.vertex_faces),
        ("face", &gpu_rows[1], &cpu.face_vertices),
        ("edge", &gpu_rows[2], &cpu.edge_edges),
    ] {
        let mut differences = 0;
        let mut entries = 0;
        for (g, c) in gpu_side.iter().zip(cpu_side) {
            let c = c.iter().copied().collect::<BTreeSet<_>>();
            differences += g.symmetric_difference(&c).count();
            entries += c.len();
        }
        println!(
            "  {name} rows: {entries} CPU entries, {differences} \
             differ"
        );
        assert!(
            differences * 10_000 <= entries,
            "{name} rows differ in {differences} of {entries}"
        );
    }

    // Contact planes against the next body by brute force.
    let body_next = {
        let (a, w) =
            (step.next as usize, f64::from(step.next_weight));
        scene.body_frames[a]
            .iter()
            .zip(&scene.body_frames[a + 1])
            .map(|(p, q)| {
                [0, 1, 2].map(|k| {
                    f64::from(p[k])
                        + w * (f64::from(q[k]) - f64::from(p[k]))
                })
            })
            .collect::<Vec<_>>()
    };
    let points = read_region(PLANE_POINT);
    let normals = read_region(PLANE_NORMAL);
    let mut worst_distance = 0.0f64;
    let mut sign_mismatches = 0;
    let mut checked = 0;
    for v in (0..n).step_by(7) {
        if points[v][1] < -1e7 {
            continue;
        }
        let mut best = f64::INFINITY;
        for f in &scene.body_triangles {
            let [a, b, c] = f.map(|i| body_next[i as usize]);
            let (closest, _) = triangle_closest_point(a, b, c, x[v]);
            best = best.min(norm(sub(x[v], closest)));
        }
        let gpu_distance = norm(sub(x[v], points[v]));
        worst_distance =
            worst_distance.max((gpu_distance - best).abs());
        let inside = crossings(
            x[v],
            [1.0297, 1.0865, 1.0347],
            &body_next,
            &scene.body_triangles,
        ) == 1;
        let gap = dot(sub(x[v], points[v]), normals[v]);
        if best > 1e-5 && (gap < 0.0) != inside {
            sign_mismatches += 1;
        }
        checked += 1;
    }
    println!(
        "  body planes: {checked} vertices, distance error \
         {worst_distance:.3e}, {sign_mismatches} sign mismatches"
    );
    assert!(worst_distance < 1e-5);
    assert_eq!(sign_mismatches, 0);

    // Gradient with contact, at the CPU pairs.
    let contact = ContactConfig {
        body_radius: f64::from(config.body_radius),
        body_stiffness: f64::from(config.body_stiffness),
        body_friction: f64::from(config.body_friction),
        cloth_radius: f64::from(config.cloth_radius),
        cloth_stiffness: f64::from(config.cloth_stiffness),
        cloth_friction: f64::from(config.cloth_friction),
        friction_epsilon: f64::from(config.friction_eps) * dt,
        edge_epsilon: f64::from(config.edge_epsilon),
    };
    let inertial32 = inertial
        .iter()
        .map(|p| p.map(|c| f64::from(c as f32)))
        .collect::<Vec<_>>();
    let mut expected = gradient(&cloth, &x, &inertial32);
    let motions = read_region(PLANE_MOTION);
    let mut active_body = 0;
    for v in 0..n {
        let (_, g) = body_terms(
            x[v], x[v], points[v], motions[v], normals[v], &contact,
        );
        if g != [0.0; 3] {
            active_body += 1;
        }
        expected[v] = add(expected[v], g);
    }
    let mut active_cloth = 0;
    let mut scatter =
        |terms: Option<(f64, [usize; 4], [[f64; 3]; 4])>| {
            if let Some((_, ids, grads)) = terms {
                active_cloth += 1;
                for (v, g) in ids.into_iter().zip(grads) {
                    expected[v] = add(expected[v], g);
                }
            }
        };
    for (v, row) in cpu.vertex_faces.iter().enumerate() {
        for &f in row {
            scatter(vt_terms(
                v,
                cloth.faces[f as usize],
                &x,
                &x,
                &contact,
            ));
        }
    }
    for (e, row) in cpu.edge_edges.iter().enumerate() {
        for &o in row {
            if (o as usize) > e {
                scatter(ee_terms(
                    cloth.edges[e],
                    cloth.edges[o as usize],
                    &x,
                    &x,
                    &contact,
                ));
            }
        }
    }
    let actual =
        f64s(&gpu.read::<[f32; 4]>(&garment.network.gradient, 0, n));
    let largest = expected
        .iter()
        .flatten()
        .fold(0.0f64, |m, g| m.max(g.abs()));
    // The friction direction of a small slip moves with the f32
    // rounding of the positions, about 6e-8 m here; allow twice that.
    let allowed = (0..n)
        .map(|v| {
            let gap = dot(sub(x[v], points[v]), normals[v]);
            let load = contact.body_stiffness
                * ((contact.body_radius - gap).max(0.0)
                    / contact.body_radius)
                * (contact.body_radius - gap).max(0.0);
            let relative = scale(motions[v], -1.0);
            let tangent = norm(sub(
                relative,
                scale(normals[v], dot(relative, normals[v])),
            ));
            1e-4 * largest
                + contact.body_friction * load * 1.2e-7
                    / tangent.max(1e-12)
        })
        .collect::<Vec<_>>();
    let mut worst = 0.0f64;
    let mut worst_strict = 0.0f64;
    let mut failures = 0;
    for v in 0..n {
        let error = (0..3)
            .map(|k| (actual[v][k] - expected[v][k]).abs())
            .fold(0.0f64, f64::max);
        worst = worst.max(error);
        if allowed[v] <= 1e-4 * largest * 1.0001 {
            worst_strict = worst_strict.max(error);
        }
        if error > allowed[v] {
            failures += 1;
        }
    }
    println!(
        "  gradient: {active_body} body and {active_cloth} cloth \
         contacts; largest component {largest:.3e}; error \
         {worst:.3e}, {worst_strict:.3e} away from small friction \
         slips"
    );
    assert_eq!(
        failures, 0,
        "{failures} vertices beyond the allowed error"
    );
}
