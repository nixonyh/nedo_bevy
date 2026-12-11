//! Checks what a garment worn by an animated body relies on:
//! collider spheres, pins that ride along and an in-place reset.

use nedo_bevy::cloth::{ClothModel, Material, Physics};
use nedo_bevy::gpu::Gpu;
use nedo_bevy::gpu::garment::{
    GarmentConfig, GarmentInputs, GpuGarment, Step,
};
use nedo_bevy::gpu::network::Precision;
use nedo_bevy::weights::Weights;

const STEPS: usize = 3;
const RADIUS: f32 = 0.1;

/// A body far below the cloth.
const FLOOR: [[f32; 3]; 3] =
    [[0.0, -9.0, 0.0], [0.0, -9.0, 1.0], [1.0, -9.0, 0.0]];

struct Scene<'a> {
    gpu: &'a Gpu,
    garment: GpuGarment,
    cloth: ClothModel,
    start: Vec<[f32; 3]>,
    first: bool,
}

impl<'a> Scene<'a> {
    /// A free 0.4 m sheet just above a sphere at the origin.
    fn new(gpu: &'a Gpu, spheres: usize, soft_pin: f32) -> Self {
        let sheet = ClothModel::hanging_square(24, 0.4);
        let n = sheet.vertices();
        let cloth = ClothModel::new(
            sheet.rest,
            sheet.faces,
            vec![false; n],
            Material::default(),
            Physics {
                dt: 1.0 / (60 * STEPS) as f64,
                ..Physics::default()
            },
        );
        let start = cloth
            .rest
            .iter()
            .map(|&[x, _, z]| {
                [x as f32, RADIUS + 0.01, z as f32 - 0.2]
            })
            .collect::<Vec<_>>();
        let garment = GpuGarment::new(
            &gpu.device,
            &Weights::released(),
            GarmentInputs {
                cloth: &cloth,
                positions: &start,
                velocities: &vec![[0.0; 3]; n],
                body_frames: &[FLOOR.to_vec(), FLOOR.to_vec()],
                body_triangles: &[[0, 1, 2]],
                spheres,
                soft_pins: &vec![soft_pin; n],
                config: GarmentConfig {
                    cloth_radius: 0.0,
                    body_sign_by_normal: true,
                    precision: Precision::Half,
                    ..GarmentConfig::two_layers()
                },
                external_body: false,
            },
        );
        Self {
            gpu,
            garment,
            cloth,
            start,
            first: true,
        }
    }

    fn shifted(&self, x: f32) -> Vec<[f32; 3]> {
        self.start
            .iter()
            .map(|p| [p[0] + x, p[1], p[2]])
            .collect::<Vec<_>>()
    }

    fn frame(&mut self) {
        let steps = std::array::from_fn::<_, STEPS, _>(|k| Step {
            current: 0,
            next: 0,
            current_weight: k as f32 / STEPS as f32,
            next_weight: (k + 1) as f32 / STEPS as f32,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&Default::default());
        self.garment.record_steps(
            &self.gpu.queue,
            &mut encoder,
            &steps,
            self.first,
        );
        self.gpu.queue.submit([encoder.finish()]);
        self.gpu.wait();
        self.first = false;
    }

    fn rows(&self, start: usize) -> Vec<[f32; 4]> {
        self.gpu.read::<[f32; 4]>(
            &self.garment.state,
            start,
            self.cloth.vertices(),
        )
    }
}

fn length(p: &[f32]) -> f32 {
    p[..3].iter().map(|c| c * c).sum::<f32>().sqrt()
}

pub fn cloth_rests_on_a_sphere(gpu: &Gpu) {
    let mut scene = Scene::new(gpu, 1, 0.0);
    let sphere = [[0.0, 0.0, 0.0, RADIUS]];
    scene.garment.set_spheres(&gpu.queue, &sphere, &sphere);
    for _ in 0..60 {
        scene.frame();
    }
    let positions = scene.rows(0);
    let nearest =
        positions.iter().map(|p| length(p)).fold(f32::MAX, f32::min);
    assert!(nearest > RADIUS - 0.002, "in the sphere: {nearest}");
    let top = positions.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    assert!((top - RADIUS).abs() < 0.015, "top at {top}");
    // The sheet drapes over it.
    let lowest =
        positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    assert!(lowest < 0.05, "lowest at {lowest}");

    for (p, normal) in positions
        .iter()
        .zip(scene.rows(scene.garment.normals_start()))
    {
        assert!((length(&normal) - 1.0).abs() < 1e-3, "{p:?}");
    }

    let start = scene.start.clone();
    scene.garment.reset(&gpu.queue, &start);
    for (p, q) in scene.rows(0).iter().zip(&start) {
        assert_eq!(&p[..3], q);
    }
}

pub fn pinned_cloth_rides_along(gpu: &Gpu) {
    let mut scene = Scene::new(gpu, 0, 20.0);
    // 1.2 m/s, several times the solver's largest move per step.
    let mut x = 0.0;
    for _ in 0..30 {
        let (from, to) = (scene.shifted(x), scene.shifted(x + 0.02));
        scene.garment.set_pin_keyframes(&gpu.queue, &from, &to);
        scene.frame();
        x += 0.02;
    }
    let targets = scene.shifted(x);
    let worst = scene
        .rows(0)
        .iter()
        .zip(&targets)
        .map(|(p, q)| {
            length(&[p[0] - q[0], p[1] - q[1], p[2] - q[2]])
        })
        .fold(0.0, f32::max);
    assert!(worst < 0.01, "{worst} m behind");
}
