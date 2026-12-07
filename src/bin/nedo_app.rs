//! Interactive NeDO scenes in a window. The solver runs on Bevy's GPU
//! device and the meshes read their positions straight from the
//! solver's storage buffers.
//!
//! Usage: nedo_app [--scene PATH] [--start N]
//!
//! `--start` picks the first scene: 1 sphere, 2 Two layers, 3 Jump at
//! low resolution, 4 Jump.

use std::path::PathBuf;
use std::time::Duration;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::input::mouse::{
    AccumulatedMouseMotion, AccumulatedMouseScroll,
};
use bevy::mesh::{
    Indices, MeshVertexBufferLayoutRef, PrimitiveTopology,
};
use bevy::pbr::{
    Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin,
};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, Buffer, RenderPipelineDescriptor,
    SpecializedMeshPipelineError,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::shader::ShaderRef;
use bevy::window::PrimaryWindow;
use nedo_bevy::gpu::garment::{
    GarmentInputs, GpuGarment, Interaction, Step,
};
use nedo_bevy::scene::ClothScene;
use nedo_bevy::weights::Weights;

const SHADER: &str = "shaders/storage_mesh.wesl";
const GRAB_STIFFNESS: f32 = 20.0;
const MAX_STEPS_PER_FRAME: usize = 10;
const WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const STEPS_PER_SECOND: f64 = 300.0;

/// A mesh drawn from vertex positions in a storage buffer.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct StorageMeshMaterial {
    #[storage(0, read_only, buffer)]
    positions: Buffer,
    #[uniform(1)]
    color: LinearRgba,
    /// Index of the first position in x.
    #[uniform(2)]
    offset: UVec4,
}

impl Material for StorageMeshMaterial {
    fn vertex_shader() -> ShaderRef {
        SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        SHADER.into()
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// The scenes on the CPU, kept for resets.
#[derive(Resource)]
struct Scenes {
    list: Vec<ClothScene>,
    current: usize,
    /// Centroid of the collider in each frame, per scene.
    body_centers: Vec<Vec<Vec3>>,
}

impl Scenes {
    fn scene(&self) -> &ClothScene {
        &self.list[self.current]
    }

    /// Collider centroid at `time`.
    fn body_center(&self, time: f64) -> Vec3 {
        let step = Step::at(&self.scene().body_times, time, 0.0);
        let centers = &self.body_centers[self.current];
        centers[step.current as usize].lerp(
            centers[step.current as usize + 1],
            step.current_weight,
        )
    }
}

/// Solver state on the GPU and playback settings.
#[derive(Resource)]
struct Sim {
    garment: Option<GpuGarment>,
    /// Steps since the last reset.
    steps: u64,
    paused: bool,
    body_frozen: bool,
    /// Simulated seconds per wall-clock second.
    speed: f64,
    /// Steps owed to the wall clock.
    owed: f64,
    /// Body time in seconds.
    body_time: f64,
    /// Steps and seconds counted towards the next rate update.
    window_steps: usize,
    window_seconds: f64,
    /// Simulated seconds per wall-clock second, averaged.
    rate: f64,
    needs_search: bool,
    grabbing: bool,
    /// Last submission of the previous frame's steps.
    in_flight: Option<wgpu::SubmissionIndex>,
}

/// Marks entities that belong to the current scene.
#[derive(Component)]
struct SceneEntity;

/// Camera orbit around a focus point.
#[derive(Resource)]
struct Orbit {
    focus: Vec3,
    /// Keep the focus on the collider.
    follow: bool,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

fn main() {
    let mut scene_path = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/research/data/two_layers.safetensors"
    ));
    let mut start = 1usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--start" => {
                start = args
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
                    .expect("scene number")
            }
            "--scene" => {
                scene_path =
                    PathBuf::from(args.next().expect("scene path"))
            }
            _ => panic!("unknown argument {arg}"),
        }
    }
    let mut list = vec![ClothScene::sphere(1, 5)];
    match ClothScene::two_layers(&scene_path) {
        Ok(scene) => list.push(scene),
        Err(error) => println!("Two layers unavailable: {error}"),
    }
    for (file, name) in
        [("jump_low", "Jump, low resolution"), ("jump", "Jump")]
    {
        let path = PathBuf::from(format!(
            "{}/research/data/{file}.safetensors",
            env!("CARGO_MANIFEST_DIR")
        ));
        match ClothScene::jump(&path) {
            Ok(mut scene) => {
                scene.name = name;
                list.push(scene);
            }
            Err(error) => println!("{name} unavailable: {error}"),
        }
    }
    let body_centers = list
        .iter()
        .map(|scene| {
            scene
                .body_frames
                .iter()
                .map(|frame| {
                    frame.iter().fold(Vec3::ZERO, |sum, p| {
                        sum + Vec3::from_array(*p)
                    }) / frame.len() as f32
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let current = start.clamp(1, list.len()) - 1;
    let focus = if current > 0 {
        body_centers[current][0]
    } else {
        Vec3::new(0.0, 0.2, 0.0)
    };
    println!(
        "Controls:\n  1 2 3 4        sphere / Two layers / Jump low \
         resolution / Jump\n  left drag      orbit\n  shift + drag   \
         pull the cloth\n  scroll         zoom\n  space          \
         pause\n  b              freeze the body\n  up / down      \
         speed x2 / x0.5\n  r              reset\n  f              \
         follow the body on or off"
    );
    App::new()
        .add_plugins((
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/assets"
                    )
                    .into(),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "NeDO".into(),
                        resolution: (1280u32, 860u32).into(),
                        ..default()
                    }),
                    ..default()
                }),
            MaterialPlugin::<StorageMeshMaterial>::default(),
        ))
        .insert_resource(ClearColor(Color::srgb(0.11, 0.12, 0.14)))
        .insert_resource(Scenes {
            list,
            current,
            body_centers,
        })
        .insert_resource(Sim {
            garment: None,
            steps: 0,
            paused: false,
            body_frozen: false,
            speed: 1.0,
            owed: 0.0,
            body_time: 0.0,
            window_steps: 0,
            window_seconds: 0.0,
            rate: 0.0,
            needs_search: true,
            grabbing: false,
            in_flight: None,
        })
        .insert_resource(Orbit {
            focus,
            follow: current > 0,
            yaw: 0.6,
            pitch: 0.45,
            distance: if current > 0 { 2.6 } else { 2.2 },
        })
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (controls, init_sim, orbit_camera, step_sim, title)
                .chain(),
        )
        .run();
}

fn setup(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 1.0, 2.2),
    ));
}

/// Creates the solver and meshes of the current scene once the render
/// device exists.
fn init_sim(
    mut commands: Commands,
    device: Option<Res<RenderDevice>>,
    scenes: Res<Scenes>,
    mut sim: ResMut<Sim>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StorageMeshMaterial>>,
) {
    if sim.garment.is_some() {
        return;
    }
    let Some(device) = device else {
        return;
    };
    let scene = scenes.scene();
    let garment = GpuGarment::new(
        device.wgpu_device(),
        &Weights::released(),
        GarmentInputs {
            cloth: &scene.cloth,
            positions: &scene.positions,
            velocities: &scene.velocities,
            body_frames: &scene.body_frames,
            body_triangles: &scene.body_triangles,
            config: scene.config,
        },
    );
    let positions = Buffer::from(garment.state.clone());
    let rest = scene.positions.clone();

    // One mesh per color over all vertices, so indices stay global.
    let colors =
        [Color::srgb(0.86, 0.38, 0.26), Color::srgb(0.27, 0.5, 0.82)];
    for (layer, color) in colors.iter().enumerate() {
        let indices = scene
            .cloth
            .faces
            .iter()
            .filter(|f| scene.layers[f[0] as usize] as usize == layer)
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        if indices.is_empty() {
            continue;
        }
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            rest.clone(),
        )
        .with_inserted_indices(Indices::U32(indices));
        let material = materials.add(StorageMeshMaterial {
            positions: positions.clone(),
            color: (*color).into(),
            offset: UVec4::ZERO,
        });
        commands.spawn((
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(material),
            NoFrustumCulling,
            SceneEntity,
        ));
    }
    let body_mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        scene.body_frames[0].clone(),
    )
    .with_inserted_indices(Indices::U32(
        scene
            .body_triangles
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
    ));
    let body = materials.add(StorageMeshMaterial {
        positions: Buffer::from(garment.body.clone()),
        color: Color::srgb(0.78, 0.76, 0.72).into(),
        // The next body follows the current one.
        offset: UVec4::new(
            scene.body_frames[0].len() as u32,
            0,
            0,
            0,
        ),
    });
    commands.spawn((
        Mesh3d(meshes.add(body_mesh)),
        MeshMaterial3d(body),
        NoFrustumCulling,
        SceneEntity,
    ));
    sim.garment = Some(garment);
    sim.steps = 0;
    sim.owed = 0.0;
    sim.body_time = 0.0;
    sim.needs_search = true;
    sim.in_flight = None;
}

fn controls(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    entities: Query<Entity, With<SceneEntity>>,
    mut scenes: ResMut<Scenes>,
    mut sim: ResMut<Sim>,
    mut orbit: ResMut<Orbit>,
) {
    if keys.just_pressed(KeyCode::Space) {
        sim.paused = !sim.paused;
    }
    if keys.just_pressed(KeyCode::KeyB) {
        sim.body_frozen = !sim.body_frozen;
    }
    if keys.just_pressed(KeyCode::ArrowUp) {
        sim.speed = (sim.speed * 2.0).min(4.0);
    }
    if keys.just_pressed(KeyCode::ArrowDown) {
        sim.speed = (sim.speed * 0.5).max(1.0 / 16.0);
    }
    if keys.just_pressed(KeyCode::KeyF) {
        orbit.follow = !orbit.follow;
    }
    let mut next = None;
    if keys.just_pressed(KeyCode::Digit1) {
        next = Some(0);
    }
    for (key, index) in [
        (KeyCode::Digit2, 1),
        (KeyCode::Digit3, 2),
        (KeyCode::Digit4, 3),
    ] {
        if keys.just_pressed(key) && index < scenes.list.len() {
            next = Some(index);
        }
    }
    if keys.just_pressed(KeyCode::KeyR) {
        next = Some(scenes.current);
    }
    if let Some(index) = next {
        // Finish queued work before dropping the solver buffers.
        sim.in_flight = None;
        sim.garment = None;
        for entity in &entities {
            commands.entity(entity).despawn();
        }
        if index != scenes.current {
            scenes.current = index;
            orbit.follow = index > 0;
            orbit.focus = if index > 0 {
                scenes.body_center(0.0)
            } else {
                Vec3::new(0.0, 0.2, 0.0)
            };
            orbit.distance = if index > 0 { 2.6 } else { 2.2 };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn orbit_camera(
    scenes: Res<Scenes>,
    sim: Res<Sim>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    mut orbit: ResMut<Orbit>,
    mut camera: Query<&mut Transform, With<Camera3d>>,
) {
    let shift = keys.pressed(KeyCode::ShiftLeft)
        || keys.pressed(KeyCode::ShiftRight);
    if buttons.pressed(MouseButton::Left) && !shift {
        orbit.yaw -= motion.delta.x * 0.005;
        orbit.pitch =
            (orbit.pitch + motion.delta.y * 0.005).clamp(-1.4, 1.4);
    }
    orbit.distance = (orbit.distance * (1.0 - scroll.delta.y * 0.02))
        .clamp(0.3, 8.0);
    if orbit.follow {
        orbit.focus = scenes.body_center(sim.body_time);
    }
    let direction = Vec3::new(
        orbit.yaw.sin() * orbit.pitch.cos(),
        orbit.pitch.sin(),
        orbit.yaw.cos() * orbit.pitch.cos(),
    );
    for mut transform in &mut camera {
        *transform = Transform::from_translation(
            orbit.focus + direction * orbit.distance,
        )
        .looking_at(orbit.focus, Vec3::Y);
    }
}

/// Records and submits the steps the wall clock asks for, one command
/// buffer each, with at most one frame of steps queued.
#[allow(clippy::too_many_arguments)]
fn step_sim(
    time: Res<Time>,
    queue: Option<Res<RenderQueue>>,
    render_device: Option<Res<RenderDevice>>,
    scenes: Res<Scenes>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Query<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform)>,
    mut sim: ResMut<Sim>,
) {
    let (Some(queue), Some(render_device)) = (queue, render_device)
    else {
        return;
    };
    let sim = &mut *sim;
    let Some(garment) = sim.garment.as_ref() else {
        return;
    };
    let device = render_device.wgpu_device();
    if let Some(index) = sim.in_flight.take()
        && device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(WAIT_TIMEOUT),
            })
            .is_err()
    {
        error!(
            "the solver did not finish within {WAIT_TIMEOUT:?}; \
             pausing"
        );
        sim.paused = true;
    }

    let shift = keys.pressed(KeyCode::ShiftLeft)
        || keys.pressed(KeyCode::ShiftRight);
    let drag = shift && buttons.pressed(MouseButton::Left);
    let pick = drag && !sim.grabbing;
    sim.grabbing = drag;
    let mut interaction = Interaction {
        flags: [u32::from(pick), u32::from(drag), 0, 0],
        ..default()
    };
    if let (Ok(window), Ok((camera, transform))) =
        (window.single(), camera.single())
        && let Some(cursor) = window.cursor_position()
        && let Ok(ray) = camera.viewport_to_world(transform, cursor)
    {
        interaction.origin = ray.origin.extend(0.0).to_array();
        interaction.direction =
            ray.direction.extend(GRAB_STIFFNESS).to_array();
    } else {
        interaction.flags = [0; 4];
    }
    garment.set_interaction(&queue, interaction);
    if pick {
        let mut encoder =
            device.create_command_encoder(&Default::default());
        garment.record_pick(
            &mut encoder.begin_compute_pass(&Default::default()),
        );
        sim.in_flight = Some(queue.submit([encoder.finish()]));
    }
    if sim.paused {
        sim.owed = 0.0;
        return;
    }
    // Steps owed to the wall clock, dropping any backlog beyond a
    // frame.
    sim.owed = (sim.owed
        + time.delta_secs_f64() * STEPS_PER_SECOND * sim.speed)
        .min(MAX_STEPS_PER_FRAME as f64);
    let steps = sim.owed.floor() as usize;
    sim.owed -= steps as f64;
    let scene = scenes.scene();
    let dt = scene.cloth.physics.dt;
    for _ in 0..steps {
        let step = if sim.body_frozen {
            Step::at(&scene.body_times, sim.body_time, 0.0)
        } else {
            let step = Step::at(&scene.body_times, sim.body_time, dt);
            sim.body_time += dt;
            step
        };
        garment.set_step(&queue, step);
        let mut encoder =
            device.create_command_encoder(&Default::default());
        garment.record_step(
            &mut encoder.begin_compute_pass(&Default::default()),
            sim.needs_search,
        );
        sim.in_flight = Some(queue.submit([encoder.finish()]));
        sim.needs_search = false;
        sim.steps += 1;
    }
    sim.window_steps += steps;
}

fn title(
    time: Res<Time>,
    scenes: Res<Scenes>,
    mut sim: ResMut<Sim>,
    mut window: Query<&mut Window, With<PrimaryWindow>>,
) {
    sim.window_seconds += time.delta_secs_f64();
    if sim.window_seconds >= 0.5 {
        sim.rate = sim.window_steps as f64
            / STEPS_PER_SECOND
            / sim.window_seconds;
        sim.window_steps = 0;
        sim.window_seconds = 0.0;
    }
    let Ok(mut window) = window.single_mut() else {
        return;
    };
    window.title = format!(
        "NeDO {} | {} vertices | step {} | {:.2}x real time (target \
         {}x){}{}",
        scenes.scene().name,
        scenes.scene().vertices(),
        sim.steps,
        sim.rate,
        sim.speed,
        if sim.paused { " | paused" } else { "" },
        if sim.body_frozen {
            " | body frozen"
        } else {
            ""
        },
    );
}
