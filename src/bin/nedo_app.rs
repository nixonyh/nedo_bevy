//! Interactive Two layers scene in a window. The solver runs on
//! Bevy's GPU device and the meshes read their positions straight
//! from the solver's storage buffers.
//!
//! Usage: nedo_app [--scene PATH]

use std::path::PathBuf;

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
use nedo_bevy::cloth::{Cloth, Material as ClothMaterial, Physics};
use nedo_bevy::gpu::garment::{
    GarmentConfig, GarmentInputs, GpuGarment, Interaction, Step,
};
use nedo_bevy::scene::TwoLayers;
use nedo_bevy::weights::Weights;

const SHADER: &str = "shaders/storage_mesh.wesl";
const GRAB_STIFFNESS: f32 = 20.0;
const MAX_STEPS_PER_FRAME: usize = 8;
const WAIT_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(5);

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

/// The scene on the CPU, kept for resets.
#[derive(Resource)]
struct SceneData {
    scene: TwoLayers,
    cloth: Cloth,
    /// Centroid of the body in each recorded frame.
    body_centers: Vec<Vec3>,
}

impl SceneData {
    /// Body centroid at `time`, from the recorded frames.
    fn body_center(&self, time: f64) -> Vec3 {
        let step = Step::at(&self.scene.body_times, time, 0.0);
        let a = self.body_centers[step.current as usize];
        let b = self.body_centers[step.current as usize + 1];
        a.lerp(b, step.current_weight)
    }
}

/// Solver state on the GPU and playback settings.
#[derive(Resource, Default)]
struct Sim {
    garment: Option<GpuGarment>,
    /// Steps since the last reset.
    steps: u64,
    /// Time of the body motion in seconds.
    body_time: f64,
    paused: bool,
    body_frozen: bool,
    steps_per_frame: usize,
    needs_search: bool,
    grabbing: bool,
    /// Last submission of the previous frame's steps.
    in_flight: Option<wgpu::SubmissionIndex>,
}

/// Materials that bind the solver buffers.
#[derive(Resource)]
struct Bindings {
    cloth: Vec<Handle<StorageMeshMaterial>>,
    body: Handle<StorageMeshMaterial>,
}

/// Camera orbit around a focus point.
#[derive(Resource)]
struct Orbit {
    focus: Vec3,
    /// Keep the focus on the body.
    follow: bool,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

fn main() {
    let mut scene_path =
        PathBuf::from("research/data/two_layers.safetensors");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scene" => {
                scene_path =
                    PathBuf::from(args.next().expect("scene path"))
            }
            _ => panic!("unknown argument {arg}"),
        }
    }
    let scene = TwoLayers::load(&scene_path).expect("scene loads");
    let n = scene.rest.len();
    let cloth = Cloth::new(
        scene
            .rest
            .iter()
            .map(|p| p.map(f64::from))
            .collect::<Vec<_>>(),
        scene.triangles.clone(),
        vec![false; n],
        ClothMaterial {
            density: 0.25,
            tri_ke: 15.0,
            tri_ka: 25.0,
            edge_ke: 0.0005,
        },
        Physics::default(),
    );
    println!(
        "Controls:\n  left drag      orbit\n  shift + drag   pull \
         the cloth\n  scroll         zoom\n  space          pause\n  \
         b              freeze the body\n  up / down      steps per \
         frame\n  r              reset\n  f              follow the \
         body on or off"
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
        .insert_resource(SceneData {
            body_centers: scene
                .body_frames
                .iter()
                .map(|frame| {
                    frame.iter().fold(Vec3::ZERO, |sum, p| {
                        sum + Vec3::from_array(*p)
                    }) / frame.len() as f32
                })
                .collect::<Vec<_>>(),
            scene,
            cloth,
        })
        .insert_resource(Sim {
            steps_per_frame: 2,
            needs_search: true,
            ..default()
        })
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (init_sim, controls, orbit_camera, step_sim, title)
                .chain(),
        )
        .run();
}

fn garment_center(data: &SceneData) -> Vec3 {
    let n = data.scene.positions.len() as f32;
    data.scene
        .positions
        .iter()
        .fold(Vec3::ZERO, |sum, p| sum + Vec3::from_array(*p))
        / n
}

fn setup(mut commands: Commands, data: Res<SceneData>) {
    let focus = garment_center(&data);
    commands.insert_resource(Orbit {
        focus,
        follow: true,
        yaw: 0.0,
        pitch: 0.15,
        distance: 2.6,
    });
    commands.spawn((
        Camera3d::default(),
        Transform::from_translation(focus + Vec3::Z * 2.6),
    ));
}

fn new_garment(
    device: &RenderDevice,
    data: &SceneData,
) -> GpuGarment {
    GpuGarment::new(
        device.wgpu_device(),
        &Weights::released(),
        GarmentInputs {
            cloth: &data.cloth,
            positions: &data.scene.positions,
            velocities: &data.scene.velocities,
            body_frames: &data.scene.body_frames,
            body_triangles: &data.scene.body_triangles,
            config: GarmentConfig::two_layers(),
        },
    )
}

/// Creates the solver once the render device exists, then the meshes.
fn init_sim(
    mut commands: Commands,
    device: Option<Res<RenderDevice>>,
    data: Res<SceneData>,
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
    let garment = new_garment(&device, &data);
    let positions = Buffer::from(garment.state.clone());
    let body_positions = Buffer::from(garment.body.clone());

    // One mesh per garment layer over all vertices, so indices are
    // global.
    let colors =
        [Color::srgb(0.86, 0.38, 0.26), Color::srgb(0.27, 0.5, 0.82)];
    let mut cloth_materials = Vec::new();
    for (layer, color) in colors.iter().enumerate() {
        let indices = data
            .cloth
            .faces
            .iter()
            .filter(|f| {
                data.scene.component[f[0] as usize] as usize == layer
            })
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            data.scene.rest.clone(),
        )
        .with_inserted_indices(Indices::U32(indices));
        let material = materials.add(StorageMeshMaterial {
            positions: positions.clone(),
            color: (*color).into(),
            offset: UVec4::ZERO,
        });
        cloth_materials.push(material.clone());
        commands.spawn((
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(material),
            NoFrustumCulling,
        ));
    }
    let body_mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        data.scene.body_frames[0].clone(),
    )
    .with_inserted_indices(Indices::U32(
        data.scene
            .body_triangles
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
    ));
    let body = materials.add(StorageMeshMaterial {
        positions: body_positions,
        color: Color::srgb(0.78, 0.76, 0.72).into(),
        // The next body follows the current one.
        offset: UVec4::new(
            data.scene.body_frames[0].len() as u32,
            0,
            0,
            0,
        ),
    });
    commands.spawn((
        Mesh3d(meshes.add(body_mesh)),
        MeshMaterial3d(body.clone()),
        NoFrustumCulling,
    ));
    commands.insert_resource(Bindings {
        cloth: cloth_materials,
        body,
    });
    sim.garment = Some(garment);
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    device: Option<Res<RenderDevice>>,
    data: Res<SceneData>,
    bindings: Option<Res<Bindings>>,
    mut sim: ResMut<Sim>,
    mut orbit: ResMut<Orbit>,
    mut materials: ResMut<Assets<StorageMeshMaterial>>,
) {
    if keys.just_pressed(KeyCode::Space) {
        sim.paused = !sim.paused;
    }
    if keys.just_pressed(KeyCode::KeyB) {
        sim.body_frozen = !sim.body_frozen;
    }
    if keys.just_pressed(KeyCode::ArrowUp) {
        sim.steps_per_frame =
            (sim.steps_per_frame + 1).min(MAX_STEPS_PER_FRAME);
    }
    if keys.just_pressed(KeyCode::ArrowDown) {
        sim.steps_per_frame =
            sim.steps_per_frame.saturating_sub(1).max(1);
    }
    if keys.just_pressed(KeyCode::KeyF) {
        orbit.follow = !orbit.follow;
    }
    if keys.just_pressed(KeyCode::KeyR)
        && let (Some(device), Some(bindings)) = (device, bindings)
    {
        let garment = new_garment(&device, &data);
        for handle in &bindings.cloth {
            if let Some(mut material) = materials.get_mut(handle) {
                material.positions =
                    Buffer::from(garment.state.clone());
            }
        }
        if let Some(mut material) = materials.get_mut(&bindings.body)
        {
            material.positions = Buffer::from(garment.body.clone());
        }
        sim.garment = Some(garment);
        sim.steps = 0;
        sim.body_time = 0.0;
        sim.needs_search = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn orbit_camera(
    data: Res<SceneData>,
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
        orbit.focus = data.body_center(sim.body_time);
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

/// Records and submits this frame's steps, one command buffer each.
#[allow(clippy::too_many_arguments)]
fn step_sim(
    queue: Option<Res<RenderQueue>>,
    render_device: Option<Res<RenderDevice>>,
    data: Res<SceneData>,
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
    // Keep at most one frame of steps queued so the GPU never falls
    // behind the input.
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
        queue.submit([encoder.finish()]);
    }
    if sim.paused {
        return;
    }
    let dt = data.cloth.physics.dt;
    let duration = *data.scene.body_times.last().unwrap_or(&0.0) - dt;
    for _ in 0..sim.steps_per_frame {
        if !sim.body_frozen {
            sim.body_time = (sim.body_time + dt) % duration.max(dt);
        }
        let step = if sim.body_frozen {
            Step::at(&data.scene.body_times, sim.body_time, 0.0)
        } else {
            Step::at(&data.scene.body_times, sim.body_time - dt, dt)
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
}

fn title(
    time: Res<Time>,
    sim: Res<Sim>,
    mut window: Query<&mut Window, With<PrimaryWindow>>,
) {
    let Ok(mut window) = window.single_mut() else {
        return;
    };
    let fps = 1.0 / time.delta_secs().max(1e-6);
    let rate = if sim.paused {
        0.0
    } else {
        fps * sim.steps_per_frame as f32 / 300.0
    };
    window.title = format!(
        "NeDO Two layers | step {} | {} steps/frame | {fps:.0} fps \
         | {rate:.2}x real time{}{}",
        sim.steps,
        sim.steps_per_frame,
        if sim.paused { " | paused" } else { "" },
        if sim.body_frozen {
            " | body frozen"
        } else {
            ""
        },
    );
}
