//! A ballet dancer in a dress, from the authors' Ballet
//! scene, simulated as it plays.
//!
//! Usage: dance [SCENE]
//!
//! D shows how the dress collides: the mesh of the body, the buffer
//! around it, and the dress colored by how near it is.
//!
//! The scene is converted by `tools/data/convert_scene.py`.

use std::f32::consts::TAU;
use std::path::PathBuf;
use std::time::Duration;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::input::mouse::{
    AccumulatedMouseMotion, AccumulatedMouseScroll,
};
use bevy::light::NotShadowCaster;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::render_resource::Buffer;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use nedo_bevy::gpu::garment::{GarmentInputs, GpuGarment, Step};
use nedo_bevy::gpu::network::Precision;
use nedo_bevy::render::{StorageMeshMaterial, StorageMeshPlugin};
use nedo_bevy::scene::ClothScene;
use nedo_bevy::weights::Weights;

const STEPS_PER_SECOND: f64 = 180.0;
const MAX_STEPS_PER_FRAME: usize = 4;
/// Vertex spacing of the cloth, in metres.
const SPACING: f64 = 0.012;
/// How much further out than the buffer the body starts to push, in
/// metres.
const CUSHION: f32 = 0.002;
const WAIT_TIMEOUT: Duration = Duration::from_secs(5);

fn main() {
    let path = std::env::args().nth(1).map_or_else(
        || {
            PathBuf::from(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/research/data/ballet.safetensors"
            ))
        },
        PathBuf::from,
    );
    let mut scene = match ClothScene::ballet(&path) {
        Ok(scene) => scene.layer(0).remeshed(SPACING),
        Err(error) => {
            eprintln!("The scene does not load: {error}");
            return;
        }
    };
    scene.cloth.physics.dt = 1.0 / STEPS_PER_SECOND;
    scene.config.precision = Precision::Half;
    // Cloth that touches itself is too slow to play live.
    scene.config.cloth_radius = 0.0;
    let debug = Debug {
        on: false,
        buffer: 0.008,
    };
    scene.config.body_radius = debug.buffer + CUSHION;
    scene.config.body_min_gap = 0.5 * debug.buffer;
    scene.config.body_hard_gap = debug.buffer;
    App::new()
        .add_plugins((
            // The steps are sent in the main world, which already
            // runs the next frame while the last one is drawn. The
            // dress would be drawn a frame ahead of the body.
            DefaultPlugins
                .build()
                .disable::<PipelinedRenderingPlugin>()
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Dance".into(),
                        ..default()
                    }),
                    ..default()
                }),
            StorageMeshPlugin,
        ))
        .insert_resource(ClearColor(Color::srgb(0.16, 0.17, 0.19)))
        .insert_resource(Dance(scene))
        .insert_resource(debug)
        .insert_resource(View {
            yaw: 0.3,
            pitch: 0.12,
            distance: 3.6,
        })
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (keys, show_debug, dance, follow).chain(),
        )
        .run();
}

/// What D shows, and what Up and Down change.
#[derive(Resource)]
struct Debug {
    on: bool,
    /// Gap the dress is kept at from the body, in metres.
    buffer: f32,
}

#[derive(Resource)]
struct Dance(ClothScene);

impl Dance {
    fn duration(&self) -> f64 {
        let times = &self.0.body_times;
        times[times.len() - 1] - times[0]
    }

    /// The body a number of seconds in.
    fn body(&self, seconds: f64) -> Vec<[f32; 3]> {
        let step = Step::at(&self.0.body_times, seconds, 0.0);
        let first = step.current as usize;
        let frames = &self.0.body_frames;
        frames[first]
            .iter()
            .zip(&frames[first + 1])
            .map(|(a, b)| {
                Vec3::from_array(*a)
                    .lerp(Vec3::from_array(*b), step.current_weight)
                    .to_array()
            })
            .collect::<Vec<_>>()
    }
}

#[derive(Resource)]
struct Solver {
    garment: GpuGarment,
    seconds: f64,
    owed: f64,
    in_flight: Option<wgpu::SubmissionIndex>,
    body: Handle<Mesh>,
    /// The body, the buffer further out.
    shell: Handle<Mesh>,
    /// The sides of the body's triangles.
    wires: Handle<Mesh>,
    sides: Vec<u32>,
    fabric: Handle<StorageMeshMaterial>,
    center: Vec3,
}

/// What only shows in debug mode.
#[derive(Component)]
struct DebugOnly;

#[derive(Component)]
struct Legend;

/// Where the camera is around the dancer.
#[derive(Resource)]
struct View {
    yaw: f32,
    pitch: f32,
    distance: f32,
}

/// The body, `out` metres further out.
fn body_mesh(
    mut positions: Vec<[f32; 3]>,
    triangles: &[[u32; 3]],
    out: f32,
) -> Mesh {
    // Bevy's own smooth normals vanish on faces as small as those of
    // the hands.
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for face in triangles {
        let [a, b, c] =
            face.map(|v| Vec3::from_array(positions[v as usize]));
        for v in face {
            normals[*v as usize] += (b - a).cross(c - a);
        }
    }
    let normals = normals
        .iter()
        .map(|n| (n / n.length().max(1e-20)).to_array())
        .collect::<Vec<_>>();
    for (p, n) in positions.iter_mut().zip(&normals) {
        *p = (Vec3::from_array(*p) + out * Vec3::from_array(*n))
            .to_array();
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_indices(Indices::U32(
        triangles.as_flattened().to_vec(),
    ))
}

/// The ends of every side of some triangles, once each.
fn sides(triangles: &[[u32; 3]]) -> Vec<u32> {
    let mut sides = triangles
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
        .map(|[a, b]| [a.min(b), a.max(b)])
        .collect::<Vec<_>>();
    sides.sort_unstable();
    sides.dedup();
    sides.into_flattened()
}

fn wire_mesh(positions: Vec<[f32; 3]>, sides: &[u32]) -> Mesh {
    Mesh::new(
        PrimitiveTopology::LineList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_indices(Indices::U32(sides.to_vec()))
}

fn setup(
    mut commands: Commands,
    device: Res<RenderDevice>,
    dance: Res<Dance>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut fabrics: ResMut<Assets<StorageMeshMaterial>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let scene = &dance.0;
    let garment = GpuGarment::new(
        device.wgpu_device(),
        &Weights::released(),
        GarmentInputs {
            cloth: &scene.cloth,
            positions: &scene.positions,
            velocities: &scene.velocities,
            body_frames: &scene.body_frames,
            body_triangles: &scene.body_triangles,
            spheres: 0,
            soft_pins: &[],
            config: scene.config,
            external_body: false,
        },
    );
    let dress = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        scene.positions.clone(),
    )
    .with_inserted_indices(Indices::U32(
        scene.cloth.faces.as_flattened().to_vec(),
    ));
    let fabric = fabrics.add(StorageMeshMaterial {
        positions: Buffer::from(garment.state.clone()),
        color: Color::srgb(0.62, 0.1, 0.14).into(),
        offset: UVec4::new(0, garment.normals_start() as u32, 0, 0),
    });
    commands.spawn((
        Mesh3d(meshes.add(dress)),
        MeshMaterial3d(fabric.clone()),
        NoFrustumCulling,
    ));
    let start = dance.body(0.0);
    let floor = scene
        .body_frames
        .iter()
        .flatten()
        .map(|p| p[1])
        .fold(f32::MAX, f32::min);
    let body = meshes.add(body_mesh(
        start.clone(),
        &scene.body_triangles,
        0.0,
    ));
    commands.spawn((
        Mesh3d(body.clone()),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.72, 0.68, 0.65),
            perceptual_roughness: 0.7,
            ..default()
        })),
        NoFrustumCulling,
    ));
    let shell = meshes.add(body_mesh(
        start.clone(),
        &scene.body_triangles,
        scene.config.body_hard_gap,
    ));
    commands.spawn((
        DebugOnly,
        Mesh3d(shell.clone()),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgba(0.2, 1.0, 0.5, 0.18),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        })),
        NoFrustumCulling,
        NotShadowCaster,
        Visibility::Hidden,
    ));
    let sides = sides(&scene.body_triangles);
    let wires = meshes.add(wire_mesh(start.clone(), &sides));
    commands.spawn((
        DebugOnly,
        Mesh3d(wires.clone()),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.1, 0.1, 0.1),
            unlit: true,
            ..default()
        })),
        NoFrustumCulling,
        NotShadowCaster,
        Visibility::Hidden,
    ));
    commands.spawn((
        Legend,
        Text::default(),
        TextFont {
            font_size: FontSize::Px(15.0),
            ..default()
        },
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(12.0),
            left: Val::Px(16.0),
            ..default()
        },
    ));
    commands.spawn((
        Mesh3d(meshes.add(Circle::new(8.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.5, 0.48, 0.46),
            perceptual_roughness: 0.9,
            ..default()
        })),
        Transform::from_xyz(0.0, floor, 0.0).with_rotation(
            Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        ),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 9_000.0,
            ..default()
        },
        Transform::from_xyz(3.0, 5.0, 4.0)
            .looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 3_000.0,
            ..default()
        },
        Transform::from_xyz(-4.0, 3.0, -2.0)
            .looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((Camera3d::default(), IsDefaultUiCamera));
    commands.insert_resource(Solver {
        center: middle(&start),
        garment,
        seconds: 0.0,
        owed: 0.0,
        in_flight: None,
        body,
        shell,
        wires,
        sides,
        fabric,
    });
}

fn middle(points: &[[f32; 3]]) -> Vec3 {
    let sum =
        points.iter().map(|&p| Vec3::from_array(p)).sum::<Vec3>();
    sum / points.len() as f32
}

/// Simulates up to now, and starts over at the end.
fn dance(
    time: Res<Time>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    dance: Res<Dance>,
    debug: Res<Debug>,
    mut solver: ResMut<Solver>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let solver = &mut *solver;
    // At most one frame of steps is queued on the GPU.
    if let Some(index) = solver.in_flight.take() {
        let waited =
            device.wgpu_device().poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(WAIT_TIMEOUT),
            });
        if waited.is_err() {
            error!("The solver did not finish");
        }
    }
    let dt = 1.0 / STEPS_PER_SECOND;
    if solver.seconds + dt >= dance.duration() {
        solver.garment.reset(&queue, &dance.0.positions);
        solver.seconds = 0.0;
        solver.owed = 0.0;
    }
    solver.owed = (solver.owed
        + time.delta_secs_f64() * STEPS_PER_SECOND)
        .min(MAX_STEPS_PER_FRAME as f64);
    let left = ((dance.duration() - solver.seconds) / dt) as usize;
    let count = (solver.owed as usize).min(left);
    solver.owed -= count as f64;
    let steps = (0..count)
        .map(|k| {
            let now = solver.seconds + k as f64 * dt;
            Step::at(&dance.0.body_times, now, dt)
        })
        .collect::<Vec<_>>();
    let mut encoder =
        device.wgpu_device().create_command_encoder(&default());
    solver
        .garment
        .record_steps(&queue, &mut encoder, &steps, false);
    solver.in_flight = Some(queue.submit([encoder.finish()]));
    solver.seconds += count as f64 * dt;

    let body = dance.body(solver.seconds);
    let blend = 1.0 - (-3.0 * time.delta_secs()).exp();
    solver.center = solver.center.lerp(middle(&body), blend);
    if let Some(mut mesh) = meshes.get_mut(&solver.body) {
        *mesh = body_mesh(body.clone(), &dance.0.body_triangles, 0.0);
    }
    if !debug.on {
        return;
    }
    let shell = body_mesh(
        body.clone(),
        &dance.0.body_triangles,
        debug.buffer,
    );
    if let Some(mut mesh) = meshes.get_mut(&solver.shell) {
        *mesh = shell;
    }
    // A little out of the body, to not be hidden by it.
    let out = body_mesh(body, &dance.0.body_triangles, 0.0007);
    if let Some(points) = out
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .and_then(|points| points.as_float3())
        && let Some(mut mesh) = meshes.get_mut(&solver.wires)
    {
        *mesh = wire_mesh(points.to_vec(), &solver.sides);
    }
}

fn keys(
    keys: Res<ButtonInput<KeyCode>>,
    queue: Res<RenderQueue>,
    mut time: ResMut<Time<Virtual>>,
    mut debug: ResMut<Debug>,
    mut solver: ResMut<Solver>,
) {
    if keys.just_pressed(KeyCode::KeyD) {
        debug.on = !debug.on;
    }
    if keys.just_pressed(KeyCode::Space) {
        if time.is_paused() {
            time.unpause();
        } else {
            time.pause();
        }
    }
    if keys.just_pressed(KeyCode::KeyS) {
        let slow = time.relative_speed() < 1.0;
        time.set_relative_speed(if slow { 1.0 } else { 0.2 });
    }
    let mut change = 0.0;
    if keys.just_pressed(KeyCode::ArrowUp) {
        change += 0.001;
    }
    if keys.just_pressed(KeyCode::ArrowDown) {
        change -= 0.001;
    }
    if change != 0.0 {
        debug.buffer = (debug.buffer + change).clamp(0.0, 0.03);
        let buffer = debug.buffer;
        solver.garment.set_body_gaps(
            &queue,
            buffer + CUSHION,
            0.5 * buffer,
            buffer,
        );
    }
}

fn show_debug(
    debug: Res<Debug>,
    time: Res<Time<Virtual>>,
    dance: Res<Dance>,
    solver: Res<Solver>,
    mut fabrics: ResMut<Assets<StorageMeshMaterial>>,
    mut shown: Query<&mut Visibility, With<DebugOnly>>,
    mut legend: Single<&mut Text, With<Legend>>,
) {
    let mut text = format!(
        "D  debug    Space  {}    S  slow motion    Up, Down  \
         buffer {:.0} mm",
        if time.is_paused() { "play" } else { "pause" },
        1e3 * debug.buffer
    );
    if debug.on {
        text += &format!(
            "\n\nThe dress collides with the body's mesh: {} \
             triangles, no spheres\nBlue: clear    Yellow: \
             touching    Red: inside    Green: the buffer",
            dance.0.body_triangles.len()
        );
    }
    if legend.0 != text {
        legend.0 = text;
    }
    if !debug.is_changed() {
        return;
    }
    for mut visibility in &mut shown {
        *visibility = if debug.on {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
    if let Some(mut fabric) = fabrics.get_mut(&solver.fabric) {
        fabric.offset.z = if debug.on {
            dance.0.positions.len() as u32
        } else {
            0
        };
        fabric.offset.w = (debug.buffer + CUSHION).to_bits();
    }
}

/// Keeps the dancer in view. Dragging turns around them.
fn follow(
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    wheel: Res<AccumulatedMouseScroll>,
    solver: Res<Solver>,
    mut view: ResMut<View>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
) {
    if buttons.pressed(MouseButton::Left) {
        view.yaw = (view.yaw - 0.006 * motion.delta.x) % TAU;
        view.pitch =
            (view.pitch + 0.006 * motion.delta.y).clamp(-0.1, 1.3);
    }
    view.distance = (view.distance * (-0.05 * wheel.delta.y).exp())
        .clamp(1.0, 10.0);
    let turn =
        Quat::from_euler(EulerRot::YXZ, view.yaw, -view.pitch, 0.0);
    let target = solver.center - 0.1 * Vec3::Y;
    **camera = Transform::from_translation(
        target + turn * (view.distance * Vec3::Z),
    )
    .looking_at(target, Vec3::Y);
}
