//! nedo_bevy in the browser: cloth scenes to play with, simulated by
//! the plugin on the GPU with WebGPU. The page in `index.html` sends
//! commands with [`send`] and reads [`stats`].

use std::f32::consts::FRAC_PI_2;
use std::sync::Mutex;

use bevy::input::mouse::{
    AccumulatedMouseMotion, AccumulatedMouseScroll,
};
use bevy::prelude::*;
use bevy::render::renderer::RenderAdapterInfo;
use bevy::window::PrimaryWindow;
use nedo_bevy::{
    Cloth, ClothCollider, ClothPins, ClothPlugin, ClothSettings,
    ResetCloth, SimulatedCloth,
};
use wasm_bindgen::prelude::*;

/// Commands from the page, as a name and a value.
static INBOX: Mutex<Vec<(String, f32)>> = Mutex::new(Vec::new());
/// What the page shows, as JSON.
static STATS: Mutex<String> = Mutex::new(String::new());

/// Sends a command to the demo: `scene` 0 to 2, `spacing` in metres,
/// `self_contact`, `bending`, `auto`, `pause` and `slow` 0 or 1, and
/// `reset`.
#[wasm_bindgen]
pub fn send(name: &str, value: f32) {
    if let Ok(mut inbox) = INBOX.lock() {
        inbox.push((name.to_owned(), value));
    }
}

/// The state of the demo, as JSON.
#[wasm_bindgen]
pub fn stats() -> String {
    STATS.lock().map(|s| s.clone()).unwrap_or_default()
}

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "nedo_bevy".into(),
                    canvas: Some("#scene".into()),
                    fit_canvas_to_parent: true,
                    prevent_default_event_handling: false,
                    ..default()
                }),
                ..default()
            }),
            ClothPlugin,
        ))
        .insert_resource(ClearColor(Color::srgb(0.055, 0.06, 0.075)))
        .insert_resource(GlobalAmbientLight {
            brightness: 350.0,
            ..default()
        })
        .insert_resource(Demo::default())
        .insert_resource(Orbit {
            yaw: 0.6,
            pitch: 0.25,
            distance: 3.6,
            target: Vec3::new(0.0, 0.8, 0.0),
        })
        .init_resource::<Drag>()
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                inbox,
                build_scene,
                tune_cloth,
                pointer,
                wander,
                aim,
                report,
            )
                .chain(),
        )
        .run();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Curtain,
    Drape,
    Hammock,
}

/// What the page has chosen.
#[derive(Resource)]
struct Demo {
    kind: Kind,
    /// Distance between simulated vertices, in metres.
    spacing: f32,
    self_contact: bool,
    bending: f32,
    /// Whether the grip moves on its own.
    auto: bool,
    /// The scene has to be built again.
    stale: bool,
    /// When the scene was built.
    since: f32,
}

impl Default for Demo {
    fn default() -> Self {
        Self {
            kind: Kind::Curtain,
            spacing: 0.02,
            self_contact: true,
            bending: 1e-3,
            auto: true,
            stale: true,
            since: 0.0,
        }
    }
}

/// Everything that belongs to the current scene.
#[derive(Component)]
struct SceneItem;

/// The ball that the mouse moves.
#[derive(Component)]
struct Grip {
    /// How near the mouse has to point to take hold, in metres.
    radius: f32,
}

#[derive(Resource)]
struct Orbit {
    yaw: f32,
    pitch: f32,
    distance: f32,
    target: Vec3,
}

/// The grip being dragged: a point on the plane it moves in, the
/// plane's normal, and where on the grip it was taken.
#[derive(Resource, Default)]
struct Drag(Option<(Vec3, Vec3, Vec3)>);

/// Shared looks.
#[derive(Resource)]
struct Looks {
    floor: Handle<Mesh>,
    floor_material: Handle<StandardMaterial>,
    ball_material: Handle<StandardMaterial>,
    post_material: Handle<StandardMaterial>,
    fabrics: [Handle<StandardMaterial>; 3],
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let fabric = |color: Color| StandardMaterial {
        base_color: color,
        perceptual_roughness: 0.85,
        reflectance: 0.3,
        ..default()
    };
    commands.insert_resource(Looks {
        floor: meshes.add(Circle::new(6.0)),
        floor_material: materials.add(StandardMaterial {
            base_color: Color::srgb(0.2, 0.21, 0.24),
            perceptual_roughness: 0.95,
            ..default()
        }),
        ball_material: materials.add(StandardMaterial {
            base_color: Color::srgb(0.85, 0.86, 0.9),
            perceptual_roughness: 0.25,
            metallic: 0.1,
            ..default()
        }),
        post_material: materials.add(StandardMaterial {
            base_color: Color::srgb(0.55, 0.42, 0.3),
            perceptual_roughness: 0.6,
            ..default()
        }),
        fabrics: [
            materials.add(fabric(Color::srgb(0.78, 0.2, 0.22))),
            materials.add(fabric(Color::srgb(0.2, 0.45, 0.8))),
            materials.add(fabric(Color::srgb(0.95, 0.68, 0.15))),
        ],
    });
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 8_000.0,
            ..default()
        },
        Transform::from_xyz(2.5, 5.0, 3.0)
            .looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 2_500.0,
            ..default()
        },
        Transform::from_xyz(-3.0, 2.0, -2.0)
            .looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn(Camera3d::default());
}

/// A square of cloth facing `normal`, `size` metres across.
fn sheet(size: Vec2, normal: Vec3, spacing: f32) -> Mesh {
    let across =
        (size.max_element() / spacing.max(0.005)).ceil() as u32;
    Plane3d::new(normal, 0.5 * size)
        .mesh()
        .subdivisions(across.clamp(2, 200))
        .build()
}

/// 1 for the vertices of a mesh that `held` picks, 0 for the others.
fn pins(mesh: &Mesh, held: impl Fn(Vec3) -> bool) -> ClothPins {
    let points = mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .and_then(|values| values.as_float3())
        .unwrap_or_default();
    ClothPins(
        points
            .iter()
            .map(
                |&p| {
                    if held(Vec3::from_array(p)) { 1.0 } else { 0.0 }
                },
            )
            .collect::<Vec<_>>(),
    )
}

fn build_scene(
    mut commands: Commands,
    time: Res<Time<Real>>,
    mut demo: ResMut<Demo>,
    mut orbit: ResMut<Orbit>,
    looks: Res<Looks>,
    mut meshes: ResMut<Assets<Mesh>>,
    items: Query<Entity, With<SceneItem>>,
) {
    if !demo.stale {
        return;
    }
    demo.stale = false;
    demo.since = time.elapsed_secs();
    for item in &items {
        commands.entity(item).despawn();
    }
    let cloth = Cloth {
        spacing: Some(demo.spacing),
        self_contact: demo.self_contact,
        bending_stiffness: demo.bending,
        ..default()
    };
    let floor = (
        SceneItem,
        Mesh3d(looks.floor.clone()),
        MeshMaterial3d(looks.floor_material.clone()),
        Transform::from_rotation(Quat::from_rotation_x(-FRAC_PI_2)),
    );
    match demo.kind {
        Kind::Curtain => {
            orbit.target = Vec3::new(0.0, 0.85, 0.0);
            let curtain =
                sheet(Vec2::splat(1.3), Vec3::Z, demo.spacing);
            let held = pins(&curtain, |p| p.y > 0.64);
            commands.spawn((
                SceneItem,
                Mesh3d(meshes.add(curtain)),
                MeshMaterial3d(looks.fabrics[0].clone()),
                Transform::from_xyz(0.0, 1.05, 0.0),
                cloth,
                held,
            ));
            commands.spawn((
                SceneItem,
                Grip { radius: 0.24 },
                Mesh3d(
                    meshes
                        .add(Sphere::new(0.2).mesh().ico(4).unwrap()),
                ),
                MeshMaterial3d(looks.ball_material.clone()),
                Transform::from_xyz(0.0, 0.8, 1.0),
                ClothCollider::default(),
            ));
            commands.spawn(floor);
        }
        Kind::Drape => {
            orbit.target = Vec3::new(0.0, 0.5, 0.0);
            commands.spawn((
                SceneItem,
                Mesh3d(meshes.add(sheet(
                    Vec2::splat(1.4),
                    Vec3::Y,
                    demo.spacing,
                ))),
                MeshMaterial3d(looks.fabrics[1].clone()),
                Transform::from_xyz(0.0, 1.4, 0.0),
                cloth,
            ));
            commands.spawn((
                SceneItem,
                Grip { radius: 0.4 },
                Mesh3d(
                    meshes.add(
                        Sphere::new(0.35).mesh().ico(4).unwrap(),
                    ),
                ),
                MeshMaterial3d(looks.ball_material.clone()),
                Transform::from_xyz(0.0, 0.45, 0.0),
                ClothCollider::default(),
            ));
            // The floor catches the cloth.
            commands.spawn((floor, ClothCollider::default()));
        }
        Kind::Hammock => {
            orbit.target = Vec3::new(0.0, 0.8, 0.0);
            let corner = 0.7;
            let hammock = sheet(
                Vec2::splat(2.0 * corner),
                Vec3::Y,
                demo.spacing,
            );
            let held = pins(&hammock, |p| {
                p.x.abs() > corner - 0.05 && p.z.abs() > corner - 0.05
            });
            commands.spawn((
                SceneItem,
                Mesh3d(meshes.add(hammock)),
                MeshMaterial3d(looks.fabrics[2].clone()),
                Transform::from_xyz(0.0, 1.0, 0.0),
                cloth,
                held,
            ));
            let post = meshes.add(Cylinder::new(0.025, 1.0));
            for (x, z) in
                [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
            {
                commands.spawn((
                    SceneItem,
                    Mesh3d(post.clone()),
                    MeshMaterial3d(looks.post_material.clone()),
                    Transform::from_xyz(x * corner, 0.5, z * corner),
                ));
            }
            commands.spawn((
                SceneItem,
                Grip { radius: 0.26 },
                Mesh3d(
                    meshes.add(
                        Sphere::new(0.22).mesh().ico(4).unwrap(),
                    ),
                ),
                MeshMaterial3d(looks.ball_material.clone()),
                Transform::from_xyz(0.0, 1.5, 0.0),
                ClothCollider::default(),
            ));
            commands.spawn(floor);
        }
    }
}

/// Applies the page's settings to the cloth, which then starts again.
fn tune_cloth(demo: Res<Demo>, mut cloths: Query<&mut Cloth>) {
    if !demo.is_changed() {
        return;
    }
    for mut cloth in &mut cloths {
        let spacing = Some(demo.spacing);
        if cloth.spacing != spacing
            || cloth.self_contact != demo.self_contact
            || cloth.bending_stiffness != demo.bending
        {
            cloth.spacing = spacing;
            cloth.self_contact = demo.self_contact;
            cloth.bending_stiffness = demo.bending;
        }
    }
}

fn inbox(
    mut demo: ResMut<Demo>,
    mut time: ResMut<Time<Virtual>>,
    mut resets: MessageWriter<ResetCloth>,
) {
    let commands = INBOX
        .lock()
        .map(|mut inbox| std::mem::take(&mut *inbox))
        .unwrap_or_default();
    for (name, value) in commands {
        match name.as_str() {
            "scene" => {
                demo.kind = match value as u32 {
                    1 => Kind::Drape,
                    2 => Kind::Hammock,
                    _ => Kind::Curtain,
                };
                demo.stale = true;
            }
            "spacing" => demo.spacing = value.clamp(0.008, 0.05),
            "self_contact" => demo.self_contact = value != 0.0,
            "bending" => demo.bending = value.clamp(1e-5, 5e-3),
            "auto" => demo.auto = value != 0.0,
            "pause" if value != 0.0 => time.pause(),
            "pause" => time.unpause(),
            "slow" => time.set_relative_speed(if value != 0.0 {
                0.25
            } else {
                1.0
            }),
            "reset" => {
                resets.write(ResetCloth);
            }
            _ => warn!("Unknown command {name}"),
        }
    }
}

/// Dragging the grip moves it; dragging anywhere else turns the view.
fn pointer(
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    wheel: Res<AccumulatedMouseScroll>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform)>,
    mut orbit: ResMut<Orbit>,
    mut drag: ResMut<Drag>,
    mut demo: ResMut<Demo>,
    mut grips: Query<(&mut Transform, &GlobalTransform, &Grip)>,
) {
    let (camera, view) = *camera;
    let ray = window.cursor_position().and_then(|cursor| {
        camera.viewport_to_world(view, cursor).ok()
    });
    if buttons.just_pressed(MouseButton::Left)
        && let Some(ray) = ray
    {
        drag.0 = grips.iter().find_map(|(_, at, grip)| {
            let center = at.translation();
            let along = (center - ray.origin).dot(*ray.direction);
            let nearest = ray.origin + along * *ray.direction;
            (nearest.distance(center) < grip.radius).then(|| {
                let normal =
                    (view.translation() - center).normalize();
                (center, normal, nearest - center)
            })
        });
        if drag.0.is_some() {
            demo.auto = false;
        }
    }
    if !buttons.pressed(MouseButton::Left) {
        drag.0 = None;
    }
    if let (Some((point, normal, offset)), Some(ray)) = (drag.0, ray)
    {
        let along =
            ray.intersect_plane(point, InfinitePlane3d::new(normal));
        if let Some(along) = along
            && let Some((mut transform, _, _)) =
                grips.iter_mut().next()
        {
            let goal = ray.get_point(along) - offset;
            let goal = goal.clamp(
                Vec3::new(-2.0, 0.1, -2.0),
                Vec3::new(2.0, 2.4, 2.0),
            );
            // Not so fast that the cloth starts over.
            let step = goal - transform.translation;
            transform.translation += step.clamp_length_max(0.15);
        }
    } else if buttons.pressed(MouseButton::Left)
        || buttons.pressed(MouseButton::Right)
    {
        orbit.yaw -= 0.006 * motion.delta.x;
        orbit.pitch =
            (orbit.pitch + 0.006 * motion.delta.y).clamp(-0.2, 1.4);
    }
    if wheel.delta.y != 0.0 {
        orbit.distance = (orbit.distance
            * (-0.1 * wheel.delta.y.signum()).exp())
        .clamp(1.2, 9.0);
    }
}

/// Moves the grip on its own until the mouse takes it.
fn wander(
    time: Res<Time>,
    demo: Res<Demo>,
    drag: Res<Drag>,
    mut grips: Query<&mut Transform, With<Grip>>,
) {
    if !demo.auto || drag.0.is_some() {
        return;
    }
    let t = time.elapsed_secs();
    for mut transform in &mut grips {
        let goal = match demo.kind {
            Kind::Curtain => Vec3::new(
                0.25 * (0.5 * t).sin(),
                0.8 + 0.1 * (1.1 * t).sin(),
                (0.8 * t).cos(),
            ),
            Kind::Drape => Vec3::new(
                0.3 * (0.35 * t).sin(),
                0.45 + 0.08 * (0.9 * t).sin(),
                0.3 * (0.35 * t).cos(),
            ),
            Kind::Hammock => Vec3::new(
                0.3 * (0.4 * t).sin(),
                1.05 + 0.32 * (1.1 * t).sin(),
                0.25 * (0.55 * t).cos(),
            ),
        };
        let step = goal - transform.translation;
        transform.translation += step.clamp_length_max(0.03);
    }
}

fn aim(
    orbit: Res<Orbit>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
) {
    let turn =
        Quat::from_euler(EulerRot::YXZ, orbit.yaw, -orbit.pitch, 0.0);
    let eye = orbit.target + turn * (orbit.distance * Vec3::Z);
    **camera = Transform::from_translation(eye)
        .looking_at(orbit.target, Vec3::Y);
}

fn report(
    time: Res<Time<Real>>,
    clock: Res<Time<Virtual>>,
    settings: Res<ClothSettings>,
    demo: Res<Demo>,
    adapter: Option<Res<RenderAdapterInfo>>,
    cloths: Query<&SimulatedCloth>,
    mut fps: Local<f32>,
) {
    let dt = time.delta_secs().max(1e-4);
    *fps = if *fps == 0.0 {
        1.0 / dt
    } else {
        *fps + 0.05 * (1.0 / dt - *fps)
    };
    let (vertices, faces) = cloths
        .iter()
        .fold((0, 0), |(v, f), c| (v + c.vertices, f + c.faces));
    // Frames that need more steps than a frame may take slow it down.
    let speed = (*fps * settings.max_steps_per_frame as f32
        / settings.steps_per_second)
        .min(1.0);
    let name = match adapter {
        Some(a) if a.name.is_empty() => "WebGPU".to_owned(),
        Some(a) => format!("{} · {:?}", a.name, a.backend),
        None => String::new(),
    };
    let fields = [
        format!(r#""vertices":{vertices}"#),
        format!(r#""faces":{faces}"#),
        format!(r#""fps":{:.1}"#, *fps),
        format!(r#""speed":{speed:.2}"#),
        format!(r#""steps":{}"#, settings.steps_per_second),
        format!(r#""auto":{}"#, demo.auto),
        format!(r#""paused":{}"#, clock.is_paused()),
        format!(r#""ready":{}"#, vertices > 0),
        format!(r#""adapter":"{}""#, name.replace('"', "'")),
    ];
    let json = format!("{{{}}}", fields.join(","));
    if let Ok(mut stats) = STATS.lock() {
        *stats = json;
    }
}
