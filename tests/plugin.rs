//! Runs the plugin in an app without a window.

use std::time::Duration;

use bevy::prelude::*;
use bevy::render::renderer::{
    RenderAdapterInfo, RenderDevice, RenderQueue,
};
use bevy::time::TimeUpdateStrategy;
use bevy::window::ExitCondition;
use bevy::winit::WinitPlugin;
use nedo_bevy::gpu::Gpu;
use nedo_bevy::{
    Cloth, ClothCollider, ClothPins, ClothPlugin, SimulatedCloth,
};

const SIDE: usize = 21;

fn app() -> App {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>(),
        ClothPlugin,
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(
        Duration::from_secs_f64(1.0 / 60.0),
    ));
    app.finish();
    app.cleanup();
    app
}

/// A level square of 0.4 m, a metre up.
fn sheet(app: &mut App, cloth: Cloth) -> Entity {
    let mesh = Plane3d::new(Vec3::Y, Vec2::splat(0.2))
        .mesh()
        .subdivisions(SIDE as u32 - 2)
        .build();
    let mesh =
        app.world_mut().resource_mut::<Assets<Mesh>>().add(mesh);
    app.world_mut()
        .spawn((
            Mesh3d(mesh),
            Transform::from_xyz(0.0, 1.0, 0.0),
            cloth,
        ))
        .id()
}

fn run(app: &mut App, seconds: f32) {
    for _ in 0..(60.0 * seconds) as usize {
        app.update();
    }
}

fn positions(app: &App, cloth: Entity) -> Vec<Vec3> {
    let world = app.world();
    let simulated = world
        .get::<SimulatedCloth>(cloth)
        .expect("the cloth is simulated");
    let queue: &wgpu::Queue = world.resource::<RenderQueue>();
    let info: &wgpu::AdapterInfo =
        world.resource::<RenderAdapterInfo>();
    let gpu = Gpu {
        device: world
            .resource::<RenderDevice>()
            .wgpu_device()
            .clone(),
        queue: queue.clone(),
        adapter_info: info.clone(),
    };
    gpu.read::<[f32; 4]>(&simulated.positions, 0, simulated.vertices)
        .iter()
        .map(|p| Vec3::new(p[0], p[1], p[2]))
        .collect::<Vec<_>>()
}

/// One test, as the renderer is slow to start.
#[test]
fn cloth_falls_hangs_and_rests() {
    let mut app = app();
    let as_is = Cloth {
        spacing: None,
        ..default()
    };
    let falling = sheet(&mut app, as_is);
    run(&mut app, 0.5);
    let points = positions(&app, falling);
    assert_eq!(points.len(), SIDE * SIDE);
    let top = points.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    assert!(top < 0.2, "fell to {top}");
    app.world_mut().entity_mut(falling).remove::<Cloth>();
    run(&mut app, 0.1);
    assert!(app.world().get::<SimulatedCloth>(falling).is_none());

    // Pinned along one side, and remeshed.
    let pinned = sheet(
        &mut app,
        Cloth {
            spacing: Some(0.03),
            ..default()
        },
    );
    let pins = (0..SIDE * SIDE)
        .map(|v| if v % SIDE == 0 { 1.0 } else { 0.0 })
        .collect::<Vec<_>>();
    app.world_mut().entity_mut(pinned).insert(ClothPins(pins));
    run(&mut app, 2.0);
    let points = positions(&app, pinned);
    let top = points.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    let bottom = points.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    assert!((top - 1.0).abs() < 1e-3, "held at {top}");
    assert!((0.55..0.75).contains(&bottom), "hangs to {bottom}");
    app.world_mut().entity_mut(pinned).despawn();

    // On a ball that moves with its transform.
    let ball = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Sphere::new(0.2));
    app.world_mut().spawn((
        Mesh3d(ball),
        Transform::from_xyz(0.0, 0.75, 0.0),
        ClothCollider::default(),
    ));
    let resting = sheet(&mut app, as_is);
    run(&mut app, 1.0);
    let center = Vec3::new(0.0, 0.75, 0.0);
    let points = positions(&app, resting);
    let closest = points
        .iter()
        .map(|p| p.distance(center))
        .fold(f32::MAX, f32::min);
    let top = points.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    assert!(closest > 0.195, "{closest} from the middle of the ball");
    assert!((0.94..0.97).contains(&top), "rests at {top}");
}
