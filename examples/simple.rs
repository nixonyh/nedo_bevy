//! A curtain that a ball swings through.

use bevy::prelude::*;
use nedo_bevy::{Cloth, ClothCollider, ClothPins, ClothPlugin};

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, ClothPlugin))
        .add_systems(Startup, setup)
        .add_systems(Update, swing)
        .run();
}

#[derive(Component)]
struct Ball;

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // The top row of vertices is held in place.
    let side = 41;
    let curtain = Plane3d::new(Vec3::Z, Vec2::splat(0.6))
        .mesh()
        .subdivisions(side - 2)
        .build();
    let pins = curtain
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .and_then(|positions| positions.as_float3())
        .expect("a plane has positions")
        .iter()
        .map(|p| if p[1] > 0.59 { 1.0 } else { 0.0 })
        .collect::<Vec<_>>();
    commands.spawn((
        Mesh3d(meshes.add(curtain)),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.8, 0.25, 0.2),
            perceptual_roughness: 0.9,
            ..default()
        })),
        Transform::from_xyz(0.0, 1.0, 0.0),
        Cloth {
            spacing: Some(0.02),
            ..default()
        },
        ClothPins(pins),
    ));
    commands.spawn((
        Ball,
        Mesh3d(meshes.add(Sphere::new(0.2))),
        MeshMaterial3d(materials.add(Color::srgb(0.3, 0.4, 0.6))),
        Transform::from_xyz(0.0, 0.8, 1.0),
        ClothCollider::default(),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Circle::new(3.0))),
        MeshMaterial3d(materials.add(Color::WHITE)),
        Transform::from_rotation(Quat::from_rotation_x(
            -std::f32::consts::FRAC_PI_2,
        )),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(2.0, 4.0, 3.0)
            .looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(1.6, 1.4, 2.4)
            .looking_at(Vec3::new(0.0, 0.9, 0.0), Vec3::Y),
    ));
}

fn swing(
    time: Res<Time>,
    mut ball: Single<&mut Transform, With<Ball>>,
) {
    ball.translation.z = (0.8 * time.elapsed_secs()).cos();
}
