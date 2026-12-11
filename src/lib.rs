//! Real-time cloth for Bevy, simulated on the GPU with NeDO (Neural
//! Deformable Optimizer).
//!
//! ```no_run
//! use bevy::prelude::*;
//! use nedo_bevy::{Cloth, ClothCollider, ClothPlugin};
//!
//! fn main() {
//!     App::new()
//!         .add_plugins((DefaultPlugins, ClothPlugin))
//!         .add_systems(Startup, setup)
//!         .run();
//! }
//!
//! fn setup(
//!     mut commands: Commands,
//!     mut meshes: ResMut<Assets<Mesh>>,
//!     mut materials: ResMut<Assets<StandardMaterial>>,
//! ) {
//!     let sheet = Plane3d::default().mesh().size(1.0, 1.0);
//!     commands.spawn((
//!         Mesh3d(meshes.add(sheet)),
//!         MeshMaterial3d(materials.add(Color::WHITE)),
//!         Transform::from_xyz(0.0, 1.0, 0.0),
//!         Cloth::default(),
//!     ));
//!     commands.spawn((
//!         Mesh3d(meshes.add(Sphere::new(0.3))),
//!         ClothCollider::default(),
//!     ));
//! }
//! ```

pub mod body;
pub mod cloth;
pub mod cpu;
pub mod gpu;
pub mod graph;
pub mod output;
pub mod plugin;
pub mod remesh;
pub mod render;
pub mod scene;
pub mod skin;
pub mod weights;

pub use plugin::{
    Cloth, ClothCollider, ClothPins, ClothPlugin, ClothSettings,
    ClothSystems, ResetCloth, SimulatedCloth,
};
pub use skin::ATTRIBUTE_PIN;
