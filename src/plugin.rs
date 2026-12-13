//! Cloth as components.

use std::time::Duration;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::{NoFrustumCulling, RenderLayers};
use bevy::ecs::system::SystemParam;
use bevy::mesh::skinning::{
    SkinnedMesh, SkinnedMeshInverseBindposes,
};
use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::prelude::*;
use bevy::render::render_resource::{Buffer, BufferInitDescriptor};
use bevy::render::renderer::{RenderDevice, RenderQueue};

use crate::cloth::{ClothModel, Material as Fabric, Physics};
use crate::gpu::garment::{
    GarmentConfig, GarmentInputs, GpuGarment, MAX_STEPS, Step,
};
use crate::gpu::network::{MAX_DEGREE, Precision};
use crate::graph::MeshGraph;
use crate::remesh::{
    Remeshed, SurfacePoint, mean_edge, remesh, subdivide, weld,
};
use crate::render::{
    ClothExtension, ClothLink, ClothMaterial, ClothMaterialPlugin,
};
use crate::skin::{
    PosedMesh, Skin, mesh_faces, mesh_pins, mesh_positions,
};
use crate::weights::Weights;

/// Longest edge drawn, in spacings.
const DRAWN_EDGE: f32 = 1.5;
/// A vertex pinned by at least this much does not move on its own.
const HARD_PIN: f32 = 0.9;
/// A vertex pinned by less than that is pulled, down to this much.
const SOFT_PIN: f32 = 0.1;
const WAIT_TIMEOUT: Duration = Duration::from_secs(5);
/// Cloth whose colliders jump further than this in one frame, in
/// metres, starts again.
const MAX_JUMP: f32 = 0.5;
/// As [`MAX_JUMP`], while the clock is stopped.
const MAX_PAUSED_JUMP: f32 = 0.02;

/// Simulates every entity with a [`Cloth`].
pub struct ClothPlugin;

impl Plugin for ClothPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ClothMaterialPlugin)
            .register_type::<Cloth>()
            .register_type::<ClothPins>()
            .register_type::<ClothCollider>()
            .init_resource::<ClothSettings>()
            .add_message::<ResetCloth>()
            .add_systems(
                PostUpdate,
                (
                    drop_outdated,
                    build_cloth,
                    follow_materials,
                    step_cloth,
                )
                    .chain()
                    .in_set(ClothSystems)
                    .run_if(resource_exists::<RenderDevice>)
                    .after(TransformSystems::Propagate),
            );
    }
}

/// The simulation, in [`PostUpdate`] once the transforms are known.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClothSystems;

/// Simulates the [`Mesh3d`] of this entity as cloth, starting from
/// the pose it is in.
///
/// It moves on its own, except where it is
/// [pinned](ClothPins), and rests on every [`ClothCollider`]. It is
/// drawn with the entity's [`StandardMaterial`].
#[derive(Component, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Component, Default)]
pub struct Cloth {
    /// Distance between the simulated vertices, in metres. `None`
    /// simulates the ones of the mesh, which should be evenly
    /// spaced.
    pub spacing: Option<f32>,
    /// Mass in kg/m^2.
    pub density: f32,
    /// How hard it is to pull out of shape, in N/m.
    pub shear_stiffness: f32,
    /// How hard it is to stretch, in N/m.
    pub area_stiffness: f32,
    /// How hard it is to fold. NeDO was trained with up to 5e-3.
    pub bending_stiffness: f32,
    /// Friction against colliders.
    pub friction: f32,
    /// Distance kept to colliders, in metres.
    pub thickness: f32,
    /// How hard the pins pull the vertices they do not hold in
    /// place, in N/m.
    pub pin_stiffness: f32,
    /// Whether it collides with itself, which takes longer to
    /// simulate.
    pub self_contact: bool,
}

impl Default for Cloth {
    fn default() -> Self {
        Self {
            spacing: Some(0.015),
            density: 0.2,
            shear_stiffness: 10.0,
            area_stiffness: 20.0,
            bending_stiffness: 1e-3,
            friction: 0.7,
            thickness: 0.005,
            pin_stiffness: 5.0,
            self_contact: false,
        }
    }
}

/// How firmly each vertex of a [`Cloth`]'s mesh is pinned to where
/// the mesh would be without the simulation: 0 leaves it loose, 0.9
/// or more holds it in place, and what is between pulls it there.
///
/// Cloth without this component takes the
/// [`ATTRIBUTE_PIN`](crate::ATTRIBUTE_PIN) of its mesh.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq)]
#[reflect(Component, Default)]
pub struct ClothPins(pub Vec<f32>);

/// Keeps [`Cloth`] off the mesh of this entity, which may move and be
/// skinned.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq)]
#[reflect(Component, Default)]
pub struct ClothCollider {
    /// Collides in place of the entity's [`Mesh3d`], with the same
    /// skeleton.
    pub mesh: Option<Handle<Mesh>>,
}

/// On a [`Cloth`] while it is simulated.
#[derive(Component, Clone, Debug)]
pub struct SimulatedCloth {
    pub vertices: usize,
    pub faces: usize,
    /// World position of each vertex, as `vec4<f32>`. Other data
    /// follows.
    pub positions: Buffer,
}

/// How finely time is simulated.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct ClothSettings {
    pub steps_per_second: f32,
    /// Frames that take longer than this many steps slow the cloth
    /// down.
    pub max_steps_per_frame: usize,
}

impl Default for ClothSettings {
    fn default() -> Self {
        Self {
            steps_per_second: 180.0,
            max_steps_per_frame: 4,
        }
    }
}

/// Puts all cloth back to where its mesh would be.
#[derive(Message, Clone, Copy, Debug, Default)]
pub struct ResetCloth;

/// What a simulation is built from.
#[derive(Clone, Debug, PartialEq)]
struct Key {
    cloth: Cloth,
    pins: Option<ClothPins>,
    mesh: AssetId<Mesh>,
    colliders: Vec<(Entity, AssetId<Mesh>)>,
    steps_per_second: f32,
}

impl Key {
    fn new(
        cloth: &Cloth,
        pins: Option<&ClothPins>,
        mesh: &Mesh3d,
        colliders: &[(Entity, AssetId<Mesh>)],
        settings: &ClothSettings,
    ) -> Self {
        Self {
            cloth: Cloth {
                // It changes without building again.
                pin_stiffness: 0.0,
                ..*cloth
            },
            pins: pins.cloned(),
            mesh: mesh.id(),
            colliders: colliders.to_vec(),
            steps_per_second: settings.steps_per_second,
        }
    }
}

/// What the solver reads of the scene at one moment.
struct Snapshot {
    body: Vec<[f32; 3]>,
    cloth: Vec<[f32; 3]>,
}

impl Snapshot {
    /// The furthest any vertex of the body is from where it is in
    /// `other`.
    fn jump(&self, other: &Self) -> f32 {
        self.body
            .iter()
            .zip(&other.body)
            .map(|(a, b)| {
                Vec3::from_array(*a)
                    .distance_squared(Vec3::from_array(*b))
            })
            .fold(0.0, f32::max)
            .sqrt()
    }
}

#[derive(Component)]
struct Running {
    key: Key,
    garment: GpuGarment,
    model: ClothModel,
    pins: Vec<f32>,
    pin_stiffness: f32,
    body: Vec<PosedMesh>,
    cloth: PosedMesh,
    /// The pose the last step ended in.
    last: Snapshot,
    first_step: bool,
    /// Steps owed to the clock.
    owed: f32,
    drawn: Entity,
    material: Handle<ClothMaterial>,
    /// The layers the entity was on before it was hidden.
    layers: Option<RenderLayers>,
}

impl Running {
    fn now(
        &self,
        transforms: &Query<&GlobalTransform>,
    ) -> Option<Snapshot> {
        Some(Snapshot {
            body: pose_all(&self.body, transforms)?,
            cloth: self.cloth.pose(transforms)?,
        })
    }

    /// Starts again from a pose.
    fn reset(&mut self, queue: &RenderQueue, pose: Snapshot) {
        self.garment.reset(queue, &pose.cloth);
        self.last = pose;
        self.first_step = true;
        self.owed = 0.0;
    }
}

fn pose_all(
    meshes: &[PosedMesh],
    transforms: &Query<&GlobalTransform>,
) -> Option<Vec<[f32; 3]>> {
    let mut all = Vec::new();
    for mesh in meshes {
        all.extend(mesh.pose(transforms)?);
    }
    if all.is_empty() {
        all.extend(NOWHERE);
    }
    Some(all)
}

/// The one triangle of a body without any, where no cloth gets.
const NOWHERE: [[f32; 3]; 3] =
    [[0.0, -1e4, 0.0], [0.0, -1e4, 1.0], [1.0, -1e4, 0.0]];

/// Pull of every vertex towards its pin, in N/m.
fn soft_pins(pins: &[f32], stiffness: f32) -> Vec<f32> {
    pins.iter()
        .map(
            |&pin| {
                if pin > SOFT_PIN { pin * stiffness } else { 0.0 }
            },
        )
        .collect::<Vec<_>>()
}

/// The meshes of the scene.
#[derive(SystemParam)]
struct Scene<'w, 's> {
    colliders: Query<
        'w,
        's,
        (Entity, Option<&'static Mesh3d>, &'static ClothCollider),
    >,
    skins: Query<'w, 's, &'static SkinnedMesh>,
    transforms: Query<'w, 's, &'static GlobalTransform>,
    meshes: Res<'w, Assets<Mesh>>,
    bindposes: Res<'w, Assets<SkinnedMeshInverseBindposes>>,
}

impl Scene<'_, '_> {
    fn collider_ids(&self) -> Vec<(Entity, AssetId<Mesh>)> {
        let mut ids = self
            .colliders
            .iter()
            .filter_map(|(entity, mesh, collider)| {
                let handle = match &collider.mesh {
                    Some(handle) => handle,
                    None => &mesh?.0,
                };
                Some((entity, handle.id()))
            })
            .collect::<Vec<_>>();
        ids.sort();
        ids
    }

    /// A mesh, once it is loaded.
    fn posed(
        &self,
        entity: Entity,
        mesh: AssetId<Mesh>,
    ) -> Option<(PosedMesh, Vec<[u32; 3]>)> {
        let mesh = self.meshes.get(mesh)?;
        let faces = mesh_faces(mesh)?;
        let positions = mesh_positions(mesh)?;
        let posed = match self.skins.get(entity) {
            Ok(skinned) => {
                let bindposes =
                    self.bindposes.get(&skinned.inverse_bindposes)?;
                PosedMesh::Skinned(Skin::from_mesh(
                    mesh, skinned, bindposes,
                )?)
            }
            Err(_) => PosedMesh::Rigid {
                entity,
                positions: positions.clone(),
            },
        };
        Some((posed, faces))
    }

    /// All colliders, once they are loaded.
    fn body(
        &self,
        ids: &[(Entity, AssetId<Mesh>)],
    ) -> Option<(Vec<PosedMesh>, Vec<[u32; 3]>)> {
        let mut body = Vec::new();
        let mut triangles = Vec::new();
        let mut start = 0;
        for &(entity, id) in ids {
            let (posed, faces) = self.posed(entity, id)?;
            triangles.extend(
                faces.iter().map(|face| face.map(|v| v + start)),
            );
            start += posed.positions().len() as u32;
            body.push(posed);
        }
        if triangles.is_empty() {
            triangles.push([0, 1, 2]);
        }
        Some((body, triangles))
    }
}

/// Stops the simulations whose cloth or colliders have changed.
fn drop_outdated(
    mut commands: Commands,
    settings: Res<ClothSettings>,
    scene: Scene,
    running: Query<(
        Entity,
        &Running,
        Option<(&Cloth, &Mesh3d)>,
        Option<&ClothPins>,
    )>,
) {
    let colliders = scene.collider_ids();
    for (entity, running, cloth, pins) in &running {
        let current = cloth.is_some_and(|(cloth, mesh)| {
            let key =
                Key::new(cloth, pins, mesh, &colliders, &settings);
            key == running.key
        });
        if current {
            continue;
        }
        commands.entity(running.drawn).try_despawn();
        let mut entity = commands.entity(entity);
        entity.remove::<(Running, SimulatedCloth, RenderLayers)>();
        if let Some(layers) = &running.layers {
            entity.insert(layers.clone());
        }
    }
}

/// What [`build_cloth`] reads of an entity.
type ClothQuery = (
    Entity,
    &'static Mesh3d,
    &'static Cloth,
    Option<&'static ClothPins>,
    Option<&'static RenderLayers>,
);

fn build_cloth(
    mut commands: Commands,
    settings: Res<ClothSettings>,
    device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    scene: Scene,
    mut materials: ResMut<Assets<ClothMaterial>>,
    cloths: Query<ClothQuery, Without<Running>>,
) {
    if cloths.is_empty() {
        return;
    }
    let colliders = scene.collider_ids();
    for (entity, mesh3d, cloth, pins, layers) in &cloths {
        let Some((original, faces)) =
            scene.posed(entity, mesh3d.id())
        else {
            continue;
        };
        let Some((body, body_triangles)) = scene.body(&colliders)
        else {
            return;
        };
        let Some(size) = original.world_size(&scene.transforms)
        else {
            continue;
        };
        let rest = original
            .positions()
            .iter()
            .map(|&p| {
                (size * Vec3::from_array(p)).to_array().map(f64::from)
            })
            .collect::<Vec<_>>();
        let meshed = simulated_mesh(&rest, &faces, cloth.spacing);
        if meshed.faces.is_empty() {
            error!("The mesh of {entity} has no cloth to simulate");
            commands.entity(entity).remove::<Cloth>();
            continue;
        }
        let to_local = size.inverse();
        let local = meshed
            .positions
            .iter()
            .map(|p| {
                let p = Vec3::from_array(p.map(|c| c as f32));
                (to_local * p).to_array()
            })
            .collect::<Vec<_>>();
        let posed = original.resample(local, &meshed.sources);
        let (Some(body_now), Some(cloth_now)) = (
            pose_all(&body, &scene.transforms),
            posed.pose(&scene.transforms),
        ) else {
            continue;
        };
        let Some(mesh) = scene.meshes.get(mesh3d.id()) else {
            continue;
        };
        let key =
            Key::new(cloth, pins, mesh3d, &colliders, &settings);
        let original_pins = pins_of(mesh, pins, rest.len());
        let pins = meshed
            .sources
            .iter()
            .map(|source| source.interpolate(&original_pins)[0])
            .collect::<Vec<_>>();
        let longest = match cloth.spacing {
            Some(spacing) => f64::from(DRAWN_EDGE * spacing),
            None => f64::INFINITY,
        };
        let (points, drawn_faces) = subdivide(&rest, &faces, longest);
        let links = meshed
            .embed(&rest, &faces, &points)
            .iter()
            .map(|point| {
                let [a, b, c] = point.corners;
                let [u, v, w] = point.weights.map(|w| w as f32);
                ClothLink {
                    corners: [a, b, c, 0],
                    weights: [u, v, w, 0.0],
                }
            })
            .collect::<Vec<_>>();

        let model = ClothModel::new(
            meshed.positions,
            meshed.faces,
            pins.iter().map(|&pin| pin >= HARD_PIN).collect(),
            Fabric {
                density: f64::from(cloth.density),
                tri_ke: f64::from(cloth.shear_stiffness),
                tri_ka: f64::from(cloth.area_stiffness),
                edge_ke: f64::from(cloth.bending_stiffness),
            },
            Physics {
                dt: 1.0 / f64::from(settings.steps_per_second),
                ..Physics::default()
            },
        );
        let garment = GpuGarment::new(
            device.wgpu_device(),
            &Weights::released(),
            GarmentInputs {
                cloth: &model,
                positions: &cloth_now,
                velocities: &vec![[0.0; 3]; cloth_now.len()],
                body_frames: &[body_now.clone(), body_now.clone()],
                body_triangles: &body_triangles,
                spheres: 0,
                soft_pins: &soft_pins(&pins, cloth.pin_stiffness),
                config: contact(cloth, &posed),
                external_body: false,
            },
        );
        let state = Buffer::from(garment.state.clone());
        let links =
            device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("cloth links"),
                contents: bytemuck::cast_slice::<ClothLink, u8>(
                    &links,
                ),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let material = materials.add(ClothMaterial {
            base: StandardMaterial::default(),
            extension: ClothExtension {
                state: state.clone(),
                links,
                offset: UVec4::new(
                    garment.normals_start() as u32,
                    0,
                    0,
                    0,
                ),
            },
        });
        let drawn = commands
            .spawn((
                Mesh3d(asset_server.add(drawn_mesh(
                    mesh,
                    &points,
                    drawn_faces,
                ))),
                MeshMaterial3d(material.clone()),
                NoFrustumCulling,
                ChildOf(entity),
            ))
            .id();
        if let Some(layers) = layers {
            commands.entity(drawn).insert(layers.clone());
        }
        commands.entity(entity).insert((
            RenderLayers::none(),
            SimulatedCloth {
                vertices: model.vertices(),
                faces: model.faces.len(),
                positions: state,
            },
            Running {
                key,
                garment,
                model,
                pins,
                pin_stiffness: cloth.pin_stiffness,
                body,
                cloth: posed,
                last: Snapshot {
                    body: body_now,
                    cloth: cloth_now,
                },
                first_step: true,
                owed: 0.0,
                drawn,
                material,
                layers: layers.cloned(),
            },
        ));
    }
}

/// The mesh to simulate in place of one, in metres.
fn simulated_mesh(
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
    spacing: Option<f32>,
) -> Remeshed {
    if let Some(spacing) = spacing {
        return remesh(positions, faces, f64::from(spacing));
    }
    let welded = weld(positions, faces);
    let model = ClothModel::new(
        welded.positions.clone(),
        welded.faces.clone(),
        vec![false; welded.positions.len()],
        Fabric::default(),
        Physics::default(),
    );
    let graph = MeshGraph::from_edges(&model.edges, model.vertices());
    if graph.max_degree() <= MAX_DEGREE {
        return welded;
    }
    warn!("Too many edges of a cloth meet, so it is meshed evenly");
    remesh(positions, faces, mean_edge(positions, faces))
}

/// How firmly each vertex of a mesh is pinned.
fn pins_of(
    mesh: &Mesh,
    pins: Option<&ClothPins>,
    vertices: usize,
) -> Vec<[f32; 1]> {
    let pins = match pins {
        Some(ClothPins(pins)) => pins.clone(),
        None => mesh_pins(mesh).unwrap_or(vec![0.0; vertices]),
    };
    if pins.len() != vertices {
        warn!(
            "{} pins for a mesh of {vertices} vertices",
            pins.len()
        );
    }
    let mut all = pins.iter().map(|&pin| [pin]).collect::<Vec<_>>();
    all.resize(vertices, [0.0]);
    all
}

fn contact(cloth: &Cloth, mesh: &PosedMesh) -> GarmentConfig {
    let config = GarmentConfig::two_layers();
    GarmentConfig {
        body_radius: cloth.thickness,
        body_friction: cloth.friction,
        cloth_radius: if cloth.self_contact {
            config.cloth_radius
        } else {
            0.0
        },
        // Colliders may have holes.
        body_sign_by_normal: true,
        // Cloth gets pinched between colliders.
        body_min_gap: 0.5 * cloth.thickness,
        // Skinned cloth is carried along with the body.
        body_hard_gap: match mesh {
            PosedMesh::Rigid { .. } => 0.6 * cloth.thickness,
            PosedMesh::Skinned(_) => 0.0,
        },
        precision: Precision::Half,
        ..config
    }
}

/// What is drawn of a mesh that follows a simulated one, at `points`
/// of it.
fn drawn_mesh(
    mesh: &Mesh,
    points: &[SurfacePoint],
    faces: Vec<[u32; 3]>,
) -> Mesh {
    let mut drawn = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    for attribute in [
        Mesh::ATTRIBUTE_POSITION,
        Mesh::ATTRIBUTE_UV_0,
        Mesh::ATTRIBUTE_UV_1,
        Mesh::ATTRIBUTE_COLOR,
    ] {
        let values: VertexAttributeValues =
            match mesh.attribute(attribute.id) {
                Some(VertexAttributeValues::Float32x2(values)) => {
                    interpolate(values, points).into()
                }
                Some(VertexAttributeValues::Float32x3(values)) => {
                    interpolate(values, points).into()
                }
                Some(VertexAttributeValues::Float32x4(values)) => {
                    interpolate(values, points).into()
                }
                _ => continue,
            };
        drawn.insert_attribute(attribute, values);
    }
    // The shader has better ones, but the pipeline asks for them.
    drawn.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![[0.0f32, 1.0, 0.0]; points.len()],
    );
    drawn.insert_indices(Indices::U32(faces.into_flattened()));
    drawn
}

fn interpolate<const N: usize>(
    values: &[[f32; N]],
    points: &[SurfacePoint],
) -> Vec<[f32; N]> {
    points
        .iter()
        .map(|point| point.interpolate(values))
        .collect::<Vec<_>>()
}

/// Keeps the look of the cloth that of its entity's material.
fn follow_materials(
    mut changes: MessageReader<AssetEvent<StandardMaterial>>,
    cloths: Query<(
        Ref<Running>,
        Ref<MeshMaterial3d<StandardMaterial>>,
    )>,
    standard: Res<Assets<StandardMaterial>>,
    mut materials: ResMut<Assets<ClothMaterial>>,
) {
    let changed = changes
        .read()
        .filter_map(|change| match change {
            AssetEvent::Added { id }
            | AssetEvent::Modified { id } => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    for (running, handle) in &cloths {
        let outdated = running.is_added()
            || handle.is_changed()
            || changed.contains(&handle.id());
        if !outdated {
            continue;
        }
        if let Some(base) = standard.get(handle.id())
            && let Some(mut material) =
                materials.get_mut(&running.material)
        {
            material.base = StandardMaterial {
                double_sided: true,
                cull_mode: None,
                ..base.clone()
            };
        }
    }
}

fn step_cloth(
    time: Res<Time>,
    clock: Res<Time<Virtual>>,
    settings: Res<ClothSettings>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    transforms: Query<&GlobalTransform>,
    mut resets: MessageReader<ResetCloth>,
    mut cloths: Query<(&Cloth, &mut Running)>,
    mut in_flight: Local<Option<wgpu::SubmissionIndex>>,
) {
    // At most one frame of steps is queued on the GPU.
    if let Some(index) = in_flight.take() {
        let waited =
            device.wgpu_device().poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(WAIT_TIMEOUT),
            });
        if waited.is_err() {
            error!(
                "The cloth solver did not finish within \
                 {WAIT_TIMEOUT:?}"
            );
        }
    }
    let reset = resets.read().count() > 0;
    let max_steps = settings.max_steps_per_frame.clamp(1, MAX_STEPS);
    let mut encoder =
        device.wgpu_device().create_command_encoder(&default());
    let mut recorded = false;
    for (cloth, mut running) in &mut cloths {
        let Some(now) = running.now(&transforms) else {
            continue;
        };
        if running.pin_stiffness != cloth.pin_stiffness {
            running.pin_stiffness = cloth.pin_stiffness;
            running.garment.set_soft_pins(
                &queue,
                &running.model,
                &soft_pins(&running.pins, cloth.pin_stiffness),
            );
        }
        let jump = now.jump(&running.last);
        if reset
            || jump > MAX_JUMP
            || (clock.is_paused() && jump > MAX_PAUSED_JUMP)
        {
            running.reset(&queue, now);
            running.garment.record_steps(
                &queue,
                &mut encoder,
                &[],
                false,
            );
            recorded = true;
            continue;
        }
        running.owed = (running.owed
            + time.delta_secs() * settings.steps_per_second)
            .min(max_steps as f32);
        let count = running.owed as usize;
        if count == 0 {
            continue;
        }
        running.owed -= count as f32;
        let garment = &running.garment;
        let last = &running.last;
        garment.set_body_keyframes(&queue, &last.body, &now.body);
        garment.set_pin_keyframes(&queue, &last.cloth, &now.cloth);
        let steps = (0..count)
            .map(|k| Step {
                current: 0,
                next: 0,
                current_weight: k as f32 / count as f32,
                next_weight: (k + 1) as f32 / count as f32,
            })
            .collect::<Vec<_>>();
        garment.record_steps(
            &queue,
            &mut encoder,
            &steps,
            running.first_step,
        );
        running.first_step = false;
        running.last = now;
        recorded = true;
    }
    if recorded {
        *in_flight = Some(queue.submit([encoder.finish()]));
    }
}
