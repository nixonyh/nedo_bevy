//! Meshes posed on the CPU, for what the solver reads.

use bevy::mesh::skinning::{
    SkinnedMesh, SkinnedMeshInverseBindposes,
};
use bevy::mesh::{
    MeshVertexAttribute, VertexAttributeValues, VertexFormat,
};
use bevy::prelude::*;

use crate::remesh::SurfacePoint;

/// How firmly each vertex of a cloth is pinned to where its mesh
/// would be, in the first component. See
/// [`ClothPins`](crate::ClothPins).
///
/// To read it from the `_PIN` attribute of glTF files, give it to
/// Bevy's `GltfPlugin`:
///
/// ```
/// # use bevy::gltf::GltfPlugin;
/// GltfPlugin::default()
///     .add_custom_vertex_attribute("PIN", nedo_bevy::ATTRIBUTE_PIN);
/// ```
pub const ATTRIBUTE_PIN: MeshVertexAttribute =
    MeshVertexAttribute::new(
        "Pin",
        4136465975,
        VertexFormat::Float32x4,
    );

/// The triangles of a mesh.
pub fn mesh_faces(mesh: &Mesh) -> Option<Vec<[u32; 3]>> {
    let indices = match mesh.indices() {
        Some(indices) => {
            indices.iter().map(|i| i as u32).collect::<Vec<_>>()
        }
        None => (0..mesh_positions(mesh)?.len() as u32)
            .collect::<Vec<_>>(),
    };
    Some(indices.as_chunks::<3>().0.to_vec())
}

/// The vertex positions of a mesh.
pub fn mesh_positions(mesh: &Mesh) -> Option<&Vec<[f32; 3]>> {
    match mesh.attribute(Mesh::ATTRIBUTE_POSITION)? {
        VertexAttributeValues::Float32x3(positions) => {
            Some(positions)
        }
        _ => None,
    }
}

/// The [`ATTRIBUTE_PIN`] of a mesh.
pub fn mesh_pins(mesh: &Mesh) -> Option<Vec<f32>> {
    match mesh.attribute(ATTRIBUTE_PIN)? {
        VertexAttributeValues::Float32x4(pins) => {
            Some(pins.iter().map(|pin| pin[0]).collect::<Vec<_>>())
        }
        _ => None,
    }
}

/// Bind-pose data of a skinned mesh.
#[derive(Clone, Debug)]
pub struct Skin {
    pub positions: Vec<[f32; 3]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    joint_entities: Vec<Entity>,
    inverse_bindposes: Vec<Mat4>,
}

impl Skin {
    pub fn from_mesh(
        mesh: &Mesh,
        skinned: &SkinnedMesh,
        bindposes: &SkinnedMeshInverseBindposes,
    ) -> Option<Self> {
        let VertexAttributeValues::Uint16x4(joints) =
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX)?
        else {
            return None;
        };
        let VertexAttributeValues::Float32x4(weights) =
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)?
        else {
            return None;
        };
        Some(Self {
            positions: mesh_positions(mesh)?.clone(),
            joints: joints.clone(),
            weights: weights.clone(),
            joint_entities: skinned.joints.clone(),
            inverse_bindposes: bindposes.to_vec(),
        })
    }

    /// The skin of vertices at `positions`, which lie on this one at
    /// `points`.
    pub fn resample(
        &self,
        positions: Vec<[f32; 3]>,
        points: &[SurfacePoint],
    ) -> Self {
        let (joints, weights) = points
            .iter()
            .map(|point| self.influences(point))
            .unzip::<_, _, Vec<_>, Vec<_>>();
        Self {
            positions,
            joints,
            weights,
            joint_entities: self.joint_entities.clone(),
            inverse_bindposes: self.inverse_bindposes.clone(),
        }
    }

    /// The four strongest joints at `point`.
    fn influences(
        &self,
        point: &SurfacePoint,
    ) -> ([u16; 4], [f32; 4]) {
        let mut all = Vec::<(u16, f32)>::with_capacity(12);
        for (&corner, &share) in
            point.corners.iter().zip(&point.weights)
        {
            let corner = corner as usize;
            for (&joint, &weight) in
                self.joints[corner].iter().zip(&self.weights[corner])
            {
                let weight = weight * share as f32;
                match all.iter_mut().find(|(j, _)| *j == joint) {
                    Some((_, total)) => *total += weight,
                    None => all.push((joint, weight)),
                }
            }
        }
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.resize(4, (0, 0.0));
        let total = all.iter().map(|(_, w)| w).sum::<f32>();
        (
            std::array::from_fn(|k| all[k].0),
            std::array::from_fn(|k| all[k].1 / total),
        )
    }

    /// The joints a vertex moves with, and their weights.
    pub fn joints_of(
        &self,
        vertex: usize,
    ) -> impl Iterator<Item = (Entity, f32)> {
        self.joints[vertex].iter().zip(self.weights[vertex]).map(
            |(&joint, weight)| {
                (self.joint_entities[joint as usize], weight)
            },
        )
    }

    /// The world transform of every joint since the bind pose.
    fn matrices(
        &self,
        transforms: &Query<&GlobalTransform>,
    ) -> Option<Vec<Mat4>> {
        self.joint_entities
            .iter()
            .zip(&self.inverse_bindposes)
            .map(|(&joint, inverse)| {
                let joint = transforms.get(joint).ok()?;
                Some(joint.affine() * *inverse)
            })
            .collect::<Option<Vec<_>>>()
    }

    /// World positions of the vertices in the current pose.
    pub fn pose(
        &self,
        transforms: &Query<&GlobalTransform>,
    ) -> Option<Vec<[f32; 3]>> {
        let matrices = self.matrices(transforms)?;
        let posed = self
            .positions
            .iter()
            .zip(&self.joints)
            .zip(&self.weights)
            .map(|((&position, joints), weights)| {
                let position = Vec3::from_array(position);
                joints
                    .iter()
                    .zip(weights)
                    .map(|(&joint, &weight)| {
                        weight
                            * matrices[joint as usize]
                                .transform_point3(position)
                    })
                    .sum::<Vec3>()
                    .to_array()
            })
            .collect::<Vec<_>>();
        Some(posed)
    }
}

/// A mesh that follows its joints, or its entity if it has none.
#[derive(Clone, Debug)]
pub(crate) enum PosedMesh {
    Rigid {
        entity: Entity,
        positions: Vec<[f32; 3]>,
    },
    Skinned(Skin),
}

impl PosedMesh {
    pub fn positions(&self) -> &[[f32; 3]] {
        match self {
            Self::Rigid { positions, .. } => positions,
            Self::Skinned(skin) => &skin.positions,
        }
    }

    /// World positions of the vertices in the current pose.
    pub fn pose(
        &self,
        transforms: &Query<&GlobalTransform>,
    ) -> Option<Vec<[f32; 3]>> {
        match self {
            Self::Rigid { entity, positions } => {
                let affine = transforms.get(*entity).ok()?.affine();
                let posed = positions
                    .iter()
                    .map(|&p| {
                        affine
                            .transform_point3(Vec3::from_array(p))
                            .to_array()
                    })
                    .collect::<Vec<_>>();
                Some(posed)
            }
            Self::Skinned(skin) => skin.pose(transforms),
        }
    }

    /// Takes the positions to the size the mesh has in the world.
    pub fn world_size(
        &self,
        transforms: &Query<&GlobalTransform>,
    ) -> Option<Mat3> {
        match self {
            Self::Rigid { entity, .. } => {
                let affine = transforms.get(*entity).ok()?.affine();
                Some(Mat3::from(affine.matrix3))
            }
            Self::Skinned(skin) => {
                let matrices = skin.matrices(transforms)?;
                let sizes = matrices
                    .iter()
                    .map(|m| m.determinant().abs().cbrt())
                    .sum::<f32>();
                let size = sizes / matrices.len() as f32;
                Some(Mat3::from_diagonal(Vec3::splat(size)))
            }
        }
    }

    /// The same for vertices at `positions`, which lie on this one
    /// at `points`.
    pub fn resample(
        &self,
        positions: Vec<[f32; 3]>,
        points: &[SurfacePoint],
    ) -> Self {
        match self {
            Self::Rigid { entity, .. } => Self::Rigid {
                entity: *entity,
                positions,
            },
            Self::Skinned(skin) => {
                Self::Skinned(skin.resample(positions, points))
            }
        }
    }
}
