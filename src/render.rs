//! Drawing meshes whose vertex positions live in a solver storage
//! buffer.

use bevy::asset::embedded_asset;
use bevy::mesh::MeshVertexBufferLayoutRef;
use bevy::pbr::{
    ExtendedMaterial, Material, MaterialExtension, MaterialPipeline,
    MaterialPipelineKey, MaterialPlugin,
};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, Buffer, RenderPipelineDescriptor,
    SpecializedMeshPipelineError,
};
use bevy::shader::ShaderRef;

const STORAGE_MESH: &str =
    "embedded://nedo_bevy/shaders/storage_mesh.wesl";
const STORAGE_MESH_PREPASS: &str =
    "embedded://nedo_bevy/shaders/storage_mesh_prepass.wesl";
const CLOTH: &str = "embedded://nedo_bevy/shaders/cloth.wesl";
const CLOTH_PREPASS: &str =
    "embedded://nedo_bevy/shaders/cloth_prepass.wesl";

/// Registers [`StorageMeshMaterial`] and its shader.
pub struct StorageMeshPlugin;

impl Plugin for StorageMeshPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/storage_mesh.wesl");
        embedded_asset!(app, "shaders/storage_mesh_prepass.wesl");
        app.add_plugins(
            MaterialPlugin::<StorageMeshMaterial>::default(),
        );
    }
}

/// A two-sided mesh whose vertex `i` is drawn at `positions[offset.x
/// + i]`, lit by the scene if it has normals.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct StorageMeshMaterial {
    #[storage(0, read_only, buffer)]
    pub positions: Buffer,
    #[uniform(1)]
    pub color: LinearRgba,
    /// Index of the first position in x and of the first normal in
    /// y, which is 0 for flat shading without the scene's lights.
    /// With the number of vertices in z and a distance as the bits
    /// of an `f32` in w, the state of a garment is colored by its
    /// gap to the body: yellow within that distance and red inside.
    #[uniform(2)]
    pub offset: UVec4,
}

impl Material for StorageMeshMaterial {
    fn vertex_shader() -> ShaderRef {
        STORAGE_MESH.into()
    }

    fn fragment_shader() -> ShaderRef {
        STORAGE_MESH.into()
    }

    fn prepass_vertex_shader() -> ShaderRef {
        STORAGE_MESH_PREPASS.into()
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

/// Registers [`ClothMaterial`] and its shaders.
pub(crate) struct ClothMaterialPlugin;

impl Plugin for ClothMaterialPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/cloth.wesl");
        embedded_asset!(app, "shaders/cloth_prepass.wesl");
        app.add_plugins(MaterialPlugin::<ClothMaterial>::default());
    }
}

/// A [`StandardMaterial`] on a mesh that follows a simulated one.
pub type ClothMaterial =
    ExtendedMaterial<StandardMaterial, ClothExtension>;

/// The simulated surface a mesh follows.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct ClothExtension {
    /// World positions and normals of the simulated vertices.
    #[storage(100, read_only, buffer)]
    pub state: Buffer,
    /// The [`ClothLink`] of each vertex of the mesh.
    #[storage(101, read_only, buffer)]
    pub links: Buffer,
    /// Index in `state` of the first normal in x.
    #[uniform(102)]
    pub offset: UVec4,
}

/// The simulated vertices a vertex is drawn between.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClothLink {
    pub corners: [u32; 4],
    pub weights: [f32; 4],
}

impl MaterialExtension for ClothExtension {
    fn vertex_shader() -> ShaderRef {
        CLOTH.into()
    }

    fn prepass_vertex_shader() -> ShaderRef {
        CLOTH_PREPASS.into()
    }

    fn deferred_vertex_shader() -> ShaderRef {
        CLOTH_PREPASS.into()
    }
}
