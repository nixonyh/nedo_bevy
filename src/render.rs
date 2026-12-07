//! Drawing meshes whose vertex positions live in a solver storage
//! buffer.

use bevy::asset::embedded_asset;
use bevy::mesh::MeshVertexBufferLayoutRef;
use bevy::pbr::{
    Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin,
};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, Buffer, RenderPipelineDescriptor,
    SpecializedMeshPipelineError,
};
use bevy::shader::ShaderRef;

const SHADER: &str = "embedded://nedo_bevy/shaders/storage_mesh.wesl";

/// Registers [`StorageMeshMaterial`] and its shader.
pub struct StorageMeshPlugin;

impl Plugin for StorageMeshPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/storage_mesh.wesl");
        app.add_plugins(
            MaterialPlugin::<StorageMeshMaterial>::default(),
        );
    }
}

/// A two-sided mesh whose vertex `i` is drawn at `positions[offset.x
/// + i]`.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct StorageMeshMaterial {
    #[storage(0, read_only, buffer)]
    pub positions: Buffer,
    #[uniform(1)]
    pub color: LinearRgba,
    /// Index of the first position in x.
    #[uniform(2)]
    pub offset: UVec4,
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
