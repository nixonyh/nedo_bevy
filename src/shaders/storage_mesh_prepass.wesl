// Depth and shadow pass of a mesh whose vertex positions live in a
// simulation storage buffer.

import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::mesh_bindings::mesh;
import bevy_pbr::render::view_transformations::position_world_to_clip;

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var<uniform> offset: vec4<u32>;

@vertex
fn vertex(
    @builtin(instance_index) instance: u32,
    @builtin(vertex_index) index: u32,
) -> @builtin(position) vec4<f32> {
    let local = index - mesh[instance].first_vertex_index;
    let p = positions[offset.x + local].xyz;
    let world_from_local = mesh_functions::get_world_from_local(instance);
    let world = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(p, 1.0));
    return position_world_to_clip(world.xyz);
}
