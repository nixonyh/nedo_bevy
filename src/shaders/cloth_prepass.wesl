// Depth, shadow and deferred passes of cloth.wesl.

import bevy_pbr::prepass::io::{Vertex, VertexOutput, decompress_vertex};
import bevy_pbr::render::mesh_bindings::mesh;
import bevy_pbr::render::view_transformations::position_world_to_clip;

struct Link {
    corners: vec4<u32>,
    weights: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<storage, read> state: array<vec4<f32>>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<storage, read> links: array<Link>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> offset: vec4<u32>;

fn blend(base: u32, link: Link) -> vec3<f32> {
    return link.weights.x * state[base + link.corners.x].xyz
        + link.weights.y * state[base + link.corners.y].xyz
        + link.weights.z * state[base + link.corners.z].xyz;
}

@vertex
fn vertex(in: Vertex, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let vertex = decompress_vertex(in, in.instance_index);
    let link = links[vertex_index - mesh[in.instance_index].first_vertex_index];
    let world = blend(0u, link);
    out.world_position = vec4<f32>(world, 1.0);
    out.position = position_world_to_clip(world);

@if(UNCLIPPED_DEPTH_ORTHO_EMULATION) {
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
}
@if(VERTEX_UVS_A)
    out.uv = vertex.uv;
@if(VERTEX_UVS_B)
    out.uv_b = vertex.uv_b;
@if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    out.world_normal = normalize(blend(offset.x, link));
@if(VERTEX_COLORS)
    out.color = vertex.color;
// The simulation keeps no positions of the last frame.
@if(MOTION_VECTOR_PREPASS)
    out.previous_world_position = out.world_position;
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = in.instance_index;

    return out;
}
