// Draws a mesh whose vertex positions live in a simulation storage buffer.
// Vertex i of the mesh reads positions[offset.x + i], and its normal at
// positions[offset.y + i]. Without normals, shading uses flat normals from
// screen-space derivatives and two fixed lights.

import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::mesh_bindings::mesh;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::pbr_functions;
import bevy_pbr::render::pbr_types::pbr_input_new;
import bevy_pbr::render::mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT;
import bevy_pbr::render::view_transformations::position_world_to_clip;

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var<uniform> color: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var<uniform> offset: vec4<u32>;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @builtin(vertex_index) vertex_index: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) normal: vec3<f32>,
    // Distance to the body, to color by.
    @location(2) gap: f32,
};

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let local = vertex.vertex_index - mesh[vertex.instance_index].first_vertex_index;
    let p = positions[offset.x + local].xyz;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(p, 1.0));
    out.clip_position = position_world_to_clip(out.world_position.xyz);
    out.normal = positions[offset.y + local].xyz;
    // The point and the normal of the contact plane.
    let plane = positions[5u * offset.z + local].xyz;
    let up = positions[7u * offset.z + local].xyz;
    out.gap = dot(p - plane, up);
    return out;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if offset.y == 0u {
        let n = normalize(cross(dpdx(in.world_position.xyz), dpdy(in.world_position.xyz)));
        let key = normalize(vec3<f32>(0.4, 0.9, 0.6));
        let fill = normalize(vec3<f32>(-0.6, 0.3, -0.4));
        let shade = 0.22 + 0.62 * abs(dot(n, key)) + 0.16 * abs(dot(n, fill));
        return vec4<f32>(color.rgb * shade, 1.0);
    }
    var base = color;
    if offset.z > 0u {
        let near = bitcast<f32>(offset.w);
        base = vec4<f32>(0.12, 0.25, 0.6, 1.0);
        if in.gap < near {
            base = mix(vec4<f32>(1.0, 0.45, 0.0, 1.0), vec4<f32>(1.0, 0.9, 0.1, 1.0), saturate(in.gap / near));
        }
        if in.gap < 0.0 {
            base = vec4<f32>(1.0, 0.0, 0.0, 1.0);
        }
    }
    var input = pbr_input_new();
    input.frag_coord = in.clip_position;
    input.world_position = in.world_position;
    input.world_normal = normalize(select(-in.normal, in.normal, is_front));
    input.N = input.world_normal;
    input.is_orthographic = view.clip_from_view[3].w == 1.0;
    input.V = pbr_functions::calculate_view(in.world_position, input.is_orthographic);
    input.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;
    input.material.base_color = base;
    input.material.perceptual_roughness = 0.85;
    input.material.reflectance = vec3<f32>(0.3);
    let lit = pbr_functions::apply_pbr_lighting(input);
    return pbr_functions::main_pass_post_lighting_processing(input, lit);
}
