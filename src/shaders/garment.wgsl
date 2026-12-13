// The garment step with body and cloth contact: body interpolation, BVH
// refit and signed closest-point queries, the hash grid pair search,
// Divide and Truncate, and the gradient with contact and friction.
// elastic.wgsl is appended and provides the `elements` pass. The Rust
// side prepends the capacity constants CAP_VT, CAP_FT and CAP_EE.

struct Params {
    n: u32,
    faces: u32,
    hinges: u32,
    edges: u32,
    body_vertices: u32,
    body_faces: u32,
    nodes: u32,
    spheres: u32,
    dt: f32,
    gravity: f32,
    mu: f32,
    bulk: f32,
    slope: f32,
    body_radius: f32,
    body_stiffness: f32,
    body_friction: f32,
    cloth_radius: f32,
    cloth_stiffness: f32,
    cloth_friction: f32,
    friction_epsilon: f32,
    query_radius: f32,
    edge_epsilon: f32,
    dat_gamma: f32,
    dat_radius: f32,
    cull_radius: f32,
    // 1 to take the inside/outside sign from the closest face normal, for
    // an open body; 0 for Warp's parity ray.
    sign_by_normal: f32,
    // Deepest penetration of an open body that counts as contact.
    max_depth: f32,
    // Offset of the spheres in `body_frames`.
    sphere_base: u32,
    // Offsets into `topo`.
    topo_edges: u32,
    topo_elements: u32,
    topo_faces: u32,
    topo_edge_list: u32,
    // Gap below which the body pushes no harder.
    body_min_gap: f32,
    // Gap that the body is kept at without fail, if positive.
    hard_gap: f32,
    pad1: f32,
    pad2: f32,
}

// Body frames and blend weights of this step.
struct Step {
    current: u32,
    next: u32,
    current_weight: f32,
    next_weight: f32,
}

struct Face {
    idx: vec4<u32>,
    dm: vec4<f32>,
    area: vec4<f32>,
}

struct Hinge {
    idx: vec4<u32>,
    weight: vec4<f32>,
}

struct Level {
    start: u32,
    end: u32,
}

// Mouse ray for picking and dragging a vertex.
struct Interact {
    origin: vec4<f32>,
    // Unit direction in xyz, spring stiffness in w.
    direction: vec4<f32>,
    // x: pick this frame, y: dragging.
    flags: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> step: Step;
@group(0) @binding(2) var<storage, read> faces: array<Face>;
@group(0) @binding(3) var<storage, read> hinges: array<Hinge>;
@group(0) @binding(4) var<storage, read_write> contrib: array<vec4<f32>>;
// Edges, element incidence, vertex faces and vertex edges; see Params.
@group(0) @binding(5) var<storage, read> topo: array<u32>;
@group(0) @binding(6) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gradient: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> history: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> proposal: array<vec4<f32>>;
// Recorded body vertices, [frame][vertex][3], then the collider spheres
// at the start and the end of the keyframe, [2][sphere][center, radius].
@group(0) @binding(10) var<storage, read> body_frames: array<f32>;
// [0, B) current body, [B, 2B) next body.
@group(0) @binding(11) var<storage, read_write> body: array<vec4<f32>>;
// Body faces [3 BF], then BVH leaf order [BF], then nodes [4 NODES].
@group(0) @binding(12) var<storage, read> body_topo: array<u32>;
// Body node bounds [2 NODES], DAT vertex [2n], face [2F] and edge [2E]
// bounds.
@group(0) @binding(13) var<storage, read_write> bounds: array<vec4<f32>>;
// Grid counts [3 CELLS], DAT fractions [n], then FLAGS.
@group(0) @binding(14) var<storage, read_write> atomics: array<atomic<u32>>;
// Grid offsets [3 (CELLS + 1)], keys [F + n + E], order [F + n + E],
// scan block sums [3 BLOCKS], previous body face [n].
@group(0) @binding(15) var<storage, read_write> ints: array<u32>;
// Row counts and targets: vertex faces, face vertices, edge edges.
@group(0) @binding(16) var<storage, read_write> pairs: array<u32>;
@group(0) @binding(17) var<uniform> interact: Interact;
@group(1) @binding(0) var<uniform> level: Level;
// Bound only for `arm`, apart from the indirect dispatches that read it.
@group(1) @binding(1) var<storage, read_write> indirect: array<u32>;

const CELLS: u32 = 262144u;
const BLOCKS: u32 = 256u;
const MAX_CELL: u32 = 64u;
const MAX_SLOTS: u32 = 64u;
const MAX_INCIDENT: u32 = 32u;
const STACK: u32 = 64u;
const TINY: f32 = 1.17549435e-38;

// State regions, each n vec4 long.
const X: u32 = 0u;
const V: u32 = 1u;
const INERTIAL: u32 = 2u;
const CANDIDATE: u32 = 3u;
const REFERENCE: u32 = 4u;
const PLANE_POINT: u32 = 5u;
const PLANE_MOTION: u32 = 6u;
const PLANE_NORMAL: u32 = 7u;
const DISP: u32 = 8u;
const RESULT: u32 = 9u;
const VERTEX: u32 = 10u;
const ORIGIN: u32 = 11u;
// Pin targets at the start and the end of the keyframe, written by the
// CPU.
const PIN_FROM: u32 = 12u;
const PIN_TO: u32 = 13u;
// Vertex normals for drawing, written by `normals`.
const NORMAL: u32 = 14u;

// Flags after the fractions in `atomics`.
const REFRESH: u32 = 0u;
const OVERFLOW_VT: u32 = 1u;
const OVERFLOW_FT: u32 = 2u;
const OVERFLOW_EE: u32 = 3u;
const EXTENT_FACE: u32 = 4u;
const EXTENT_EDGE: u32 = 5u;
const DETECTIONS: u32 = 6u;
const TRUNCATED: u32 = 7u;
const UNCERTAIN_SIGN: u32 = 8u;
const PICK: u32 = 9u;
const GRAB_VERTEX: u32 = 10u;
const GRAB_DEPTH: u32 = 11u;

// Indirect argument slots, three u32 each.
const ARG_N: u32 = 0u;
const ARG_GRID: u32 = 1u;
const ARG_SCAN: u32 = 2u;
const ARG_CELLS: u32 = 3u;
const ARG_F: u32 = 4u;
const ARG_E: u32 = 5u;
// One workgroup per grid.
const ARG_ONE: u32 = 6u;

fn at(region: u32, v: u32) -> u32 {
    return region * params.n + v;
}

fn pos(v: u32) -> vec3<f32> {
    return state[at(CANDIDATE, v)].xyz;
}

fn flag(i: u32) -> u32 {
    return 3u * CELLS + params.n + i;
}

fn edge_of(e: u32) -> vec2<u32> {
    return vec2<u32>(topo[params.topo_edges + 2u * e], topo[params.topo_edges + 2u * e + 1u]);
}

fn groups(count: u32, size: u32) -> u32 {
    return (count + size - 1u) / size;
}

// ---------------------------------------------------------------------
// Shared geometry.

fn separation_eps(scale: f32) -> f32 {
    return max(1.0e-6, 4.0 * 1.1920929e-7 * scale);
}

fn max3(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

// Closest point on a triangle and its barycentric weights, upstream
// nedo/collision/body.py triangle_closest_point.
fn triangle_closest(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> array<vec3<f32>, 2> {
    let ab = b - a;
    let ac = c - a;
    let normal = cross(ab, ac);
    let area_sq = dot(normal, normal);
    if area_sq > 0.0 {
        let v = dot(cross(p - a, ac), normal) / area_sq;
        let w = dot(cross(ab, p - a), normal) / area_sq;
        let u = 1.0 - v - w;
        if min(u, min(v, w)) >= 0.0 {
            return array<vec3<f32>, 2>(a + v * ab + w * ac, vec3<f32>(u, v, w));
        }
    }
    var closest = a;
    var bary = vec3<f32>(1.0, 0.0, 0.0);
    var best = dot(p - a, p - a);
    let corners = array<vec3<f32>, 3>(a, b, c);
    for (var i = 0u; i < 3u; i++) {
        let j = (i + 1u) % 3u;
        let edge = corners[j] - corners[i];
        let length_sq = dot(edge, edge);
        if length_sq > 0.0 {
            let t = clamp(dot(p - corners[i], edge) / length_sq, 0.0, 1.0);
            let point = corners[i] + t * edge;
            let distance = dot(p - point, p - point);
            if distance < best {
                best = distance;
                closest = point;
                var w = vec3<f32>(0.0);
                w[i] = 1.0 - t;
                w[j] = t;
                bary = w;
            }
        }
    }
    return array<vec3<f32>, 2>(closest, bary);
}

// Warp closest_point_edge_edge: parameters (s, t).
fn edge_edge(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>, epsilon: f32) -> vec2<f32> {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    if a <= epsilon && e <= epsilon {
        return vec2<f32>(0.0);
    }
    if a <= epsilon {
        return vec2<f32>(0.0, clamp(f / e, 0.0, 1.0));
    }
    let c = dot(d1, r);
    if e <= epsilon {
        return vec2<f32>(clamp(-c / a, 0.0, 1.0), 0.0);
    }
    let b = dot(d1, d2);
    let denom = a * e - b * b;
    var s = 0.0;
    if denom != 0.0 {
        s = clamp((b * f - c * e) / denom, 0.0, 1.0);
    }
    var t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
    }
    return vec2<f32>(s, t);
}

fn contact_potential(distance: f32, radius: f32, stiffness: f32) -> vec2<f32> {
    let penetration = max(radius - distance, 0.0);
    let load = stiffness * (penetration / radius) * penetration;
    return vec2<f32>(load * penetration / 3.0, load);
}

fn friction_gradient(relative: vec3<f32>, normal: vec3<f32>, load: f32, epsilon: f32) -> vec3<f32> {
    let tangent = relative - dot(relative, normal) * normal;
    let distance = length(tangent);
    if distance <= 0.0 {
        return vec3<f32>(0.0);
    }
    var derivative = load;
    if distance < epsilon {
        let ratio = distance / epsilon;
        derivative = load * ratio * (2.0 - ratio);
    }
    let g = derivative * (tangent / distance);
    return g - dot(g, normal) * normal;
}

// ---------------------------------------------------------------------
// Body: interpolation, refit and signed closest point.

fn body_point(v: u32, which: u32) -> vec3<f32> {
    return body[which * params.body_vertices + v].xyz;
}

fn frame_point(frame: u32, v: u32) -> vec3<f32> {
    let i = 3u * (frame * params.body_vertices + v);
    return vec3<f32>(body_frames[i], body_frames[i + 1u], body_frames[i + 2u]);
}

// The body that contact planes are found on. A cloth that the body may not
// enter is outside of it at the start of the step, but a fast limb can be past
// the cloth by the end.
fn query_point(v: u32) -> vec3<f32> {
    return body_point(v, select(1u, 0u, params.hard_gap > 0.0));
}

@compute @workgroup_size(256)
fn body_interp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.body_vertices {
        return;
    }
    let current = mix(frame_point(step.current, v), frame_point(step.current + 1u, v), step.current_weight);
    let next = mix(frame_point(step.next, v), frame_point(step.next + 1u, v), step.next_weight);
    body[v] = vec4<f32>(current, 0.0);
    body[params.body_vertices + v] = vec4<f32>(next, 0.0);
}

fn body_face(f: u32) -> vec3<u32> {
    return vec3<u32>(body_topo[3u * f], body_topo[3u * f + 1u], body_topo[3u * f + 2u]);
}

fn node(i: u32) -> vec4<i32> {
    let base = 4u * params.body_faces + 4u * i;
    return vec4<i32>(
        bitcast<i32>(body_topo[base]),
        bitcast<i32>(body_topo[base + 1u]),
        bitcast<i32>(body_topo[base + 2u]),
        bitcast<i32>(body_topo[base + 3u]),
    );
}

fn leaf_face(j: u32) -> u32 {
    return body_topo[3u * params.body_faces + j];
}

@compute @workgroup_size(64)
fn bvh_refit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = level.start + gid.x;
    if i >= level.end {
        return;
    }
    let info = node(i);
    var lo = vec3<f32>(1e30);
    var hi = vec3<f32>(-1e30);
    if info.x < 0 {
        for (var j = u32(info.z); j < u32(info.z + info.w); j++) {
            let f = body_face(leaf_face(j));
            for (var k = 0u; k < 3u; k++) {
                let p = query_point(f[k]);
                lo = min(lo, p);
                hi = max(hi, p);
            }
        }
    } else {
        lo = min(bounds[2u * u32(info.x)].xyz, bounds[2u * u32(info.y)].xyz);
        hi = max(bounds[2u * u32(info.x) + 1u].xyz, bounds[2u * u32(info.y) + 1u].xyz);
    }
    bounds[2u * i] = vec4<f32>(lo, 0.0);
    bounds[2u * i + 1u] = vec4<f32>(hi, 0.0);
}

fn box_distance_sq(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let d = max(vec3<f32>(0.0), max(lo - p, p - hi));
    return dot(d, d);
}

// Closest point coordinates (u for a, v for b) from Warp intersect.h
// by way of NeDO-Metal, see NOTICE.
fn barycentric(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec2<f32> {
    let ab = b - a;
    let ac = c - a;
    let d1 = dot(ab, p - a);
    let d2 = dot(ac, p - a);
    if d1 <= 0.0 && d2 <= 0.0 {
        return vec2<f32>(1.0, 0.0);
    }
    let d3 = dot(ab, p - b);
    let d4 = dot(ac, p - b);
    if d3 >= 0.0 && d4 <= d3 {
        return vec2<f32>(0.0, 1.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return vec2<f32>(1.0 - v, v);
    }
    let d5 = dot(ab, p - c);
    let d6 = dot(ac, p - c);
    if d6 >= 0.0 && d5 <= d6 {
        return vec2<f32>(0.0, 0.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return vec2<f32>(1.0 - d2 / (d2 - d6), 0.0);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let v = 1.0 - w;
        return vec2<f32>(1.0 - v - w, v);
    }
    let inv = 1.0 / (va + vb + vc);
    let v = vb * inv;
    let w = vc * inv;
    return vec2<f32>(1.0 - v - w, v);
}

fn determinant2(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

// Watertight ray-triangle test along `ray` from the origin; the corners
// are relative to the ray origin. 1 hit, 0 miss, -1 exactly on an edge.
fn ray_hit(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, ray: vec3<f32>) -> i32 {
    let k = ray.zx / ray.y;
    let sa = a.zx - k * a.y;
    let sb = b.zx - k * b.y;
    let sc = c.zx - k * c.y;
    let u = determinant2(sc, sb);
    let v = determinant2(sa, sc);
    let w = determinant2(sb, sa);
    if u == 0.0 || v == 0.0 || w == 0.0 {
        return -1;
    }
    if min(u, min(v, w)) < 0.0 && max(u, max(v, w)) > 0.0 {
        return 0;
    }
    let inv = 1.0 / ray.y;
    let t = u * (inv * a.y) + v * (inv * b.y) + w * (inv * c.y);
    if t == 0.0 {
        return -1;
    }
    return select(0, 1, (t > 0.0) == (u + v + w > 0.0));
}

// Parity of crossings of the next body along `ray`, or -1 if a crossing
// lies exactly on an edge.
fn crossings(p: vec3<f32>, ray: vec3<f32>) -> i32 {
    var stack: array<u32, 64>;
    var top = 1u;
    stack[0] = 0u;
    var hits = 0;
    let inv = 1.0 / ray;
    for (var guard = 0u; guard < 16384u && top > 0u; guard++) {
        top -= 1u;
        let i = stack[top];
        let near = (bounds[2u * i].xyz - p) * inv;
        let far = (bounds[2u * i + 1u].xyz - p) * inv;
        let enter = max(0.0, max3(min(near, far)));
        let leave = min(max(near.x, far.x), min(max(near.y, far.y), max(near.z, far.z)));
        if enter > leave {
            continue;
        }
        let info = node(i);
        if info.x >= 0 {
            if top + 2u <= STACK {
                stack[top] = u32(info.x);
                stack[top + 1u] = u32(info.y);
                top += 2u;
            }
            continue;
        }
        for (var j = u32(info.z); j < u32(info.z + info.w); j++) {
            let f = body_face(leaf_face(j));
            let hit = ray_hit(query_point(f.x) - p, query_point(f.y) - p, query_point(f.z) - p, ray);
            if hit < 0 {
                return -1;
            }
            hits += hit;
        }
    }
    return hits % 2;
}

// A contact plane on the collider, with the signed distance to it and the
// motion of its point over the step.
struct Plane {
    gap: f32,
    point: vec3<f32>,
    normal: vec3<f32>,
    motion: vec3<f32>,
}

fn no_plane(p: vec3<f32>) -> Plane {
    let up = vec3<f32>(0.0, 1.0, 0.0);
    return Plane(1.0e8, p - 1.0e8 * up, up, vec3<f32>(0.0));
}

fn hint_slot(i: u32) -> u32 {
    return 3u * (CELLS + 1u) + 2u * (params.faces + params.n + params.edges) + 3u * BLOCKS + i;
}

fn sphere_at(s: u32, weight: f32) -> vec4<f32> {
    let a = params.sphere_base + 4u * s;
    let b = a + 4u * params.spheres;
    let first = vec4<f32>(body_frames[a], body_frames[a + 1u], body_frames[a + 2u], body_frames[a + 3u]);
    let last = vec4<f32>(body_frames[b], body_frames[b + 1u], body_frames[b + 2u], body_frames[b + 3u]);
    return mix(first, last, weight);
}

// The plane on the sphere that `p` is deepest in or closest to.
fn sphere_plane(p: vec3<f32>) -> Plane {
    var best = no_plane(p);
    var nearest = 0u;
    for (var s = 0u; s < params.spheres; s++) {
        let sphere = sphere_at(s, step.next_weight);
        let gap = length(p - sphere.xyz) - sphere.w;
        if gap < best.gap {
            best.gap = gap;
            nearest = s;
        }
    }
    if params.spheres == 0u {
        return best;
    }
    let sphere = sphere_at(nearest, step.next_weight);
    let offset = p - sphere.xyz;
    let distance = length(offset);
    if distance > 1.0e-7 {
        best.normal = offset / distance;
    }
    best.point = sphere.xyz + sphere.w * best.normal;
    best.motion = sphere.xyz - sphere_at(nearest, step.current_weight).xyz;
    return best;
}

// The plane at the closest point of the body mesh.
// Along the first side of a face, across it, and along its normal.
fn face_frame(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> mat3x3<f32> {
    let side = (b - a) / max(length(b - a), 1.0e-12);
    let cross_sides = cross(b - a, c - a);
    let up = cross_sides / max(length(cross_sides), 1.0e-18);
    return mat3x3<f32>(side, cross(up, side), up);
}

fn mesh_plane(i: u32, p: vec3<f32>) -> Plane {
    let root_lo = bounds[0].xyz - vec3<f32>(params.cull_radius);
    let root_hi = bounds[1].xyz + vec3<f32>(params.cull_radius);
    if any(p < root_lo) || any(p > root_hi) {
        return no_plane(p);
    }
    var best = 1.0e16;
    if params.sign_by_normal != 0.0 {
        // Nothing past this distance is a contact of an open body.
        best = params.cull_radius * params.cull_radius;
    }
    let hint = bitcast<i32>(ints[hint_slot(i)]);
    if hint >= 0 {
        let f = body_face(u32(hint));
        let hit = triangle_closest(query_point(f.x), query_point(f.y), query_point(f.z), p);
        let d = length(p - hit[0]) * 1.001 + 1.0e-4;
        best = min(best, d * d);
    }
    var face = -1;
    var uv = vec2<f32>(0.0);
    // How squarely the closest face faces `p`, to choose between faces
    // that share the closest point.
    var squareness = 0.0;
    var stack: array<u32, 64>;
    var top = 1u;
    stack[0] = 0u;
    for (var guard = 0u; guard < 16384u && top > 0u; guard++) {
        top -= 1u;
        let n = stack[top];
        if box_distance_sq(p, bounds[2u * n].xyz, bounds[2u * n + 1u].xyz) > best {
            continue;
        }
        let info = node(n);
        if info.x >= 0 {
            let l = u32(info.x);
            let r = u32(info.y);
            let dl = box_distance_sq(p, bounds[2u * l].xyz, bounds[2u * l + 1u].xyz);
            let dr = box_distance_sq(p, bounds[2u * r].xyz, bounds[2u * r + 1u].xyz);
            // Push the farther child first so the nearer one is visited first.
            var first = l;
            var second = r;
            var d_first = dl;
            var d_second = dr;
            if dl < dr {
                first = r;
                second = l;
                d_first = dr;
                d_second = dl;
            }
            if d_first <= best && top < STACK {
                stack[top] = first;
                top += 1u;
            }
            if d_second <= best && top < STACK {
                stack[top] = second;
                top += 1u;
            }
            continue;
        }
        for (var j = u32(info.z); j < u32(info.z + info.w); j++) {
            let fid = leaf_face(j);
            let f = body_face(fid);
            let a = query_point(f.x);
            let b = query_point(f.y);
            let c = query_point(f.z);
            let nrm = cross(b - a, c - a);
            let size = sqrt(dot(nrm, nrm));
            if size / (dot(b - a, b - a) + dot(c - a, c - a) + dot(c - b, c - b)) < 1.0e-6 {
                continue;
            }
            let coords = barycentric(a, b, c, p);
            let w = 1.0 - coords.x - coords.y;
            let d = coords.x * a + coords.y * b + w * c - p;
            let distance = dot(d, d);
            let square = abs(dot(d, nrm)) / size;
            if distance < best * (1.0 - 1.0e-5) || (distance <= best * (1.0 + 1.0e-5) && square > squareness) {
                best = min(best, distance);
                face = i32(fid);
                uv = coords;
                squareness = square;
            }
        }
    }
    ints[hint_slot(i)] = bitcast<u32>(face);
    if face < 0 {
        return no_plane(p);
    }
    let f = body_face(u32(face));
    let pa = query_point(f.x);
    let pb = query_point(f.y);
    let pc = query_point(f.z);
    let w = 1.0 - uv.x - uv.y;
    let closest = uv.x * pa + uv.y * pb + w * pc;
    let relative = p - closest;
    let distance = length(relative);
    var sign = 1.0;
    if params.sign_by_normal != 0.0 {
        sign = select(-1.0, 1.0, dot(relative, cross(pb - pa, pc - pa)) >= 0.0);
        if sign < 0.0 && distance > params.max_depth {
            return no_plane(p);
        }
    } else {
        // Warp's parity ray, then a second direction on an exact edge hit.
        var parity = crossings(p, vec3<f32>(0x1.079a7cp0, 0x1.16230cp0, 0x1.08e1c4p0));
        if parity < 0 {
            atomicAdd(&atomics[flag(UNCERTAIN_SIGN)], 1u);
            parity = crossings(p, vec3<f32>(0.5773, 0.6123, -0.5401));
        }
        sign = select(1.0, -1.0, parity == 1);
    }
    var normal = normalize(cross(pb - pa, pc - pa));
    if distance > 1.0e-7 {
        normal = sign * (relative / distance);
    }
    let qa = body_point(f.x, 1u);
    let qb = body_point(f.y, 1u);
    let qc = body_point(f.z, 1u);
    let motion = (qa - body_point(f.x, 0u)) * uv.x + (qb - body_point(f.y, 0u)) * uv.y + (qc - body_point(f.z, 0u)) * w;
    if params.hard_gap <= 0.0 {
        return Plane(sign * distance, closest, normal, motion);
    }
    // The plane moves with its face.
    let local = transpose(face_frame(pa, pb, pc)) * normal;
    let turned = face_frame(qa, qb, qc) * local;
    let carried_normal = turned / max(length(turned), 1.0e-12);
    return Plane(sign * distance, closest + motion, carried_normal, motion);
}

@compute @workgroup_size(64)
fn body_query(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.n {
        return;
    }
    let p = carried(i);
    let query = select(p, state[at(X, i)].xyz, params.hard_gap > 0.0);
    var plane = mesh_plane(i, query);
    let sphere = sphere_plane(p);
    if sphere.gap < plane.gap {
        plane = sphere;
    }
    state[at(PLANE_POINT, i)] = vec4<f32>(plane.point, 0.0);
    state[at(PLANE_MOTION, i)] = vec4<f32>(plane.motion, 0.0);
    state[at(PLANE_NORMAL, i)] = vec4<f32>(plane.normal, 0.0);
}

// ---------------------------------------------------------------------
// Prediction and acceptance.

fn pinned(v: u32) -> bool {
    return state[at(VERTEX, v)].y != 0.0;
}

// The position of vertex `v` at the start of the step, carried along by
// the motion of its pin target. Cloth that rides on a fast limb starts
// the step beside it, not where the limb was.
fn carried(v: u32) -> vec3<f32> {
    let motion = state[at(PIN_TO, v)].xyz - state[at(PIN_FROM, v)].xyz;
    return state[at(X, v)].xyz + (step.next_weight - step.current_weight) * motion;
}

fn pin_target(v: u32) -> vec3<f32> {
    return mix(state[at(PIN_FROM, v)].xyz, state[at(PIN_TO, v)].xyz, step.next_weight);
}

// `p`, moved out of the body if it has to stay out of it.
fn outside(v: u32, p: vec3<f32>) -> vec3<f32> {
    if params.hard_gap <= 0.0 {
        return p;
    }
    let normal = state[at(PLANE_NORMAL, v)].xyz;
    let gap = dot(p - state[at(PLANE_POINT, v)].xyz, normal);
    return p + clamp(params.hard_gap - gap, 0.0, params.cull_radius) * normal;
}

@compute @workgroup_size(256)
fn predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let x = state[at(X, v)].xyz;
    let start = carried(v);
    // The pairs found at the reference stay near as they move together.
    state[at(REFERENCE, v)] += vec4<f32>(start - x, 0.0);
    var inertial = x + params.dt * state[at(V, v)].xyz;
    if pinned(v) {
        inertial = pin_target(v);
    }
    state[at(INERTIAL, v)] = vec4<f32>(inertial, 0.0);
    if !pinned(v) {
        inertial = outside(v, inertial);
    }
    dat_init(v, start, inertial);
    // Moving on is safe, so only contact planes bound it: those of a body
    // further away are unknown.
    state[at(DISP, v)].w = params.cull_radius;
}

@compute @workgroup_size(256)
fn propose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let current = pos(v);
    var proposed = current + proposal[params.n + v].xyz;
    if pinned(v) {
        proposed = pin_target(v);
    } else {
        proposed = outside(v, proposed);
    }
    dat_init(v, current, proposed);
}

@compute @workgroup_size(256)
fn accept_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    state[at(CANDIDATE, v)] = state[at(RESULT, v)];
}

@compute @workgroup_size(256)
fn accept(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let next = state[at(RESULT, v)].xyz;
    history[params.n + v] = vec4<f32>(next - pos(v), 0.0);
    state[at(CANDIDATE, v)] = vec4<f32>(next, 0.0);
}

@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    var next = pos(v);
    if params.cloth_radius <= 0.0 && !pinned(v) {
        next = outside(v, next);
    }
    state[at(V, v)] = vec4<f32>((next - state[at(X, v)].xyz) / params.dt, 0.0);
    state[at(X, v)] = vec4<f32>(next, 0.0);
}

// ---------------------------------------------------------------------
// Divide and Truncate, from upstream nedo/collision/dat.py and
// separators.py, which derive from Newton; see NOTICE.

const MARGIN_SCALE: f32 = 1.0638298;
const SMALL_LEN_EPS: f32 = 1.0e-9;

fn expand_lo(lo: vec3<f32>, hi: vec3<f32>, motion: f32) -> vec3<f32> {
    let scale = max(1.0, max(max3(abs(lo)), max3(abs(hi))));
    let pad = (motion + 24.0 * separation_eps(scale) + 0.01 * max3(hi - lo)) * MARGIN_SCALE + 1.0e-5 * scale;
    return lo - vec3<f32>(pad);
}

fn expand_hi(lo: vec3<f32>, hi: vec3<f32>, motion: f32) -> vec3<f32> {
    let scale = max(1.0, max(max3(abs(lo)), max3(abs(hi))));
    let pad = (motion + 24.0 * separation_eps(scale) + 0.01 * max3(hi - lo)) * MARGIN_SCALE + 1.0e-5 * scale;
    return hi + vec3<f32>(pad);
}

fn dat_init(v: u32, origin: vec3<f32>, proposed: vec3<f32>) {
    let d = proposed - origin;
    state[at(ORIGIN, v)] = vec4<f32>(origin, 0.0);
    state[at(DISP, v)] = vec4<f32>(d, 0.0);
    let motion = length(d);
    bounds[dat_vertex_bound(v)] = vec4<f32>(expand_lo(origin, origin, motion), 0.0);
    bounds[dat_vertex_bound(v) + 1u] = vec4<f32>(expand_hi(origin, origin, motion), 0.0);
    atomicStore(&atomics[3u * CELLS + v], bitcast<u32>(1.0));
    if v == 0u {
        atomicStore(&atomics[flag(REFRESH)], 0u);
    }
}

fn dat_vertex_bound(v: u32) -> u32 {
    return 2u * params.nodes + 2u * v;
}

fn dat_face_bound(f: u32) -> u32 {
    return 2u * params.nodes + 2u * params.n + 2u * f;
}

fn dat_edge_bound(e: u32) -> u32 {
    return 2u * params.nodes + 2u * params.n + 2u * params.faces + 2u * e;
}

fn origin_of(v: u32) -> vec3<f32> {
    return state[at(ORIGIN, v)].xyz;
}

fn disp_of(v: u32) -> vec3<f32> {
    return state[at(DISP, v)].xyz;
}

@compute @workgroup_size(256)
fn dat_bounds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i < params.faces {
        let f = faces[i].idx;
        let pa = origin_of(f.x);
        let pb = origin_of(f.y);
        let pc = origin_of(f.z);
        let lo = min(pa, min(pb, pc));
        let hi = max(pa, max(pb, pc));
        let motion = sqrt(max(dot(disp_of(f.x), disp_of(f.x)), max(dot(disp_of(f.y), disp_of(f.y)), dot(disp_of(f.z), disp_of(f.z)))));
        bounds[dat_face_bound(i)] = vec4<f32>(expand_lo(lo, hi, motion), 0.0);
        bounds[dat_face_bound(i) + 1u] = vec4<f32>(expand_hi(lo, hi, motion), 0.0);
    }
    if i < params.edges {
        let e = edge_of(i);
        let pa = origin_of(e.x);
        let pb = origin_of(e.y);
        let lo = min(pa, pb);
        let hi = max(pa, pb);
        let motion = sqrt(max(dot(disp_of(e.x), disp_of(e.x)), dot(disp_of(e.y), disp_of(e.y))));
        bounds[dat_edge_bound(i)] = vec4<f32>(expand_lo(lo, hi, motion), 0.0);
        bounds[dat_edge_bound(i) + 1u] = vec4<f32>(expand_hi(lo, hi, motion), 0.0);
    }
}

fn boxes_separated(a: u32, b: u32) -> bool {
    let lo0 = bounds[a].xyz;
    let hi0 = bounds[a + 1u].xyz;
    let lo1 = bounds[b].xyz;
    let hi1 = bounds[b + 1u].xyz;
    return any(hi0 < lo1) || any(hi1 < lo0);
}

// Separating direction, support point on the negative side and gap.
struct Separator {
    valid: bool,
    n: vec3<f32>,
    support: vec3<f32>,
    gap: f32,
}

fn certify(raw: vec3<f32>, pos_pts: array<vec3<f32>, 3>, pos_n: u32, neg_pts: array<vec3<f32>, 3>, neg_n: u32) -> Separator {
    let l = length(raw);
    if l <= SMALL_LEN_EPS {
        return Separator(false, vec3<f32>(0.0), neg_pts[0], 0.0);
    }
    let n = raw / l;
    let origin = neg_pts[0];
    var pos_min = dot(n, pos_pts[0] - origin);
    for (var i = 1u; i < pos_n; i++) {
        pos_min = min(pos_min, dot(n, pos_pts[i] - origin));
    }
    var support = neg_pts[0];
    var neg_max = 0.0;
    for (var i = 1u; i < neg_n; i++) {
        let proj = dot(n, neg_pts[i] - origin);
        if proj > neg_max {
            neg_max = proj;
            support = neg_pts[i];
        }
    }
    let gap = pos_min - neg_max;
    return Separator(gap > 0.0, n, support, gap);
}

fn certify_unoriented(axis: vec3<f32>, pos_pts: array<vec3<f32>, 3>, pos_n: u32, neg_pts: array<vec3<f32>, 3>, neg_n: u32) -> Separator {
    let s = certify(axis, pos_pts, pos_n, neg_pts, neg_n);
    if s.valid {
        return s;
    }
    return certify(-axis, pos_pts, pos_n, neg_pts, neg_n);
}

fn feature_cross(u: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let u2 = dot(u, u);
    let v2 = dot(v, v);
    if u2 <= SMALL_LEN_EPS * SMALL_LEN_EPS || v2 <= SMALL_LEN_EPS * SMALL_LEN_EPS {
        return vec3<f32>(0.0);
    }
    let c = cross(u, v);
    let c2 = dot(c, c);
    if c2 <= 1.0e-8 * u2 * v2 {
        return vec3<f32>(0.0);
    }
    return c / sqrt(c2);
}

fn closest_on_segment(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let d = b - a;
    let d2 = dot(d, d);
    if d2 <= SMALL_LEN_EPS * SMALL_LEN_EPS {
        return a;
    }
    if dot(p - a, p - a) <= dot(p - b, p - b) {
        return a + clamp(dot(p - a, d) / d2, 0.0, 1.0) * d;
    }
    return b - clamp(dot(p - b, -d) / d2, 0.0, 1.0) * d;
}

fn vt_separator(v: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, eps: f32) -> Separator {
    let pv = array<vec3<f32>, 3>(v, v, v);
    let tri = array<vec3<f32>, 3>(a, b, c);
    let closest = triangle_closest(a, b, c, v)[0];
    var best = certify_unoriented(v - closest, pv, 1u, tri, 3u);
    if best.valid && best.gap >= 2.0 * eps {
        return best;
    }
    if !best.valid {
        best = Separator(false, vec3<f32>(0.0), a, 0.0);
    }
    let face_n = feature_cross(b - a, c - a);
    let axes = array<vec3<f32>, 4>(face_n, cross(face_n, b - a), cross(face_n, c - a), cross(face_n, c - b));
    for (var i = 0u; i < 4u; i++) {
        let s = certify_unoriented(axes[i], pv, 1u, tri, 3u);
        if s.valid && s.gap > best.gap {
            best = s;
        }
    }
    return best;
}

fn ee_separator(a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>, eps: f32) -> Separator {
    let ea = array<vec3<f32>, 3>(a0, a1, a1);
    let eb = array<vec3<f32>, 3>(b0, b1, b1);
    let da = a1 - a0;
    let db = b1 - b0;
    let st = edge_edge(a0, a1, b0, b1, SMALL_LEN_EPS * SMALL_LEN_EPS);
    let axis0 = a0 + st.x * da - b0 - st.y * db;
    var best = certify_unoriented(axis0, ea, 2u, eb, 2u);
    if best.valid && best.gap >= 2.0 * eps {
        return best;
    }
    if !best.valid {
        best.gap = 0.0;
    }
    let da2 = dot(da, da);
    let db2 = dot(db, db);
    var axes = array<vec3<f32>, 7>(
        feature_cross(db, da),
        a0 - closest_on_segment(a0, b0, b1),
        a1 - closest_on_segment(a1, b0, b1),
        closest_on_segment(b0, a0, a1) - b0,
        closest_on_segment(b1, a0, a1) - b1,
        vec3<f32>(0.0),
        vec3<f32>(0.0),
    );
    if da2 > SMALL_LEN_EPS * SMALL_LEN_EPS {
        axes[5] = axis0 - dot(axis0, da) / da2 * da;
    }
    if db2 > SMALL_LEN_EPS * SMALL_LEN_EPS {
        axes[6] = axis0 - dot(axis0, db) / db2 * db;
    }
    for (var i = 0u; i < 7u; i++) {
        let s = certify_unoriented(axes[i], ea, 2u, eb, 2u);
        if s.valid && s.gap > best.gap {
            best = s;
        }
    }
    return best;
}

fn division_plane(s: Separator, pos_approach: f32, neg_approach: f32, eps: f32) -> vec3<f32> {
    var ratio = 0.5;
    if s.gap >= 2.0 * eps {
        let total = pos_approach + neg_approach;
        if total > 0.0 {
            ratio = neg_approach / total;
        }
        let lo = max(0.05, eps / s.gap);
        ratio = clamp(ratio, lo, 1.0 - lo);
    }
    return s.support + (ratio * s.gap) * s.n;
}

fn truncation_t(v: vec3<f32>, dv: vec3<f32>, n: vec3<f32>, d: vec3<f32>, gamma: f32, min_dist: f32) -> f32 {
    let s0 = dot(n, v - d) - min_dist;
    let s1 = s0 + dot(n, dv);
    if s0 < 0.0 {
        if s1 >= s0 {
            return 1.0;
        }
        return 0.0;
    }
    if s1 >= 0.0 {
        return 1.0;
    }
    return clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0);
}

fn clip(v: u32, p: vec3<f32>, dv: vec3<f32>, n: vec3<f32>, plane: vec3<f32>, eps: f32) {
    let t = truncation_t(p, dv, n, plane, params.dat_gamma, eps);
    if t < 1.0 {
        atomicMin(&atomics[3u * CELLS + v], bitcast<u32>(t));
    }
}

fn pair_eps(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> f32 {
    let first = max(max3(abs(a)), max3(abs(b)));
    let second = max(max3(abs(c)), max3(abs(d)));
    return separation_eps(max(1.0, max(first, second)));
}

fn is_zero(d: vec3<f32>) -> bool {
    return dot(d, d) == 0.0;
}

@compute @workgroup_size(64)
fn dat_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let count = min(pairs[v], CAP_VT);
    for (var k = 0u; k < count; k++) {
        let fid = pairs[params.n + v * CAP_VT + k];
        if boxes_separated(dat_vertex_bound(v), dat_face_bound(fid)) {
            continue;
        }
        let f = faces[fid].idx;
        let dv = disp_of(v);
        let d0 = disp_of(f.x);
        let d1 = disp_of(f.y);
        let d2 = disp_of(f.z);
        if is_zero(dv) && is_zero(d0) && is_zero(d1) && is_zero(d2) {
            continue;
        }
        let pv = origin_of(v);
        let p0 = origin_of(f.x);
        let p1 = origin_of(f.y);
        let p2 = origin_of(f.z);
        let eps = pair_eps(pv, p0, p1, p2);
        let s = vt_separator(pv, p0, p1, p2, eps);
        if s.gap <= 0.0 {
            continue;
        }
        let v_approach = max(-dot(s.n, dv), 0.0);
        let t_approach = max(max(dot(s.n, d0), dot(s.n, d1)), max(dot(s.n, d2), 0.0));
        let plane = division_plane(s, v_approach, t_approach, eps);
        clip(v, pv, dv, s.n, plane, eps);
        clip(f.x, p0, d0, -s.n, plane, eps);
        clip(f.y, p1, d1, -s.n, plane, eps);
        clip(f.z, p2, d2, -s.n, plane, eps);
    }
}

fn ee_base() -> u32 {
    return params.n + params.n * CAP_VT + params.faces + params.faces * CAP_FT;
}

@compute @workgroup_size(64)
fn dat_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ea = gid.x;
    if ea >= params.edges {
        return;
    }
    let base = ee_base();
    let count = min(pairs[base + ea], CAP_EE);
    for (var k = 0u; k < count; k++) {
        let eb = pairs[base + params.edges + ea * CAP_EE + k];
        if eb <= ea {
            continue;
        }
        if boxes_separated(dat_edge_bound(ea), dat_edge_bound(eb)) {
            continue;
        }
        let a = edge_of(ea);
        let b = edge_of(eb);
        let da0 = disp_of(a.x);
        let da1 = disp_of(a.y);
        let db0 = disp_of(b.x);
        let db1 = disp_of(b.y);
        if is_zero(da0) && is_zero(da1) && is_zero(db0) && is_zero(db1) {
            continue;
        }
        let pa0 = origin_of(a.x);
        let pa1 = origin_of(a.y);
        let pb0 = origin_of(b.x);
        let pb1 = origin_of(b.y);
        let eps = pair_eps(pa0, pa1, pb0, pb1);
        let s = ee_separator(pa0, pa1, pb0, pb1, eps);
        if s.gap <= 0.0 {
            continue;
        }
        let a_approach = max(max(-dot(s.n, da0), -dot(s.n, da1)), 0.0);
        let b_approach = max(max(dot(s.n, db0), dot(s.n, db1)), 0.0);
        let plane = division_plane(s, a_approach, b_approach, eps);
        clip(a.x, pa0, da0, s.n, plane, eps);
        clip(a.y, pa1, da1, s.n, plane, eps);
        clip(b.x, pb0, db0, -s.n, plane, eps);
        clip(b.y, pb1, db1, -s.n, plane, eps);
    }
}

@compute @workgroup_size(256)
fn dat_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.n {
        return;
    }
    let point = origin_of(i);
    let fraction = bitcast<f32>(atomicLoad(&atomics[3u * CELLS + i]));
    let direction = disp_of(i) * fraction;
    var reference = state[at(REFERENCE, i)].xyz;
    if params.cloth_radius <= 0.0 {
        // Without cloth contact the radius only bounds one move.
        reference = point;
    }
    let offset = point - reference;
    var radius = params.dat_radius;
    if params.cloth_radius <= 0.0 {
        radius = max(radius, state[at(DISP, i)].w);
    }
    let a = dot(direction, direction);
    let b = 2.0 * dot(offset, direction);
    let c = dot(offset, offset) - radius * radius;
    var budget = 1.0;
    if length(offset + direction) > radius && a > 0.0 {
        let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
        var root = 0.0;
        if b >= 0.0 {
            root = -2.0 * c / max(b + disc, 1.0e-30);
        } else {
            root = (-b + disc) / max(2.0 * a, 1.0e-30);
        }
        budget = clamp(root, 0.0, 1.0);
    }
    let p = point + direction * budget;
    state[at(RESULT, i)] = vec4<f32>(p, 0.0);
    if fraction < 1.0 {
        atomicAdd(&atomics[flag(TRUNCATED)], 1u);
    }
    if budget < 1.0 || length(p - reference) >= radius * (1.0 - 1.0e-6) {
        atomicMax(&atomics[flag(REFRESH)], 1u);
    }
}

// ---------------------------------------------------------------------
// Pair search on demand. `arm` turns the refresh flag into indirect
// dispatch sizes; every later search pass is dispatched indirectly.

fn write_args(slot: u32, x: u32, y: u32, on: bool) {
    indirect[3u * slot] = select(0u, x, on);
    indirect[3u * slot + 1u] = y;
    indirect[3u * slot + 2u] = 1u;
}

@compute @workgroup_size(1)
fn arm() {
    let on = atomicLoad(&atomics[flag(REFRESH)]) != 0u;
    write_args(ARG_N, groups(params.n, 64u), 1u, on);
    write_args(ARG_GRID, groups(max(params.faces, max(params.n, params.edges)), 256u), 3u, on);
    write_args(ARG_SCAN, BLOCKS, 3u, on);
    write_args(ARG_CELLS, groups(CELLS, 256u), 3u, on);
    write_args(ARG_F, groups(params.faces, 64u), 1u, on);
    write_args(ARG_E, groups(params.edges, 64u), 1u, on);
    write_args(ARG_ONE, 1u, 3u, on);
    if on {
        atomicStore(&atomics[flag(EXTENT_FACE)], 0u);
        atomicStore(&atomics[flag(EXTENT_EDGE)], 0u);
        atomicAdd(&atomics[flag(DETECTIONS)], 1u);
    }
}

// Forces a search at the next `arm`.
@compute @workgroup_size(1)
fn request_search() {
    atomicStore(&atomics[flag(REFRESH)], 1u);
}

@compute @workgroup_size(64)
fn snapshot(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    state[at(REFERENCE, v)] = state[at(CANDIDATE, v)];
}

// Grid g: 0 faces, 1 vertices, 2 edges.
fn grid_count(g: u32) -> u32 {
    if g == 0u {
        return params.faces;
    }
    if g == 1u {
        return params.n;
    }
    return params.edges;
}

fn grid_base(g: u32) -> u32 {
    if g == 0u {
        return 0u;
    }
    if g == 1u {
        return params.faces;
    }
    return params.faces + params.n;
}

fn prim_box(g: u32, i: u32) -> array<vec3<f32>, 2> {
    if g == 0u {
        let f = faces[i].idx;
        let a = pos(f.x);
        let b = pos(f.y);
        let c = pos(f.z);
        return array<vec3<f32>, 2>(min(a, min(b, c)), max(a, max(b, c)));
    }
    if g == 1u {
        let p = pos(i);
        return array<vec3<f32>, 2>(p, p);
    }
    let e = edge_of(i);
    let a = pos(e.x);
    let b = pos(e.y);
    return array<vec3<f32>, 2>(min(a, b), max(a, b));
}

@compute @workgroup_size(256)
fn grid_extent(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.y;
    let i = gid.x;
    if i >= grid_count(g) || g == 1u {
        return;
    }
    let b = prim_box(g, i);
    let extent = max3(b[1] - b[0]);
    let slot = select(EXTENT_EDGE, EXTENT_FACE, g == 0u);
    atomicMax(&atomics[flag(slot)], bitcast<u32>(extent));
}

fn cell_size(g: u32) -> f32 {
    if g == 2u {
        let extent = bitcast<f32>(atomicLoad(&atomics[flag(EXTENT_EDGE)]));
        return (params.query_radius + extent) * 1.001 + 1.0e-6;
    }
    let extent = bitcast<f32>(atomicLoad(&atomics[flag(EXTENT_FACE)]));
    return (params.query_radius + 0.5 * extent) * 1.001 + 1.0e-6;
}

fn cell_of(p: vec3<f32>, cell: f32) -> vec3<i32> {
    return vec3<i32>(clamp(floor(p / cell), vec3<f32>(-1.0e9), vec3<f32>(1.0e9)));
}

fn key_of(c: vec3<i32>) -> u32 {
    let m = vec3<u32>(bitcast<vec3<u32>>(c) & vec3<u32>(63u));
    return m.x + 64u * m.y + 4096u * m.z;
}

@compute @workgroup_size(256)
fn grid_keys(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.y;
    let i = gid.x;
    if i >= grid_count(g) {
        return;
    }
    let b = prim_box(g, i);
    let key = key_of(cell_of(0.5 * (b[0] + b[1]), cell_size(g)));
    ints[3u * (CELLS + 1u) + grid_base(g) + i] = key;
    atomicAdd(&atomics[g * CELLS + key], 1u);
}

var<workgroup> scan_tmp: array<u32, 256>;

// Exclusive scan of 1024 counts per workgroup.
@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let g = wid.y;
    let base = g * CELLS + wid.x * 1024u + 4u * li;
    let c0 = atomicLoad(&atomics[base]);
    let c1 = atomicLoad(&atomics[base + 1u]);
    let c2 = atomicLoad(&atomics[base + 2u]);
    let c3 = atomicLoad(&atomics[base + 3u]);
    let total = c0 + c1 + c2 + c3;
    scan_tmp[li] = total;
    workgroupBarrier();
    for (var s = 1u; s < 256u; s <<= 1u) {
        var add = 0u;
        if li >= s {
            add = scan_tmp[li - s];
        }
        workgroupBarrier();
        scan_tmp[li] += add;
        workgroupBarrier();
    }
    let before = scan_tmp[li] - total;
    let out = g * (CELLS + 1u) + wid.x * 1024u + 4u * li;
    ints[out] = before;
    ints[out + 1u] = before + c0;
    ints[out + 2u] = before + c0 + c1;
    ints[out + 3u] = before + c0 + c1 + c2;
    if li == 255u {
        ints[block_sum(g, wid.x)] = scan_tmp[255];
    }
}

fn block_sum(g: u32, b: u32) -> u32 {
    return 3u * (CELLS + 1u) + 2u * (params.faces + params.n + params.edges) + g * BLOCKS + b;
}

// Exclusive scan of the block sums of each grid, and the grid totals.
@compute @workgroup_size(256)
fn scan_sums(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let g = wid.y;
    let value = ints[block_sum(g, li)];
    scan_tmp[li] = value;
    workgroupBarrier();
    for (var s = 1u; s < 256u; s <<= 1u) {
        var add = 0u;
        if li >= s {
            add = scan_tmp[li - s];
        }
        workgroupBarrier();
        scan_tmp[li] += add;
        workgroupBarrier();
    }
    ints[block_sum(g, li)] = scan_tmp[li] - value;
    if li == 255u {
        ints[g * (CELLS + 1u) + CELLS] = scan_tmp[255];
    }
}

@compute @workgroup_size(256)
fn scan_add(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let g = wid.y;
    let add = ints[block_sum(g, wid.x)];
    let out = g * (CELLS + 1u) + wid.x * 1024u + 4u * li;
    for (var k = 0u; k < 4u; k++) {
        ints[out + k] += add;
    }
}

fn offset_of(g: u32, cell: u32) -> u32 {
    return ints[g * (CELLS + 1u) + cell];
}

fn order_at(g: u32, slot: u32) -> u32 {
    return ints[3u * (CELLS + 1u) + params.faces + params.n + params.edges + grid_base(g) + slot];
}

@compute @workgroup_size(256)
fn grid_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.y;
    let i = gid.x;
    if i >= grid_count(g) {
        return;
    }
    let key = ints[3u * (CELLS + 1u) + grid_base(g) + i];
    let rank = atomicSub(&atomics[g * CELLS + key], 1u) - 1u;
    let slot = offset_of(g, key) + rank;
    ints[3u * (CELLS + 1u) + params.faces + params.n + params.edges + grid_base(g) + slot] = i;
}

// Sorts each cell by primitive index so the search is deterministic.
@compute @workgroup_size(256)
fn grid_sort(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.y;
    let cell = gid.x;
    if cell >= CELLS {
        return;
    }
    let start = offset_of(g, cell);
    let count = offset_of(g, cell + 1u) - start;
    if count < 2u || count > MAX_CELL {
        return;
    }
    let base = 3u * (CELLS + 1u) + params.faces + params.n + params.edges + grid_base(g) + start;
    for (var i = 1u; i < count; i++) {
        let value = ints[base + i];
        var j = i;
        for (var guard = 0u; guard < MAX_CELL && j > 0u && ints[base + j - 1u] > value; guard++) {
            ints[base + j] = ints[base + j - 1u];
            j -= 1u;
        }
        ints[base + j] = value;
    }
}

fn gap_sq(lo0: vec3<f32>, hi0: vec3<f32>, lo1: vec3<f32>, hi1: vec3<f32>) -> f32 {
    let g = max(max(lo0 - hi1, lo1 - hi0), vec3<f32>(0.0));
    return dot(g, g);
}

fn point_triangle_distance(p: vec3<f32>, f: vec3<u32>) -> f32 {
    let hit = triangle_closest(pos(f.x), pos(f.y), pos(f.z), p);
    return length(p - hit[0]);
}

fn segment_distance(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> f32 {
    let st = edge_edge(a, b, c, d, params.edge_epsilon);
    return length((a + st.x * (b - a)) - (c + st.y * (d - c)));
}

// Vertex rows: faces near each vertex.
@compute @workgroup_size(64)
fn query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let p = pos(v);
    let cell = cell_of(p, cell_size(0u));
    let r2 = (params.query_radius + 1.0e-6) * (params.query_radius + 1.0e-6);
    var count = 0u;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let key = key_of(cell + vec3<i32>(dx, dy, dz));
                let start = offset_of(0u, key);
                let end = offset_of(0u, key + 1u);
                for (var s = start; s < end; s++) {
                    let fid = order_at(0u, s);
                    let f = faces[fid].idx;
                    if f.x == v || f.y == v || f.z == v {
                        continue;
                    }
                    let b = prim_box(0u, fid);
                    if gap_sq(p, p, b[0], b[1]) >= r2 {
                        continue;
                    }
                    if point_triangle_distance(p, f.xyz) >= params.query_radius {
                        continue;
                    }
                    if count < CAP_VT {
                        pairs[params.n + v * CAP_VT + count] = fid;
                    }
                    count += 1u;
                }
            }
        }
    }
    pairs[v] = count;
    if count > CAP_VT {
        atomicAdd(&atomics[flag(OVERFLOW_VT)], 1u);
    }
}

// Face rows: vertices near each face, the transpose of the vertex rows.
@compute @workgroup_size(64)
fn query_ft(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fid = gid.x;
    if fid >= params.faces {
        return;
    }
    let f = faces[fid].idx;
    let b = prim_box(0u, fid);
    let cell = cell_of(0.5 * (b[0] + b[1]), cell_size(0u));
    let r2 = (params.query_radius + 1.0e-6) * (params.query_radius + 1.0e-6);
    let base = params.n + params.n * CAP_VT;
    var count = 0u;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let key = key_of(cell + vec3<i32>(dx, dy, dz));
                let start = offset_of(1u, key);
                let end = offset_of(1u, key + 1u);
                for (var s = start; s < end; s++) {
                    let v = order_at(1u, s);
                    if f.x == v || f.y == v || f.z == v {
                        continue;
                    }
                    let p = pos(v);
                    if gap_sq(p, p, b[0], b[1]) >= r2 {
                        continue;
                    }
                    if point_triangle_distance(p, f.xyz) >= params.query_radius {
                        continue;
                    }
                    if count < CAP_FT {
                        pairs[base + params.faces + fid * CAP_FT + count] = v;
                    }
                    count += 1u;
                }
            }
        }
    }
    pairs[base + fid] = count;
    if count > CAP_FT {
        atomicAdd(&atomics[flag(OVERFLOW_FT)], 1u);
    }
}

// Edge rows: every edge near each edge.
@compute @workgroup_size(64)
fn query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ea = gid.x;
    if ea >= params.edges {
        return;
    }
    let a = edge_of(ea);
    let pa = pos(a.x);
    let pb = pos(a.y);
    let lo = min(pa, pb);
    let hi = max(pa, pb);
    let cell = cell_of(0.5 * (lo + hi), cell_size(2u));
    let r2 = (params.query_radius + 1.0e-6) * (params.query_radius + 1.0e-6);
    let base = ee_base();
    var count = 0u;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let key = key_of(cell + vec3<i32>(dx, dy, dz));
                let start = offset_of(2u, key);
                let end = offset_of(2u, key + 1u);
                for (var s = start; s < end; s++) {
                    let eb = order_at(2u, s);
                    let b = edge_of(eb);
                    if a.x == b.x || a.x == b.y || a.y == b.x || a.y == b.y {
                        continue;
                    }
                    let pc = pos(b.x);
                    let pd = pos(b.y);
                    if gap_sq(lo, hi, min(pc, pd), max(pc, pd)) >= r2 {
                        continue;
                    }
                    // Lower edge first so both rows see the same distance.
                    var distance = 0.0;
                    if ea < eb {
                        distance = segment_distance(pa, pb, pc, pd);
                    } else {
                        distance = segment_distance(pc, pd, pa, pb);
                    }
                    if distance >= params.query_radius {
                        continue;
                    }
                    if count < CAP_EE {
                        pairs[base + params.edges + ea * CAP_EE + count] = eb;
                    }
                    count += 1u;
                }
            }
        }
    }
    pairs[base + ea] = count;
    if count > CAP_EE {
        atomicAdd(&atomics[flag(OVERFLOW_EE)], 1u);
    }
}

// ---------------------------------------------------------------------
// Gradient: inertia, gravity, elasticity, body and cloth contact.

// Contact force of a cloth pair from its separation and weights, or
// zero beyond the contact radius.
fn cloth_force(separation: vec3<f32>, ids: vec4<u32>, weights: vec4<f32>) -> vec3<f32> {
    let distance = length(separation);
    if distance >= params.cloth_radius || distance <= 0.0 {
        return vec3<f32>(0.0);
    }
    let load = contact_potential(distance, params.cloth_radius, params.cloth_stiffness).y;
    let normal = separation / distance;
    var relative = vec3<f32>(0.0);
    for (var c = 0u; c < 4u; c++) {
        relative += weights[c] * (pos(ids[c]) - state[at(X, ids[c])].xyz);
    }
    let slip = friction_gradient(relative, normal, params.cloth_friction * load, params.friction_epsilon);
    return -load * normal + slip;
}

// Gradient of a vertex-triangle pair on corner `corner` (0 the vertex).
fn vt_gradient(v: u32, fid: u32, corner: u32) -> vec3<f32> {
    let f = faces[fid].idx;
    let p = pos(v);
    let a = pos(f.x);
    let b = pos(f.y);
    let c = pos(f.z);
    let r = params.cloth_radius;
    if gap_sq(p, p, min(a, min(b, c)), max(a, max(b, c))) >= r * r {
        return vec3<f32>(0.0);
    }
    let hit = triangle_closest(a, b, c, p);
    let weights = vec4<f32>(1.0, -hit[1].x, -hit[1].y, -hit[1].z);
    let force = cloth_force(p - hit[0], vec4<u32>(v, f.x, f.y, f.z), weights);
    return weights[corner] * force;
}

// Gradient of an edge-edge pair on endpoint `end` of edge `ea`.
fn ee_gradient(ea: u32, eb: u32, end: u32) -> vec3<f32> {
    // Evaluate with the lower edge first so both rows agree.
    var first = ea;
    var second = eb;
    var corner = end;
    if eb < ea {
        first = eb;
        second = ea;
        corner = end + 2u;
    }
    let e0 = edge_of(first);
    let e1 = edge_of(second);
    let a = pos(e0.x);
    let b = pos(e0.y);
    let c = pos(e1.x);
    let d = pos(e1.y);
    let r = params.cloth_radius;
    if gap_sq(min(a, b), max(a, b), min(c, d), max(c, d)) >= r * r {
        return vec3<f32>(0.0);
    }
    let st = edge_edge(a, b, c, d, params.edge_epsilon);
    let separation = (a + st.x * (b - a)) - (c + st.y * (d - c));
    let weights = vec4<f32>(1.0 - st.x, st.x, st.y - 1.0, -st.y);
    let force = cloth_force(separation, vec4<u32>(e0.x, e0.y, e1.x, e1.y), weights);
    return weights[corner] * force;
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let p = pos(v);
    let mass = state[at(VERTEX, v)].x;
    var total = mass * (p - state[at(INERTIAL, v)].xyz) / (params.dt * params.dt);
    total.y += params.gravity * mass;

    let el_start = topo[params.topo_elements + v];
    let el_end = topo[params.topo_elements + v + 1u];
    for (var s = el_start; s < min(el_end, el_start + MAX_SLOTS); s++) {
        total += contrib[topo[params.topo_elements + params.n + 1u + s]].xyz;
    }

    // Spring of a soft pin.
    let pin = state[at(VERTEX, v)].z;
    if pin > 0.0 {
        total += pin * (p - pin_target(v));
    }

    // Body contact and friction against this step's plane.
    let normal = state[at(PLANE_NORMAL, v)].xyz;
    let gap = dot(p - state[at(PLANE_POINT, v)].xyz, normal);
    let load = contact_potential(max(gap, params.body_min_gap), params.body_radius, params.body_stiffness).y;
    if load > 0.0 {
        let relative = p - state[at(X, v)].xyz - state[at(PLANE_MOTION, v)].xyz;
        total += -load * normal + friction_gradient(relative, normal, params.body_friction * load, params.friction_epsilon);
    }

    // The vertex against nearby faces.
    let count = min(pairs[v], CAP_VT);
    for (var k = 0u; k < count; k++) {
        total += vt_gradient(v, pairs[params.n + v * CAP_VT + k], 0u);
    }
    // Nearby vertices against the faces of this vertex.
    let ft_base = params.n + params.n * CAP_VT;
    let vf_start = topo[params.topo_faces + v];
    let vf_end = topo[params.topo_faces + v + 1u];
    for (var s = vf_start; s < min(vf_end, vf_start + MAX_INCIDENT); s++) {
        let entry = topo[params.topo_faces + params.n + 1u + s];
        let fid = entry >> 2u;
        let corner = (entry & 3u) + 1u;
        let rows = min(pairs[ft_base + fid], CAP_FT);
        for (var k = 0u; k < rows; k++) {
            total += vt_gradient(pairs[ft_base + params.faces + fid * CAP_FT + k], fid, corner);
        }
    }
    // Edges of this vertex against nearby edges.
    let ee = ee_base();
    let ve_start = topo[params.topo_edge_list + v];
    let ve_end = topo[params.topo_edge_list + v + 1u];
    for (var s = ve_start; s < min(ve_end, ve_start + MAX_INCIDENT); s++) {
        let entry = topo[params.topo_edge_list + params.n + 1u + s];
        let ea = entry >> 1u;
        let end = entry & 1u;
        let rows = min(pairs[ee + ea], CAP_EE);
        for (var k = 0u; k < rows; k++) {
            total += ee_gradient(ea, pairs[ee + params.edges + ea * CAP_EE + k], end);
        }
    }
    // Spring to the mouse ray at the depth where the vertex was picked.
    if interact.flags.y != 0u && atomicLoad(&atomics[flag(GRAB_VERTEX)]) == v {
        let depth = bitcast<f32>(atomicLoad(&atomics[flag(GRAB_DEPTH)]));
        let goal = interact.origin.xyz + interact.direction.xyz * depth;
        total += interact.direction.w * (p - goal);
    }
    gradient[v] = vec4<f32>(total, 0.0);
}

@compute @workgroup_size(64)
fn normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    var total = vec3<f32>(0.0);
    let start = topo[params.topo_faces + v];
    let end = topo[params.topo_faces + v + 1u];
    for (var s = start; s < end; s++) {
        let f = faces[topo[params.topo_faces + params.n + 1u + s] >> 2u].idx;
        let a = state[at(X, f.x)].xyz;
        total += cross(state[at(X, f.y)].xyz - a, state[at(X, f.z)].xyz - a);
    }
    state[at(NORMAL, v)] = vec4<f32>(total / max(length(total), 1.0e-20), 0.0);
}

// ---------------------------------------------------------------------
// Picking the vertex nearest the mouse ray.

@compute @workgroup_size(1)
fn pick_reset() {
    atomicStore(&atomics[flag(PICK)], 0xffffffffu);
}

@compute @workgroup_size(256)
fn pick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n || interact.flags.x == 0u {
        return;
    }
    let offset = state[at(X, v)].xyz - interact.origin.xyz;
    let depth = dot(offset, interact.direction.xyz);
    if depth <= 0.0 {
        return;
    }
    let miss = length(offset - depth * interact.direction.xyz);
    // Distance in 0.1 mm above the 15-bit vertex index.
    let key = (min(u32(miss * 1.0e4), 0x1ffffu) << 15u) | (v & 0x7fffu);
    atomicMin(&atomics[flag(PICK)], key);
}

@compute @workgroup_size(1)
fn pick_finish() {
    let key = atomicLoad(&atomics[flag(PICK)]);
    if interact.flags.x == 0u || key == 0xffffffffu || (key >> 15u) > 300u {
        return;
    }
    let v = key & 0x7fffu;
    let depth = dot(state[at(X, v)].xyz - interact.origin.xyz, interact.direction.xyz);
    atomicStore(&atomics[flag(GRAB_VERTEX)], v);
    atomicStore(&atomics[flag(GRAB_DEPTH)], bitcast<u32>(depth));
}
