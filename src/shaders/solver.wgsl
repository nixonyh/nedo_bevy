// Contact-free incremental potential and the solver's per-vertex passes.
// elastic.wgsl is appended and provides the `elements` pass.
// Element gradients go to `contrib`, one slot per face corner and hinge
// corner, and `gather` sums them per vertex from the incidence list.

struct Params {
    n: u32,
    faces: u32,
    hinges: u32,
    pad: u32,
    dt: f32,
    gravity: f32,
    mu: f32,
    bulk: f32,
    slope: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
}

struct Face {
    idx: vec4<u32>,
    // Inverse rest shape matrix: dm00, dm01, dm10, dm11.
    dm: vec4<f32>,
    // Area in x.
    area: vec4<f32>,
}

struct Hinge {
    idx: vec4<u32>,
    // Weight in x.
    weight: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> faces: array<Face>;
@group(0) @binding(2) var<storage, read> hinges: array<Hinge>;
@group(0) @binding(3) var<storage, read_write> contrib: array<vec4<f32>>;
// [0, n + 1) slot offsets per vertex, then slots.
@group(0) @binding(4) var<storage, read> incidence: array<u32>;
// [0, n) positions, [n, 2n) velocities, [2n, 3n) inertial target,
// [3n, 4n) candidate, [4n, 5n) pin targets, [5n, 6n) mass in x and
// pinned flag in y.
@group(0) @binding(5) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> gradient: array<vec4<f32>>;
// Network history: [n, 2n) is the last accepted update.
@group(0) @binding(7) var<storage, read_write> history: array<vec4<f32>>;
// Network output: [n, 2n) is the proposed update.
@group(0) @binding(8) var<storage, read> proposal: array<vec4<f32>>;

// Largest number of element corners at one vertex.
const MAX_SLOTS: u32 = 64u;

const X: u32 = 0u;
const V: u32 = 1u;
const INERTIAL: u32 = 2u;
const CANDIDATE: u32 = 3u;
const TARGET: u32 = 4u;
const VERTEX: u32 = 5u;

fn at(region: u32, v: u32) -> u32 {
    return region * params.n + v;
}

fn pos(v: u32) -> vec3<f32> {
    return state[at(CANDIDATE, v)].xyz;
}

fn is_pinned(v: u32) -> bool {
    return state[at(VERTEX, v)].y != 0.0;
}

@compute @workgroup_size(256)
fn prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    var inertial = state[at(X, v)].xyz + params.dt * state[at(V, v)].xyz;
    if is_pinned(v) {
        inertial = state[at(TARGET, v)].xyz;
    }
    state[at(INERTIAL, v)] = vec4<f32>(inertial, 0.0);
    state[at(CANDIDATE, v)] = vec4<f32>(inertial, 0.0);
}

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let mass = state[at(VERTEX, v)].x;
    var total = mass * (pos(v) - state[at(INERTIAL, v)].xyz) / (params.dt * params.dt);
    total.y += params.gravity * mass;
    let start = incidence[v];
    let end = incidence[v + 1u];
    for (var s = start; s < min(end, start + MAX_SLOTS); s++) {
        total += contrib[incidence[params.n + 1u + s]].xyz;
    }
    gradient[v] = vec4<f32>(total, 0.0);
}

@compute @workgroup_size(256)
fn accept(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let current = pos(v);
    var next = current + proposal[params.n + v].xyz;
    if is_pinned(v) {
        next = state[at(TARGET, v)].xyz;
    }
    history[params.n + v] = vec4<f32>(next - current, 0.0);
    state[at(CANDIDATE, v)] = vec4<f32>(next, 0.0);
}

@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let next = pos(v);
    state[at(V, v)] = vec4<f32>((next - state[at(X, v)].xyz) / params.dt, 0.0);
    state[at(X, v)] = vec4<f32>(next, 0.0);
}
