// Contact-free incremental potential and the solver's per-vertex passes.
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

fn stretching(f: u32) {
    let face = faces[f];
    let i = face.idx.x;
    let j = face.idx.y;
    let k = face.idx.z;
    let dm = face.dm;
    let area = face.area.x;
    let xi = pos(i);
    let a = pos(j) - xi;
    let b = pos(k) - xi;
    let f0 = a * dm.x + b * dm.z;
    let f1 = a * dm.y + b * dm.w;
    let c = cross(f0, f1);
    let determinant = dot(c, c);
    let ratio = sqrt(max(determinant, 1e-20));
    var derivative = (params.bulk * (ratio - 1.0) - params.mu) / (2.0 * ratio);
    if determinant < 1e-20 {
        derivative = params.slope;
    }
    let p0 = area * (params.mu * f0 + 2.0 * derivative * cross(f1, c));
    let p1 = area * (params.mu * f1 + 2.0 * derivative * cross(c, f0));
    let g1 = p0 * dm.x + p1 * dm.y;
    let g2 = p0 * dm.z + p1 * dm.w;
    contrib[3u * f] = vec4<f32>(-g1 - g2, 0.0);
    contrib[3u * f + 1u] = vec4<f32>(g1, 0.0);
    contrib[3u * f + 2u] = vec4<f32>(g2, 0.0);
}

fn normal_derivative(normal: vec3<f32>, length: f32, g: vec3<f32>) -> vec3<f32> {
    return (g - normal * dot(normal, g)) / length;
}

fn bending(h: u32) {
    let hinge = hinges[h];
    let x0 = pos(hinge.idx.x);
    let x1 = pos(hinge.idx.y);
    let x2 = pos(hinge.idx.z);
    let x3 = pos(hinge.idx.w);
    let base = 3u * params.faces + 4u * h;
    let a = x2 - x0;
    let b = x3 - x0;
    let c = x3 - x1;
    let d = x2 - x1;
    let first = cross(a, b);
    let second = cross(c, d);
    let edge = x3 - x2;
    let al = length(first);
    let bl = length(second);
    let el = length(edge);
    var gi = vec3<f32>(0.0);
    var gj = vec3<f32>(0.0);
    var gk = vec3<f32>(0.0);
    var gl = vec3<f32>(0.0);
    if al >= 1e-6 && bl >= 1e-6 && el >= 1e-6 {
        let n1 = first / al;
        let n2 = second / bl;
        let tangent = edge / el;
        let nc = cross(n1, n2);
        let cosine = dot(n1, n2);
        let sine = dot(tangent, nc);
        let angle = atan2(sine, cosine);
        let s = hinge.weight.x * angle / (cosine * cosine + sine * sine);
        let dc = -sine * s;
        let ds = cosine * s;
        let g1 = normal_derivative(n1, al, dc * n2 + ds * cross(n2, tangent));
        let g2 = normal_derivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
        let ge = normal_derivative(tangent, el, ds * nc);
        let ga = cross(b, g1);
        let gb = cross(g1, a);
        let gc = cross(d, g2);
        let gd = cross(g2, c);
        gi = -ga - gb;
        gj = -gc - gd;
        gk = ga + gd - ge;
        gl = gb + gc + ge;
    }
    contrib[base] = vec4<f32>(gi, 0.0);
    contrib[base + 1u] = vec4<f32>(gj, 0.0);
    contrib[base + 2u] = vec4<f32>(gk, 0.0);
    contrib[base + 3u] = vec4<f32>(gl, 0.0);
}

@compute @workgroup_size(256)
fn elements(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if e < params.faces {
        stretching(e);
    }
    if e < params.hinges {
        bending(e);
    }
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
