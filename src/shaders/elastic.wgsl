// Stretching and hinge bending gradients per element, shared by the
// solvers. The including module provides `params` (faces, hinges, mu,
// bulk, slope), `faces`, `hinges`, `contrib` and `pos`.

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

