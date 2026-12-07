// The learned optimizer as compute passes: reduce, rms, encode, update,
// finish and apply. The Rust side prepends the weight offsets (OFF_*, in
// vec4 units) and MAX_DEGREE. Norm affines are folded into the next
// linear layer, so `v` and `hidden` are normalized without affine.

const TILE: u32 = 32u;
const QUADS: u32 = 8u;
const COLS: u32 = 24u;
const EPS: f32 = 1e-5;
const TINY: f32 = 1.17549435e-38;
const MIN_LOG_SCALE: f32 = -20.0;

struct Params {
    n: u32,
    parts: u32,
    tiles: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
// Gradient per vertex in xyz.
@group(0) @binding(2) var<storage, read> gradient: array<vec4<f32>>;
// [0, n) last gradient, [n, 2n) last update.
@group(0) @binding(3) var<storage, read_write> history: array<vec4<f32>>;
// [0] rms in x, [1] log scale in xyz, [2, 2 + parts) reduce partials,
// then pool partials, 24 per tile.
@group(0) @binding(4) var<storage, read_write> scratch: array<vec4<f32>>;
// [0, 24n) h0, [24n, 48n) normalized h0.
@group(0) @binding(5) var<storage, read_write> act: array<vec4<f32>>;
// [0, 4n) direction, [4n, 8n) update.
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
// [0, n) pinned, [n, 2n + 1) row offsets, then neighbours.
@group(0) @binding(7) var<storage, read> graph: array<u32>;

// Activations of a tile, transposed: element [k * 8 + q] holds channel k
// of rows 4q..4q+3. Two buffers at A and B.
const A: u32 = 0u;
const B: u32 = 768u;
var<workgroup> sh: array<vec4<f32>, 1536>;
var<workgroup> red: array<vec4<f32>, 192>;
var<workgroup> red_a: array<f32, 256>;
var<workgroup> red_b: array<vec2<f32>, 256>;

// tanh that saturates before Metal's fast math can overflow.
fn tanh_s(x: f32) -> f32 {
    return select(tanh(x), sign(x), abs(x) > 9.0);
}

// 10 tanh(x / scale / 10) without forming an infinite ratio.
fn soft_clip(x: f32, scale: f32) -> f32 {
    if abs(x) > scale * 1e3 {
        return 10.0 * sign(x);
    }
    return 10.0 * tanh_s(x / scale * 0.1);
}

fn silu(x: f32) -> f32 {
    let e = exp(-abs(x));
    let s = select(e / (1.0 + e), 1.0 / (1.0 + e), x >= 0.0);
    return x * s;
}

fn silu4(x: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(silu(x.x), silu(x.y), silu(x.z), silu(x.w));
}

// erff from FreeBSD msun s_erff.c, see NOTICE.
fn erf(x: f32) -> f32 {
    let ax = abs(x);
    if ax < 0.84375 {
        let z = x * x;
        let r = 1.2837916613e-01 + z * (-3.2504209876e-01 + z * (-2.8481749818e-02
            + z * (-5.7702702470e-03 + z * -2.3763017452e-05)));
        let s = 1.0 + z * (3.9791721106e-01 + z * (6.5022252500e-02
            + z * (5.0813062117e-03 + z * (1.3249473704e-04 + z * -3.9602282413e-06))));
        return x + x * (r / s);
    }
    var y: f32;
    if ax < 1.25 {
        let s = ax - 1.0;
        let p = -2.3621185683e-03 + s * (4.1485610604e-01 + s * (-3.7220788002e-01
            + s * (3.1834661961e-01 + s * (-1.1089469492e-01 + s * (3.5478305072e-02
            + s * -2.1663755178e-03)))));
        let q = 1.0 + s * (1.0642088205e-01 + s * (5.4039794207e-01 + s * (7.1828655899e-02
            + s * (1.2617121637e-01 + s * (1.3637083583e-02 + s * 1.1984500103e-02)))));
        y = 8.4506291151e-01 + p / q;
    } else if ax < 6.0 {
        let s = 1.0 / (ax * ax);
        var r: f32;
        var big: f32;
        if ax < 2.857142857 {
            r = -9.8649440333e-03 + s * (-6.9385856390e-01 + s * (-1.0558626175e+01
                + s * (-6.2375331879e+01 + s * (-1.6239666748e+02 + s * (-1.8460508728e+02
                + s * (-8.1287437439e+01 + s * -9.8143291473e+00))))));
            big = 1.0 + s * (1.9651271820e+01 + s * (1.3765776062e+02 + s * (4.3456588745e+02
                + s * (6.4538726807e+02 + s * (4.2900814819e+02 + s * (1.0863500214e+02
                + s * (6.5702495575e+00 + s * -6.0424413532e-02)))))));
        } else {
            r = -9.8649431020e-03 + s * (-7.9928326607e-01 + s * (-1.7757955551e+01
                + s * (-1.6063638306e+02 + s * (-6.3756646729e+02 + s * (-1.0250950928e+03
                + s * -4.8351919556e+02)))));
            big = 1.0 + s * (3.0338060379e+01 + s * (3.2579251099e+02 + s * (1.5367296143e+03
                + s * (3.1998581543e+03 + s * (2.5530502930e+03 + s * (4.7452853394e+02
                + s * -2.2440952301e+01))))));
        }
        let z = bitcast<f32>(bitcast<u32>(ax) & 0xffffe000u);
        y = 1.0 - exp(-z * z - 0.5625) * exp((z - ax) * (z + ax) + r / big) / ax;
    } else {
        y = 1.0;
    }
    return select(y, -y, x < 0.0);
}

fn gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf(x * 0.70710678118654752));
}

fn gelu4(x: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(gelu(x.x), gelu(x.y), gelu(x.z), gelu(x.w));
}

fn sum4(x: vec4<f32>) -> f32 {
    return (x.x + x.y) + (x.z + x.w);
}

// Four rows of four columns held by one thread.
struct Block {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    r3: vec4<f32>,
}

// Rows 4q..4q+3, columns 4c..4c+3 of `src` times a weight matrix whose
// row k starts at w[off + k * stride]. `k_len` is a multiple of 8; eight
// rows are loaded before they are used.
fn matmul(src: u32, k_len: u32, off: u32, stride: u32, q: u32, c: u32) -> Block {
    var r0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0);
    var r3 = vec4<f32>(0.0);
    for (var k = 0u; k < k_len; k += 8u) {
        let wk = off + k * stride + c;
        let sk = src + k * QUADS + q;
        let b0 = w[wk + 0u * stride];
        let b1 = w[wk + 1u * stride];
        let b2 = w[wk + 2u * stride];
        let b3 = w[wk + 3u * stride];
        let b4 = w[wk + 4u * stride];
        let b5 = w[wk + 5u * stride];
        let b6 = w[wk + 6u * stride];
        let b7 = w[wk + 7u * stride];
        let a0 = sh[sk + 0u * QUADS];
        let a1 = sh[sk + 1u * QUADS];
        let a2 = sh[sk + 2u * QUADS];
        let a3 = sh[sk + 3u * QUADS];
        let a4 = sh[sk + 4u * QUADS];
        let a5 = sh[sk + 5u * QUADS];
        let a6 = sh[sk + 6u * QUADS];
        let a7 = sh[sk + 7u * QUADS];
        r0 = fma(vec4<f32>(a0.x), b0, r0);
        r1 = fma(vec4<f32>(a0.y), b0, r1);
        r2 = fma(vec4<f32>(a0.z), b0, r2);
        r3 = fma(vec4<f32>(a0.w), b0, r3);
        r0 = fma(vec4<f32>(a1.x), b1, r0);
        r1 = fma(vec4<f32>(a1.y), b1, r1);
        r2 = fma(vec4<f32>(a1.z), b1, r2);
        r3 = fma(vec4<f32>(a1.w), b1, r3);
        r0 = fma(vec4<f32>(a2.x), b2, r0);
        r1 = fma(vec4<f32>(a2.y), b2, r1);
        r2 = fma(vec4<f32>(a2.z), b2, r2);
        r3 = fma(vec4<f32>(a2.w), b2, r3);
        r0 = fma(vec4<f32>(a3.x), b3, r0);
        r1 = fma(vec4<f32>(a3.y), b3, r1);
        r2 = fma(vec4<f32>(a3.z), b3, r2);
        r3 = fma(vec4<f32>(a3.w), b3, r3);
        r0 = fma(vec4<f32>(a4.x), b4, r0);
        r1 = fma(vec4<f32>(a4.y), b4, r1);
        r2 = fma(vec4<f32>(a4.z), b4, r2);
        r3 = fma(vec4<f32>(a4.w), b4, r3);
        r0 = fma(vec4<f32>(a5.x), b5, r0);
        r1 = fma(vec4<f32>(a5.y), b5, r1);
        r2 = fma(vec4<f32>(a5.z), b5, r2);
        r3 = fma(vec4<f32>(a5.w), b5, r3);
        r0 = fma(vec4<f32>(a6.x), b6, r0);
        r1 = fma(vec4<f32>(a6.y), b6, r1);
        r2 = fma(vec4<f32>(a6.z), b6, r2);
        r3 = fma(vec4<f32>(a6.w), b6, r3);
        r0 = fma(vec4<f32>(a7.x), b7, r0);
        r1 = fma(vec4<f32>(a7.y), b7, r1);
        r2 = fma(vec4<f32>(a7.z), b7, r2);
        r3 = fma(vec4<f32>(a7.w), b7, r3);
    }
    return Block(r0, r1, r2, r3);
}

fn add(x: Block, y: Block) -> Block {
    return Block(x.r0 + y.r0, x.r1 + y.r1, x.r2 + y.r2, x.r3 + y.r3);
}

fn add_bias(x: Block, b: vec4<f32>) -> Block {
    return Block(x.r0 + b, x.r1 + b, x.r2 + b, x.r3 + b);
}

fn silu_block(x: Block) -> Block {
    return Block(silu4(x.r0), silu4(x.r1), silu4(x.r2), silu4(x.r3));
}

fn gelu_block(x: Block) -> Block {
    return Block(gelu4(x.r0), gelu4(x.r1), gelu4(x.r2), gelu4(x.r3));
}

// Writes a thread's block transposed into `dst`.
fn store_t(dst: u32, x: Block, q: u32, c: u32) {
    let base = dst + c * 4u * QUADS + q;
    sh[base] = vec4<f32>(x.r0.x, x.r1.x, x.r2.x, x.r3.x);
    sh[base + QUADS] = vec4<f32>(x.r0.y, x.r1.y, x.r2.y, x.r3.y);
    sh[base + 2u * QUADS] = vec4<f32>(x.r0.z, x.r1.z, x.r2.z, x.r3.z);
    sh[base + 3u * QUADS] = vec4<f32>(x.r0.w, x.r1.w, x.r2.w, x.r3.w);
}

// Row `v` of the activations at `base`, or zero past the end.
fn load_row(base: u32, v: u32, c: u32) -> vec4<f32> {
    if v < params.n {
        return act[(base + v) * COLS + c];
    }
    return vec4<f32>(0.0);
}

fn load_rows(base: u32, row: u32, c: u32) -> Block {
    return Block(
        load_row(base, row, c),
        load_row(base, row + 1u, c),
        load_row(base, row + 2u, c),
        load_row(base, row + 3u, c),
    );
}

fn store_row(base: u32, v: u32, c: u32, x: vec4<f32>) {
    if v < params.n {
        act[(base + v) * COLS + c] = x;
    }
}

fn store_rows(base: u32, row: u32, c: u32, x: Block) {
    store_row(base, row, c, x.r0);
    store_row(base, row + 1u, c, x.r1);
    store_row(base, row + 2u, c, x.r2);
    store_row(base, row + 3u, c, x.r3);
}

// LayerNorm without affine over the 96 channels of each row.
fn row_norm(x: Block, q: u32, c: u32) -> Block {
    red[c * QUADS + q] = vec4<f32>(sum4(x.r0), sum4(x.r1), sum4(x.r2), sum4(x.r3));
    workgroupBarrier();
    var total = vec4<f32>(0.0);
    for (var i = 0u; i < COLS; i++) {
        total += red[i * QUADS + q];
    }
    let mean = total * (1.0 / 96.0);
    workgroupBarrier();
    let y = Block(x.r0 - vec4<f32>(mean.x), x.r1 - vec4<f32>(mean.y),
        x.r2 - vec4<f32>(mean.z), x.r3 - vec4<f32>(mean.w));
    red[c * QUADS + q] = vec4<f32>(dot(y.r0, y.r0), dot(y.r1, y.r1), dot(y.r2, y.r2), dot(y.r3, y.r3));
    workgroupBarrier();
    var variance = vec4<f32>(0.0);
    for (var i = 0u; i < COLS; i++) {
        variance += red[i * QUADS + q];
    }
    let inverse = 1.0 / sqrt(variance * (1.0 / 96.0) + vec4<f32>(EPS));
    workgroupBarrier();
    return Block(y.r0 * inverse.x, y.r1 * inverse.y, y.r2 * inverse.z, y.r3 * inverse.w);
}

@compute @workgroup_size(256)
fn reduce(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let v = wid.x * 256u + li;
    var raw = vec3<f32>(0.0);
    var free = 0.0;
    if v < params.n && graph[v] == 0u {
        raw = gradient[v].xyz;
        free = 1.0;
    }
    let magnitude = abs(raw);
    red_a[li] = max(magnitude.x, max(magnitude.y, magnitude.z));
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if li < s {
            red_a[li] = max(red_a[li], red_a[li + s]);
        }
        workgroupBarrier();
    }
    let peak = red_a[0];
    let scaled = raw / select(1.0, peak, peak > 0.0);
    red_b[li] = vec2<f32>(dot(scaled, scaled), free);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if li < s {
            red_b[li] += red_b[li + s];
        }
        workgroupBarrier();
    }
    if li == 0u {
        scratch[2u + wid.x] = vec4<f32>(peak, red_b[0].x, red_b[0].y, 0.0);
    }
}

@compute @workgroup_size(256)
fn rms(@builtin(local_invocation_index) li: u32) {
    var peak = 0.0;
    for (var i = li; i < params.parts; i += 256u) {
        peak = max(peak, scratch[2u + i].x);
    }
    red_a[li] = peak;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if li < s {
            red_a[li] = max(red_a[li], red_a[li + s]);
        }
        workgroupBarrier();
    }
    let top = red_a[0];
    let divisor = select(1.0, top, top > 0.0);
    var sums = vec2<f32>(0.0);
    for (var i = li; i < params.parts; i += 256u) {
        let part = scratch[2u + i];
        let ratio = part.x / divisor;
        sums += vec2<f32>(part.y * ratio * ratio, part.z);
    }
    red_b[li] = sums;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if li < s {
            red_b[li] += red_b[li + s];
        }
        workgroupBarrier();
    }
    if li == 0u {
        let mean_square = red_b[0].x / max(3.0 * red_b[0].y, 1.0);
        scratch[0] = vec4<f32>(max(top * sqrt(max(mean_square, TINY)), TINY), 0.0, 0.0, 0.0);
    }
}

// Input features of a tile, [k * 32 + row].
var<workgroup> feat: array<f32, 288>;

@compute @workgroup_size(192)
fn encode(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let n = params.n;
    let q = li / COLS;
    let c = li % COLS;
    let row0 = wid.x * TILE;
    if li < TILE {
        let v = row0 + li;
        var g = vec3<f32>(0.0);
        var lg = vec3<f32>(0.0);
        var lu = vec3<f32>(0.0);
        if v < n && graph[v] == 0u {
            g = gradient[v].xyz;
            lg = history[v].xyz;
            lu = history[n + v].xyz;
        }
        if v < n {
            history[v] = vec4<f32>(g, 0.0);
        }
        let rms = scratch[0].x;
        let step = max(exp(scratch[1].xyz), vec3<f32>(TINY));
        feat[li] = soft_clip(g.x, rms);
        feat[TILE + li] = soft_clip(g.y, rms);
        feat[2u * TILE + li] = soft_clip(g.z, rms);
        feat[3u * TILE + li] = soft_clip(lg.x, rms);
        feat[4u * TILE + li] = soft_clip(lg.y, rms);
        feat[5u * TILE + li] = soft_clip(lg.z, rms);
        feat[6u * TILE + li] = soft_clip(lu.x, step.x);
        feat[7u * TILE + li] = soft_clip(lu.y, step.y);
        feat[8u * TILE + li] = soft_clip(lu.z, step.z);
    }
    workgroupBarrier();
    var r0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0);
    var r3 = vec4<f32>(0.0);
    for (var k = 0u; k < 9u; k++) {
        let base = k * TILE + q * 4u;
        let b = w[OFF_E0 + k * COLS + c];
        r0 = fma(vec4<f32>(feat[base]), b, r0);
        r1 = fma(vec4<f32>(feat[base + 1u]), b, r1);
        r2 = fma(vec4<f32>(feat[base + 2u]), b, r2);
        r3 = fma(vec4<f32>(feat[base + 3u]), b, r3);
    }
    store_t(A, silu_block(add_bias(Block(r0, r1, r2, r3), w[OFF_E0B + c])), q, c);
    workgroupBarrier();
    let h = add_bias(matmul(A, 96u, OFF_E1, COLS, q, c), w[OFF_E1B + c]);
    let row = row0 + q * 4u;
    store_rows(0u, row, c, h);
    store_rows(n, row, c, row_norm(h, q, c));
}

// Mean of the normalized rows of the neighbours of `v`, itself included.
fn gather(v: u32, c: u32) -> vec4<f32> {
    let n = params.n;
    if v >= n {
        return vec4<f32>(0.0);
    }
    let start = graph[n + v];
    let count = graph[n + v + 1u] - start;
    var total = vec4<f32>(0.0);
    for (var j = 0u; j < min(count, MAX_DEGREE); j++) {
        let source = graph[2u * n + 1u + start + j];
        total += act[(n + source) * COLS + c];
    }
    return total / f32(count);
}

fn valid(v: u32) -> f32 {
    return select(0.0, 1.0, v < params.n);
}

@compute @workgroup_size(192)
fn update(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let n = params.n;
    let q = li / COLS;
    let c = li % COLS;
    let row0 = wid.x * TILE;
    let row = row0 + q * 4u;

    let mean = Block(gather(row, c), gather(row + 1u, c), gather(row + 2u, c), gather(row + 3u, c));
    store_t(A, mean, q, c);
    workgroupBarrier();

    let projection = add_bias(matmul(A, 96u, OFF_P, COLS, q, c), w[OFF_PB + c]);
    let residual = add(projection, load_rows(0u, row, c));
    store_t(A, row_norm(residual, q, c), q, c);
    workgroupBarrier();

    var mlp = Block(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var chunk = 0u; chunk < 4u; chunk++) {
        let t = add_bias(
            matmul(A, 96u, OFF_M0 + chunk * COLS, 4u * COLS, q, c),
            w[OFF_M0B + chunk * COLS + c],
        );
        store_t(B, gelu_block(t), q, c);
        workgroupBarrier();
        mlp = add(mlp, matmul(B, 96u, OFF_M1 + chunk * 96u * COLS, COLS, q, c));
        workgroupBarrier();
    }
    let hidden = row_norm(add(add_bias(mlp, w[OFF_M1B + c]), residual), q, c);

    red[c * QUADS + q] = hidden.r0 * valid(row) + hidden.r1 * valid(row + 1u)
        + hidden.r2 * valid(row + 2u) + hidden.r3 * valid(row + 3u);
    store_t(A, hidden, q, c);
    workgroupBarrier();
    if q == 0u {
        var total = vec4<f32>(0.0);
        for (var j = 0u; j < QUADS; j++) {
            total += red[c * QUADS + j];
        }
        scratch[2u + params.parts + wid.x * COLS + c] = total;
    }

    let d = add_bias(matmul(A, 96u, OFF_D0, COLS, q, c), w[OFF_D0B + c]);
    store_t(B, silu_block(d), q, c);
    workgroupBarrier();
    if li < 96u {
        let r = li / 3u;
        let axis = li % 3u;
        var total = w[OFF_D1B][axis];
        for (var k = 0u; k < 96u; k++) {
            total = fma(sh[B + k * QUADS + r / 4u][r % 4u], w[OFF_D1 + k][axis], total);
        }
        let v = row0 + r;
        if v < n {
            out[v * 4u + axis] = tanh_s(total);
        }
    }
}

var<workgroup> pooled: array<f32, 192>;
var<workgroup> pool_parts: array<vec4<f32>, 240>;

@compute @workgroup_size(240)
fn finish(@builtin(local_invocation_index) li: u32) {
    // Ten partial sums per vec4 column, then one per column.
    let c = li % COLS;
    let part = li / COLS;
    var total = vec4<f32>(0.0);
    let base = 2u + params.parts;
    for (var t = part; t < params.tiles; t += 10u) {
        total += scratch[base + t * COLS + c];
    }
    pool_parts[li] = total;
    workgroupBarrier();
    if li < COLS {
        var sum = vec4<f32>(0.0);
        for (var j = 0u; j < 10u; j++) {
            sum += pool_parts[j * COLS + li];
        }
        let mean = sum / f32(params.n);
        pooled[li * 4u] = mean.x;
        pooled[li * 4u + 1u] = mean.y;
        pooled[li * 4u + 2u] = mean.z;
        pooled[li * 4u + 3u] = mean.w;
    }
    workgroupBarrier();
    if li < 96u {
        var acc = w[OFF_S0B + li / 4u][li % 4u];
        for (var k = 0u; k < 96u; k++) {
            acc = fma(pooled[k], w[OFF_S0 + k * COLS + li / 4u][li % 4u], acc);
        }
        pooled[96u + li] = silu(acc);
    }
    workgroupBarrier();
    if li < 3u {
        var z = w[OFF_S1B][li];
        for (var k = 0u; k < 96u; k++) {
            z = fma(pooled[96u + k], w[OFF_S1 + k][li], z);
        }
        pooled[li] = 2.0 * tanh_s(z * 0.5) - 1.0;
    }
    workgroupBarrier();
    if li == 0u {
        let controller = vec3<f32>(pooled[0], pooled[1], pooled[2]);
        let log_scale = max(scratch[1].xyz + controller, vec3<f32>(MIN_LOG_SCALE));
        scratch[1] = vec4<f32>(log_scale, 0.0);
    }
}

@compute @workgroup_size(256)
fn apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= params.n {
        return;
    }
    let step = exp(scratch[1].xyz);
    for (var a = 0u; a < 3u; a++) {
        out[(params.n + v) * 4u + a] = step[a] * out[v * 4u + a];
    }
}
