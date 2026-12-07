//! Plain-Rust forward pass of the learned optimizer.
//!
//! Follows upstream `nedo/nn/network.py`. Dot products and reductions
//! accumulate in f64 and every stored value is f32.

use crate::graph::MeshGraph;
use crate::weights::{
    INITIAL_SCALE, INPUTS, LAYER_NORM_EPS, LayerNorm, Linear,
    MIN_LOG_SCALE, WIDTH, Weights,
};

/// Recurrent optimizer state carried between iterations.
#[derive(Clone, Debug, PartialEq)]
pub struct History {
    pub last_gradient: Vec<[f32; 3]>,
    pub last_update: Vec<[f32; 3]>,
    pub log_scale: [f32; 3],
}

impl History {
    /// The state before the first iteration.
    pub fn new(vertices: usize) -> Self {
        Self {
            last_gradient: vec![[0.0; 3]; vertices],
            last_update: vec![[0.0; 3]; vertices],
            log_scale: [INITIAL_SCALE.ln(); 3],
        }
    }
}

/// Intermediate values of one call, row-major per vertex.
#[derive(Clone, Debug, Default)]
pub struct Layers {
    /// Clipped input channels, `[N][9]`.
    pub features: Vec<f32>,
    /// Input encoder output, `[N][96]`.
    pub h0: Vec<f32>,
    pub norm1: Vec<f32>,
    /// Neighbour mean of `norm1`.
    pub mean: Vec<f32>,
    pub projection: Vec<f32>,
    pub norm2: Vec<f32>,
    pub mlp: Vec<f32>,
    /// Graph block output.
    pub block: Vec<f32>,
    /// Output norm, the input of both heads.
    pub hidden: Vec<f32>,
    /// Direction head before tanh, `[N][3]`.
    pub direction_pre: Vec<f32>,
    pub direction: Vec<f32>,
    /// Mean of `hidden` over all vertices.
    pub pooled: Vec<f32>,
    /// Scale head output on `pooled`.
    pub scale_pre: [f32; 3],
}

/// Result of one call.
#[derive(Clone, Debug)]
pub struct Output {
    /// Proposed displacement per vertex.
    pub update: Vec<[f32; 3]>,
    /// History with the masked gradient, `update` and the new scale.
    pub history: History,
    pub layers: Layers,
}

/// Runs the network on one gradient.
pub fn forward(
    weights: &Weights,
    graph: &MeshGraph,
    gradient: &[[f32; 3]],
    history: &History,
    pinned: &[bool],
) -> Output {
    let n = graph.vertices();
    assert_eq!(gradient.len(), n);
    assert_eq!(pinned.len(), n);
    let raw = gradient
        .iter()
        .zip(pinned)
        .map(|(&g, &pin)| if pin { [0.0; 3] } else { g })
        .collect::<Vec<_>>();
    let features = node_features(&raw, history, pinned);

    let encoded = silu(&linear(&features, &weights.input_encoder[0]));
    let h0 = linear(&encoded, &weights.input_encoder[1]);
    let norm1 = layer_norm(&h0, &weights.norm1);
    let mean = neighbor_mean(&norm1, graph);
    let projection = linear(&mean, &weights.projection);
    let residual = add(&h0, &projection);
    let norm2 = layer_norm(&residual, &weights.norm2);
    let expanded = gelu(&linear(&norm2, &weights.mlp[0]));
    let mlp = linear(&expanded, &weights.mlp[1]);
    let block = add(&residual, &mlp);
    let hidden = layer_norm(&block, &weights.output_norm);

    let direction_hidden =
        silu(&linear(&hidden, &weights.direction_head[0]));
    let direction_pre =
        linear(&direction_hidden, &weights.direction_head[1]);
    let direction =
        direction_pre.iter().map(|x| x.tanh()).collect::<Vec<_>>();

    let pooled = (0..WIDTH)
        .map(|c| {
            let sum = (0..n)
                .map(|v| f64::from(hidden[v * WIDTH + c]))
                .sum::<f64>();
            (sum / n as f64) as f32
        })
        .collect::<Vec<_>>();
    let scale_hidden = silu(&linear(&pooled, &weights.scale_head[0]));
    let scale = linear(&scale_hidden, &weights.scale_head[1]);
    let scale_pre = [scale[0], scale[1], scale[2]];
    let log_scale = std::array::from_fn::<f32, 3, _>(|axis| {
        let controller = 2.0 * (scale_pre[axis] / 2.0).tanh() - 1.0;
        (history.log_scale[axis] + controller).max(MIN_LOG_SCALE)
    });
    let step = log_scale.map(f32::exp);
    let update = (0..n)
        .map(|v| {
            std::array::from_fn::<f32, 3, _>(|axis| {
                step[axis] * direction[v * 3 + axis]
            })
        })
        .collect::<Vec<_>>();

    Output {
        history: History {
            last_gradient: raw,
            last_update: update.clone(),
            log_scale,
        },
        update,
        layers: Layers {
            features,
            h0,
            norm1,
            mean,
            projection,
            norm2,
            mlp,
            block,
            hidden,
            direction_pre,
            direction,
            pooled,
            scale_pre,
        },
    }
}

/// The 9 clipped input channels: gradient, previous gradient and
/// previous update, `[N][9]`.
fn node_features(
    raw: &[[f32; 3]],
    history: &History,
    pinned: &[bool],
) -> Vec<f32> {
    let rms = free_rms(raw, pinned);
    let update_scale =
        history.log_scale.map(|s| s.exp().max(f32::MIN_POSITIVE));
    let mut features = Vec::with_capacity(raw.len() * INPUTS);
    for (v, &pin) in pinned.iter().enumerate() {
        let last_gradient = if pin {
            [0.0; 3]
        } else {
            history.last_gradient[v]
        };
        let last_update = if pin {
            [0.0; 3]
        } else {
            history.last_update[v]
        };
        features.extend(raw[v].map(|x| soft_clip(x / rms)));
        features.extend(last_gradient.map(|x| soft_clip(x / rms)));
        features.extend((0..3).map(|axis| {
            soft_clip(last_update[axis] / update_scale[axis])
        }));
    }
    features
}

/// Root mean square over the free vertices, computed relative to the
/// peak magnitude.
fn free_rms(raw: &[[f32; 3]], pinned: &[bool]) -> f32 {
    let peak = raw
        .iter()
        .flatten()
        .fold(0.0f32, |peak, x| peak.max(x.abs()));
    let divisor = if peak > 0.0 { peak } else { 1.0 };
    let squares = raw
        .iter()
        .flatten()
        .map(|&x| {
            let scaled = f64::from(x / divisor);
            scaled * scaled
        })
        .sum::<f64>();
    let free = pinned.iter().filter(|&&pin| !pin).count();
    let count = (3 * free).max(1);
    let mean_square = (squares / count as f64) as f32;
    (peak * mean_square.max(f32::MIN_POSITIVE).sqrt())
        .max(f32::MIN_POSITIVE)
}

fn soft_clip(x: f32) -> f32 {
    10.0 * (x / 10.0).tanh()
}

/// `x W^T + b` for every row of `x`.
fn linear(x: &[f32], layer: &Linear) -> Vec<f32> {
    let rows = x.len() / layer.inputs;
    let mut y = Vec::with_capacity(rows * layer.outputs);
    for input in x.chunks_exact(layer.inputs) {
        for o in 0..layer.outputs {
            let dot = input
                .iter()
                .zip(layer.row(o))
                .map(|(&a, &w)| f64::from(a) * f64::from(w))
                .sum::<f64>();
            y.push((dot + f64::from(layer.bias[o])) as f32);
        }
    }
    y
}

fn layer_norm(x: &[f32], norm: &LayerNorm) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    for row in x.as_chunks::<WIDTH>().0 {
        let mean = row.iter().map(|&a| f64::from(a)).sum::<f64>()
            / WIDTH as f64;
        let variance = row
            .iter()
            .map(|&a| (f64::from(a) - mean).powi(2))
            .sum::<f64>()
            / WIDTH as f64;
        let inverse =
            1.0 / (variance + f64::from(LAYER_NORM_EPS)).sqrt();
        y.extend(row.iter().enumerate().map(|(c, &a)| {
            let normalized = (f64::from(a) - mean) * inverse;
            (normalized * f64::from(norm.weight[c])
                + f64::from(norm.bias[c])) as f32
        }));
    }
    y
}

/// Mean of each vertex's incoming neighbour rows, itself included.
fn neighbor_mean(x: &[f32], graph: &MeshGraph) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    for v in 0..graph.vertices() {
        let row = graph.row(v);
        for c in 0..WIDTH {
            let sum = row
                .iter()
                .map(|&s| f64::from(x[s as usize * WIDTH + c]))
                .sum::<f64>();
            y.push((sum / row.len() as f64) as f32);
        }
    }
    y
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect::<Vec<_>>()
}

fn silu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&a| {
            (f64::from(a) / (1.0 + (-f64::from(a)).exp())) as f32
        })
        .collect::<Vec<_>>()
}

/// GELU with the exact error function.
fn gelu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&a| {
            let a = f64::from(a);
            (0.5 * a
                * (1.0
                    + libm::erf(a * std::f64::consts::FRAC_1_SQRT_2)))
                as f32
        })
        .collect::<Vec<_>>()
}
