//! Compares the CPU network with tensors from upstream PyTorch,
//! written by `tools/reference/make_reference.py`.

use std::collections::BTreeMap;

use nedo_bevy::cpu::network::{self, History, Layers};
use nedo_bevy::graph::MeshGraph;
use nedo_bevy::weights::Weights;
use safetensors::{Dtype, SafeTensors};

const FIXTURE: &[u8] =
    include_bytes!("fixtures/network_reference.safetensors");
const ATOL: f32 = 1e-6;
const RTOL: f32 = 1e-4;
const CASES: [&str; 3] = ["tiny_free", "tiny_pins", "sheet"];

struct Fixture<'a>(SafeTensors<'a>);

impl Fixture<'_> {
    fn has(&self, name: &str) -> bool {
        self.0.tensor(name).is_ok()
    }

    fn f32s(&self, name: &str) -> Vec<f32> {
        let view =
            self.0.tensor(name).unwrap_or_else(|_| panic!("{name}"));
        assert_eq!(view.dtype(), Dtype::F32, "{name}");
        view.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect::<Vec<_>>()
    }

    fn u32s(&self, name: &str) -> Vec<u32> {
        let view =
            self.0.tensor(name).unwrap_or_else(|_| panic!("{name}"));
        match view.dtype() {
            Dtype::I32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b) as u32)
                .collect::<Vec<_>>(),
            Dtype::U8 => view
                .data()
                .iter()
                .map(|&b| u32::from(b))
                .collect::<Vec<_>>(),
            dtype => panic!("{name} has dtype {dtype:?}"),
        }
    }

    fn vec3s(&self, name: &str) -> Vec<[f32; 3]> {
        self.f32s(name).as_chunks::<3>().0.to_vec()
    }

    fn vec3(&self, name: &str) -> [f32; 3] {
        let values = self.f32s(name);
        [values[0], values[1], values[2]]
    }

    fn steps(&self, case: &str) -> usize {
        self.u32s(&format!("{case}.steps"))[0] as usize
    }

    fn graph(&self, case: &str) -> MeshGraph {
        let edges = self
            .u32s(&format!("{case}.edges"))
            .as_chunks::<2>()
            .0
            .to_vec();
        MeshGraph::from_edges(&edges, self.pinned(case).len())
    }

    fn pinned(&self, case: &str) -> Vec<bool> {
        self.u32s(&format!("{case}.pinned"))
            .iter()
            .map(|&p| p != 0)
            .collect::<Vec<_>>()
    }

    fn history(&self, key: &str) -> History {
        History {
            last_gradient: self
                .vec3s(&format!("{key}.last_gradient")),
            last_update: self.vec3s(&format!("{key}.last_update")),
            log_scale: self.vec3(&format!("{key}.log_scale")),
        }
    }
}

fn fixture() -> Fixture<'static> {
    Fixture(SafeTensors::deserialize(FIXTURE).expect("valid fixture"))
}

/// Largest absolute error per quantity and every value outside the
/// tolerance.
#[derive(Default)]
struct Report {
    max_error: BTreeMap<String, f32>,
    failures: Vec<String>,
}

impl Report {
    fn compare(
        &mut self,
        label: &str,
        quantity: &str,
        actual: &[f32],
        expected: &[f32],
    ) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label} {quantity}"
        );
        let entry =
            self.max_error.entry(quantity.to_owned()).or_insert(0.0);
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let error = (a - e).abs();
            if !a.is_finite() || error > ATOL + RTOL * e.abs() {
                self.failures.push(format!(
                    "{label} {quantity}[{i}]: {a} vs {e} (error \
                     {error:e})"
                ));
            }
            *entry = entry.max(error);
        }
    }

    fn finish(self, title: &str) {
        println!("{title}: largest absolute errors");
        for (quantity, error) in &self.max_error {
            println!("  {quantity:>14}: {error:.3e}");
        }
        assert!(
            self.failures.is_empty(),
            "{} values outside atol {ATOL:e} rtol {RTOL:e}, first: \
             {:#?}",
            self.failures.len(),
            &self.failures[..self.failures.len().min(10)]
        );
    }
}

fn flatten(values: &[[f32; 3]]) -> Vec<f32> {
    values.iter().flatten().copied().collect::<Vec<_>>()
}

fn layer<'a>(layers: &'a Layers, name: &str) -> &'a [f32] {
    match name {
        "features" => &layers.features,
        "h0" => &layers.h0,
        "norm1" => &layers.norm1,
        "mean" => &layers.mean,
        "projection" => &layers.projection,
        "norm2" => &layers.norm2,
        "mlp" => &layers.mlp,
        "block" => &layers.block,
        "hidden" => &layers.hidden,
        "direction_pre" => &layers.direction_pre,
        "direction" => &layers.direction,
        "pooled" => &layers.pooled,
        "scale_pre" => &layers.scale_pre,
        _ => unreachable!(),
    }
}

const LAYERS: [&str; 13] = [
    "features",
    "h0",
    "norm1",
    "mean",
    "projection",
    "norm2",
    "mlp",
    "block",
    "hidden",
    "direction_pre",
    "direction",
    "pooled",
    "scale_pre",
];

#[test]
fn graph_matches_upstream() {
    let fixture = fixture();
    for case in CASES {
        let graph = fixture.graph(case);
        assert_eq!(
            graph.neighbors,
            fixture.u32s(&format!("{case}.neighbors"))
        );
        assert_eq!(
            graph.row_ptr,
            fixture.u32s(&format!("{case}.row_ptr"))
        );
    }
    let faces =
        fixture.u32s("sheet.faces").as_chunks::<3>().0.to_vec();
    assert_eq!(
        MeshGraph::from_triangles(&faces, 100),
        fixture.graph("sheet")
    );
}

/// Feeds each recorded input and compares the outputs with upstream
/// at the tolerance.
#[test]
fn outputs_match_upstream() {
    let fixture = fixture();
    let weights = Weights::released();
    let mut report = Report::default();
    for case in CASES {
        let graph = fixture.graph(case);
        let pinned = fixture.pinned(case);
        for step in 0..fixture.steps(case) {
            let key = format!("{case}.{step}");
            let output = network::forward(
                &weights,
                &graph,
                &fixture.vec3s(&format!("{key}.gradient")),
                &fixture.history(&key),
                &pinned,
            );
            report.compare(
                &key,
                "update",
                &flatten(&output.update),
                &fixture.f32s(&format!("{key}.update")),
            );
            report.compare(
                &key,
                "raw",
                &flatten(&output.history.last_gradient),
                &fixture.f32s(&format!("{key}.raw")),
            );
            report.compare(
                &key,
                "log_scale",
                &output.history.log_scale,
                &fixture.f32s(&format!("{key}.next_log_scale")),
            );
        }
    }
    report.finish("teacher forced");
}

/// Compares every layer with a float64 run of upstream. Each layer
/// must be at least as close to it as upstream's own float32 run.
#[test]
fn layers_as_accurate_as_upstream() {
    let fixture = fixture();
    let weights = Weights::released();
    let mut ours = BTreeMap::<&str, f32>::new();
    let mut upstream = BTreeMap::<&str, f32>::new();
    let mut failures = Vec::new();
    for case in CASES {
        let graph = fixture.graph(case);
        let pinned = fixture.pinned(case);
        for step in 0..fixture.steps(case) {
            let key = format!("{case}.{step}");
            if !fixture.has(&format!("{key}.h0.exact")) {
                continue;
            }
            let output = network::forward(
                &weights,
                &graph,
                &fixture.vec3s(&format!("{key}.gradient")),
                &fixture.history(&key),
                &pinned,
            );
            for name in LAYERS {
                let exact =
                    fixture.f32s(&format!("{key}.{name}.exact"));
                let reference =
                    fixture.f32s(&format!("{key}.{name}"));
                let actual = layer(&output.layers, name);
                let error = max_error(actual, &exact);
                let bound = max_error(&reference, &exact);
                let worst = ours.entry(name).or_insert(0.0);
                *worst = worst.max(error);
                let worst = upstream.entry(name).or_insert(0.0);
                *worst = worst.max(bound);
                if error.is_nan() || error > bound + ATOL {
                    failures.push(format!(
                        "{key} {name}: {error:e} vs upstream \
                         {bound:e}"
                    ));
                }
            }
        }
    }
    println!(
        "largest error against upstream float64: ours, upstream f32"
    );
    for name in LAYERS {
        println!(
            "  {name:>14}: {:.3e}  {:.3e}",
            ours[name], upstream[name]
        );
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

fn max_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0, f32::max)
}

/// Runs every case recurrently from its first input, as the solver
/// does.
#[test]
fn recurrent_outputs_match_upstream() {
    let fixture = fixture();
    let weights = Weights::released();
    let mut report = Report::default();
    for case in CASES {
        let graph = fixture.graph(case);
        let pinned = fixture.pinned(case);
        let mut history = History::new(pinned.len());
        for step in 0..fixture.steps(case) {
            let key = format!("{case}.{step}");
            let output = network::forward(
                &weights,
                &graph,
                &fixture.vec3s(&format!("{key}.gradient")),
                &history,
                &pinned,
            );
            report.compare(
                &key,
                "update",
                &flatten(&output.update),
                &fixture.f32s(&format!("{key}.update")),
            );
            report.compare(
                &key,
                "log_scale",
                &output.history.log_scale,
                &fixture.f32s(&format!("{key}.next_log_scale")),
            );
            history = output.history;
            if case == "sheet" {
                for (update, &pin) in
                    history.last_update.iter_mut().zip(&pinned)
                {
                    if pin {
                        *update = [0.0; 3];
                    }
                }
            }
        }
    }
    report.finish("recurrent");
}
