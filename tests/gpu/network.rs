//! Compares the WGSL network with the CPU reference on the fixture
//! inputs.

use std::collections::BTreeMap;

use nedo_bevy::cpu::network::{self, History};
use nedo_bevy::gpu::Gpu;
use nedo_bevy::gpu::network::{GpuNetwork, Precision, vec4s};
use nedo_bevy::graph::MeshGraph;
use nedo_bevy::weights::Weights;
use safetensors::{Dtype, SafeTensors};

const FIXTURE: &[u8] =
    include_bytes!("../fixtures/network_reference.safetensors");
const ATOL: f32 = 2e-6;
const RTOL: f32 = 1e-4;

struct Fixture<'a>(SafeTensors<'a>);

impl Fixture<'_> {
    fn bytes(&self, name: &str) -> (Dtype, Vec<u8>) {
        let view =
            self.0.tensor(name).unwrap_or_else(|_| panic!("{name}"));
        (view.dtype(), view.data().to_vec())
    }

    fn f32s(&self, name: &str) -> Vec<f32> {
        let (dtype, data) = self.bytes(name);
        assert_eq!(dtype, Dtype::F32);
        bytemuck::pod_collect_to_vec::<u8, f32>(&data)
    }

    fn u32s(&self, name: &str) -> Vec<u32> {
        let (dtype, data) = self.bytes(name);
        match dtype {
            Dtype::I32 => {
                bytemuck::pod_collect_to_vec::<u8, u32>(&data)
            }
            Dtype::U8 => {
                data.iter().map(|&b| u32::from(b)).collect::<Vec<_>>()
            }
            dtype => panic!("{name} has dtype {dtype:?}"),
        }
    }

    fn vec3s(&self, name: &str) -> Vec<[f32; 3]> {
        self.f32s(name).as_chunks::<3>().0.to_vec()
    }
}

#[derive(Default)]
struct Report {
    max_error: BTreeMap<&'static str, f32>,
    failures: Vec<String>,
}

impl Report {
    fn compare(
        &mut self,
        label: &str,
        quantity: &'static str,
        actual: &[f32],
        expected: &[f32],
    ) {
        assert_eq!(actual.len(), expected.len());
        let worst = self.max_error.entry(quantity).or_insert(0.0);
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let error = (a - e).abs();
            if !a.is_finite() || error > ATOL + RTOL * e.abs() {
                self.failures.push(format!(
                    "{label} {quantity}[{i}]: {a} vs {e} ({error:e})"
                ));
            }
            *worst = worst.max(error);
        }
    }
}

fn run(gpu: &Gpu, net: &GpuNetwork) {
    let mut encoder =
        gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass =
            encoder.begin_compute_pass(&Default::default());
        net.record(&mut pass);
    }
    gpu.queue.submit([encoder.finish()]);
    gpu.wait();
}

fn upload(
    gpu: &Gpu,
    net: &GpuNetwork,
    gradient: &[[f32; 3]],
    history: &History,
) {
    let n = gradient.len();
    gpu.queue.write_buffer(
        &net.gradient,
        0,
        bytemuck::cast_slice::<[f32; 4], u8>(&vec4s(gradient)),
    );
    let mut rows = vec4s(&history.last_gradient);
    rows.extend(vec4s(&history.last_update));
    assert_eq!(rows.len(), 2 * n);
    gpu.queue.write_buffer(
        &net.history,
        0,
        bytemuck::cast_slice::<[f32; 4], u8>(&rows),
    );
    let [x, y, z] = history.log_scale;
    gpu.queue.write_buffer(
        &net.scratch,
        16,
        bytemuck::cast_slice::<f32, u8>(&[x, y, z, 0.0]),
    );
}

pub fn network_matches_cpu(gpu: &Gpu) {
    println!(
        "adapter: {} ({:?})",
        gpu.adapter_info.name, gpu.adapter_info.backend
    );
    let fixture = Fixture(SafeTensors::deserialize(FIXTURE).unwrap());
    let weights = Weights::released();
    let mut report = Report::default();
    for case in ["tiny_free", "tiny_pins", "sheet"] {
        let pinned = fixture
            .u32s(&format!("{case}.pinned"))
            .iter()
            .map(|&p| p != 0)
            .collect::<Vec<_>>();
        let n = pinned.len();
        let edges = fixture
            .u32s(&format!("{case}.edges"))
            .as_chunks::<2>()
            .0
            .to_vec();
        let graph = MeshGraph::from_edges(&edges, n);
        let net = GpuNetwork::new(
            &gpu.device,
            &weights,
            &graph,
            &pinned,
            Precision::Full,
            None,
        );
        let half = GpuNetwork::new(
            &gpu.device,
            &weights,
            &graph,
            &pinned,
            Precision::Half,
            None,
        );
        let steps =
            fixture.u32s(&format!("{case}.steps"))[0] as usize;
        for step in 0..steps {
            let key = format!("{case}.{step}");
            let gradient = fixture.vec3s(&format!("{key}.gradient"));
            let history = History {
                last_gradient: fixture
                    .vec3s(&format!("{key}.last_gradient")),
                last_update: fixture
                    .vec3s(&format!("{key}.last_update")),
                log_scale: fixture.f32s(&format!("{key}.log_scale"))
                    [..3]
                    .try_into()
                    .unwrap(),
            };
            let cpu = network::forward(
                &weights, &graph, &gradient, &history, &pinned,
            );
            upload(gpu, &net, &gradient, &history);
            run(gpu, &net);
            let output = gpu.read::<[f32; 4]>(&net.output, 0, 2 * n);
            let direction = output[..n]
                .iter()
                .flat_map(|d| [d[0], d[1], d[2]])
                .collect::<Vec<_>>();
            let update = output[n..]
                .iter()
                .flat_map(|d| [d[0], d[1], d[2]])
                .collect::<Vec<_>>();
            if gpu.has_f16() {
                upload(gpu, &half, &gradient, &history);
                run(gpu, &half);
                let output = gpu.read::<[f32; 4]>(&half.output, 0, n);
                let error = output
                    .iter()
                    .flat_map(|d| [d[0], d[1], d[2]])
                    .zip(&direction)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(
                    error < 0.05,
                    "{key}: 16 bits off by {error}"
                );
            }
            let h0 = gpu.read::<f32>(&net.activations, 0, 96 * n);
            let log_scale = gpu.read::<f32>(&net.scratch, 4, 3);
            let raw = gpu
                .read::<[f32; 4]>(&net.history, 0, n)
                .iter()
                .flat_map(|d| [d[0], d[1], d[2]])
                .collect::<Vec<_>>();
            report.compare(&key, "h0", &h0, &cpu.layers.h0);
            report.compare(
                &key,
                "direction",
                &direction,
                &cpu.layers.direction,
            );
            report.compare(
                &key,
                "update",
                &update,
                &cpu.update
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            );
            report.compare(
                &key,
                "log_scale",
                &log_scale,
                &cpu.history.log_scale,
            );
            report.compare(
                &key,
                "raw",
                &raw,
                &cpu.history
                    .last_gradient
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            );
        }
    }
    println!("largest absolute error against the CPU reference");
    for (quantity, error) in &report.max_error {
        println!("  {quantity:>10}: {error:.3e}");
    }
    assert!(
        report.failures.is_empty(),
        "{} failures, first: {:#?}",
        report.failures.len(),
        &report.failures[..report.failures.len().min(10)]
    );
}
