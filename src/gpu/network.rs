//! The learned optimizer as WGSL compute passes.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu::groups;
use crate::graph::MeshGraph;
use crate::weights::{
    INITIAL_SCALE, LayerNorm, Linear, MLP_WIDTH, WIDTH, Weights,
};

/// Vertices per workgroup of the encode and update passes.
pub const TILE: usize = 32;

/// Vertices per workgroup of the reduce pass.
pub const REDUCE: usize = 256;

/// Largest supported row length of the graph.
pub const MAX_DEGREE: usize = 64;

/// Entry points of one network call, in order.
pub const STAGES: [&str; 6] =
    ["reduce", "rms", "encode", "update", "finish", "apply"];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n: u32,
    parts: u32,
    tiles: u32,
    max_log_scale: f32,
}

/// Packed weights with the norm affines folded into the next layer,
/// and the offsets of every block in vec4 units.
pub struct PackedWeights {
    pub data: Vec<f32>,
    pub offsets: Vec<(&'static str, usize)>,
}

impl PackedWeights {
    /// Packs the weights as `[inputs][outputs]` blocks followed by
    /// their bias.
    pub fn new(weights: &Weights) -> Self {
        let mut packed = Self {
            data: Vec::new(),
            offsets: Vec::new(),
        };
        let [e0, e1] = &weights.input_encoder;
        let [m0, m1] = &weights.mlp;
        let [d0, d1] = &weights.direction_head;
        let [s0, s1] = &weights.scale_head;
        packed.push("E0", e0, None, WIDTH);
        packed.push("E1", e1, None, WIDTH);
        packed.push(
            "P",
            &weights.projection,
            Some(&weights.norm1),
            WIDTH,
        );
        packed.push("M0", m0, Some(&weights.norm2), MLP_WIDTH);
        packed.push("M1", m1, None, WIDTH);
        packed.push("D0", d0, Some(&weights.output_norm), WIDTH);
        packed.push("D1", d1, None, 4);
        packed.push("S0", s0, Some(&weights.output_norm), WIDTH);
        packed.push("S1", s1, None, 4);
        packed
    }

    fn push(
        &mut self,
        name: &'static str,
        layer: &Linear,
        norm: Option<&LayerNorm>,
        columns: usize,
    ) {
        self.offsets.push((name, self.data.len() / 4));
        for k in 0..layer.inputs {
            let scale =
                norm.map_or(1.0, |norm| f64::from(norm.weight[k]));
            for o in 0..columns {
                let value = if o < layer.outputs {
                    scale * f64::from(layer.row(o)[k])
                } else {
                    0.0
                };
                self.data.push(value as f32);
            }
        }
        self.offsets.push((bias_name(name), self.data.len() / 4));
        for o in 0..columns {
            let value = if o < layer.outputs {
                let shift = norm.map_or(0.0, |norm| {
                    norm.bias
                        .iter()
                        .zip(layer.row(o))
                        .map(|(&b, &w)| f64::from(b) * f64::from(w))
                        .sum::<f64>()
                });
                f64::from(layer.bias[o]) + shift
            } else {
                0.0
            };
            self.data.push(value as f32);
        }
        assert_eq!(self.data.len() % 4, 0);
    }

    /// WGSL constants for the offsets.
    pub fn wgsl(&self) -> String {
        self.offsets
            .iter()
            .map(|(name, offset)| {
                format!("const OFF_{name}: u32 = {offset}u;\n")
            })
            .collect::<String>()
    }
}

fn bias_name(name: &str) -> &'static str {
    match name {
        "E0" => "E0B",
        "E1" => "E1B",
        "P" => "PB",
        "M0" => "M0B",
        "M1" => "M1B",
        "D0" => "D0B",
        "D1" => "D1B",
        "S0" => "S0B",
        "S1" => "S1B",
        _ => unreachable!(),
    }
}

/// How exactly the network is evaluated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// 32 bits, as upstream.
    #[default]
    Full,
    /// Weights and hidden layers in 16 bits, and an approximate GELU.
    /// [`Precision::Full`] on a device without
    /// [`wgpu::Features::SHADER_F16`].
    Half,
}

impl Precision {
    fn supported(self, device: &wgpu::Device) -> Self {
        if device.features().contains(wgpu::Features::SHADER_F16) {
            self
        } else {
            Self::Full
        }
    }

    /// Bytes of a vec4 of the hidden layers.
    fn vec4_bytes(self) -> usize {
        match self {
            Self::Full => 16,
            Self::Half => 8,
        }
    }

    fn weights(self, values: &[f32]) -> Vec<u8> {
        match self {
            Self::Full => {
                bytemuck::cast_slice::<f32, u8>(values).to_vec()
            }
            Self::Half => values
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_ne_bytes())
                .collect::<Vec<_>>(),
        }
    }
}

/// The WGSL source with the weight offsets and graph bound.
pub fn shader_source(
    packed: &PackedWeights,
    precision: Precision,
) -> String {
    let (types, gelu) = match precision {
        Precision::Full => (
            "alias real = f32;\nalias real4 = vec4<f32>;\n",
            include_str!("../shaders/gelu.wgsl"),
        ),
        Precision::Half => (
            "enable f16;\nalias real = f16;\nalias real4 = \
             vec4<f16>;\n",
            include_str!("../shaders/gelu_fast.wgsl"),
        ),
    };
    format!(
        "{types}{}const MAX_DEGREE: u32 = {MAX_DEGREE}u;\n{gelu}\n{}",
        packed.wgsl(),
        include_str!("../shaders/network.wgsl")
    )
}

/// Buffers and pipelines of the network for one graph.
pub struct GpuNetwork {
    pub vertices: usize,
    /// Input gradient per vertex as vec4, xyz used.
    pub gradient: wgpu::Buffer,
    /// Last gradient in `[0, n)` and last update in `[n, 2n)` as
    /// vec4.
    pub history: wgpu::Buffer,
    /// RMS in element 0, log scale in element 1, then partial sums,
    /// as vec4.
    pub scratch: wgpu::Buffer,
    /// `h0` in `[0, 96n)` and its normalization in `[96n, 192n)`.
    pub activations: wgpu::Buffer,
    /// Direction in `[0, 4n)` and update in `[4n, 8n)`.
    pub output: wgpu::Buffer,
    pub graph: wgpu::Buffer,
    _params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipelines: [wgpu::ComputePipeline; 6],
    parts: u32,
    tiles: u32,
}

impl GpuNetwork {
    /// Uploads the weights and graph and builds the pipelines.
    /// `max_scale` caps the learned step scale, in metres.
    pub fn new(
        device: &wgpu::Device,
        weights: &Weights,
        graph: &MeshGraph,
        pinned: &[bool],
        precision: Precision,
        max_scale: Option<f32>,
    ) -> Self {
        let precision = precision.supported(device);
        let n = graph.vertices();
        assert_eq!(pinned.len(), n);
        assert!(graph.max_degree() <= MAX_DEGREE);
        let parts = groups(n, REDUCE);
        let tiles = groups(n, TILE);
        let packed = PackedWeights::new(weights);

        let init = |label: &str, contents: &[u8], usage| {
            device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                },
            )
        };
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let zeros = |label: &str, vec4s: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (vec4s.max(1) * 16) as u64,
                usage: storage,
                mapped_at_creation: false,
            })
        };
        let params = init(
            "network params",
            bytemuck::bytes_of(&Params {
                n: n as u32,
                parts,
                tiles,
                max_log_scale: max_scale.map_or(f32::MAX, f32::ln),
            }),
            wgpu::BufferUsages::UNIFORM,
        );
        let packed_weights = init(
            "network weights",
            &precision.weights(&packed.data),
            wgpu::BufferUsages::STORAGE,
        );
        let mut graph_data = pinned
            .iter()
            .map(|&pin| u32::from(pin))
            .collect::<Vec<_>>();
        graph_data.extend(&graph.row_ptr);
        graph_data.extend(&graph.neighbors);
        let graph_buffer = init(
            "network graph",
            bytemuck::cast_slice::<u32, u8>(&graph_data),
            storage,
        );
        let gradient = zeros("network gradient", n);
        let history = zeros("network history", 2 * n);
        let mut scratch_data =
            vec![
                0.0f32;
                4 * (2 + parts as usize + tiles as usize * 24)
            ];
        scratch_data[4..7].fill(INITIAL_SCALE.ln());
        let scratch = init(
            "network scratch",
            bytemuck::cast_slice::<f32, u8>(&scratch_data),
            storage,
        );
        let activations =
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("network activations"),
                size: (2 * 24 * n.max(1) * precision.vec4_bytes())
                    as u64,
                usage: storage,
                mapped_at_creation: false,
            });
        let output = zeros("network output", 2 * n);

        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("network"),
                entries: &[
                    entry(
                        0,
                        wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                    ),
                    entry(1, buffer(true)),
                    entry(2, buffer(true)),
                    entry(3, buffer(false)),
                    entry(4, buffer(false)),
                    entry(5, buffer(false)),
                    entry(6, buffer(false)),
                    entry(7, buffer(true)),
                ],
            },
        );
        let resources = [
            &params,
            &packed_weights,
            &gradient,
            &history,
            &scratch,
            &activations,
            &output,
            &graph_buffer,
        ];
        let bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("network"),
                layout: &layout,
                entries: &resources
                    .iter()
                    .enumerate()
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            });
        let pipeline_layout = device.create_pipeline_layout(
            &wgpu::PipelineLayoutDescriptor {
                label: Some("network"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            },
        );
        let module = device.create_shader_module(
            wgpu::ShaderModuleDescriptor {
                label: Some("network"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(
                    shader_source(&packed, precision),
                )),
            },
        );
        let pipeline = |entry_point| {
            device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    // Every workgroup variable is written before it
                    // is read.
                    compilation_options:
                        wgpu::PipelineCompilationOptions {
                            zero_initialize_workgroup_memory: false,
                            ..Default::default()
                        },
                    cache: None,
                },
            )
        };
        let pipelines = STAGES.map(pipeline);

        Self {
            vertices: n,
            gradient,
            history,
            scratch,
            activations,
            output,
            graph: graph_buffer,
            _params: params,
            bind_group,
            pipelines,
            parts,
            tiles,
        }
    }

    /// Records one network call into a compute pass.
    pub fn record(&self, pass: &mut wgpu::ComputePass<'_>) {
        for stage in 0..STAGES.len() {
            self.record_stage(pass, stage);
        }
    }

    /// Records one of [`STAGES`].
    pub fn record_stage(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        stage: usize,
    ) {
        let counts = [
            self.parts,
            1,
            self.tiles,
            self.tiles,
            1,
            groups(self.vertices, 256),
        ];
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.pipelines[stage]);
        pass.dispatch_workgroups(counts[stage], 1, 1);
    }

    /// Clears the last gradient and update and restores the initial
    /// step scale.
    pub fn reset_history(&self, queue: &wgpu::Queue) {
        queue.write_buffer(
            &self.history,
            0,
            &vec![0u8; 2 * 16 * self.vertices],
        );
        let log_scale = INITIAL_SCALE.ln();
        queue.write_buffer(
            &self.scratch,
            16,
            bytemuck::cast_slice::<f32, u8>(&[
                log_scale, log_scale, log_scale, 0.0,
            ]),
        );
    }

    /// Byte offset of the update in [`Self::output`].
    pub fn update_offset(&self) -> u64 {
        (self.vertices * 16) as u64
    }
}

/// Packs `[x, y, z]` rows as vec4.
pub fn vec4s(values: &[[f32; 3]]) -> Vec<[f32; 4]> {
    values
        .iter()
        .map(|&[x, y, z]| [x, y, z, 0.0])
        .collect::<Vec<_>>()
}
