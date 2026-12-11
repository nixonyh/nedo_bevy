//! The NeDO time step on the GPU without contact.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::cloth::ClothModel;
use crate::gpu::groups;
use crate::gpu::network::{GpuNetwork, Precision};
use crate::graph::MeshGraph;
use crate::weights::Weights;

/// Largest number of element corners at one vertex.
pub const MAX_SLOTS: usize = 64;

/// Entry points of the solver shader.
const STAGES: [&str; 5] =
    ["prepare", "elements", "gather", "accept", "finish"];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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
    pad1: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Face {
    idx: [u32; 4],
    dm: [f32; 4],
    area: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Hinge {
    idx: [u32; 4],
    weight: [f32; 4],
}

/// Regions of [`GpuSolver::state`], each `n` vec4 long.
#[derive(Clone, Copy, Debug)]
pub enum Region {
    Positions = 0,
    Velocities = 1,
    Inertial = 2,
    Candidate = 3,
    PinTargets = 4,
    Vertex = 5,
}

/// Solver buffers and pipelines for one cloth.
pub struct GpuSolver {
    pub network: GpuNetwork,
    pub iterations: usize,
    pub vertices: usize,
    /// Positions, velocities, inertial target, candidate, pin
    /// targets and per-vertex data, see [`Region`].
    pub state: wgpu::Buffer,
    _params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipelines: [wgpu::ComputePipeline; 5],
    elements: usize,
}

impl GpuSolver {
    /// Uploads the cloth with its current positions and velocities.
    pub fn new(
        device: &wgpu::Device,
        weights: &Weights,
        cloth: &ClothModel,
        positions: &[[f32; 3]],
        velocities: &[[f32; 3]],
        iterations: usize,
    ) -> Self {
        let n = cloth.vertices();
        let graph = MeshGraph::from_edges(&cloth.edges, n);
        let network = GpuNetwork::new(
            device,
            weights,
            &graph,
            &cloth.pinned,
            Precision::Full,
            None,
        );
        let faces = cloth
            .faces
            .iter()
            .zip(&cloth.dm_inverse)
            .zip(&cloth.area)
            .map(|((&[i, j, k], dm), &area)| Face {
                idx: [i, j, k, 0],
                dm: dm.map(|v| v as f32),
                area: [area as f32, 0.0, 0.0, 0.0],
            })
            .collect::<Vec<_>>();
        let hinges = cloth
            .hinges
            .iter()
            .zip(&cloth.bending_weight)
            .map(|(&idx, &weight)| Hinge {
                idx,
                weight: [weight as f32, 0.0, 0.0, 0.0],
            })
            .collect::<Vec<_>>();
        let incidence = incidence(cloth);
        let vec4 = |p: &[f32; 3]| [p[0], p[1], p[2], 0.0];
        let mut state = Vec::<[f32; 4]>::with_capacity(6 * n);
        state.extend(positions.iter().map(vec4));
        state.extend(velocities.iter().map(vec4));
        state.extend(positions.iter().map(vec4));
        state.extend(positions.iter().map(vec4));
        state.extend(positions.iter().map(vec4));
        state.extend(cloth.mass.iter().zip(&cloth.pinned).map(
            |(&m, &pin)| {
                [m as f32, if pin { 1.0 } else { 0.0 }, 0.0, 0.0]
            },
        ));
        let material = &cloth.material;
        let params = Params {
            n: n as u32,
            faces: faces.len() as u32,
            hinges: hinges.len() as u32,
            pad: 0,
            dt: cloth.physics.dt as f32,
            gravity: cloth.physics.gravity as f32,
            mu: material.tri_ke as f32,
            bulk: material.bulk() as f32,
            slope: material.slope() as f32,
            pad1: [0.0; 3],
        };

        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let init = |label: &str, contents: &[u8], usage| {
            device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                },
            )
        };
        let params_buffer = init(
            "solver params",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let faces_buffer = init(
            "faces",
            bytemuck::cast_slice::<Face, u8>(&faces),
            storage,
        );
        let hinges_buffer = init(
            "hinges",
            bytemuck::cast_slice::<Hinge, u8>(&hinges),
            storage,
        );
        let contrib = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("element gradients"),
            size: (16 * (3 * faces.len() + 4 * hinges.len()).max(1))
                as u64,
            usage: storage,
            mapped_at_creation: false,
        });
        let incidence_buffer = init(
            "incidence",
            bytemuck::cast_slice::<u32, u8>(&incidence),
            storage,
        );
        let state_buffer = init(
            "solver state",
            bytemuck::cast_slice::<[f32; 4], u8>(&state),
            storage,
        );

        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let storage_entry = |binding, read_only| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let layout = device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("solver"),
                entries: &[
                    entry(
                        0,
                        wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                    ),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                    storage_entry(4, true),
                    storage_entry(5, false),
                    storage_entry(6, false),
                    storage_entry(7, false),
                    storage_entry(8, true),
                ],
            },
        );
        let resources = [
            &params_buffer,
            &faces_buffer,
            &hinges_buffer,
            &contrib,
            &incidence_buffer,
            &state_buffer,
            &network.gradient,
            &network.history,
            &network.output,
        ];
        let bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("solver"),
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
                label: Some("solver"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            },
        );
        let module = device.create_shader_module(
            wgpu::ShaderModuleDescriptor {
                label: Some("solver"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(
                    format!(
                        "{}\n{}",
                        include_str!("../shaders/solver.wgsl"),
                        include_str!("../shaders/elastic.wgsl")
                    ),
                )),
            },
        );
        let pipelines = STAGES.map(|entry_point| {
            device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });

        Self {
            network,
            iterations,
            vertices: n,
            state: state_buffer,
            _params: params_buffer,
            bind_group,
            pipelines,
            elements: faces.len().max(hinges.len()),
        }
    }

    /// Byte offset of a region of [`Self::state`].
    pub fn offset(&self, region: Region) -> u64 {
        (region as usize * self.vertices * 16) as u64
    }

    fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        stage: usize,
    ) {
        let count = if stage == 1 {
            groups(self.elements, 256)
        } else {
            groups(self.vertices, 256)
        };
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.pipelines[stage]);
        pass.dispatch_workgroups(count, 1, 1);
    }

    /// Records one solver iteration: gradient, network and accept.
    pub fn record_iteration(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.dispatch(pass, 1);
        self.dispatch(pass, 2);
        self.network.record(pass);
        self.dispatch(pass, 3);
    }

    /// Records one time step into a single compute pass.
    pub fn record_step(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.dispatch(pass, 0);
        for _ in 0..self.iterations {
            self.record_iteration(pass);
        }
        self.dispatch(pass, 4);
    }

    /// Records one time step and copies the candidate after the
    /// prediction and after every iteration into `capture`.
    pub fn record_step_captured(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        capture: &wgpu::Buffer,
    ) {
        let bytes = (self.vertices * 16) as u64;
        let copy = |encoder: &mut wgpu::CommandEncoder,
                    index: usize| {
            encoder.copy_buffer_to_buffer(
                &self.state,
                self.offset(Region::Candidate),
                capture,
                index as u64 * bytes,
                bytes,
            );
        };
        self.dispatch(
            &mut encoder.begin_compute_pass(&Default::default()),
            0,
        );
        copy(encoder, 0);
        for iteration in 0..self.iterations {
            self.record_iteration(
                &mut encoder.begin_compute_pass(&Default::default()),
            );
            copy(encoder, iteration + 1);
        }
        self.dispatch(
            &mut encoder.begin_compute_pass(&Default::default()),
            4,
        );
    }

    /// Records only the energy gradient of the current candidate.
    pub fn record_gradient(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.dispatch(pass, 1);
        self.dispatch(pass, 2);
    }
}

/// Slot offsets per vertex followed by the slots: `3f + corner` for
/// faces and `3F + 4h + corner` for hinges.
pub fn incidence(cloth: &ClothModel) -> Vec<u32> {
    let n = cloth.vertices();
    let mut rows = vec![Vec::<u32>::new(); n];
    for (f, face) in cloth.faces.iter().enumerate() {
        for (corner, &v) in face.iter().enumerate() {
            rows[v as usize].push((3 * f + corner) as u32);
        }
    }
    let base = 3 * cloth.faces.len();
    for (h, hinge) in cloth.hinges.iter().enumerate() {
        for (corner, &v) in hinge.iter().enumerate() {
            rows[v as usize].push((base + 4 * h + corner) as u32);
        }
    }
    let mut data = Vec::with_capacity(n + 1);
    let mut offset = 0u32;
    data.push(0);
    for row in &rows {
        assert!(
            row.len() <= MAX_SLOTS,
            "vertex has {} slots",
            row.len()
        );
        offset += row.len() as u32;
        data.push(offset);
    }
    data.extend(rows.into_iter().flatten());
    data
}
