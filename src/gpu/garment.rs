//! The NeDO garment step with body contact, cloth contact and Divide
//! and Truncate, recorded as one compute pass per step.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::body::Bvh;
use crate::cloth::ClothModel;
use crate::gpu::network::{GpuNetwork, Precision};
use crate::gpu::solver::incidence;
use crate::gpu::{GpuTimer, groups};
use crate::graph::MeshGraph;
use crate::weights::Weights;

/// Faces kept per vertex row.
pub const CAP_VT: u32 = 96;
/// Vertices kept per face row.
pub const CAP_FT: u32 = 64;
/// Edges kept per edge row.
pub const CAP_EE: u32 = 192;

const CELLS: usize = 262_144;
const BLOCKS: usize = 256;
const STATE_REGIONS: usize = 15;
/// Most steps of one [`GpuGarment::record_steps`].
pub const MAX_STEPS: usize = 32;
const FLAGS: usize = 16;
/// Deepest penetration of an open body that counts as contact. A
/// point on the far side of a hole reads as much deeper.
const MAX_DEPTH: f32 = 0.02;

/// Search slots of the indirect argument buffer.
const ARG_N: u64 = 0;
const ARG_GRID: u64 = 1;
const ARG_SCAN: u64 = 2;
const ARG_CELLS: u64 = 3;
const ARG_F: u64 = 4;
const ARG_E: u64 = 5;
const ARG_ONE: u64 = 6;

/// A [`GarmentConfig::body_min_gap`] that no contact reaches.
const UNLIMITED_GAP: f32 = -1.0e8;

/// Flags read back for reporting, see garment.wgsl.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub overflow_vt: u32,
    pub overflow_ft: u32,
    pub overflow_ee: u32,
    pub searches: u32,
    pub truncated: u32,
    pub uncertain_signs: u32,
}

/// Contact and solver settings of a garment scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GarmentConfig {
    pub iterations: usize,
    pub body_radius: f32,
    pub body_stiffness: f32,
    pub body_friction: f32,
    /// Zero turns cloth contact off.
    pub cloth_radius: f32,
    pub cloth_stiffness: f32,
    pub cloth_friction: f32,
    pub friction_eps: f32,
    pub query_radius: f32,
    pub edge_epsilon: f32,
    pub dat_gamma: f32,
    /// Take the inside/outside sign of a body contact from the
    /// closest face normal instead of a parity ray, for a body that
    /// is not closed.
    pub body_sign_by_normal: bool,
    pub precision: Precision,
    /// Gap below which the body pushes no harder. The force on cloth
    /// pinched between two parts of a body has no bound otherwise,
    /// and drowns every other one.
    pub body_min_gap: f32,
    /// Gap the body is kept at however fast it moves, in metres.
    /// Zero leaves that to its stiffness, as upstream.
    pub body_hard_gap: f32,
}

impl GarmentConfig {
    /// Upstream `examples/configs/jump.yaml` over `config.yaml`.
    pub fn jump() -> Self {
        Self {
            iterations: 5,
            body_radius: 0.008,
            body_stiffness: 2000.0,
            body_friction: 0.3,
            cloth_radius: 0.002,
            cloth_stiffness: 1000.0,
            cloth_friction: 0.5,
            friction_eps: 0.01,
            query_radius: 0.01,
            edge_epsilon: 1e-5,
            dat_gamma: 0.85,
            body_sign_by_normal: false,
            precision: Precision::Full,
            body_min_gap: UNLIMITED_GAP,
            body_hard_gap: 0.0,
        }
    }

    /// Upstream `examples/configs/ballet.yaml` over `config.yaml`.
    pub fn ballet() -> Self {
        Self {
            body_radius: 0.004,
            body_stiffness: 1000.0,
            body_friction: 0.8,
            cloth_friction: 0.8,
            query_radius: 0.007,
            ..Self::two_layers()
        }
    }

    /// Upstream `examples/configs/sphere.yaml` over `config.yaml`,
    /// which uses 15 iterations.
    pub fn sphere(iterations: usize) -> Self {
        Self {
            iterations,
            body_radius: 0.002,
            body_stiffness: 1000.0,
            body_friction: 0.6,
            cloth_radius: 0.002,
            cloth_stiffness: 1000.0,
            cloth_friction: 0.6,
            friction_eps: 0.01,
            query_radius: 0.02,
            edge_epsilon: 1e-5,
            dat_gamma: 0.85,
            body_sign_by_normal: false,
            precision: Precision::Full,
            body_min_gap: UNLIMITED_GAP,
            body_hard_gap: 0.0,
        }
    }

    /// Upstream `examples/configs/two-layers.yaml` over
    /// `config.yaml`.
    pub fn two_layers() -> Self {
        Self {
            iterations: 5,
            body_radius: 0.005,
            body_stiffness: 2000.0,
            body_friction: 0.7,
            cloth_radius: 0.002,
            cloth_stiffness: 1000.0,
            cloth_friction: 0.8,
            friction_eps: 0.01,
            query_radius: 0.008,
            edge_epsilon: 1e-5,
            dat_gamma: 0.85,
            body_sign_by_normal: false,
            precision: Precision::Full,
            body_min_gap: UNLIMITED_GAP,
            body_hard_gap: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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
    sign_by_normal: f32,
    max_depth: f32,
    sphere_base: u32,
    topo_edges: u32,
    topo_elements: u32,
    topo_faces: u32,
    topo_edge_list: u32,
    body_min_gap: f32,
    hard_gap: f32,
    pad: [f32; 2],
}

/// Body frames and blend weights of one step.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Step {
    pub current: u32,
    pub next: u32,
    pub current_weight: f32,
    pub next_weight: f32,
}

impl Step {
    /// Frames around `time` and `time + dt`, as upstream
    /// `Scene.body_at`.
    pub fn at(times: &[f64], time: f64, dt: f64) -> Self {
        let (current, current_weight) = blend(times, time);
        let (next, next_weight) = blend(times, time + dt);
        Self {
            current,
            next,
            current_weight,
            next_weight,
        }
    }
}

fn blend(times: &[f64], time: f64) -> (u32, f32) {
    let t = times[0] + time;
    let index = times.partition_point(|&s| s <= t).saturating_sub(1);
    let index = index.min(times.len() - 2);
    let span = times[index + 1] - times[index];
    let weight = if span <= 0.0 {
        0.0
    } else {
        ((t - times[index]) / span).clamp(0.0, 1.0)
    };
    (index as u32, weight as f32)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Level {
    start: u32,
    end: u32,
    pad: [u32; 62],
}

/// Entry points of garment.wgsl and elastic.wgsl.
const STAGES: [&str; 31] = [
    "body_interp",
    "body_query",
    "predict",
    "propose",
    "accept_predict",
    "accept",
    "finish",
    "dat_bounds",
    "dat_vt",
    "dat_ee",
    "dat_apply",
    "arm",
    "request_search",
    "snapshot",
    "grid_extent",
    "grid_keys",
    "scan_blocks",
    "scan_sums",
    "scan_add",
    "grid_scatter",
    "grid_sort",
    "query_vt",
    "query_ft",
    "query_ee",
    "elements",
    "gather",
    "bvh_refit",
    "pick_reset",
    "pick",
    "pick_finish",
    "normals",
];

fn stage(name: &str) -> usize {
    STAGES
        .iter()
        .position(|&s| s == name)
        .unwrap_or_else(|| panic!("no stage {name}"))
}

/// Mouse ray for picking and dragging a vertex, see garment.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Interaction {
    pub origin: [f32; 4],
    /// Unit direction in xyz, spring stiffness in w.
    pub direction: [f32; 4],
    /// x: pick this frame, y: dragging.
    pub flags: [u32; 4],
}

/// Inputs of a garment scene.
pub struct GarmentInputs<'a> {
    pub cloth: &'a ClothModel,
    pub positions: &'a [[f32; 3]],
    pub velocities: &'a [[f32; 3]],
    /// Recorded body vertices per frame.
    pub body_frames: &'a [Vec<[f32; 3]>],
    pub body_triangles: &'a [[u32; 3]],
    /// Number of collider spheres, placed by
    /// [`GpuGarment::set_spheres`].
    pub spheres: usize,
    /// Spring stiffness in N/m of every vertex towards its pin
    /// target. Empty for none.
    pub soft_pins: &'a [f32],
    pub config: GarmentConfig,
    /// The body positions come from [`GpuGarment::set_body`] instead
    /// of `body_frames`, which then only gives the rest pose.
    pub external_body: bool,
}

/// Buffers and pipelines of the garment step.
pub struct GpuGarment {
    pub network: GpuNetwork,
    pub vertices: usize,
    pub config: GarmentConfig,
    /// Positions, velocities and the other per-vertex regions.
    pub state: wgpu::Buffer,
    /// Current and next body vertices.
    pub body: wgpu::Buffer,
    pub atomics: wgpu::Buffer,
    pub pairs: wgpu::Buffer,
    frames: wgpu::Buffer,
    /// Byte offset of the spheres in `frames`.
    sphere_offset: u64,
    spheres: usize,
    params: Params,
    params_buffer: wgpu::Buffer,
    step: wgpu::Buffer,
    /// The steps of one submission, copied to `step` in turn.
    steps: wgpu::Buffer,
    interaction: wgpu::Buffer,
    indirect: wgpu::Buffer,
    /// The buffers of each pass in [`STAGES`].
    groups: Vec<wgpu::BindGroup>,
    level_group: wgpu::BindGroup,
    arm_group: wgpu::BindGroup,
    pipelines: Vec<wgpu::ComputePipeline>,
    faces: usize,
    edges: usize,
    elements: usize,
    body_vertices: usize,
    external_body: bool,
    /// Node count of every BVH level.
    levels: Vec<u32>,
}

impl GpuGarment {
    /// Uploads the scene and builds the pipelines.
    pub fn new(
        device: &wgpu::Device,
        weights: &Weights,
        inputs: GarmentInputs<'_>,
    ) -> Self {
        let cloth = inputs.cloth;
        let config = inputs.config;
        let n = cloth.vertices();
        let faces_n = cloth.faces.len();
        let edges_n = cloth.edges.len();
        let hinges_n = cloth.hinges.len();
        let graph = MeshGraph::from_edges(&cloth.edges, n);
        let network = GpuNetwork::new(
            device,
            weights,
            &graph,
            &cloth.pinned,
            config.precision,
            Some(0.5 * config.dat_gamma * config.query_radius),
        );

        let bvh =
            Bvh::build(&inputs.body_frames[0], inputs.body_triangles);
        let nodes_n = bvh.nodes.len();
        let body_vertices = inputs.body_frames[0].len();

        // Static topology.
        let mut topo =
            cloth.edges.iter().flatten().copied().collect::<Vec<_>>();
        let topo_elements = topo.len() as u32;
        topo.extend(incidence(cloth));
        let topo_faces = topo.len() as u32;
        topo.extend(csr(
            n,
            cloth.faces.iter().enumerate().flat_map(|(f, face)| {
                face.iter().enumerate().map(move |(corner, &v)| {
                    (v, ((f as u32) << 2) | corner as u32)
                })
            }),
        ));
        let topo_edge_list = topo.len() as u32;
        topo.extend(csr(
            n,
            cloth.edges.iter().enumerate().flat_map(|(e, edge)| {
                edge.iter().enumerate().map(move |(end, &v)| {
                    (v, ((e as u32) << 1) | end as u32)
                })
            }),
        ));

        let face_data = cloth
            .faces
            .iter()
            .zip(&cloth.dm_inverse)
            .zip(&cloth.area)
            .flat_map(|((&[i, j, k], dm), &area)| {
                let dm = dm.map(|v| v as f32);
                [
                    i.to_le_bytes(),
                    j.to_le_bytes(),
                    k.to_le_bytes(),
                    0u32.to_le_bytes(),
                    dm[0].to_le_bytes(),
                    dm[1].to_le_bytes(),
                    dm[2].to_le_bytes(),
                    dm[3].to_le_bytes(),
                    (area as f32).to_le_bytes(),
                    0f32.to_le_bytes(),
                    0f32.to_le_bytes(),
                    0f32.to_le_bytes(),
                ]
            })
            .flatten()
            .collect::<Vec<u8>>();
        let hinge_data = cloth
            .hinges
            .iter()
            .zip(&cloth.bending_weight)
            .flat_map(|(idx, &w)| {
                [
                    idx[0].to_le_bytes(),
                    idx[1].to_le_bytes(),
                    idx[2].to_le_bytes(),
                    idx[3].to_le_bytes(),
                    (w as f32).to_le_bytes(),
                    0f32.to_le_bytes(),
                    0f32.to_le_bytes(),
                    0f32.to_le_bytes(),
                ]
            })
            .flatten()
            .collect::<Vec<u8>>();

        let vec4 = |p: &[f32; 3]| [p[0], p[1], p[2], 0.0];
        let mut state = vec![[0.0f32; 4]; STATE_REGIONS * n];
        for (v, p) in inputs.positions.iter().enumerate() {
            state[v] = vec4(p);
            state[3 * n + v] = vec4(p);
            state[4 * n + v] = vec4(p);
            state[12 * n + v] = vec4(p);
            state[13 * n + v] = vec4(p);
        }
        for (v, p) in inputs.velocities.iter().enumerate() {
            state[n + v] = vec4(p);
        }
        state[10 * n..11 * n]
            .copy_from_slice(&vertex_rows(cloth, inputs.soft_pins));

        let mut body_topo = inputs
            .body_triangles
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        body_topo.extend(&bvh.order);
        for node in &bvh.nodes {
            body_topo.extend([
                node.left as u32,
                node.right as u32,
                node.start,
                node.count,
            ]);
        }
        let mut frames = inputs
            .body_frames
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect::<Vec<f32>>();
        let sphere_offset = (4 * frames.len()) as u64;
        frames.resize(frames.len() + 8 * inputs.spheres, 0.0);

        let prims = faces_n + n + edges_n;
        let ints_len = 3 * (CELLS + 1) + 2 * prims + 3 * BLOCKS + n;
        let mut ints = vec![0u32; ints_len];
        ints[ints_len - n..].fill(u32::MAX);
        let pairs_len = n
            + n * CAP_VT as usize
            + faces_n
            + faces_n * CAP_FT as usize
            + edges_n
            + edges_n * CAP_EE as usize;

        let material = &cloth.material;
        let params = Params {
            n: n as u32,
            faces: faces_n as u32,
            hinges: hinges_n as u32,
            edges: edges_n as u32,
            body_vertices: body_vertices as u32,
            body_faces: inputs.body_triangles.len() as u32,
            nodes: nodes_n as u32,
            spheres: inputs.spheres as u32,
            dt: cloth.physics.dt as f32,
            gravity: cloth.physics.gravity as f32,
            mu: material.tri_ke as f32,
            bulk: material.bulk() as f32,
            slope: material.slope() as f32,
            body_radius: config.body_radius,
            body_stiffness: config.body_stiffness,
            body_friction: config.body_friction,
            cloth_radius: config.cloth_radius,
            cloth_stiffness: config.cloth_stiffness,
            cloth_friction: config.cloth_friction,
            friction_epsilon: config.friction_eps
                * cloth.physics.dt as f32,
            query_radius: config.query_radius,
            edge_epsilon: config.edge_epsilon,
            dat_gamma: config.dat_gamma,
            dat_radius: config.dat_gamma * config.query_radius * 0.5,
            cull_radius: 0.05f32
                .max(config.body_radius + config.query_radius),
            sign_by_normal: f32::from(u8::from(
                config.body_sign_by_normal,
            )),
            max_depth: MAX_DEPTH,
            sphere_base: (3
                * body_vertices
                * inputs.body_frames.len())
                as u32,
            topo_edges: 0,
            topo_elements,
            topo_faces,
            topo_edge_list,
            body_min_gap: config.body_min_gap,
            hard_gap: config.body_hard_gap,
            pad: [0.0; 2],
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
        let zeros = |label: &str, bytes: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let params_buffer = init(
            "garment params",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST,
        );
        let step_buffer = zeros(
            "garment step",
            16,
            wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST,
        );
        let steps_buffer = zeros(
            "garment steps",
            16 * MAX_STEPS,
            wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let interaction_buffer = zeros(
            "garment interaction",
            48,
            wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST,
        );
        let faces_buffer = init("garment faces", &face_data, storage);
        let hinges_buffer =
            init("garment hinges", &hinge_data, storage);
        let contrib = zeros(
            "garment element gradients",
            16 * (3 * faces_n + 4 * hinges_n),
            storage,
        );
        let topo_buffer = init(
            "garment topology",
            bytemuck::cast_slice::<u32, u8>(&topo),
            storage,
        );
        let state_buffer = init(
            "garment state",
            bytemuck::cast_slice::<[f32; 4], u8>(&state),
            storage,
        );
        let frames_buffer = init(
            "body frames",
            bytemuck::cast_slice::<f32, u8>(&frames),
            storage,
        );
        let body_buffer =
            zeros("body", 16 * 2 * body_vertices, storage);
        let body_topo_buffer = init(
            "body topology",
            bytemuck::cast_slice::<u32, u8>(&body_topo),
            storage,
        );
        let bounds = zeros(
            "bounds",
            16 * 2 * (nodes_n + n + faces_n + edges_n),
            storage,
        );
        let atomics =
            zeros("atomics", 4 * (3 * CELLS + n + FLAGS), storage);
        let ints_buffer = init(
            "ints",
            bytemuck::cast_slice::<u32, u8>(&ints),
            storage,
        );
        let pairs = zeros("pairs", 4 * pairs_len, storage);
        let indirect = zeros(
            "indirect",
            4 * 3 * 8,
            storage | wgpu::BufferUsages::INDIRECT,
        );

        let levels = bvh
            .levels
            .iter()
            .map(|&(start, end)| Level {
                start,
                end,
                pad: [0; 62],
            })
            .collect::<Vec<_>>();
        let levels_buffer = init(
            "bvh levels",
            bytemuck::cast_slice::<Level, u8>(&levels),
            wgpu::BufferUsages::UNIFORM,
        );

        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let buffer = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let read_only = [
            false, false, true, true, false, true, false, false,
            false, true, true, false, true, false, false, false,
            false, false,
        ];
        let entries = (0..18u32)
            .map(|b| {
                if b < 2 || b == 17 {
                    entry(b, uniform)
                } else {
                    entry(b, buffer(read_only[b as usize]))
                }
            })
            .collect::<Vec<_>>();
        let level_layout = device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("bvh level"),
                entries: &[entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(8),
                    },
                )],
            },
        );
        let resources = [
            &params_buffer,
            &step_buffer,
            &faces_buffer,
            &hinges_buffer,
            &contrib,
            &topo_buffer,
            &state_buffer,
            &network.gradient,
            &network.history,
            &network.output,
            &frames_buffer,
            &body_buffer,
            &body_topo_buffer,
            &bounds,
            &atomics,
            &ints_buffer,
            &pairs,
            &interaction_buffer,
        ];
        let level_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bvh level"),
                layout: &level_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(
                        wgpu::BufferBinding {
                            buffer: &levels_buffer,
                            offset: 0,
                            size: wgpu::BufferSize::new(8),
                        },
                    ),
                }],
            });
        let arm_layout = device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("search arguments"),
                entries: &[entry(1, buffer(false))],
            },
        );
        let arm_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("search arguments"),
                layout: &arm_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 1,
                    resource: indirect.as_entire_binding(),
                }],
            });
        let source = format!(
            "const CAP_VT: u32 = {CAP_VT}u;\nconst CAP_FT: u32 = \
             {CAP_FT}u;\nconst CAP_EE: u32 = {CAP_EE}u;\n{}\n{}",
            include_str!("../shaders/garment.wgsl"),
            include_str!("../shaders/elastic.wgsl")
        );
        let module = device.create_shader_module(
            wgpu::ShaderModuleDescriptor {
                label: Some("garment"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(
                    &source,
                )),
            },
        );
        // Each pass binds only the buffers it uses, as browsers allow
        // a shader only 10 storage buffers.
        let used = used_bindings(&source);
        let mut groups = Vec::new();
        let pipelines = STAGES
            .iter()
            .map(|&entry_point| {
                let bindings = &used[entry_point];
                let layout = device.create_bind_group_layout(
                    &wgpu::BindGroupLayoutDescriptor {
                        label: Some(entry_point),
                        entries: &entries
                            .iter()
                            .filter(|e| bindings.contains(&e.binding))
                            .copied()
                            .collect::<Vec<_>>(),
                    },
                );
                groups.push(
                    device.create_bind_group(
                        &wgpu::BindGroupDescriptor {
                            label: Some(entry_point),
                            layout: &layout,
                            entries: &bindings
                                .iter()
                                .map(|&b| wgpu::BindGroupEntry {
                                    binding: b,
                                    resource: resources[b as usize]
                                        .as_entire_binding(),
                                })
                                .collect::<Vec<_>>(),
                        },
                    ),
                );
                let second = match entry_point {
                    "bvh_refit" => Some(&level_layout),
                    "arm" => Some(&arm_layout),
                    _ => None,
                };
                let layout = device.create_pipeline_layout(
                    &wgpu::PipelineLayoutDescriptor {
                        label: Some(entry_point),
                        bind_group_layouts: &[Some(&layout), second],
                        immediate_size: 0,
                    },
                );
                device.create_compute_pipeline(
                    &wgpu::ComputePipelineDescriptor {
                        label: Some(entry_point),
                        layout: Some(&layout),
                        module: &module,
                        entry_point: Some(entry_point),
                        // Every workgroup variable is written before
                        // it is read.
                        compilation_options:
                            wgpu::PipelineCompilationOptions {
                                zero_initialize_workgroup_memory:
                                    false,
                                ..Default::default()
                            },
                        cache: None,
                    },
                )
            })
            .collect::<Vec<_>>();
        drop(levels_buffer);

        Self {
            network,
            vertices: n,
            config,
            state: state_buffer,
            body: body_buffer,
            atomics,
            pairs,
            frames: frames_buffer,
            sphere_offset,
            spheres: inputs.spheres,
            params,
            params_buffer,
            step: step_buffer,
            steps: steps_buffer,
            interaction: interaction_buffer,
            indirect,
            groups,
            level_group,
            arm_group,
            pipelines,
            faces: faces_n,
            edges: edges_n,
            elements: faces_n.max(hinges_n),
            body_vertices,
            external_body: inputs.external_body,
            levels: bvh
                .levels
                .iter()
                .map(|&(start, end)| end - start)
                .collect::<Vec<_>>(),
        }
    }

    /// Changes how far the body keeps the cloth: where it starts to
    /// push, and the gaps of [`GarmentConfig::body_min_gap`] and
    /// [`GarmentConfig::body_hard_gap`].
    pub fn set_body_gaps(
        &mut self,
        queue: &wgpu::Queue,
        radius: f32,
        min_gap: f32,
        hard_gap: f32,
    ) {
        self.config.body_radius = radius;
        self.config.body_min_gap = min_gap;
        self.config.body_hard_gap = hard_gap;
        self.params.body_radius = radius;
        self.params.body_min_gap = min_gap;
        self.params.hard_gap = hard_gap;
        queue.write_buffer(
            &self.params_buffer,
            0,
            bytemuck::bytes_of(&self.params),
        );
    }

    /// Writes the mouse ray of the next frame.
    pub fn set_interaction(
        &self,
        queue: &wgpu::Queue,
        interaction: Interaction,
    ) {
        queue.write_buffer(
            &self.interaction,
            0,
            bytemuck::bytes_of(&interaction),
        );
    }

    /// Records picking the vertex nearest the mouse ray at the
    /// positions.
    pub fn record_pick(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.dispatch(pass, "pick_reset", 1, 1);
        self.per_vertex(pass, "pick", 256);
        self.dispatch(pass, "pick_finish", 1, 1);
    }

    /// Writes the body positions at the start and end of the next
    /// step, for a garment made with `external_body`.
    pub fn set_body(
        &self,
        queue: &wgpu::Queue,
        current: &[[f32; 3]],
        next: &[[f32; 3]],
    ) {
        let rows = current
            .iter()
            .chain(next)
            .map(|p| [p[0], p[1], p[2], 0.0])
            .collect::<Vec<_>>();
        queue.write_buffer(
            &self.body,
            0,
            bytemuck::cast_slice::<[f32; 4], u8>(&rows),
        );
    }

    /// Writes the targets of the pinned vertices for the next step.
    pub fn set_pin_targets(
        &self,
        queue: &wgpu::Queue,
        targets: &[[f32; 3]],
    ) {
        self.set_pin_keyframes(queue, targets, targets);
    }

    /// Writes the targets of the pinned vertices at the start and the
    /// end of a keyframe. A step goes to [`Step::next_weight`] of the
    /// way between them.
    pub fn set_pin_keyframes(
        &self,
        queue: &wgpu::Queue,
        from: &[[f32; 3]],
        to: &[[f32; 3]],
    ) {
        assert_eq!(from.len(), self.vertices);
        assert_eq!(to.len(), self.vertices);
        let rows = from
            .iter()
            .chain(to)
            .map(|p| [p[0], p[1], p[2], 0.0])
            .collect::<Vec<_>>();
        queue.write_buffer(
            &self.state,
            self.region(12),
            bytemuck::cast_slice::<[f32; 4], u8>(&rows),
        );
    }

    /// Writes the body at the start and the end of a keyframe, for a
    /// garment made with two body frames. A step blends between them
    /// by its [`Step`] weights.
    pub fn set_body_keyframes(
        &self,
        queue: &wgpu::Queue,
        from: &[[f32; 3]],
        to: &[[f32; 3]],
    ) {
        assert_eq!(from.len(), self.body_vertices);
        assert_eq!(to.len(), self.body_vertices);
        for (frame, points) in [from, to].into_iter().enumerate() {
            let bytes = bytemuck::cast_slice::<[f32; 3], u8>(points);
            let offset = (frame * bytes.len()) as u64;
            queue.write_buffer(&self.frames, offset, bytes);
        }
    }

    /// Writes the collider spheres, as center and radius, at the
    /// start and the end of a keyframe.
    pub fn set_spheres(
        &self,
        queue: &wgpu::Queue,
        from: &[[f32; 4]],
        to: &[[f32; 4]],
    ) {
        assert_eq!(from.len(), self.spheres);
        assert_eq!(to.len(), self.spheres);
        for (frame, spheres) in [from, to].into_iter().enumerate() {
            let bytes = bytemuck::cast_slice::<[f32; 4], u8>(spheres);
            let offset = (frame * bytes.len()) as u64;
            queue.write_buffer(
                &self.frames,
                self.sphere_offset + offset,
                bytes,
            );
        }
    }

    /// Writes the spring stiffness in N/m of every vertex towards its
    /// pin target.
    pub fn set_soft_pins(
        &self,
        queue: &wgpu::Queue,
        cloth: &ClothModel,
        stiffness: &[f32],
    ) {
        let rows = vertex_rows(cloth, stiffness);
        queue.write_buffer(
            &self.state,
            self.region(10),
            bytemuck::cast_slice::<[f32; 4], u8>(&rows),
        );
    }

    /// Puts the cloth at rest at `positions`. The next step is a
    /// first step.
    pub fn reset(&self, queue: &wgpu::Queue, positions: &[[f32; 3]]) {
        assert_eq!(positions.len(), self.vertices);
        let rows = positions
            .iter()
            .map(|p| [p[0], p[1], p[2], 0.0])
            .collect::<Vec<_>>();
        let bytes = bytemuck::cast_slice::<[f32; 4], u8>(&rows);
        for region in [0, 3, 4, 12, 13] {
            queue.write_buffer(
                &self.state,
                self.region(region),
                bytes,
            );
        }
        queue.write_buffer(
            &self.state,
            self.region(1),
            &vec![0u8; bytes.len()],
        );
        self.network.reset_history(queue);
    }

    /// Writes the body frames of the next step.
    pub fn set_step(&self, queue: &wgpu::Queue, step: Step) {
        queue.write_buffer(&self.step, 0, bytemuck::bytes_of(&step));
    }

    fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        name: &str,
        x: u32,
        y: u32,
    ) {
        pass.set_bind_group(0, &self.groups[stage(name)], &[]);
        pass.set_pipeline(&self.pipelines[stage(name)]);
        pass.dispatch_workgroups(x, y, 1);
    }

    fn indirect(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        name: &str,
        slot: u64,
    ) {
        pass.set_bind_group(0, &self.groups[stage(name)], &[]);
        pass.set_pipeline(&self.pipelines[stage(name)]);
        pass.dispatch_workgroups_indirect(&self.indirect, 12 * slot);
    }

    fn per_vertex(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        name: &str,
        size: usize,
    ) {
        self.dispatch(pass, name, groups(self.vertices, size), 1);
    }

    /// Whether the cloth touches itself.
    fn cloth_contact(&self) -> bool {
        self.config.cloth_radius > 0.0
    }

    /// Pair search at the candidate if the refresh flag is set.
    fn record_search(&self, pass: &mut wgpu::ComputePass<'_>) {
        if !self.cloth_contact() {
            return;
        }
        pass.set_bind_group(0, &self.groups[stage("arm")], &[]);
        pass.set_bind_group(1, &self.arm_group, &[]);
        pass.set_pipeline(&self.pipelines[stage("arm")]);
        pass.dispatch_workgroups(1, 1, 1);
        self.indirect(pass, "snapshot", ARG_N);
        self.indirect(pass, "grid_extent", ARG_GRID);
        self.indirect(pass, "grid_keys", ARG_GRID);
        self.indirect(pass, "scan_blocks", ARG_SCAN);
        self.indirect(pass, "scan_sums", ARG_ONE);
        self.indirect(pass, "scan_add", ARG_SCAN);
        self.indirect(pass, "grid_scatter", ARG_GRID);
        self.indirect(pass, "grid_sort", ARG_CELLS);
        self.indirect(pass, "query_vt", ARG_N);
        self.indirect(pass, "query_ft", ARG_F);
        self.indirect(pass, "query_ee", ARG_E);
    }

    /// Search passes after `arm`, in order.
    pub const SEARCH_PASSES: [&'static str; 11] = [
        "snapshot",
        "grid_extent",
        "grid_keys",
        "scan_blocks",
        "scan_sums",
        "scan_add",
        "grid_scatter",
        "grid_sort",
        "query_vt",
        "query_ft",
        "query_ee",
    ];

    /// Records a forced search with each pass in its own timed pass.
    pub fn record_profiled_search(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timer: &GpuTimer,
    ) {
        let mut index = 0;
        timed(encoder, timer, &mut index, |pass| {
            self.dispatch(pass, "request_search", 1, 1);
            pass.set_bind_group(0, &self.groups[stage("arm")], &[]);
            pass.set_bind_group(1, &self.arm_group, &[]);
            pass.set_pipeline(&self.pipelines[stage("arm")]);
            pass.dispatch_workgroups(1, 1, 1);
        });
        let slots = [
            ARG_N, ARG_GRID, ARG_GRID, ARG_SCAN, ARG_ONE, ARG_SCAN,
            ARG_GRID, ARG_CELLS, ARG_N, ARG_F, ARG_E,
        ];
        for (name, slot) in Self::SEARCH_PASSES.iter().zip(slots) {
            timed(encoder, timer, &mut index, |pass| {
                self.indirect(pass, name, slot)
            });
        }
    }

    fn record_dat(&self, pass: &mut wgpu::ComputePass<'_>) {
        if !self.cloth_contact() {
            self.per_vertex(pass, "dat_apply", 256);
            return;
        }
        self.dispatch(
            pass,
            "dat_bounds",
            groups(self.faces.max(self.edges), 256),
            1,
        );
        self.per_vertex(pass, "dat_vt", 64);
        self.dispatch(pass, "dat_ee", groups(self.edges, 64), 1);
        self.per_vertex(pass, "dat_apply", 256);
    }

    /// Records a pair search at the candidate.
    pub fn record_search_now(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
    ) {
        self.dispatch(pass, "request_search", 1, 1);
        self.record_search(pass);
    }

    /// Records the body update and the contact planes at the
    /// positions.
    pub fn record_body(&self, pass: &mut wgpu::ComputePass<'_>) {
        if !self.external_body {
            self.dispatch(
                pass,
                "body_interp",
                groups(self.body_vertices, 256),
                1,
            );
        }
        for (level, &count) in self.levels.iter().enumerate().rev() {
            pass.set_bind_group(
                0,
                &self.groups[stage("bvh_refit")],
                &[],
            );
            pass.set_bind_group(
                1,
                &self.level_group,
                &[(level * 256) as u32],
            );
            pass.set_pipeline(&self.pipelines[stage("bvh_refit")]);
            pass.dispatch_workgroups(
                groups(count as usize, 64),
                1,
                1,
            );
        }
        self.per_vertex(pass, "body_query", 64);
    }

    /// Records the gradient of the candidate into the network input.
    pub fn record_gradient(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.dispatch(
            pass,
            "elements",
            groups(self.elements, 256),
            1,
        );
        self.per_vertex(pass, "gather", 64);
    }

    /// Byte offset of a state region, see garment.wgsl.
    pub fn region(&self, index: usize) -> u64 {
        (index * self.vertices * 16) as u64
    }

    /// Records one time step. The first step also searches at the
    /// initial positions.
    pub fn record_step(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        first_step: bool,
    ) {
        if first_step {
            self.dispatch(pass, "request_search", 1, 1);
            self.record_search(pass);
        }
        self.record_body(pass);
        self.per_vertex(pass, "predict", 256);
        self.record_dat(pass);
        self.per_vertex(pass, "accept_predict", 256);
        self.record_search(pass);
        for _ in 0..self.config.iterations {
            self.dispatch(
                pass,
                "elements",
                groups(self.elements, 256),
                1,
            );
            self.per_vertex(pass, "gather", 64);
            self.network.record(pass);
            self.per_vertex(pass, "propose", 256);
            self.record_dat(pass);
            self.per_vertex(pass, "accept", 256);
            self.record_search(pass);
        }
        self.per_vertex(pass, "finish", 256);
    }

    /// Records several time steps for one submission, then the vertex
    /// normals.
    pub fn record_steps(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        steps: &[Step],
        first_step: bool,
    ) {
        assert!(steps.len() <= MAX_STEPS);
        queue.write_buffer(
            &self.steps,
            0,
            bytemuck::cast_slice::<Step, u8>(steps),
        );
        for k in 0..steps.len() {
            let size = std::mem::size_of::<Step>() as u64;
            encoder.copy_buffer_to_buffer(
                &self.steps,
                k as u64 * size,
                &self.step,
                0,
                size,
            );
            self.record_step(
                &mut encoder.begin_compute_pass(&Default::default()),
                first_step && k == 0,
            );
        }
        self.record_normals(
            &mut encoder.begin_compute_pass(&Default::default()),
        );
    }

    /// Records the vertex normals at the positions.
    pub fn record_normals(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.per_vertex(pass, "normals", 64);
    }

    /// Index in [`Self::state`] of the first vertex normal.
    pub fn normals_start(&self) -> usize {
        14 * self.vertices
    }

    /// Phases of [`Self::record_profiled_step`], in timer order.
    pub const PHASES: [&'static str; 6] = [
        "body",
        "predict and DAT",
        "gradient",
        "network",
        "DAT",
        "pair search",
    ];

    /// Records one step with each phase in its own timed pass. Timer
    /// pass `i` belongs to phase [`Self::profile_phase`]`(i)`.
    pub fn record_profiled_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timer: &GpuTimer,
    ) {
        let mut index = 0;
        timed(encoder, timer, &mut index, |pass| {
            self.record_body(pass)
        });
        timed(encoder, timer, &mut index, |pass| {
            self.per_vertex(pass, "predict", 256);
            self.record_dat(pass);
            self.per_vertex(pass, "accept_predict", 256);
        });
        timed(encoder, timer, &mut index, |pass| {
            self.record_search(pass)
        });
        for _ in 0..self.config.iterations {
            timed(encoder, timer, &mut index, |pass| {
                self.record_gradient(pass)
            });
            timed(encoder, timer, &mut index, |pass| {
                self.network.record(pass)
            });
            timed(encoder, timer, &mut index, |pass| {
                self.per_vertex(pass, "propose", 256);
                self.record_dat(pass);
                self.per_vertex(pass, "accept", 256);
            });
            timed(encoder, timer, &mut index, |pass| {
                self.record_search(pass)
            });
        }
        timed(encoder, timer, &mut index, |pass| {
            self.per_vertex(pass, "finish", 256)
        });
    }

    /// Number of timer passes of [`Self::record_profiled_step`].
    pub fn profile_passes(&self) -> u32 {
        (4 + 4 * self.config.iterations) as u32
    }

    /// Phase index of timer pass `i`, or `None` for the finish pass.
    pub fn profile_phase(&self, i: usize) -> Option<usize> {
        match i {
            0 => Some(0),
            1 => Some(1),
            2 => Some(5),
            _ if i < 3 + 4 * self.config.iterations => {
                Some([2, 3, 4, 5][(i - 3) % 4])
            }
            _ => None,
        }
    }

    /// Records one step in a timed pass.
    pub fn record_timed_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timer: &GpuTimer,
        first_step: bool,
    ) {
        let mut pass = encoder.begin_compute_pass(
            &wgpu::ComputePassDescriptor {
                label: Some("garment step"),
                timestamp_writes: Some(timer.writes(0)),
            },
        );
        self.record_step(&mut pass, first_step);
    }

    /// Offset in floats of the flags in [`Self::atomics`].
    pub fn flag_offset(&self) -> usize {
        3 * CELLS + self.vertices
    }

    /// Converts the raw flags into counters.
    pub fn counters(flags: &[u32]) -> Counters {
        Counters {
            overflow_vt: flags[1],
            overflow_ft: flags[2],
            overflow_ee: flags[3],
            searches: flags[6],
            truncated: flags[7],
            uncertain_signs: flags[8],
        }
    }

    /// Byte offsets of the row counts in [`Self::pairs`]: vertex,
    /// face and edge rows.
    pub fn row_layout(&self) -> [(usize, usize, u32); 3] {
        let n = self.vertices;
        let vt = (0, n, CAP_VT);
        let ft_start = n + n * CAP_VT as usize;
        let ft = (ft_start, self.faces, CAP_FT);
        let ee_start =
            ft_start + self.faces + self.faces * CAP_FT as usize;
        let ee = (ee_start, self.edges, CAP_EE);
        [vt, ft, ee]
    }
}

/// Records `record` in its own pass with timer slot `index`, then
/// advances `index`.
fn timed<F: FnOnce(&mut wgpu::ComputePass<'_>)>(
    encoder: &mut wgpu::CommandEncoder,
    timer: &GpuTimer,
    index: &mut u32,
    record: F,
) {
    let mut pass =
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("phase"),
            timestamp_writes: Some(timer.writes(*index)),
        });
    record(&mut pass);
    *index += 1;
}

/// Mass, hard pin and soft pin stiffness of every vertex.
fn vertex_rows(
    cloth: &ClothModel,
    soft_pins: &[f32],
) -> Vec<[f32; 4]> {
    cloth
        .mass
        .iter()
        .zip(&cloth.pinned)
        .enumerate()
        .map(|(v, (&mass, &pinned))| {
            [
                mass as f32,
                f32::from(u8::from(pinned)),
                soft_pins.get(v).copied().unwrap_or(0.0),
                0.0,
            ]
        })
        .collect::<Vec<_>>()
}

/// Compressed rows from `(row, value)` entries in order.
fn csr(
    rows: usize,
    entries: impl Iterator<Item = (u32, u32)>,
) -> Vec<u32> {
    let mut lists = vec![Vec::new(); rows];
    for (row, value) in entries {
        lists[row as usize].push(value);
    }
    let mut out = Vec::with_capacity(rows + 1);
    let mut offset = 0u32;
    out.push(0);
    for list in &lists {
        offset += list.len() as u32;
        out.push(offset);
    }
    out.extend(lists.into_iter().flatten());
    out
}

/// The bindings of group 0 that each entry point of a shader uses.
fn used_bindings(
    source: &str,
) -> std::collections::HashMap<String, Vec<u32>> {
    let module = naga::front::wgsl::parse_str(source)
        .expect("the garment shader parses");
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("the garment shader is valid");
    module
        .entry_points
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let uses = info.get_entry_point(i);
            let mut bindings = module
                .global_variables
                .iter()
                .filter(|(handle, _)| !uses[*handle].is_empty())
                .filter_map(|(_, global)| global.binding.as_ref())
                .filter(|binding| binding.group == 0)
                .map(|binding| binding.binding)
                .collect::<Vec<_>>();
            bindings.sort_unstable();
            (entry.name.clone(), bindings)
        })
        .collect()
}
