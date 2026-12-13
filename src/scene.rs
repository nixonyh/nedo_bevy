//! Example scenes converted by `tools/data/convert_scene.py`.

use std::path::Path;

use safetensors::{Dtype, SafeTensors};

/// The authors' *Two layers* garment on a recorded body.
#[derive(Clone, Debug)]
pub struct TwoLayers {
    pub rest: Vec<[f32; 3]>,
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub component: Vec<u32>,
    /// Body vertices per recorded frame.
    pub body_frames: Vec<Vec<[f32; 3]>>,
    /// Time of each recorded frame in seconds.
    pub body_times: Vec<f64>,
    pub body_triangles: Vec<[u32; 3]>,
}

impl TwoLayers {
    /// Reads the converted scene.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|error| {
            format!("{}: {error}", path.display())
        })?;
        let tensors =
            SafeTensors::deserialize(&bytes).map_err(|error| {
                format!("{}: {error}", path.display())
            })?;
        let read = Reader(&tensors);
        let body = read.f32s("body.vertices")?;
        let body_vertices = read.shape("body.vertices")?[1];
        Ok(Self {
            rest: read.vec3s("garment.rest")?,
            positions: read.vec3s("garment.cloth_positions")?,
            velocities: read.vec3s("garment.cloth_velocities")?,
            triangles: read.triangles("garment.triangles")?,
            component: read.u32s("garment.component_id")?,
            body_frames: body
                .as_chunks::<3>()
                .0
                .chunks(body_vertices)
                .map(<[[f32; 3]]>::to_vec)
                .collect::<Vec<_>>(),
            body_times: read.f64s("body.timestamps")?,
            body_triangles: read.triangles("body.body_triangles")?,
        })
    }
}

struct Reader<'a>(&'a SafeTensors<'a>);

impl Reader<'_> {
    fn view(
        &self,
        name: &str,
        dtype: Dtype,
    ) -> Result<safetensors::tensor::TensorView<'_>, String> {
        let view = self
            .0
            .tensor(name)
            .map_err(|_| format!("missing tensor {name}"))?;
        if view.dtype() != dtype {
            return Err(format!(
                "{name} has dtype {:?}",
                view.dtype()
            ));
        }
        Ok(view)
    }

    fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        Ok(self
            .0
            .tensor(name)
            .map_err(|_| format!("missing tensor {name}"))?
            .shape()
            .to_vec())
    }

    fn f32s(&self, name: &str) -> Result<Vec<f32>, String> {
        let view = self.view(name, Dtype::F32)?;
        Ok(bytemuck::pod_collect_to_vec::<u8, f32>(view.data()))
    }

    fn f64s(&self, name: &str) -> Result<Vec<f64>, String> {
        let view = self.view(name, Dtype::F64)?;
        Ok(bytemuck::pod_collect_to_vec::<u8, f64>(view.data()))
    }

    fn u32s(&self, name: &str) -> Result<Vec<u32>, String> {
        let view = self.view(name, Dtype::I32)?;
        Ok(bytemuck::pod_collect_to_vec::<u8, u32>(view.data()))
    }

    fn vec3s(&self, name: &str) -> Result<Vec<[f32; 3]>, String> {
        Ok(self.f32s(name)?.as_chunks::<3>().0.to_vec())
    }

    fn triangles(&self, name: &str) -> Result<Vec<[u32; 3]>, String> {
        Ok(self.u32s(name)?.as_chunks::<3>().0.to_vec())
    }
}

/// Everything the garment solver needs for one scene.
pub struct ClothScene {
    pub name: &'static str,
    pub cloth: crate::cloth::ClothModel,
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    /// Color index of each vertex.
    pub layers: Vec<u32>,
    /// Collider vertices per recorded frame.
    pub body_frames: Vec<Vec<[f32; 3]>>,
    /// Time of each collider frame in seconds.
    pub body_times: Vec<f64>,
    pub body_triangles: Vec<[u32; 3]>,
    pub config: crate::gpu::garment::GarmentConfig,
}

impl ClothScene {
    /// The authors' Jump scene with its released settings.
    pub fn jump(path: &Path) -> Result<Self, String> {
        Self::recorded(
            "Jump",
            path,
            crate::cloth::Material {
                density: 0.2,
                tri_ke: 12.0,
                tri_ka: 20.0,
                edge_ke: 0.0003,
            },
            crate::gpu::garment::GarmentConfig::jump(),
        )
    }

    /// The authors' Two layers scene with its released settings.
    pub fn two_layers(path: &Path) -> Result<Self, String> {
        Self::recorded(
            "Two layers",
            path,
            crate::cloth::Material {
                density: 0.25,
                tri_ke: 15.0,
                tri_ka: 25.0,
                edge_ke: 0.0005,
            },
            crate::gpu::garment::GarmentConfig::two_layers(),
        )
    }

    /// The authors' Ballet scene with its released settings.
    pub fn ballet(path: &Path) -> Result<Self, String> {
        Self::recorded(
            "Ballet",
            path,
            crate::cloth::Material {
                density: 0.25,
                tri_ke: 12.0,
                tri_ka: 22.0,
                edge_ke: 0.0015,
            },
            crate::gpu::garment::GarmentConfig::ballet(),
        )
    }

    /// A recorded garment and body converted by
    /// `tools/data/convert_scene.py`.
    fn recorded(
        name: &'static str,
        path: &Path,
        material: crate::cloth::Material,
        config: crate::gpu::garment::GarmentConfig,
    ) -> Result<Self, String> {
        let scene = TwoLayers::load(path)?;
        let n = scene.rest.len();
        let cloth = crate::cloth::ClothModel::new(
            scene
                .rest
                .iter()
                .map(|p| p.map(f64::from))
                .collect::<Vec<_>>(),
            scene.triangles.clone(),
            vec![false; n],
            material,
            crate::cloth::Physics::default(),
        );
        Ok(Self {
            name,
            cloth,
            positions: scene.positions,
            velocities: scene.velocities,
            layers: scene.component,
            body_frames: scene.body_frames,
            body_times: scene.body_times,
            body_triangles: scene.body_triangles,
            config,
        })
    }

    /// Upstream `examples/configs/sphere.yaml`: `layers` sheets of 51
    /// x 51 vertices dropped onto a ball on the ground, which spins
    /// once after two seconds.
    pub fn sphere(layers: usize, iterations: usize) -> Self {
        let n = 51;
        let side = 1.1f64;
        let radius = 0.2f64;
        let height = 0.1;
        let gap = 0.008;
        let step_degrees = 18.0f64;
        let mut rest = Vec::new();
        let mut faces = Vec::new();
        for layer in 0..layers {
            let (s, c) =
                (layer as f64 * step_degrees).to_radians().sin_cos();
            let base = rest.len() as u32;
            for i in 0..n {
                for j in 0..n {
                    let x = -side / 2.0
                        + side * i as f64 / (n - 1) as f64;
                    let z = -side / 2.0
                        + side * j as f64 / (n - 1) as f64;
                    let y =
                        2.0 * radius + height + layer as f64 * gap;
                    rest.push([c * x + s * z, y, -s * x + c * z]);
                }
            }
            for i in 0..n - 1 {
                for j in 0..n - 1 {
                    let a = base + (i * n + j) as u32;
                    let b = a + n as u32;
                    faces.push([a, b + 1, b]);
                    faces.push([a, a + 1, b + 1]);
                }
            }
        }
        let vertices = rest.len();
        let cloth = crate::cloth::ClothModel::new(
            rest.clone(),
            faces,
            vec![false; vertices],
            crate::cloth::Material {
                density: 0.4,
                tri_ke: 20.0,
                tri_ka: 40.0,
                edge_ke: 0.003,
            },
            crate::cloth::Physics::default(),
        );
        let positions = rest
            .iter()
            .map(|p| p.map(|c| c as f32))
            .collect::<Vec<_>>();
        let layer_ids = (0..vertices)
            .map(|v| (v / (n * n)) as u32 % 2)
            .collect::<Vec<_>>();
        let (sphere, mut triangles) =
            uv_sphere([0.0, 0.0, 0.0], radius as f32, 24, 48);
        let (ground, ground_triangles) =
            cuboid([-1.8, -0.1, -1.8], [1.8, 0.0, 1.8]);
        let base = sphere.len() as u32;
        triangles.extend(
            ground_triangles.iter().map(|t| t.map(|v| v + base)),
        );
        // Settle, spin once with a smootherstep, hold.
        let (settle, spin, hold) = (2.0, 2.0, 2.0);
        let frames = 181;
        let duration = settle + spin + hold;
        let mut body_frames = Vec::with_capacity(frames);
        let mut body_times = Vec::with_capacity(frames);
        for k in 0..frames {
            let t = duration * k as f64 / (frames - 1) as f64;
            let f = ((t - settle) / spin).clamp(0.0, 1.0);
            let angle = std::f64::consts::TAU
                * (6.0 * f.powi(5) - 15.0 * f.powi(4)
                    + 10.0 * f.powi(3));
            let (s, c) = (angle.sin() as f32, angle.cos() as f32);
            let mut frame = sphere
                .iter()
                .map(|p| {
                    [
                        c * p[0] + s * p[2],
                        p[1] + radius as f32,
                        -s * p[0] + c * p[2],
                    ]
                })
                .collect::<Vec<_>>();
            frame.extend(&ground);
            body_frames.push(frame);
            body_times.push(t);
        }
        Self {
            name: "Cloth on a sphere",
            cloth,
            velocities: vec![[0.0; 3]; vertices],
            positions,
            layers: layer_ids,
            body_frames,
            body_times,
            body_triangles: triangles,
            config: crate::gpu::garment::GarmentConfig::sphere(
                iterations,
            ),
        }
    }

    /// The scene with one of its layers of cloth.
    pub fn layer(self, layer: u32) -> Self {
        let kept = (0..self.layers.len())
            .filter(|&v| self.layers[v] == layer)
            .collect::<Vec<_>>();
        let mut index = vec![0; self.layers.len()];
        for (new, &old) in kept.iter().enumerate() {
            index[old] = new as u32;
        }
        let pick = |values: &[[f32; 3]]| {
            kept.iter().map(|&v| values[v]).collect::<Vec<_>>()
        };
        Self {
            positions: pick(&self.positions),
            velocities: pick(&self.velocities),
            layers: vec![layer; kept.len()],
            cloth: crate::cloth::ClothModel::new(
                kept.iter()
                    .map(|&v| self.cloth.rest[v])
                    .collect::<Vec<_>>(),
                self.cloth
                    .faces
                    .iter()
                    .filter(|f| self.layers[f[0] as usize] == layer)
                    .map(|f| f.map(|v| index[v as usize]))
                    .collect::<Vec<_>>(),
                vec![false; kept.len()],
                self.cloth.material,
                self.cloth.physics,
            ),
            ..self
        }
    }

    /// The scene with its cloth remeshed to edges of about `length`
    /// metres.
    pub fn remeshed(self, length: f64) -> Self {
        let posed = self
            .positions
            .iter()
            .map(|p| p.map(f64::from))
            .collect::<Vec<_>>();
        let meshed =
            crate::remesh::remesh(&posed, &self.cloth.faces, length);
        let rest = meshed
            .sources
            .iter()
            .map(|source| source.position(&self.cloth.rest))
            .collect::<Vec<_>>();
        let sample = |values: &[[f32; 3]]| {
            meshed
                .sources
                .iter()
                .map(|source| source.interpolate(values))
                .collect::<Vec<_>>()
        };
        Self {
            positions: sample(&self.positions),
            velocities: sample(&self.velocities),
            layers: meshed
                .sources
                .iter()
                .map(|s| self.layers[s.corners[0] as usize])
                .collect::<Vec<_>>(),
            cloth: crate::cloth::ClothModel::new(
                rest,
                meshed.faces,
                vec![false; meshed.sources.len()],
                self.cloth.material,
                self.cloth.physics,
            ),
            ..self
        }
    }

    /// Number of cloth vertices.
    pub fn vertices(&self) -> usize {
        self.positions.len()
    }
}

/// A closed sphere with outward-facing triangles.
fn uv_sphere(
    center: [f32; 3],
    radius: f32,
    stacks: u32,
    slices: u32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut points = vec![[center[0], center[1] + radius, center[2]]];
    for i in 1..stacks {
        let theta = std::f32::consts::PI * i as f32 / stacks as f32;
        for j in 0..slices {
            let phi =
                std::f32::consts::TAU * j as f32 / slices as f32;
            points.push([
                center[0] + radius * theta.sin() * phi.cos(),
                center[1] + radius * theta.cos(),
                center[2] + radius * theta.sin() * phi.sin(),
            ]);
        }
    }
    let bottom = points.len() as u32;
    points.push([center[0], center[1] - radius, center[2]]);
    let ring = |i: u32, j: u32| 1 + (i - 1) * slices + j % slices;
    let mut triangles = Vec::new();
    for j in 0..slices {
        triangles.push([0, ring(1, j + 1), ring(1, j)]);
        triangles.push([
            bottom,
            ring(stacks - 1, j),
            ring(stacks - 1, j + 1),
        ]);
    }
    for i in 1..stacks - 1 {
        for j in 0..slices {
            let (a, b, c, d) = (
                ring(i, j),
                ring(i, j + 1),
                ring(i + 1, j),
                ring(i + 1, j + 1),
            );
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    (points, triangles)
}

/// A closed box with outward-facing triangles.
fn cuboid(
    lo: [f32; 3],
    hi: [f32; 3],
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let points = (0..8)
        .map(|i| {
            [
                if i & 1 == 0 { lo[0] } else { hi[0] },
                if i & 2 == 0 { lo[1] } else { hi[1] },
                if i & 4 == 0 { lo[2] } else { hi[2] },
            ]
        })
        .collect::<Vec<_>>();
    let quads = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let triangles = quads
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .collect::<Vec<_>>();
    (points, triangles)
}
