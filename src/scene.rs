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
