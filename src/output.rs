//! Writing results as safetensors.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use safetensors::{Dtype, View};

/// An owned tensor.
pub struct Tensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl Tensor {
    pub fn new<T: bytemuck::Pod>(
        dtype: Dtype,
        shape: &[usize],
        data: &[T],
    ) -> Self {
        let tensor = Self {
            dtype,
            shape: shape.to_vec(),
            data: bytemuck::cast_slice::<T, u8>(data).to_vec(),
        };
        assert_eq!(
            tensor.data.len(),
            shape.iter().product::<usize>() * dtype.bitsize() / 8,
            "tensor size"
        );
        tensor
    }
}

impl View for &Tensor {
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

/// Writes named tensors and metadata, creating the directory.
pub fn write(
    path: &Path,
    entries: &[(&str, Tensor)],
    metadata: HashMap<String, String>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    safetensors::serialize_to_file(
        entries.iter().map(|(name, t)| (*name, t)),
        Some(metadata),
        path,
    )
    .map_err(|e| e.to_string())
}

/// xyz of vec4 rows.
pub fn xyz(rows: &[[f32; 4]]) -> Vec<f32> {
    rows.iter()
        .flat_map(|r| [r[0], r[1], r[2]])
        .collect::<Vec<_>>()
}
