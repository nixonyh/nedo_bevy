//! The released NeDO checkpoint and its layers.

use std::fmt;

use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

/// The 2026-12-05 NeDO checkpoint as float32 safetensors.
pub const CHECKPOINT: &[u8] =
    include_bytes!("../checkpoints/nedo.safetensors");

/// SHA-256 of [`CHECKPOINT`].
pub const CHECKPOINT_SHA256: &str =
    "59ba492be4e029bc1649cf35dd5523b9b33536f7535bc5347cce84aab13d0ad9";

/// Hidden width of the network.
pub const WIDTH: usize = 96;

/// Width of the graph block's MLP.
pub const MLP_WIDTH: usize = 4 * WIDTH;

/// Number of input channels per vertex.
pub const INPUTS: usize = 9;

/// Epsilon of every LayerNorm.
pub const LAYER_NORM_EPS: f32 = 1e-5;

/// Lower bound of the log step scale.
pub const MIN_LOG_SCALE: f32 = -20.0;

/// Step scale of the first iteration.
pub const INITIAL_SCALE: f32 = 1e-4;

/// A dense layer with a row-major `[outputs][inputs]` weight, as in
/// PyTorch.
#[derive(Clone, Debug)]
pub struct Linear {
    pub inputs: usize,
    pub outputs: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Linear {
    /// The weight row of one output.
    pub fn row(&self, output: usize) -> &[f32] {
        &self.weight[output * self.inputs..(output + 1) * self.inputs]
    }
}

/// A LayerNorm affine transform.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// All layers of `LearnedOptimizer(width=96, depth=1)`.
#[derive(Clone, Debug)]
pub struct Weights {
    pub input_encoder: [Linear; 2],
    pub norm1: LayerNorm,
    pub projection: Linear,
    pub norm2: LayerNorm,
    pub mlp: [Linear; 2],
    pub output_norm: LayerNorm,
    pub direction_head: [Linear; 2],
    pub scale_head: [Linear; 2],
}

/// An error while reading a checkpoint.
#[derive(Debug)]
pub enum WeightsError {
    Checksum(String),
    Format(safetensors::SafeTensorError),
    Missing(String),
    Layout {
        name: String,
        dtype: Dtype,
        shape: Vec<usize>,
    },
    Count(usize),
}

impl fmt::Display for WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checksum(found) => write!(
                f,
                "checkpoint SHA-256 is {found}, expected \
                 {CHECKPOINT_SHA256}"
            ),
            Self::Format(error) => {
                write!(f, "invalid safetensors: {error}")
            }
            Self::Missing(name) => write!(f, "missing tensor {name}"),
            Self::Layout { name, dtype, shape } => write!(
                f,
                "tensor {name} has dtype {dtype:?} and shape \
                 {shape:?}"
            ),
            Self::Count(count) => {
                write!(
                    f,
                    "checkpoint has {count} tensors, expected 24"
                )
            }
        }
    }
}

impl std::error::Error for WeightsError {}

impl From<safetensors::SafeTensorError> for WeightsError {
    fn from(error: safetensors::SafeTensorError) -> Self {
        Self::Format(error)
    }
}

impl Weights {
    /// Loads the embedded checkpoint.
    pub fn released() -> Self {
        Self::from_bytes(CHECKPOINT)
            .expect("embedded checkpoint is valid")
    }

    /// Reads a checkpoint and checks its SHA-256.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WeightsError> {
        let digest = Sha256::digest(bytes);
        let found = digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        if found != CHECKPOINT_SHA256 {
            return Err(WeightsError::Checksum(found));
        }
        let tensors = SafeTensors::deserialize(bytes)?;
        if tensors.len() != 24 {
            return Err(WeightsError::Count(tensors.len()));
        }
        let reader = Reader(&tensors);
        Ok(Self {
            input_encoder: [
                reader.linear("input_encoder.0", INPUTS, WIDTH)?,
                reader.linear("input_encoder.2", WIDTH, WIDTH)?,
            ],
            norm1: reader.norm("blocks.0.norm1")?,
            projection: reader.linear(
                "blocks.0.projection",
                WIDTH,
                WIDTH,
            )?,
            norm2: reader.norm("blocks.0.norm2")?,
            mlp: [
                reader.linear("blocks.0.mlp.0", WIDTH, MLP_WIDTH)?,
                reader.linear("blocks.0.mlp.2", MLP_WIDTH, WIDTH)?,
            ],
            output_norm: reader.norm("output_norm")?,
            direction_head: [
                reader.linear("direction_head.0", WIDTH, WIDTH)?,
                reader.linear("direction_head.2", WIDTH, 3)?,
            ],
            scale_head: [
                reader.linear("scale_head.0", WIDTH, WIDTH)?,
                reader.linear("scale_head.2", WIDTH, 3)?,
            ],
        })
    }

    /// Number of scalar parameters.
    pub fn parameter_count(&self) -> usize {
        let linears = self
            .input_encoder
            .iter()
            .chain([&self.projection])
            .chain(&self.mlp)
            .chain(&self.direction_head)
            .chain(&self.scale_head)
            .map(|layer| layer.weight.len() + layer.bias.len())
            .sum::<usize>();
        let norms = [&self.norm1, &self.norm2, &self.output_norm]
            .iter()
            .map(|norm| norm.weight.len() + norm.bias.len())
            .sum::<usize>();
        linears + norms
    }
}

struct Reader<'a>(&'a SafeTensors<'a>);

impl Reader<'_> {
    fn tensor(
        &self,
        name: &str,
        shape: &[usize],
    ) -> Result<Vec<f32>, WeightsError> {
        let view = self
            .0
            .tensor(name)
            .map_err(|_| WeightsError::Missing(name.to_owned()))?;
        if view.dtype() != Dtype::F32 || view.shape() != shape {
            return Err(WeightsError::Layout {
                name: name.to_owned(),
                dtype: view.dtype(),
                shape: view.shape().to_vec(),
            });
        }
        Ok(view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect::<Vec<_>>())
    }

    fn linear(
        &self,
        prefix: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Linear, WeightsError> {
        Ok(Linear {
            inputs,
            outputs,
            weight: self.tensor(
                &format!("{prefix}.weight"),
                &[outputs, inputs],
            )?,
            bias: self
                .tensor(&format!("{prefix}.bias"), &[outputs])?,
        })
    }

    fn norm(&self, prefix: &str) -> Result<LayerNorm, WeightsError> {
        Ok(LayerNorm {
            weight: self
                .tensor(&format!("{prefix}.weight"), &[WIDTH])?,
            bias: self.tensor(&format!("{prefix}.bias"), &[WIDTH])?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_checkpoint_has_all_parameters() {
        assert_eq!(Weights::released().parameter_count(), 113_574);
    }

    #[test]
    fn rejects_modified_checkpoint() {
        let mut bytes = CHECKPOINT.to_vec();
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        assert!(matches!(
            Weights::from_bytes(&bytes),
            Err(WeightsError::Checksum(_))
        ));
    }
}
