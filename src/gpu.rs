//! GPU context and helpers shared by the compute modules.

pub mod garment;
pub mod network;
pub mod solver;

use std::time::Duration;

use bytemuck::Pod;
use wgpu::util::DeviceExt;

/// Longest wait for one submission before giving up.
pub const WAIT_TIMEOUT: Duration = Duration::from_secs(10);

/// A wgpu device and queue.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
}

/// An error while opening the GPU.
#[derive(Debug)]
pub struct GpuError(pub String);

impl std::fmt::Display for GpuError {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

impl Gpu {
    /// Opens the high-performance adapter without a surface, with the
    /// adapter's limits and timestamp queries when available.
    pub fn headless() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let adapter = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference:
                    wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                ..Default::default()
            },
        ))
        .map_err(|error| GpuError(format!("no adapter: {error}")))?;
        let features = adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::SHADER_F16);
        let (device, queue) = pollster::block_on(
            adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("nedo"),
                required_features: features,
                required_limits: adapter.limits(),
                ..Default::default()
            }),
        )
        .map_err(|error| GpuError(format!("no device: {error}")))?;
        Ok(Self {
            device,
            queue,
            adapter_info: adapter.get_info(),
        })
    }

    /// Whether timestamp queries are available.
    pub fn has_timestamps(&self) -> bool {
        self.device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
    }

    /// Whether shaders can use 16-bit floats.
    pub fn has_f16(&self) -> bool {
        self.device.features().contains(wgpu::Features::SHADER_F16)
    }

    /// Blocks until all submitted work is done.
    ///
    /// Panics if the GPU takes longer than [`WAIT_TIMEOUT`].
    pub fn wait(&self) {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(WAIT_TIMEOUT),
            })
            .expect("GPU work finished in time");
    }

    /// Copies `count` elements starting at element `offset` of a
    /// buffer back to the CPU.
    pub fn read<T: Pod>(
        &self,
        buffer: &wgpu::Buffer,
        offset: usize,
        count: usize,
    ) -> Vec<T> {
        let size = std::mem::size_of::<T>();
        let bytes = (count * size) as u64;
        let staging =
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: bytes.max(4),
                usage: wgpu::BufferUsages::MAP_READ
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            buffer,
            (offset * size) as u64,
            &staging,
            0,
            bytes,
        );
        self.queue.submit([encoder.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |result| {
            result.expect("readback mapped");
        });
        self.wait();
        let data = staging
            .slice(..bytes)
            .get_mapped_range()
            .expect("readback range mapped");
        bytemuck::cast_slice::<u8, T>(&data[..]).to_vec()
    }

    /// Creates a storage buffer holding `data`.
    pub fn storage<T: Pod>(
        &self,
        label: &str,
        data: &[T],
    ) -> wgpu::Buffer {
        self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice::<T, u8>(data),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            },
        )
    }
}

/// Number of workgroups of `size` covering `count` items.
pub fn groups(count: usize, size: usize) -> u32 {
    count.div_ceil(size) as u32
}

/// Timestamps written at the start and end of compute passes.
pub struct GpuTimer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    passes: u32,
}

impl GpuTimer {
    /// Room for `passes` timed passes.
    pub fn new(device: &wgpu::Device, passes: u32) -> Self {
        Self {
            query_set: device.create_query_set(
                &wgpu::QuerySetDescriptor {
                    label: Some("timer"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2 * passes,
                },
            ),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timer resolve"),
                size: 16 * u64::from(passes),
                usage: wgpu::BufferUsages::QUERY_RESOLVE
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            passes,
        }
    }

    /// Timestamp writes for pass `index`.
    pub fn writes(
        &self,
        index: u32,
    ) -> wgpu::ComputePassTimestampWrites<'_> {
        assert!(index < self.passes);
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(2 * index),
            end_of_pass_write_index: Some(2 * index + 1),
        }
    }

    /// Copies the timestamps into the resolve buffer.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(
            &self.query_set,
            0..2 * self.passes,
            &self.resolve,
            0,
        );
    }

    /// Duration of every pass in milliseconds.
    pub fn read(&self, gpu: &Gpu) -> Vec<f64> {
        let period = f64::from(gpu.queue.get_timestamp_period());
        gpu.read::<u64>(&self.resolve, 0, 2 * self.passes as usize)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[start, end]| {
                end.wrapping_sub(*start) as f64 * period * 1e-6
            })
            .collect::<Vec<_>>()
    }
}

/// Value at fraction `p` of sorted samples.
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[index]
}
