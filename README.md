# nedo_bevy

A port of NeDO (Neural Deformable Optimizer) to Rust on Bevy and wgpu. The
aim is to run the whole solver step on the GPU, including the learned
optimizer, energy gradients and collision handling.

- Paper and project page: https://zhoujingyu.com/nedo/
- Upstream (PyTorch, CUDA): https://github.com/zhojyu/nedo
- Apple Silicon port (MLX, Metal): https://github.com/eDeveloperOZ/NeDO-Metal

## Status

1. CPU reference forward pass of the released network, checked against
   upstream PyTorch. Done.
2. The network as WGSL compute passes, checked against the CPU reference.
   Done.
3. Energy gradients and the solver loop on the GPU, without contact. Done.
4. The *Two layers* garment scene with body and cloth contact.

## Tests

```sh
cargo test --release
```

`tests/fixtures/network_reference.safetensors` holds inputs and per-layer
outputs of the unmodified upstream network on the CPU, in float32 and in
float64. To regenerate it, clone upstream into `research/` and use a separate
virtual environment:

```sh
git clone https://github.com/zhojyu/nedo research/upstream_nedo
uv venv --python 3.12 research/venv
uv pip install --python research/venv/bin/python torch numpy safetensors
research/venv/bin/python -I tools/reference/make_reference.py \
  research/upstream_nedo checkpoints/nedo.safetensors \
  tests/fixtures/network_reference.safetensors
```

The outputs (update, masked gradient, log scale) must match upstream within
1e-6 absolute and 1e-4 relative. The intermediate layers are compared with
the float64 run instead: each must be at least as close to it as upstream's
own float32 run.

## Measurements

All on an Apple M5 Max (Metal through wgpu 30), GPU time from timestamp
queries, median of 30 frames after 3 warm-up frames.

| Five network calls, *Two layers* graph (23,059 vertices) | Time |
| :--- | ---: |
| nedo_bevy, WGSL, f32 | 4.69 ms |
| NeDO-Metal, MLX and Metal, f16, Apple M1 | 30.45 ms |

```sh
cargo run --release --bin bench_network -- --frames 30
```

### Hanging sheet (paper Fig. 29)

A 32 x 32 sheet (1,024 vertices) held at two corners falls from the flat
state for 100 steps (0.33 s). The next step runs 30 iterations, and
`tools/analysis/sheet_convergence.py` measures the energy above the
minimum of that step, found with Newton's method in float64, relative to
the start. The paper does not give the size or material of its sheet. With
the default material, a 0.62 m sheet has a condition number of 679 at the
minimum, close to the paper's 709.

| After 30 iterations | Energy gap left |
| :--- | ---: |
| nedo_bevy, history carried over from the previous step, as upstream | 4.9e-7 |
| nedo_bevy, history reset at the start of the step | 2.9e-4 |
| Paper, NeDO | 9.7e-6 |
| Float32 rounding of the minimum | 3.0e-8 |

![Energy gap per iteration](docs/images/sheet_convergence.png)
![The sheet after the test step](docs/images/sheet_state.png)

A step of 30 iterations takes 4.15 ms of GPU time (median of 100 steps).

```sh
cargo run --release --bin hanging_sheet -- --frames 100 --size 0.62 \
  --output research/out/sheet/hanging_sheet.safetensors
research/venv/bin/python -I tools/analysis/sheet_convergence.py \
  research/out/sheet/hanging_sheet.safetensors research/out/sheet
```

The benchmark reads `research/data/two_layers.safetensors`. To make it,
download the authors' examples (see NeDO-Metal's `fetch.py` for the URL),
extract `nedo-examples/two-layers/` into `research/data/nedo_examples/two_layers`
and run:

```sh
research/venv/bin/python -I tools/data/convert_scene.py \
  research/data/nedo_examples/two_layers research/data/two_layers.safetensors
```

## License

The code is licensed under either of [Apache License, Version
2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option. Parts
adapted from Apache-2.0 projects keep their attribution in [NOTICE](NOTICE).

The checkpoint was trained on data derived from SMPL and AMASS, whose
licenses allow non-commercial use only. Check those terms before using the
weights or anything they produce commercially.
