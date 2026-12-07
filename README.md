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
4. The *Two layers* garment scene with body and cloth contact. Done.

## Interactive app

```sh
cargo run --release --bin nedo_app
```

Two scenes in a window, paced to the wall clock (300 steps per simulated
second, at most 10 per frame, never more than one frame of steps queued on
the GPU):

1. *Cloth on a sphere*, upstream's `sphere.yaml` with one layer: a 51 x 51
   sheet (2,601 vertices) dropped onto a ball on the ground; the ball spins
   once after two seconds. Upstream uses 15 iterations (6.9 ms per step). The
   app uses 8 (3.75 ms, about 0.9x real time). 5 iterations is marginal: one
   build ran the whole sequence, but a later build whose only change altered
   floating-point rounding threw the sheet upward after it hit the ground.
2. *Two layers*, about 0.3x real time at 13 ms per step.
3. *Jump, low resolution*: the authors' Jump sequence (upstream `jump.yaml`,
   9.6 s, 5 iterations) with the dress decimated from 8,410 to 2,647 vertices
   by `tools/data/decimate_scene.py` (quadric decimation with borders kept;
   new vertices take the rest position and velocity of their closest point on
   the original, at most 0.93 mm away). It averages 3.52 ms per step over the
   whole sequence (median 3.44 ms), so it runs at about real time, a little
   below during the jumps. The audit finds no garment intersections in 288
   saved frames and garment-body pairs in 72. Halving the mesh again to 2,500
   triangles was slower (3.9 ms, more DAT refreshes) and crossed the body in
   177 frames.
4. *Jump* at full resolution: 5.7 ms per step, about 0.6x real time; no
   garment intersections, garment-body pairs in 41 of 288 frames.

The other recorded sequences need stitches, attachments, more iterations or a
two-ring contact filter, which are not ported yet.

The solver runs on Bevy's own wgpu device, one command buffer per step, and
the meshes read their positions straight from the solver's storage buffers in
the vertex shader. Shift-dragging the cloth picks the nearest vertex on the
GPU and adds a spring towards the mouse ray to the energy, which the network
then minimizes.

| Input | Action |
| :--- | :--- |
| 1 2 3 4 | Sphere / Two layers / Jump low resolution / Jump |
| Left drag | Orbit |
| Shift + left drag | Pull the cloth |
| Scroll | Zoom |
| Space | Pause |
| B | Freeze the body |
| Up / Down | Speed x2 / x0.5 |
| R | Reset |
| F | Follow the body on or off |

![Cloth on a sphere](docs/images/app_sphere.png)
![Jump, low resolution](docs/images/app_jump.png)
![Two layers](docs/images/app.png)

`two_layers --sphere --iterations 5 --frames 1800` runs the sphere scene
headless.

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
research/venv/bin/python -I tools/data/convert_scene.py \
  research/data/nedo_examples/jump research/data/jump.safetensors
research/venv/bin/python -I tools/data/decimate_scene.py \
  research/data/jump.safetensors research/data/jump_low.safetensors 5000
```

The decimation tool needs `pyfqmr` in the research environment.

### Two layers

The authors' stair-climbing sequence: 23,059 garment vertices, 45,411
triangles, a recorded body of 6,890 vertices and 13,776 triangles, 4,040
steps of 1/300 s with five learned updates each, the released
`two-layers.yaml` settings and an 8 mm contact search radius. Every step is
one command buffer and never reads back to the CPU:

- the body is interpolated from the recorded frames on the GPU, its BVH is
  refitted one level per dispatch, and each cloth vertex gets a signed
  closest-point contact plane (Warp's parity ray, a second ray on an exact
  edge hit);
- Divide and Truncate clips every proposed move with `atomicMin` on the u32
  bits of each vertex's fraction;
- when DAT asks for it, a one-thread pass writes the indirect dispatch sizes
  of the pair search: a 64^3 hash grid built by counting sort, then vertex,
  face and edge rows. The vertex and face rows are transposes of each other,
  so each vertex sums its own contact forces without float atomics.

| Mean time per step, full sequence | Time |
| :--- | ---: |
| nedo_bevy, Apple M5 Max, GPU time | 13.3 ms |
| NeDO-Metal, Apple M1 | 88.8 ms |
| Paper, RTX 4090 | 3.08 ms |
| Real time | 3.33 ms |

The median step takes 10.9 ms and the 90th percentile 20.0 ms; steps that
search for pairs more often are slower. The full run took 56.1 s of wall time
including the readback of every tenth step for saving.

| Phase, mean of 300 profiled steps | ms per step |
| :--- | ---: |
| Body refit and closest points | 0.36 |
| Prediction and its DAT projection | 0.22 |
| Gradient with contact, five times | 2.18 |
| Network, five times | 4.65 |
| DAT projection, five times | 0.79 |
| Pair search, about 1.7 times | 5.28 |

The intersection audit (`tools/analysis/audit_two_layers.py`, libigl with
CGAL as in NeDO-Metal) counts triangle pairs that intersect in each of the 405
saved frames:

| Saved frames with intersections | nedo_bevy | NeDO-Metal |
| :--- | ---: | ---: |
| Garment, same layer | 0 | 0 |
| Garment, between layers | 0 | 0 |
| Garment and body | 20 (at most 51 pairs) | 39 |

The pair search never overflowed its rows (longest 52 of 96 faces per
vertex, 28 of 64 vertices per face, 115 of 192 edges per edge) and no parity
ray hit an edge exactly. On the initial state the GPU search matches a CPU
search in all but 3 of 147,491 vertex-triangle entries (pairs at the 8 mm
threshold) and all 809,562 edge-edge entries, the contact planes match a
brute-force CPU query within 4.4e-7 m with every inside/outside sign
correct, and the gradient with contact matches the f64 CPU energy within
2e-6 of its largest component, except where a body friction slip is so small
that f32 rounding of the positions turns its direction.

```sh
cargo run --release --bin two_layers -- --frames 4040 \
  --output research/out/two_layers/rollout.safetensors
research/venv/bin/python -I tools/analysis/audit_two_layers.py \
  research/data/two_layers.safetensors research/out/two_layers/rollout.safetensors \
  research/out/two_layers/audit.json
```

`--profile` times each phase in its own pass and then ten forced searches
pass by pass. One search takes about 2.4 ms, most of it in the row queries
(edge rows 1.34 ms, vertex rows 0.41 ms, face rows 0.28 ms) and the per-cell
sort (0.26 ms); building the grid takes about 0.1 ms. The edge query and the
network are the next targets.

## License

The code is licensed under either of [Apache License, Version
2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option. Parts
adapted from Apache-2.0 projects keep their attribution in [NOTICE](NOTICE).

The checkpoint was trained on data derived from SMPL and AMASS, whose
licenses allow non-commercial use only. Check those terms before using the
weights or anything they produce commercially.
