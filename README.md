# nedo_bevy

Real-time cloth for [Bevy](https://bevy.org), simulated entirely on the GPU.

![A curtain draped over a ball](docs/images/simple.png)

**[Try it in your browser](https://nixonyh.github.io/nedo_bevy/)**. It needs
WebGPU: a recent Chrome or Edge on desktop, or Safari 26.

Add the plugin, put `Cloth` on a mesh, and it behaves like fabric. It works on
skinned characters too, and looks the way your `StandardMaterial` does.

## Use it

Add it to a project that uses Bevy 0.20:

```toml
[dependencies]
nedo_bevy = { git = "https://github.com/nixonyh/nedo_bevy" }
```

Then drop a sheet on a ball:

```rust
use bevy::prelude::*;
use nedo_bevy::{Cloth, ClothCollider, ClothPlugin};

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, ClothPlugin))
        .add_systems(Startup, setup)
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(1.0, 1.0))),
        MeshMaterial3d(materials.add(Color::WHITE)),
        Transform::from_xyz(0.0, 1.0, 0.0),
        Cloth::default(),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(0.3))),
        MeshMaterial3d(materials.add(Color::BLACK)),
        ClothCollider::default(),
    ));
    commands.spawn((
        DirectionalLight::default(),
        Transform::from_xyz(1.0, 2.0, 1.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(1.5, 1.5, 1.5).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
```

| Add this | To |
| :--- | :--- |
| `Cloth` | Simulate a mesh. Its fields set the weight, stiffness and detail |
| `ClothCollider` | Keep cloth off a mesh, such as a character's body |
| `ClothPins` | Hold parts of the cloth in place, from 0 for loose to 1 for fixed |

Send `ResetCloth` to start the cloth again, for example after a cut.

In Blender, paint the pins as a `_PIN` attribute instead. `ATTRIBUTE_PIN` shows
how to load it.

### When something looks wrong

| Problem | Try |
| :--- | :--- |
| It is too slow | A larger `spacing`, for fewer vertices |
| It is too limp or too stiff | `bending_stiffness` |
| The garment slides off | `ClothPins`, with a higher `pin_stiffness` |
| It passes through itself | `self_contact`, which costs more |

### Good to know

- Sizes are in metres, and gravity points down along Y.
- Normal maps are not drawn on cloth yet.
- It has only been tested on a Mac so far.

## See it

You need [Rust](https://rustup.rs).

```sh
cargo run --release --example simple
cargo run --release --example nedo_app
```

The browser demo is in `web/`. With
[trunk](https://trunkrs.dev) installed:

```sh
cd web && trunk serve --release
```

`simple` is the curtain above. `nedo_app` has the scenes of the original
research, which you can pull on with Shift and the mouse. Most of them need the
authors' recordings in `research/data`.

## How it works

Cloth is usually simulated by solving the same equations over and over until
they settle. nedo_bevy uses a small neural network that has learned to get
there in a handful of steps. The method is
[NeDO](https://zhoujingyu.com/nedo/), and this is a port of
[the authors' code](https://github.com/zhojyu/nedo) to Rust and wgpu, so it
does not need an NVIDIA card.

How it was checked against the original, and how fast it is, is in
[docs/notes.md](docs/notes.md). Run the tests with `cargo test --release`.

## License

The code is licensed under either of [Apache License, Version
2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option. Parts
adapted from Apache-2.0 projects keep their attribution in [NOTICE](NOTICE).

The checkpoint was trained on data derived from SMPL and AMASS, whose
licenses allow non-commercial use only. Check those terms before using the
weights or anything they produce commercially.
