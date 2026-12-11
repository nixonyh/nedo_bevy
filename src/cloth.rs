//! Cloth rest geometry and material, following upstream
//! `nedo/model.py`.

use std::collections::HashMap;

/// Cloth material, upstream `Material`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Mass per area in kg/m^2.
    pub density: f64,
    /// Shear stiffness `mu` in N/m.
    pub tri_ke: f64,
    /// Area stiffness in N/m.
    pub tri_ka: f64,
    /// Bending stiffness per rest hinge length.
    pub edge_ke: f64,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            density: 0.2,
            tri_ke: 10.0,
            tri_ka: 20.0,
            edge_ke: 1e-3,
        }
    }
}

impl Material {
    /// Bulk stiffness `tri_ka + tri_ke`.
    pub fn bulk(&self) -> f64 {
        self.tri_ka + self.tri_ke
    }

    /// Slope of the linear extension of the stretching density below
    /// `det = 1e-20`.
    pub fn slope(&self) -> f64 {
        (self.bulk() * (1e-10 - 1.0) - self.tri_ke) / 2e-10
    }
}

/// Time step and gravity, upstream `PhysicsConfig`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Physics {
    pub dt: f64,
    /// Gravity along -y in m/s^2.
    pub gravity: f64,
}

impl Default for Physics {
    fn default() -> Self {
        Self {
            dt: 1.0 / 300.0,
            gravity: 9.81,
        }
    }
}

/// Rest geometry of a triangle mesh.
#[derive(Clone, Debug)]
pub struct ClothModel {
    pub rest: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    /// Sorted unique edges.
    pub edges: Vec<[u32; 2]>,
    /// Two opposite vertices, then the shared edge.
    pub hinges: Vec<[u32; 4]>,
    /// Inverse rest shape matrix per face, row-major.
    pub dm_inverse: Vec<[f64; 4]>,
    pub area: Vec<f64>,
    pub mass: Vec<f64>,
    pub bending_weight: Vec<f64>,
    pub pinned: Vec<bool>,
    pub material: Material,
    pub physics: Physics,
}

impl ClothModel {
    /// Builds the rest geometry.
    pub fn new(
        rest: Vec<[f64; 3]>,
        faces: Vec<[u32; 3]>,
        pinned: Vec<bool>,
        material: Material,
        physics: Physics,
    ) -> Self {
        assert_eq!(rest.len(), pinned.len());
        // Degenerate rest triangles carry no stretching and are
        // dropped.
        let faces = faces
            .into_iter()
            .filter(|&[i, j, k]| {
                let a = rest[i as usize];
                let normal = cross(
                    sub(rest[j as usize], a),
                    sub(rest[k as usize], a),
                );
                0.5 * norm(normal) > 1e-12
            })
            .collect::<Vec<_>>();
        let mut dm_inverse = Vec::with_capacity(faces.len());
        let mut area = Vec::with_capacity(faces.len());
        let mut mass = vec![0.0; rest.len()];
        for &[i, j, k] in &faces {
            let a = rest[i as usize];
            let first = sub(rest[j as usize], a);
            let second = sub(rest[k as usize], a);
            let normal = cross(first, second);
            let face_area = 0.5 * norm(normal);
            let basis0 = normalize(first);
            let basis1 = normalize(cross(normalize(normal), basis0));
            let dm = [
                dot(basis0, first),
                dot(basis0, second),
                dot(basis1, first),
                dot(basis1, second),
            ];
            let det = dm[0] * dm[3] - dm[1] * dm[2];
            dm_inverse.push([
                dm[3] / det,
                -dm[1] / det,
                -dm[2] / det,
                dm[0] / det,
            ]);
            area.push(face_area);
            for v in [i, j, k] {
                mass[v as usize] +=
                    face_area / 3.0 * material.density;
            }
        }

        // Edge to faces in first-seen order, as upstream
        // mesh_topology.
        let mut order = Vec::<[u32; 2]>::new();
        let mut adjacent = HashMap::<[u32; 2], Vec<usize>>::new();
        for (face, &[a, b, c]) in faces.iter().enumerate() {
            for (p, q) in [(a, b), (b, c), (c, a)] {
                let key = [p.min(q), p.max(q)];
                let entry = adjacent.entry(key).or_default();
                if entry.is_empty() {
                    order.push(key);
                }
                entry.push(face);
            }
        }
        let mut edges = order.clone();
        edges.sort_unstable();
        let mut hinges = Vec::new();
        let mut bending_weight = Vec::new();
        for key in order {
            let pair = &adjacent[&key];
            // Edges of three or more faces get no hinge.
            if pair.len() == 2 {
                let opposite = |face: usize| {
                    faces[face]
                        .into_iter()
                        .find(|&v| v != key[0] && v != key[1])
                        .expect("triangle has an opposite vertex")
                };
                hinges.push([
                    opposite(pair[0]),
                    opposite(pair[1]),
                    key[0],
                    key[1],
                ]);
                bending_weight.push(
                    material.edge_ke
                        * norm(sub(
                            rest[key[1] as usize],
                            rest[key[0] as usize],
                        )),
                );
            }
        }
        Self {
            rest,
            faces,
            edges,
            hinges,
            dm_inverse,
            area,
            mass,
            bending_weight,
            pinned,
            material,
            physics,
        }
    }

    /// Horizontal one-metre square in the xz plane with `side`
    /// vertices per side, held at its two corners at z = 0, as
    /// NeDO-Metal's hanging cloth.
    pub fn hanging_sheet(side: usize) -> Self {
        Self::hanging_square(side, 1.0)
    }

    /// [`Self::hanging_sheet`] with edge length `length` metres.
    pub fn hanging_square(side: usize, length: f64) -> Self {
        let mut rest = Vec::with_capacity(side * side);
        for row in 0..side {
            for col in 0..side {
                let t = |i: usize| i as f32 / (side - 1) as f32;
                rest.push([
                    length * f64::from(t(col) - 0.5),
                    0.0,
                    length * f64::from(t(row)),
                ]);
            }
        }
        let mut faces = Vec::new();
        for row in 0..side - 1 {
            for col in 0..side - 1 {
                let a = (row * side + col) as u32;
                let s = side as u32;
                faces.push([a, a + s, a + 1]);
                faces.push([a + 1, a + s, a + s + 1]);
            }
        }
        let mut pinned = vec![false; side * side];
        pinned[0] = true;
        pinned[side - 1] = true;
        Self::new(
            rest,
            faces,
            pinned,
            Material::default(),
            Physics::default(),
        )
    }

    /// Number of vertices.
    pub fn vertices(&self) -> usize {
        self.rest.len()
    }
}

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

pub fn normalize(a: [f64; 3]) -> [f64; 3] {
    scale(a, 1.0 / norm(a))
}
