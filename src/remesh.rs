//! Isotropic remeshing of a garment, after Botsch and Kobbelt, *A
//! remeshing approach to multiresolution modeling* (2004).
//!
//! The solver needs triangles of about one size: a sliver is so
//! stiff that its gradient drowns every other one.

use std::collections::{HashMap, HashSet};

use crate::body::Bvh;
use crate::cloth::{add, cross, dot, norm, scale, sub};

const ITERATIONS: usize = 8;
/// Connected pieces of a smaller area are dropped, in faces of the
/// edge length.
const MIN_PIECE: f64 = 16.0;
/// Vertices closer than this share of the edge length are merged.
const WELD: f64 = 0.05;
/// Cosine of the sharpest fold an edge is flipped across.
const FLAT: f64 = 0.8;

/// A remeshed surface.
#[derive(Clone, Debug)]
pub struct Remeshed {
    pub positions: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    /// The point of the original surface each vertex lies on.
    pub sources: Vec<SurfacePoint>,
}

/// A point of a triangle mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfacePoint {
    /// Vertices of the triangle.
    pub corners: [u32; 3],
    /// Barycentric weights of the corners.
    pub weights: [f64; 3],
}

impl SurfacePoint {
    /// The vertex attribute `values` at this point.
    pub fn interpolate<const N: usize>(
        &self,
        values: &[[f32; N]],
    ) -> [f32; N] {
        let mut out = [0.0; N];
        for (&corner, &weight) in
            self.corners.iter().zip(&self.weights)
        {
            for (out, value) in
                out.iter_mut().zip(values[corner as usize])
            {
                *out += value * weight as f32;
            }
        }
        out
    }

    /// Where this point is.
    pub fn position(&self, positions: &[[f64; 3]]) -> [f64; 3] {
        let [a, b, c] = self.corners.map(|v| positions[v as usize]);
        let [u, v, w] = self.weights;
        add(add(scale(a, u), scale(b, v)), scale(c, w))
    }
}

/// Remeshes a surface to edges of about `length` metres.
pub fn remesh(
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
    length: f64,
) -> Remeshed {
    let surface = Surface::new(positions, faces);
    let mut mesh = Mesh::new(positions, faces, WELD * length);
    mesh.drop_pieces(MIN_PIECE * 3f64.sqrt() / 4.0 * length * length);
    for _ in 0..ITERATIONS {
        mesh.split(4.0 / 3.0 * length);
        mesh.collapse(0.8 * length, 4.0 / 3.0 * length);
        mesh.flip();
        mesh.relax(&surface);
    }
    mesh.collapse(0.5 * length, 4.0 / 3.0 * length);
    mesh.flip();
    mesh.compact();
    let sources = mesh
        .positions
        .iter()
        .map(|&p| surface.closest(p).0)
        .collect::<Vec<_>>();
    Remeshed {
        positions: mesh.positions,
        faces: mesh.faces,
        sources,
    }
}

/// The surface as it is, as one manifold mesh: vertices at the same
/// place are merged.
pub fn weld(positions: &[[f64; 3]], faces: &[[u32; 3]]) -> Remeshed {
    let surface = Surface::new(positions, faces);
    let length = mean_edge(positions, faces);
    let mut mesh = Mesh::new(positions, faces, 1e-3 * length);
    mesh.compact();
    let sources = mesh
        .positions
        .iter()
        .map(|&p| surface.closest(p).0)
        .collect::<Vec<_>>();
    Remeshed {
        positions: mesh.positions,
        faces: mesh.faces,
        sources,
    }
}

/// Splits the faces of a surface until no edge is longer than
/// `longest` metres, without moving it. Returns the vertices of the
/// new faces.
pub fn subdivide(
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
    longest: f64,
) -> (Vec<SurfacePoint>, Vec<[u32; 3]>) {
    // Original vertices and their weights, so that faces share the
    // vertices of a side.
    type Key = Vec<(u32, u64)>;
    let mut found = HashMap::<Key, u32>::new();
    let mut points = Vec::new();
    let mut out = Vec::new();
    for &face in faces {
        let corner = |k: usize| {
            let mut weights = [0.0; 3];
            weights[k] = 1.0;
            weights
        };
        let mut pending = vec![[0, 1, 2].map(corner)];
        while let Some(weights) = pending.pop() {
            let long = |p: [f64; 3], q: [f64; 3]| {
                let at = |weights| {
                    SurfacePoint {
                        corners: face,
                        weights,
                    }
                    .position(positions)
                };
                norm(sub(at(p), at(q))) > longest
            };
            // Turned so that the long sides come first.
            let sides = [0, 1, 2]
                .map(|k| long(weights[k], weights[(k + 1) % 3]));
            let turn = match sides {
                [false, true, false] | [false, true, true] => 1,
                [false, false, true] | [true, false, true] => 2,
                _ => 0,
            };
            let [a, b, c] =
                [0, 1, 2].map(|k| weights[(k + turn) % 3]);
            let middle =
                |p: [f64; 3], q: [f64; 3]| scale(add(p, q), 0.5);
            let (ab, bc, ca) =
                (middle(a, b), middle(b, c), middle(c, a));
            match sides.iter().filter(|&&side| side).count() {
                0 => out.push([a, b, c].map(|weights| {
                    let mut key = face
                        .into_iter()
                        .zip(weights.map(f64::to_bits))
                        .filter(|&(_, weight)| weight != 0)
                        .collect::<Key>();
                    key.sort();
                    *found.entry(key).or_insert_with(|| {
                        points.push(SurfacePoint {
                            corners: face,
                            weights,
                        });
                        points.len() as u32 - 1
                    })
                })),
                1 => pending.extend([[a, ab, c], [ab, b, c]]),
                2 => pending.extend([
                    [ab, b, bc],
                    [a, ab, bc],
                    [a, bc, c],
                ]),
                _ => pending.extend([
                    [a, ab, ca],
                    [ab, b, bc],
                    [ca, bc, c],
                    [ab, bc, ca],
                ]),
            }
        }
    }
    (points, out)
}

/// Mean length of the sides of the faces.
pub fn mean_edge(positions: &[[f64; 3]], faces: &[[u32; 3]]) -> f64 {
    let total = faces
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
        .map(|side| {
            let [a, b] = side.map(|v| positions[v as usize]);
            norm(sub(a, b))
        })
        .sum::<f64>();
    total / (3 * faces.len()).max(1) as f64
}

/// A number for every vertex, shared by the ones that faces connect.
pub fn pieces(vertices: usize, faces: &[[u32; 3]]) -> Vec<usize> {
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    let mut root = (0..vertices).collect::<Vec<_>>();
    for &face in faces {
        let [a, b, c] = face.map(|v| find(&mut root, v as usize));
        root[a] = c;
        root[b] = c;
    }
    (0..vertices)
        .map(|v| find(&mut root, v))
        .collect::<Vec<_>>()
}

impl Remeshed {
    /// The point of this surface nearest each of `points` on the
    /// original one, on the piece it became.
    pub fn embed(
        &self,
        positions: &[[f64; 3]],
        faces: &[[u32; 3]],
        points: &[SurfacePoint],
    ) -> Vec<SurfacePoint> {
        // Vertices at the same place are one, as in a seam.
        let mut first = HashMap::<[u64; 3], u32>::new();
        let joined = positions
            .iter()
            .enumerate()
            .map(|(v, p)| {
                *first.entry(p.map(f64::to_bits)).or_insert(v as u32)
            })
            .collect::<Vec<_>>();
        let joined_faces = faces
            .iter()
            .map(|face| face.map(|v| joined[v as usize]))
            .collect::<Vec<_>>();
        let piece = pieces(positions.len(), &joined_faces);
        let mut groups = HashMap::<usize, Vec<[u32; 3]>>::new();
        for &face in &self.faces {
            let source = &self.sources[face[0] as usize];
            let corner = joined[source.corners[0] as usize];
            groups
                .entry(piece[corner as usize])
                .or_default()
                .push(face);
        }
        let surfaces = groups
            .iter()
            .map(|(&piece, faces)| {
                (piece, Surface::new(&self.positions, faces))
            })
            .collect::<HashMap<_, _>>();
        let whole = Surface::new(&self.positions, &self.faces);
        points
            .iter()
            .map(|point| {
                let v = joined[point.corners[0] as usize];
                surfaces
                    .get(&piece[v as usize])
                    .unwrap_or(&whole)
                    .closest(point.position(positions))
                    .0
            })
            .collect::<Vec<_>>()
    }
}

/// The original surface, for closest-point queries.
struct Surface<'a> {
    positions: &'a [[f64; 3]],
    faces: &'a [[u32; 3]],
    bvh: Bvh,
    /// Box of every node.
    boxes: Vec<[[f64; 3]; 2]>,
}

impl<'a> Surface<'a> {
    fn new(positions: &'a [[f64; 3]], faces: &'a [[u32; 3]]) -> Self {
        let points = positions
            .iter()
            .map(|p| p.map(|c| c as f32))
            .collect::<Vec<_>>();
        let bvh = Bvh::build(&points, faces);
        let mut boxes =
            vec![
                [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
                bvh.nodes.len()
            ];
        for i in (0..bvh.nodes.len()).rev() {
            let node = bvh.nodes[i];
            let mut out = boxes[i];
            let mut grow = |lo: [f64; 3], hi: [f64; 3]| {
                for k in 0..3 {
                    out[0][k] = out[0][k].min(lo[k]);
                    out[1][k] = out[1][k].max(hi[k]);
                }
            };
            if node.left < 0 {
                for j in node.start..node.start + node.count {
                    let face = faces[bvh.order[j as usize] as usize];
                    for v in face {
                        let p = positions[v as usize];
                        grow(p, p);
                    }
                }
            } else {
                for child in [node.left, node.right] {
                    let [lo, hi] = boxes[child as usize];
                    grow(lo, hi);
                }
            }
            boxes[i] = out;
        }
        Self {
            positions,
            faces,
            bvh,
            boxes,
        }
    }

    /// The closest point of the surface and its position.
    fn closest(&self, p: [f64; 3]) -> (SurfacePoint, [f64; 3]) {
        let distance_to = |i: usize| {
            let [lo, hi] = self.boxes[i];
            (0..3)
                .map(|k| {
                    (lo[k] - p[k]).max(p[k] - hi[k]).max(0.0).powi(2)
                })
                .sum::<f64>()
        };
        let mut best = f64::INFINITY;
        let mut found = (
            SurfacePoint {
                corners: [0; 3],
                weights: [1.0, 0.0, 0.0],
            },
            p,
        );
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            if distance_to(i) >= best {
                continue;
            }
            let node = self.bvh.nodes[i];
            if node.left >= 0 {
                let (l, r) =
                    (node.left as usize, node.right as usize);
                if distance_to(l) < distance_to(r) {
                    stack.extend([r, l]);
                } else {
                    stack.extend([l, r]);
                }
                continue;
            }
            for j in node.start..node.start + node.count {
                let face =
                    self.faces[self.bvh.order[j as usize] as usize];
                let [a, b, c] =
                    face.map(|v| self.positions[v as usize]);
                let weights = closest_on_triangle(p, a, b, c);
                let point = add(
                    add(scale(a, weights[0]), scale(b, weights[1])),
                    scale(c, weights[2]),
                );
                let offset = sub(p, point);
                let distance = dot(offset, offset);
                if distance < best {
                    best = distance;
                    found = (
                        SurfacePoint {
                            corners: face,
                            weights,
                        },
                        point,
                    );
                }
            }
        }
        found
    }
}

/// Barycentric weights of the point of a triangle closest to `p`,
/// after Ericson, *Real-Time Collision Detection*, 5.1.5.
fn closest_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> [f64; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let total = va + vb + vc;
    if total <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let (v, w) = (vb / total, vc / total);
    [1.0 - v - w, v, w]
}

fn key(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

/// The corner of `face` on neither end of the edge `a`, `b`.
fn opposite(face: [u32; 3], [a, b]: [u32; 2]) -> u32 {
    face.into_iter()
        .find(|&v| v != a && v != b)
        .expect("a triangle has a third corner")
}

/// `face` with the corner `from` replaced by `to`.
fn replaced(face: [u32; 3], from: u32, to: u32) -> [u32; 3] {
    face.map(|v| if v == from { to } else { v })
}

struct Mesh {
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
}

impl Mesh {
    /// A manifold copy of a surface.
    fn new(
        positions: &[[f64; 3]],
        faces: &[[u32; 3]],
        weld: f64,
    ) -> Self {
        let mut cells = HashMap::<[i64; 3], Vec<u32>>::new();
        let mut merged = Vec::with_capacity(positions.len());
        for (i, &p) in positions.iter().enumerate() {
            let cell = p.map(|c| (c / weld).floor() as i64);
            let near = (0..27)
                .filter_map(|k| {
                    cells.get(&[
                        cell[0] + k % 3 - 1,
                        cell[1] + k / 3 % 3 - 1,
                        cell[2] + k / 9 - 1,
                    ])
                })
                .flatten()
                .copied()
                .find(|&j| {
                    norm(sub(positions[j as usize], p)) < weld
                });
            match near {
                Some(j) => merged.push(j),
                None => {
                    cells.entry(cell).or_default().push(i as u32);
                    merged.push(i as u32);
                }
            }
        }
        let mut mesh = Self {
            positions: positions.to_vec(),
            faces: Vec::new(),
        };
        let mut faces = faces
            .iter()
            .map(|f| f.map(|v| merged[v as usize]))
            .filter(|&[a, b, c]| a != b && b != c && c != a)
            .collect::<Vec<_>>();
        // The larger faces at an edge stay.
        faces.sort_by(|&f, &g| mesh.area(g).total_cmp(&mesh.area(f)));
        let mut uses = HashMap::<[u32; 2], usize>::new();
        for face in faces {
            let [a, b, c] = face;
            let edges = [key(a, b), key(b, c), key(c, a)];
            if edges
                .iter()
                .any(|e| uses.get(e).is_some_and(|&n| n >= 2))
            {
                continue;
            }
            for edge in edges {
                *uses.entry(edge).or_default() += 1;
            }
            mesh.faces.push(face);
        }
        mesh
    }

    fn drop_pieces(&mut self, min_area: f64) {
        let piece = pieces(self.positions.len(), &self.faces);
        let mut areas = vec![0.0; self.positions.len()];
        for &face in &self.faces {
            areas[piece[face[0] as usize]] += self.area(face);
        }
        self.faces.retain(|face| {
            areas[piece[face[0] as usize]] >= min_area
        });
    }

    fn p(&self, v: u32) -> [f64; 3] {
        self.positions[v as usize]
    }

    fn length(&self, [a, b]: [u32; 2]) -> f64 {
        norm(sub(self.p(a), self.p(b)))
    }

    /// Normal of a face, twice its area long.
    fn normal(&self, [a, b, c]: [u32; 3]) -> [f64; 3] {
        let a = self.p(a);
        cross(sub(self.p(b), a), sub(self.p(c), a))
    }

    fn area(&self, face: [u32; 3]) -> f64 {
        0.5 * norm(self.normal(face))
    }

    /// Faces at every edge.
    fn edges(&self) -> HashMap<[u32; 2], Vec<usize>> {
        let mut edges = HashMap::<_, Vec<_>>::new();
        for (f, &[a, b, c]) in self.faces.iter().enumerate() {
            for edge in [key(a, b), key(b, c), key(c, a)] {
                edges.entry(edge).or_default().push(f);
            }
        }
        edges
    }

    /// Whether each vertex is on a boundary.
    fn boundary(
        &self,
        edges: &HashMap<[u32; 2], Vec<usize>>,
    ) -> Vec<bool> {
        let mut boundary = vec![false; self.positions.len()];
        for (edge, faces) in edges {
            if faces.len() == 1 {
                for &v in edge {
                    boundary[v as usize] = true;
                }
            }
        }
        boundary
    }

    /// Edges that pass `keep`, longest first.
    fn sorted_edges(
        &self,
        edges: &HashMap<[u32; 2], Vec<usize>>,
        keep: impl Fn(f64) -> bool,
    ) -> Vec<[u32; 2]> {
        let mut list = edges
            .keys()
            .map(|&edge| (self.length(edge), edge))
            .filter(|&(length, _)| keep(length))
            .collect::<Vec<_>>();
        list.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        list.into_iter().map(|(_, edge)| edge).collect::<Vec<_>>()
    }

    /// Splits the edges longer than `longest`.
    fn split(&mut self, longest: f64) {
        for _ in 0..8 {
            let edges = self.edges();
            let long = self.sorted_edges(&edges, |l| l > longest);
            if long.is_empty() {
                return;
            }
            let mut touched = HashSet::new();
            for edge in long {
                let sides = &edges[&edge];
                if sides.iter().any(|f| touched.contains(f)) {
                    continue;
                }
                let [a, b] = edge;
                let middle = self.positions.len() as u32;
                self.positions
                    .push(scale(add(self.p(a), self.p(b)), 0.5));
                for &f in sides {
                    let face = self.faces[f];
                    self.faces[f] = replaced(face, b, middle);
                    self.faces.push(replaced(face, a, middle));
                    touched.insert(f);
                }
            }
        }
    }

    /// Collapses the edges shorter than `shortest` that leave no edge
    /// longer than `longest`.
    fn collapse(&mut self, shortest: f64, longest: f64) {
        let edges = self.edges();
        let boundary = self.boundary(&edges);
        let mut at = vec![Vec::new(); self.positions.len()];
        for (f, face) in self.faces.iter().enumerate() {
            for &v in face {
                at[v as usize].push(f);
            }
        }
        let mut dead = vec![false; self.faces.len()];
        let mut short = self.sorted_edges(&edges, |l| l < shortest);
        short.reverse();
        for edge in short {
            let [a, b] = edge;
            let around = |v: u32, faces: &[[u32; 3]]| {
                at[v as usize]
                    .iter()
                    .flat_map(|&f| faces[f])
                    .filter(|&w| w != v)
                    .collect::<HashSet<_>>()
            };
            let (near_a, near_b) =
                (around(a, &self.faces), around(b, &self.faces));
            if !near_a.contains(&b) || self.length(edge) >= shortest {
                continue;
            }
            let sides = at[a as usize]
                .iter()
                .copied()
                .filter(|&f| self.faces[f].contains(&b))
                .collect::<Vec<_>>();
            // Anything else pinches the surface.
            if near_a.intersection(&near_b).count() != sides.len() {
                continue;
            }
            let (edge_a, edge_b) =
                (boundary[a as usize], boundary[b as usize]);
            if edge_a && edge_b && sides.len() != 1 {
                continue;
            }
            let goal = match (edge_a, edge_b) {
                (true, false) => self.p(a),
                (false, true) => self.p(b),
                _ => scale(add(self.p(a), self.p(b)), 0.5),
            };
            let fits =
                [(a, b), (b, a)].into_iter().all(|(v, other)| {
                    at[v as usize].iter().all(|&f| {
                        let face = self.faces[f];
                        if face.contains(&other) {
                            return true;
                        }
                        let before = self.normal(face);
                        let [x, y, z] = face.map(|w| {
                            if w == v { goal } else { self.p(w) }
                        });
                        let after = cross(sub(y, x), sub(z, x));
                        let longest_side = [(x, y), (y, z), (z, x)]
                            .into_iter()
                            .map(|(s, t)| norm(sub(s, t)))
                            .fold(0.0, f64::max);
                        longest_side <= longest
                            && dot(before, after)
                                >= 0.2 * norm(before) * norm(after)
                            && norm(after)
                                > 0.05 * longest_side * longest_side
                    })
                });
            if !fits {
                continue;
            }
            // `a` stays, so that a boundary keeps its flags.
            let (stay, go) =
                if edge_b && !edge_a { (b, a) } else { (a, b) };
            self.positions[stay as usize] = goal;
            for f in sides {
                dead[f] = true;
                for v in self.faces[f] {
                    at[v as usize].retain(|&g| g != f);
                }
            }
            for f in std::mem::take(&mut at[go as usize]) {
                self.faces[f] = replaced(self.faces[f], go, stay);
                at[stay as usize].push(f);
            }
        }
        let mut alive = dead.iter().map(|&d| !d);
        self.faces.retain(|_| alive.next().unwrap_or(true));
    }

    /// Flips the edges that are not Delaunay, where the surface is
    /// nearly flat.
    fn flip(&mut self) {
        for _ in 0..4 {
            let edges = self.edges();
            let mut all = edges.keys().copied().collect::<Vec<_>>();
            all.sort_unstable();
            let mut touched = HashSet::new();
            let mut made = HashSet::new();
            for edge in all {
                let &[f, g] = edges[&edge].as_slice() else {
                    continue;
                };
                if touched.contains(&f) || touched.contains(&g) {
                    continue;
                }
                let [a, b] = edge;
                let (one, two) = (self.faces[f], self.faces[g]);
                let (c, d) =
                    (opposite(one, edge), opposite(two, edge));
                let new = key(c, d);
                if c == d
                    || edges.contains_key(&new)
                    || made.contains(&new)
                {
                    continue;
                }
                let angle = |v: u32| {
                    let x = sub(self.p(a), self.p(v));
                    let y = sub(self.p(b), self.p(v));
                    norm(cross(x, y)).atan2(dot(x, y))
                };
                if angle(c) + angle(d) <= std::f64::consts::PI + 1e-6
                {
                    continue;
                }
                let flat = |f: [u32; 3], g: [u32; 3]| {
                    let (m, n) = (self.normal(f), self.normal(g));
                    dot(m, n) >= FLAT * norm(m) * norm(n)
                        && norm(m) > 0.0
                        && norm(n) > 0.0
                };
                // Replacing `b` in one face and `a` in the other
                // keeps both windings.
                let (first, second) =
                    (replaced(one, b, d), replaced(two, a, c));
                let sliver =
                    self.area(one).min(self.area(two)) < 1e-12;
                if !(sliver || flat(one, two)) || !flat(first, second)
                {
                    continue;
                }
                self.faces[f] = first;
                self.faces[g] = second;
                touched.extend([f, g]);
                made.insert(new);
            }
            if touched.is_empty() {
                return;
            }
        }
    }

    /// Moves each inner vertex towards the middle of its neighbours,
    /// along the surface.
    fn relax(&mut self, surface: &Surface) {
        let edges = self.edges();
        let boundary = self.boundary(&edges);
        let n = self.positions.len();
        let mut sum = vec![[0.0; 3]; n];
        let mut count = vec![0.0; n];
        for &[a, b] in edges.keys() {
            for (v, w) in [(a, b), (b, a)] {
                let v = v as usize;
                sum[v] = add(sum[v], self.p(w));
                count[v] += 1.0;
            }
        }
        let mut normals = vec![[0.0; 3]; n];
        for &face in &self.faces {
            let normal = self.normal(face);
            for v in face {
                let v = v as usize;
                normals[v] = add(normals[v], normal);
            }
        }
        for v in 0..n {
            let length = norm(normals[v]);
            if boundary[v] || count[v] == 0.0 || length == 0.0 {
                continue;
            }
            let p = self.positions[v];
            let normal = scale(normals[v], 1.0 / length);
            let offset = sub(scale(sum[v], 1.0 / count[v]), p);
            let along =
                sub(offset, scale(normal, dot(offset, normal)));
            self.positions[v] =
                surface.closest(add(p, scale(along, 0.5))).1;
        }
    }

    /// Drops the vertices no face uses.
    fn compact(&mut self) {
        let mut index = vec![u32::MAX; self.positions.len()];
        let mut kept = Vec::new();
        for v in self.faces.iter_mut().flatten() {
            let slot = &mut index[*v as usize];
            if *slot == u32::MAX {
                *slot = kept.len() as u32;
                kept.push(self.positions[*v as usize]);
            }
            *v = *slot;
        }
        self.positions = kept;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bumpy 1 m sheet of `side` x `side` vertices, with a sliver
    /// at one corner.
    fn sheet(side: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut positions = Vec::new();
        for i in 0..side {
            for j in 0..side {
                let (x, z) = (
                    i as f64 / (side - 1) as f64,
                    (j as f64 / (side - 1) as f64).powi(2),
                );
                positions.push([x, 0.05 * (6.0 * x).sin(), z]);
            }
        }
        let mut faces = Vec::new();
        let s = side as u32;
        for i in 0..s - 1 {
            for j in 0..s - 1 {
                let a = i * s + j;
                faces.push([a, a + 1, a + s]);
                faces.push([a + 1, a + s + 1, a + s]);
            }
        }
        (positions, faces)
    }

    #[test]
    fn triangles_come_out_manifold_and_of_one_size() {
        let (positions, faces) = sheet(24);
        let length = 0.05;
        let out = remesh(&positions, &faces, length);
        let mesh = Mesh {
            positions: out.positions.clone(),
            faces: out.faces.clone(),
        };
        let area =
            out.faces.iter().map(|&f| mesh.area(f)).sum::<f64>();
        let original = Mesh {
            positions: positions.clone(),
            faces: faces.clone(),
        };
        let expected =
            faces.iter().map(|&f| original.area(f)).sum::<f64>();
        assert!((area / expected - 1.0).abs() < 0.02, "{area}");
        for (edge, sides) in mesh.edges() {
            assert!(sides.len() <= 2);
            let l = mesh.length(edge);
            assert!(
                (0.3 * length..1.5 * length).contains(&l),
                "edge of {l}"
            );
        }
        for &face in &out.faces {
            // Every face still faces the way it did.
            assert!(mesh.normal(face)[1] > 0.0);
        }
    }

    #[test]
    fn sources_lie_on_the_vertices() {
        let (positions, faces) = sheet(12);
        let single = positions
            .iter()
            .map(|p| p.map(|c| c as f32))
            .collect::<Vec<_>>();
        let out = remesh(&positions, &faces, 0.08);
        for (p, source) in out.positions.iter().zip(&out.sources) {
            let total = source.weights.iter().sum::<f64>();
            assert!((total - 1.0).abs() < 1e-9);
            let q = source.interpolate(&single);
            let gap = (0..3)
                .map(|k| (p[k] - f64::from(q[k])).abs())
                .fold(0.0, f64::max);
            assert!(gap < 0.01, "{gap}");
        }
    }

    #[test]
    fn a_remeshed_surface_carries_the_original() {
        let (positions, faces) = sheet(12);
        let meshed = remesh(&positions, &faces, 0.06);
        let sim = meshed
            .positions
            .iter()
            .map(|p| p.map(|c| c as f32))
            .collect::<Vec<_>>();
        let (points, _) = subdivide(&positions, &faces, 0.05);
        assert!(points.len() > positions.len());
        let links = meshed.embed(&positions, &faces, &points);
        for (point, link) in points.iter().zip(links) {
            let p = point.position(&positions);
            let q = link.interpolate(&sim).map(f64::from);
            assert!(norm(sub(p, q)) < 0.02, "{p:?} {q:?}");
        }
    }

    #[test]
    fn subdividing_leaves_no_cracks_and_keeps_the_winding() {
        let (positions, faces) = sheet(6);
        let longest = 0.04;
        let (points, split) = subdivide(&positions, &faces, longest);
        let mesh = Mesh {
            positions: points
                .iter()
                .map(|point| point.position(&positions))
                .collect::<Vec<_>>(),
            faces: split,
        };
        let before = Mesh { positions, faces };
        let area = |mesh: &Mesh| {
            mesh.faces.iter().map(|&f| mesh.area(f)).sum::<f64>()
        };
        assert!((area(&mesh) - area(&before)).abs() < 1e-9);
        assert!(
            mesh.faces.iter().all(|&f| mesh.normal(f)[1] > 0.0)
                == before
                    .faces
                    .iter()
                    .all(|&f| before.normal(f)[1] > 0.0)
        );
        // An edge with one face is on the outline of the sheet.
        for (edge, sides) in mesh.edges() {
            assert!(mesh.length(edge) <= longest);
            if sides.len() == 1 {
                let outline = [0, 2].iter().any(|&k| {
                    edge.iter().all(|&v| mesh.p(v)[k].abs() < 1e-9)
                        || edge.iter().all(|&v| {
                            (mesh.p(v)[k] - 1.0).abs() < 1e-9
                        })
                });
                assert!(outline);
            }
        }
    }

    #[test]
    fn coarse_surfaces_are_kept_and_seams_welded() {
        // A square of two triangles that share no vertices.
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let faces = [[0, 1, 2], [3, 4, 5]];
        let welded = weld(&positions, &faces);
        assert_eq!(welded.positions.len(), 4);
        assert_eq!(welded.faces.len(), 2);
        assert!(remesh(&positions, &faces, 0.1).faces.len() > 100);
    }
}
