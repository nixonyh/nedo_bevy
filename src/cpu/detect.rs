//! Reference cloth pair search on the CPU: every vertex-triangle and
//! edge-edge pair closer than the query radius, excluding pairs that
//! share a vertex, as upstream `GridQuery` with one filter ring.

use std::collections::HashMap;

use crate::cpu::contact::{
    point_triangle_distance, segment_distance,
};

/// Pairs as rows: faces near each vertex, vertices near each face and
/// edges near each edge.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub vertex_faces: Vec<Vec<u32>>,
    pub face_vertices: Vec<Vec<u32>>,
    pub edge_edges: Vec<Vec<u32>>,
}

impl Rows {
    /// Number of vertex-triangle and edge-edge pairs, each counted
    /// once.
    pub fn pair_counts(&self) -> (usize, usize) {
        let vt =
            self.vertex_faces.iter().map(Vec::len).sum::<usize>();
        let ee =
            self.edge_edges.iter().map(Vec::len).sum::<usize>() / 2;
        (vt, ee)
    }
}

fn lower_upper(points: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

fn gap(
    lo0: [f64; 3],
    hi0: [f64; 3],
    lo1: [f64; 3],
    hi1: [f64; 3],
) -> f64 {
    let mut sq = 0.0;
    for k in 0..3 {
        let g = (lo0[k] - hi1[k]).max(lo1[k] - hi0[k]).max(0.0);
        sq += g * g;
    }
    sq.sqrt()
}

/// Finds all pairs within `radius`.
pub fn detect(
    x: &[[f64; 3]],
    faces: &[[u32; 3]],
    edges: &[[u32; 2]],
    radius: f64,
    edge_epsilon: f64,
) -> Rows {
    let face_boxes = faces
        .iter()
        .map(|f| lower_upper(&f.map(|v| x[v as usize])))
        .collect::<Vec<_>>();
    let edge_boxes = edges
        .iter()
        .map(|e| lower_upper(&e.map(|v| x[v as usize])))
        .collect::<Vec<_>>();
    let extent = face_boxes
        .iter()
        .chain(&edge_boxes)
        .map(|(lo, hi)| {
            (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max)
        })
        .fold(0.0, f64::max);
    let cell = radius + extent;
    let key = |p: [f64; 3]| p.map(|c| (c / cell).floor() as i64);
    let mut face_grid = HashMap::<[i64; 3], Vec<u32>>::new();
    for (f, (lo, _)) in face_boxes.iter().enumerate() {
        face_grid.entry(key(*lo)).or_default().push(f as u32);
    }
    let mut edge_grid = HashMap::<[i64; 3], Vec<u32>>::new();
    for (e, (lo, _)) in edge_boxes.iter().enumerate() {
        edge_grid.entry(key(*lo)).or_default().push(e as u32);
    }
    let near = |grid: &HashMap<[i64; 3], Vec<u32>>,
                lo: [f64; 3],
                hi: [f64; 3]| {
        let a = key(lo.map(|c| c - cell));
        let b = key(hi.map(|c| c + cell));
        let mut out = Vec::new();
        for i in a[0]..=b[0] {
            for j in a[1]..=b[1] {
                for k in a[2]..=b[2] {
                    if let Some(list) = grid.get(&[i, j, k]) {
                        out.extend(list);
                    }
                }
            }
        }
        out
    };

    let mut rows = Rows {
        vertex_faces: vec![Vec::new(); x.len()],
        face_vertices: vec![Vec::new(); faces.len()],
        edge_edges: vec![Vec::new(); edges.len()],
    };
    for (v, p) in x.iter().enumerate() {
        for f in near(&face_grid, *p, *p) {
            let face = faces[f as usize];
            if face.contains(&(v as u32)) {
                continue;
            }
            let (lo, hi) = face_boxes[f as usize];
            if gap(*p, *p, lo, hi) >= radius {
                continue;
            }
            let [a, b, c] = face.map(|i| x[i as usize]);
            if point_triangle_distance(*p, a, b, c) < radius {
                rows.vertex_faces[v].push(f);
                rows.face_vertices[f as usize].push(v as u32);
            }
        }
    }
    for (e, edge) in edges.iter().enumerate() {
        let (lo, hi) = edge_boxes[e];
        for o in near(&edge_grid, lo, hi) {
            if o as usize <= e {
                continue;
            }
            let other = edges[o as usize];
            if edge.iter().any(|v| other.contains(v)) {
                continue;
            }
            let (olo, ohi) = edge_boxes[o as usize];
            if gap(lo, hi, olo, ohi) >= radius {
                continue;
            }
            let [a, b] = edge.map(|i| x[i as usize]);
            let [c, d] = other.map(|i| x[i as usize]);
            if segment_distance(a, b, c, d, edge_epsilon) < radius {
                rows.edge_edges[e].push(o);
                rows.edge_edges[o as usize].push(e as u32);
            }
        }
    }
    for row in rows
        .vertex_faces
        .iter_mut()
        .chain(&mut rows.face_vertices)
        .chain(&mut rows.edge_edges)
    {
        row.sort_unstable();
    }
    rows
}
