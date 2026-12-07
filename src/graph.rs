//! The vertex graph the network aggregates over.

/// Incoming neighbours of every vertex in compressed sparse rows.
///
/// Each undirected edge appears in both directions and every vertex
/// has a self loop. The order of a row matches upstream
/// `MeshGraph.build`: sources of forward edges, then sources of
/// reversed edges, then the vertex itself, each in edge order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshGraph {
    pub neighbors: Vec<u32>,
    pub row_ptr: Vec<u32>,
}

impl MeshGraph {
    /// Builds the graph from undirected edges.
    pub fn from_edges(edges: &[[u32; 2]], vertices: usize) -> Self {
        let directed = edges
            .iter()
            .map(|&[a, b]| (a, b))
            .chain(edges.iter().map(|&[a, b]| (b, a)))
            .chain((0..vertices as u32).map(|v| (v, v)));
        let mut row_ptr = vec![0u32; vertices + 1];
        for (_, destination) in directed.clone() {
            row_ptr[destination as usize + 1] += 1;
        }
        for v in 0..vertices {
            row_ptr[v + 1] += row_ptr[v];
        }
        let mut cursor = row_ptr[..vertices].to_vec();
        let mut neighbors = vec![0u32; row_ptr[vertices] as usize];
        for (source, destination) in directed {
            let slot = &mut cursor[destination as usize];
            neighbors[*slot as usize] = source;
            *slot += 1;
        }
        Self { neighbors, row_ptr }
    }

    /// Builds the graph from triangles.
    pub fn from_triangles(
        faces: &[[u32; 3]],
        vertices: usize,
    ) -> Self {
        Self::from_edges(&unique_edges(faces), vertices)
    }

    /// Number of vertices.
    pub fn vertices(&self) -> usize {
        self.row_ptr.len() - 1
    }

    /// Incoming neighbours of one vertex, itself included.
    pub fn row(&self, vertex: usize) -> &[u32] {
        let start = self.row_ptr[vertex] as usize;
        let end = self.row_ptr[vertex + 1] as usize;
        &self.neighbors[start..end]
    }

    /// Largest row length.
    pub fn max_degree(&self) -> usize {
        (0..self.vertices())
            .map(|v| self.row(v).len())
            .max()
            .unwrap_or(0)
    }
}

/// The unique edges of a triangle mesh as sorted `[low, high]` pairs
/// in lexicographic order.
pub fn unique_edges(faces: &[[u32; 3]]) -> Vec<[u32; 2]> {
    let mut edges = faces
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
        .map(|[a, b]| [a.min(b), a.max(b)])
        .collect::<Vec<_>>();
    edges.sort_unstable();
    edges.dedup();
    edges
}
