//! Bounding volume hierarchy over the body triangles, built once on
//! the CPU in level order so the GPU can refit it one level per
//! dispatch.

/// Largest number of triangles in a leaf.
pub const LEAF_SIZE: usize = 4;

/// One node: children for an inner node, a range of
/// [`Bvh::order`] for a leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    /// Left child, or -1 for a leaf.
    pub left: i32,
    pub right: i32,
    pub start: u32,
    pub count: u32,
}

/// Nodes in level order: every node of level `l` lies in `levels[l]`
/// and children follow their parents.
#[derive(Clone, Debug)]
pub struct Bvh {
    pub nodes: Vec<Node>,
    /// Triangle ids in leaf order.
    pub order: Vec<u32>,
    /// Node index range of every level, root first.
    pub levels: Vec<(u32, u32)>,
}

impl Bvh {
    /// Median split along the longest axis of the triangle centroids.
    pub fn build(
        points: &[[f32; 3]],
        triangles: &[[u32; 3]],
    ) -> Self {
        let centroids = triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| points[v as usize]);
                [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.0)
            })
            .collect::<Vec<_>>();
        let mut order =
            (0..triangles.len() as u32).collect::<Vec<_>>();
        // Ranges of `order` per node, built breadth first.
        let mut ranges = vec![(0usize, order.len())];
        let mut nodes = Vec::new();
        let mut levels = Vec::new();
        let mut level = vec![0usize];
        while !level.is_empty() {
            let start = nodes.len();
            levels.push((start as u32, (start + level.len()) as u32));
            let mut next = Vec::new();
            for &index in &level {
                let (lo, hi) = ranges[index];
                if hi - lo <= LEAF_SIZE {
                    nodes.push(Node {
                        left: -1,
                        right: -1,
                        start: lo as u32,
                        count: (hi - lo) as u32,
                    });
                    continue;
                }
                let slice = &mut order[lo..hi];
                let mut min = [f32::INFINITY; 3];
                let mut max = [f32::NEG_INFINITY; 3];
                for &t in slice.iter() {
                    for k in 0..3 {
                        min[k] = min[k].min(centroids[t as usize][k]);
                        max[k] = max[k].max(centroids[t as usize][k]);
                    }
                }
                let axis = (0..3)
                    .max_by(|&a, &b| {
                        (max[a] - min[a])
                            .total_cmp(&(max[b] - min[b]))
                    })
                    .unwrap_or(0);
                let mid = slice.len() / 2;
                slice.select_nth_unstable_by(mid, |a, b| {
                    centroids[*a as usize][axis]
                        .total_cmp(&centroids[*b as usize][axis])
                        .then(a.cmp(b))
                });
                let left = ranges.len();
                ranges.push((lo, lo + mid));
                ranges.push((lo + mid, hi));
                next.push(left);
                next.push(left + 1);
                nodes.push(Node {
                    left: 0,
                    right: 0,
                    start: lo as u32,
                    count: (hi - lo) as u32,
                });
            }
            level = next;
        }
        // Ranges are numbered in creation order, which is level
        // order, so the node of range r is r.
        let mut child = 1i32;
        for node in &mut nodes {
            if node.left >= 0 {
                node.left = child;
                node.right = child + 1;
                child += 2;
            }
        }
        Self {
            nodes,
            order,
            levels,
        }
    }

    /// Number of levels.
    pub fn depth(&self) -> usize {
        self.levels.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn children_follow_parents_and_leaves_cover_all() {
        let mut points = Vec::new();
        let mut triangles = Vec::new();
        for i in 0..100u32 {
            let x = i as f32;
            points.extend([
                [x, 0.0, 0.0],
                [x, 1.0, 0.0],
                [x, 0.0, 1.0],
            ]);
            triangles.push([3 * i, 3 * i + 1, 3 * i + 2]);
        }
        let bvh = Bvh::build(&points, &triangles);
        let mut seen = vec![false; triangles.len()];
        for (i, node) in bvh.nodes.iter().enumerate() {
            if node.left < 0 {
                for j in node.start..node.start + node.count {
                    seen[bvh.order[j as usize] as usize] = true;
                }
            } else {
                assert!(node.left as usize > i);
                let l = bvh.nodes[node.left as usize];
                let r = bvh.nodes[node.right as usize];
                assert_eq!(l.start, node.start);
                assert_eq!(l.count + r.count, node.count);
            }
        }
        assert!(seen.into_iter().all(|s| s));
        for (l, &(start, end)) in
            bvh.levels.iter().enumerate().skip(1)
        {
            assert_eq!(start, bvh.levels[l - 1].1);
            assert!(end > start);
        }
    }
}
