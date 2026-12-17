//! Discrete raster polygonization.
//!
//! Traces exact orthogonal pixel-corner grid edges (no diagonal marching-squares bevels),
//! merges collinear run-length boundaries, excludes non-finite/nodata pixels, and nests
//! interior holes inside their enclosing exterior rings.

use std::collections::{BTreeMap, HashMap};

use crate::geom::shoelace_2x_i128;
use crate::grid::{Raster, Scalar};
use crate::isobands::{TracedRing, nest_rings};
use crate::limits::Budget;
use crate::{ClassPolygons, Error, Limits};

/// Polygonize the pixel classes of `grid` (origin at the `(0, 0)` pixel corner) along exact
/// pixel-corner edges.
///
/// Directed pixel-corner edges are charged against the edge budget while they are collected,
/// so adversarial rasters (e.g. a checkerboard, four edges per pixel) fail with bounded peak
/// memory instead of materializing the full edge graph before the vertex cap is checked.
pub(crate) fn polygonize<T: Scalar>(
    grid: &Raster<'_, T>,
    limits: Limits,
) -> Result<Vec<ClassPolygons>, Error> {
    let mut budget = Budget::new(limits);
    let mut by_class = Edges::new();
    collect(grid, 0..grid.height, 0, &mut by_class, &mut budget)?;
    finish(grid, by_class, &mut budget)
}
pub(crate) type Edges = BTreeMap<i64, Vec<([u32; 2], [u32; 2])>>;
pub(crate) fn collect<T: Scalar>(
    grid: &Raster<'_, T>,
    rows: std::ops::Range<usize>,
    offset: usize,
    by_class: &mut Edges,
    budget: &mut Budget,
) -> Result<(), Error> {
    let w = grid.width;
    let h = grid.height;
    // Classify pixels on the fly (no `O(W * H)` side table allocated before the budget is
    // charged): finite in-range values round to their `i64` class, everything else is nodata.
    let class_at = |i: usize| -> Option<i64> {
        let v = grid.sample(i - offset * w);
        (v.is_finite() && v >= (i64::MIN as f64) && v < -(i64::MIN as f64))
            .then(|| v.round() as i64)
    };

    // Collect directed CW pixel-corner edges per discrete class in one O(W * H) pass.

    for r in rows {
        let rr = r as u32;
        for c in 0..w {
            let Some(cls) = class_at(r * w + c) else {
                continue;
            };
            let cc = c as u32;
            let edges = by_class.entry(cls).or_default();
            let before = edges.len();
            // Top
            if r == 0 || class_at((r - 1) * w + c) != Some(cls) {
                edges.push(([cc, rr], [cc + 1, rr]));
            }
            // Right
            if c + 1 == w || class_at(r * w + (c + 1)) != Some(cls) {
                edges.push(([cc + 1, rr], [cc + 1, rr + 1]));
            }
            // Bottom
            if r + 1 == h || class_at((r + 1) * w + c) != Some(cls) {
                edges.push(([cc + 1, rr + 1], [cc, rr + 1]));
            }
            // Left
            if c == 0 || class_at(r * w + (c - 1)) != Some(cls) {
                edges.push(([cc, rr + 1], [cc, rr]));
            }
            budget.charge_edges(edges.len() - before)?;
        }
    }

    Ok(())
}

// Outgoing edges mark transitions out of this class around the four
// incident pixels. At most two are possible (diagonally opposite pixels).
// usize::MAX cannot be an index in the edge vector.
struct EdgeSlots([usize; 2]);

impl Default for EdgeSlots {
    fn default() -> Self {
        Self([usize::MAX; 2])
    }
}

impl EdgeSlots {
    fn push(&mut self, idx: usize) -> Result<(), Error> {
        let slot = self
            .0
            .iter_mut()
            .find(|i| **i == usize::MAX)
            .ok_or(Error::Topology(
                "more than two outgoing edges at a pixel corner",
            ))?;
        *slot = idx;
        Ok(())
    }

    fn as_slice(&self) -> &[usize] {
        match self.0 {
            [usize::MAX, _] => &[],
            [_, usize::MAX] => &self.0[..1],
            _ => &self.0,
        }
    }
}

pub(crate) fn finish<T: Scalar>(
    grid: &Raster<'_, T>,
    by_class: Edges,
    budget: &mut Budget,
) -> Result<Vec<ClassPolygons>, Error> {
    let mut out = Vec::with_capacity(by_class.len());
    let mut out_adj: HashMap<[u32; 2], EdgeSlots> = HashMap::new();
    let mut visited: Vec<bool> = Vec::new();
    let mut corner_loop: Vec<[u32; 2]> = Vec::new();
    let mut junctions: HashMap<[u32; 2], usize> = HashMap::new();
    let mut simplified: Vec<[i32; 2]> = Vec::new();

    for (cls, edges) in by_class {
        if edges.is_empty() {
            continue;
        }
        // `clear()` is O(capacity); a huge background class would otherwise tax every
        // later small class.
        if out_adj.capacity() > 4 * edges.len().max(16) {
            out_adj = HashMap::new();
        } else {
            out_adj.clear();
        }
        for (idx, &(u, _)) in edges.iter().enumerate() {
            out_adj.entry(u).or_default().push(idx)?;
        }

        visited.clear();
        visited.resize(edges.len(), false);
        let mut raw_rings: Vec<TracedRing> = Vec::new();

        let mut emit_cycle = |loop_pts: &[[u32; 2]]| -> Result<(), Error> {
            // Merge collinear vertices along straight orthogonal pixel runs.
            let n = loop_pts.len();
            simplified.clear();
            for i in 0..n {
                let p = loop_pts[(i + n - 1) % n];
                let c = loop_pts[i];
                let q = loop_pts[(i + 1) % n];
                let dx1 = i64::from(c[0]) - i64::from(p[0]);
                let dy1 = i64::from(c[1]) - i64::from(p[1]);
                let dx2 = i64::from(q[0]) - i64::from(c[0]);
                let dy2 = i64::from(q[1]) - i64::from(c[1]);
                if dx1 * dy2 - dy1 * dx2 != 0 {
                    simplified.push([c[0] as i32, c[1] as i32]);
                }
            }
            if simplified.len() < 3 {
                return Ok(());
            }
            let area2 = shoelace_2x_i128(&simplified);
            if area2 == 0 {
                return Ok(());
            }

            budget.charge_vertices(simplified.len() + 1)?;

            let closed = || simplified.iter().chain(&simplified[..1]);
            raw_rings.push(TracedRing {
                world: closed()
                    .map(|&[gc, gr]| grid.node_xy(gc as usize, gr as usize))
                    .collect(),
                grid: closed().map(|p| p.map(f64::from)).collect(),
                area2: area2 as f64,
                // Integer corners: the area is exact.
                noise: 0.0,
                // Monotone per-axis maps preserve the orientation of orthogonal rings exactly.
                visible: true,
            });
            Ok(())
        };

        for start_idx in 0..edges.len() {
            if visited[start_idx] {
                continue;
            }
            visited[start_idx] = true;
            let (start_v, mut cur_v) = edges[start_idx];
            let mut prev_v = start_v;
            corner_loop.clear();
            corner_loop.push(start_v);
            if cur_v != start_v {
                corner_loop.push(cur_v);
            }

            // Only corners with multiple outgoing edges can recur on the active walk.
            junctions.clear();
            while cur_v != start_v {
                let Some(cands) = out_adj.get(&cur_v).map(EdgeSlots::as_slice) else {
                    break;
                };
                if cands.len() > 1 {
                    let pos = corner_loop.len() - 1;
                    if let Some(&first) = junctions.get(&cur_v) {
                        emit_cycle(&corner_loop[first..pos])?;
                        for p in &corner_loop[first + 1..pos] {
                            junctions.remove(p);
                        }
                        corner_loop.truncate(first + 1);
                    } else {
                        junctions.insert(cur_v, pos);
                    }
                }
                let grid_point = |p: [u32; 2]| p.map(|v| f64::from(v as i32));
                let Some(next_idx) = super::take_rightmost_unvisited(
                    grid_point(prev_v),
                    grid_point(cur_v),
                    cands,
                    &mut visited,
                    |i| grid_point(edges[i].1),
                ) else {
                    break;
                };
                let (_, nv) = edges[next_idx];
                prev_v = cur_v;
                cur_v = nv;
                if cur_v != start_v {
                    corner_loop.push(cur_v);
                }
            }

            if cur_v != start_v || corner_loop.len() < 3 {
                continue;
            }

            emit_cycle(&corner_loop)?;
        }

        let polygons = nest_rings(raw_rings)?;
        if !polygons.is_empty() {
            out.push(ClassPolygons {
                class: cls,
                polygons,
            });
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests;
