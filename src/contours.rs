//! Marching-squares isoline extraction with bilinear saddle disambiguation and canonical
//! grid-edge topological segment chaining.

use std::collections::HashMap;

use crate::error::check_finite;
use crate::grid::{Raster, Scalar};
use crate::limits::Budget;
use crate::{Contour, Error, Limits};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum EdgeAxis {
    /// Horizontal grid edge between `(col, row)` and `(col + 1, row)`.
    H,
    /// Vertical grid edge between `(col, row)` and `(col, row + 1)`.
    V,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct EdgeKey {
    pub(crate) axis: EdgeAxis,
    pub(crate) row: u32,
    pub(crate) col: u32,
}

#[inline(always)]
pub(crate) fn interp_edge(p0: [f64; 2], v0: f64, p1: [f64; 2], v1: f64, z: f64) -> [f64; 2] {
    if z == v0 {
        return p0;
    }
    if z == v1 {
        return p1;
    }
    let denom = v1 - v0;
    let t = if denom.is_finite() {
        (z - v0) / denom
    } else {
        (0.5 * z - 0.5 * v0) / (0.5 * v1 - 0.5 * v0)
    };
    [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])]
}

#[derive(Clone, Copy)]
pub(crate) enum CellEdge {
    Top,
    Right,
    Bottom,
    Left,
}

/// Directed isoline segments with the high side on the right in grid coordinates.
pub(super) fn level_segments(
    mask: u8,
    [tl, tr, br, bl]: [f64; 4],
    z: f64,
    mut emit: impl FnMut(CellEdge, CellEdge),
) {
    // Bilinear asymptotic decider. An exact tie connects TL to BR.
    let tl_br_connected = || {
        let [a, b, c, d] = [tl, tr, br, bl].map(|v| (v - z).abs());
        let (ac, bd) = (a * c, b * d);
        if ac == bd && (ac == 0.0 || ac.is_infinite()) {
            // Compare the products as ratios if they both underflowed or overflowed.
            if a == 0.0 || c == 0.0 {
                return b == 0.0 || d == 0.0;
            }
            a / b >= d / c
        } else {
            ac >= bd
        }
    };
    match mask {
        1 => emit(CellEdge::Left, CellEdge::Bottom),
        14 => emit(CellEdge::Bottom, CellEdge::Left),
        2 => emit(CellEdge::Bottom, CellEdge::Right),
        13 => emit(CellEdge::Right, CellEdge::Bottom),
        3 => emit(CellEdge::Left, CellEdge::Right),
        12 => emit(CellEdge::Right, CellEdge::Left),
        4 => emit(CellEdge::Right, CellEdge::Top),
        11 => emit(CellEdge::Top, CellEdge::Right),
        6 => emit(CellEdge::Bottom, CellEdge::Top),
        9 => emit(CellEdge::Top, CellEdge::Bottom),
        7 => emit(CellEdge::Left, CellEdge::Top),
        8 => emit(CellEdge::Top, CellEdge::Left),
        5 => {
            if tl_br_connected() {
                emit(CellEdge::Right, CellEdge::Top);
                emit(CellEdge::Left, CellEdge::Bottom);
            } else {
                emit(CellEdge::Left, CellEdge::Top);
                emit(CellEdge::Right, CellEdge::Bottom);
            }
        }
        10 => {
            if tl_br_connected() {
                emit(CellEdge::Top, CellEdge::Right);
                emit(CellEdge::Bottom, CellEdge::Left);
            } else {
                emit(CellEdge::Top, CellEdge::Left);
                emit(CellEdge::Bottom, CellEdge::Right);
            }
        }
        _ => {}
    }
}

struct Segment {
    e0: EdgeKey,
    p0: [f64; 2],
    e1: EdgeKey,
    p1: [f64; 2],
}

/// Inline 2-slot segment adjacency for a grid edge.
///
/// Every marching-squares grid edge is shared by at most two adjacent cells, so storing up to
/// two segment indices inline eliminates millions of per-edge `Vec` heap allocations.
///
/// Uses `usize` indices so segment counts on 64-bit grids cannot collide with `EMPTY` or wrap.
#[derive(Clone, Copy)]
struct EdgeSlots([usize; 2]);

impl EdgeSlots {
    const EMPTY: usize = usize::MAX;

    #[inline]
    fn new(first: usize) -> Self {
        debug_assert_ne!(first, Self::EMPTY);
        Self([first, Self::EMPTY])
    }

    #[inline]
    fn push(&mut self, seg: usize) {
        debug_assert_ne!(seg, Self::EMPTY);
        if self.0[0] == Self::EMPTY {
            self.0[0] = seg;
        } else {
            debug_assert_eq!(
                self.0[1],
                Self::EMPTY,
                "grid edge shared by more than two contour segments"
            );
            self.0[1] = seg;
        }
    }

    #[inline]
    fn single(self) -> Option<usize> {
        (self.0[0] != Self::EMPTY && self.0[1] == Self::EMPTY).then_some(self.0[0])
    }

    #[inline]
    fn next_unvisited(self, visited: &[bool]) -> Option<usize> {
        let a = self.0[0];
        if a != Self::EMPTY && !visited[a] {
            return Some(a);
        }
        let b = self.0[1];
        if b != Self::EMPTY && !visited[b] {
            return Some(b);
        }
        None
    }
}

/// March all requested `levels` across `grid` and stitch segments into topological chains.
///
/// Segments are charged against the edge budget (and, since every segment becomes at least
/// one output vertex, against the vertex cap) as they are collected, so noisy grids fail
/// before the full segment graph is materialized.
pub(crate) fn march<T: Scalar>(
    grid: &Raster<'_, T>,
    levels: &[f64],
    limits: Limits,
) -> Result<Vec<Contour>, Error> {
    check_finite(levels)?;
    let w = grid.width;
    let h = grid.height;
    let mut budget = Budget::new(limits, true);

    let mut segs: Vec<Segment> = Vec::new();
    let mut adj: HashMap<EdgeKey, EdgeSlots> = HashMap::new();
    let mut visited: Vec<bool> = Vec::new();
    let mut open_starts: Vec<(EdgeKey, usize)> = Vec::new();
    let mut out = Vec::new();

    for &z in levels {
        segs.clear();
        adj.clear();

        let edge_vertex = |axis_edge: CellEdge,
                           c: usize,
                           r: usize,
                           tl: f64,
                           tr: f64,
                           br: f64,
                           bl: f64|
         -> (EdgeKey, [f64; 2]) {
            match axis_edge {
                CellEdge::Top => (
                    EdgeKey {
                        axis: EdgeAxis::H,
                        row: r as u32,
                        col: c as u32,
                    },
                    interp_edge(grid.node_xy(c, r), tl, grid.node_xy(c + 1, r), tr, z),
                ),
                CellEdge::Right => (
                    EdgeKey {
                        axis: EdgeAxis::V,
                        row: r as u32,
                        col: (c + 1) as u32,
                    },
                    interp_edge(
                        grid.node_xy(c + 1, r),
                        tr,
                        grid.node_xy(c + 1, r + 1),
                        br,
                        z,
                    ),
                ),
                CellEdge::Bottom => (
                    EdgeKey {
                        axis: EdgeAxis::H,
                        row: (r + 1) as u32,
                        col: c as u32,
                    },
                    interp_edge(
                        grid.node_xy(c, r + 1),
                        bl,
                        grid.node_xy(c + 1, r + 1),
                        br,
                        z,
                    ),
                ),
                CellEdge::Left => (
                    EdgeKey {
                        axis: EdgeAxis::V,
                        row: r as u32,
                        col: c as u32,
                    },
                    interp_edge(grid.node_xy(c, r), tl, grid.node_xy(c, r + 1), bl, z),
                ),
            }
        };

        for r in 0..h - 1 {
            let row0 = &grid.values[r * w..(r + 1) * w];
            let row1 = &grid.values[(r + 1) * w..(r + 2) * w];
            for c in 0..w - 1 {
                let tl = row0[c].to_f64();
                let tr = row0[c + 1].to_f64();
                let br = row1[c + 1].to_f64();
                let bl = row1[c].to_f64();
                // Skip quads touching nodata / non-finite cells so lines terminate cleanly at voids.
                if !(tl.is_finite() && tr.is_finite() && br.is_finite() && bl.is_finite()) {
                    continue;
                }
                let mask = ((tl >= z) as u8) << 3
                    | ((tr >= z) as u8) << 2
                    | ((br >= z) as u8) << 1
                    | ((bl >= z) as u8);
                if mask == 0 || mask == 15 {
                    continue;
                }

                let before = segs.len();
                let mut push_pair = |ea: CellEdge, eb: CellEdge| {
                    let (k0, p0) = edge_vertex(ea, c, r, tl, tr, br, bl);
                    let (k1, p1) = edge_vertex(eb, c, r, tl, tr, br, bl);
                    let idx = segs.len();
                    segs.push(Segment {
                        e0: k0,
                        p0,
                        e1: k1,
                        p1,
                    });
                    adj.entry(k0)
                        .and_modify(|s| s.push(idx))
                        .or_insert_with(|| EdgeSlots::new(idx));
                    adj.entry(k1)
                        .and_modify(|s| s.push(idx))
                        .or_insert_with(|| EdgeSlots::new(idx));
                };

                level_segments(mask, [tl, tr, br, bl], z, &mut push_pair);
                budget.charge_edges(segs.len() - before)?;
            }
        }

        if segs.is_empty() {
            continue;
        }

        let lines = chain_segments(&segs, &adj, &mut visited, &mut open_starts, &mut budget)?;
        if !lines.is_empty() {
            out.push(Contour { level: z, lines });
        }
    }

    Ok(out)
}

fn walk_chain(
    segs: &[Segment],
    adj: &HashMap<EdgeKey, EdgeSlots>,
    visited: &mut [bool],
    start_seg: usize,
    start_edge: EdgeKey,
    budget: &mut Budget,
) -> Result<Vec<[f64; 2]>, Error> {
    visited[start_seg] = true;
    let s0 = &segs[start_seg];
    let (first_pt, mut cur_pt, mut cur_edge) = if s0.e0 == start_edge {
        (s0.p0, s0.p1, s0.e1)
    } else {
        (s0.p1, s0.p0, s0.e0)
    };
    let mut pts = vec![first_pt, cur_pt];
    budget.charge_vertices(2)?;

    while let Some(&slots) = adj.get(&cur_edge) {
        let Some(ns) = slots.next_unvisited(visited) else {
            if cur_edge == start_edge && pts.len() >= 3 {
                pts.push(pts[0]);
                budget.charge_vertices(1)?;
            }
            break;
        };
        visited[ns] = true;
        let seg = &segs[ns];
        let (next_pt, next_edge) = if seg.e0 == cur_edge {
            (seg.p1, seg.e1)
        } else {
            (seg.p0, seg.e0)
        };
        cur_pt = next_pt;
        cur_edge = next_edge;
        if cur_edge == start_edge && pts.len() >= 2 {
            pts.push(pts[0]);
            budget.charge_vertices(1)?;
            break;
        }
        pts.push(cur_pt);
        budget.charge_vertices(1)?;
    }
    pts.dedup();
    Ok(pts)
}

fn chain_segments(
    segs: &[Segment],
    adj: &HashMap<EdgeKey, EdgeSlots>,
    visited: &mut Vec<bool>,
    open_starts: &mut Vec<(EdgeKey, usize)>,
    budget: &mut Budget,
) -> Result<Vec<Vec<[f64; 2]>>, Error> {
    visited.clear();
    visited.resize(segs.len(), false);
    let mut chains = Vec::new();

    // Pass 1: open polylines anchored at degree-1 boundary / nodata endpoints (sorted deterministically).
    open_starts.clear();
    open_starts.extend(
        adj.iter()
            .filter_map(|(&ek, &slots)| slots.single().map(|seg_i| (ek, seg_i))),
    );
    open_starts.sort_unstable_by_key(|&(ek, seg_i)| {
        let ax = match ek.axis {
            EdgeAxis::H => 0u8,
            EdgeAxis::V => 1u8,
        };
        (ax, ek.row, ek.col, seg_i)
    });
    for &(ek, seg_i) in open_starts.iter() {
        if !visited[seg_i] {
            chains.push(walk_chain(segs, adj, visited, seg_i, ek, budget)?);
        }
    }

    // Pass 2: remaining interior closed rings.
    for (seg_i, seg) in segs.iter().enumerate() {
        if !visited[seg_i] {
            chains.push(walk_chain(segs, adj, visited, seg_i, seg.e0, budget)?);
        }
    }

    chains.retain(|line| line.len() >= 2);
    Ok(chains)
}

#[cfg(test)]
mod tests;
