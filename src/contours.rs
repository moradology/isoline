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
fn weighted_term(d: f64, span: f64, coord: f64) -> f64 {
    let w = d / span;
    if w.is_normal() || d == 0.0 {
        w * coord
    } else {
        // `d / span` underflowed (zero or subnormal); divide `coord` by `span` first when
        // that ratio is normal to preserve full mantissa precision.
        let ratio = coord / span;
        if ratio.is_normal() {
            d * ratio
        } else if !ratio.is_finite() {
            // `coord / span` overflowed (`span < 1`, `d < 2^-1022`, `span > 2^-52`).
            // Exact power-of-two rescaling keeps both factors normal and finite.
            const SCALE: f64 = 18_014_398_509_481_984.0; // 2^54
            const INV_SCALE: f64 = 1.0 / SCALE; // 2^-54
            (d * SCALE) * ((coord * INV_SCALE) / span)
        } else {
            // Both `d / span` and `coord / span` are subnormal or zero, so `d < 4` and
            // `|coord| < 4`; multiplying first cannot overflow and avoids amplifying
            // subnormal rounding error in `coord / span`.
            (d * coord) / span
        }
    }
}

#[inline(always)]
fn interp_coord(a: f64, b: f64, d0: f64, d1: f64, span: f64) -> f64 {
    if a == b {
        return a;
    }
    // Opposite signs (or either endpoint zero): convex combination `w1 * a + w0 * b` is
    // strictly monotonic, symmetric, overflow-free, and cancellation-free near both endpoints.
    // Same nonzero sign: `b - a` cannot overflow; anchoring at the smaller-magnitude endpoint
    // (`|a| < |b|`) keeps both terms the same sign (zero cancellation), depends only on `(a, b)`
    // (no midpoint branch discontinuity, strictly monotonic in `z`), and is endpoint-swap symmetric.
    let res = if (a <= 0.0 && b >= 0.0) || (a >= 0.0 && b <= 0.0) {
        weighted_term(d1, span, a) + weighted_term(d0, span, b)
    } else if a.abs() < b.abs() {
        a + weighted_term(d0, span, b - a)
    } else {
        b + weighted_term(d1, span, a - b)
    };
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    res.clamp(lo, hi)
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
    let (d0, d1, span) = if denom.is_finite() {
        ((z - v0).abs(), (v1 - z).abs(), denom.abs())
    } else {
        let h0 = 0.5 * v0;
        let h1 = 0.5 * v1;
        let hz = 0.5 * z;
        ((hz - h0).abs(), (h1 - hz).abs(), (h1 - h0).abs())
    };
    // Monotonic, endpoint-swap-symmetric interpolation that avoids `1 - t` cancellation
    // near either endpoint and handles overflowing value/coordinate spans.
    [
        interp_coord(p0[0], p1[0], d0, d1, span),
        interp_coord(p0[1], p1[1], d0, d1, span),
    ]
}

#[derive(Clone, Copy)]
pub(crate) enum CellEdge {
    Top,
    Right,
    Bottom,
    Left,
}

/// Sign of the bilinear asymptotic decider. Exact ties connect TL to BR.
fn saddle_connected([tl, tr, br, bl]: [f64; 4], z: f64) -> bool {
    let ac = (tl - z) * (br - z);
    let bd = (tr - z) * (bl - z);
    // For normal products each side has two rounded differences and one
    // multiplication. Subnormal differences of binary64 inputs are exact.
    // Leave a conservative margin for all six roundings.
    if ac.is_normal() && bd.is_normal() && (ac - bd).abs() > 8.0 * f64::EPSILON * ac.max(bd) {
        return ac > bd;
    }
    exact_saddle([tl, tr, br, bl], z)
}

/// Expand the determinant before subtracting the level so even a rounded
/// difference or an overflowing product cannot turn a near tie into a tie.
#[cold]
fn exact_saddle([tl, tr, br, bl]: [f64; 4], z: f64) -> bool {
    // Every finite value is a signed integer times 2^(shift - 1074).
    fn parts(x: f64) -> (u128, usize) {
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as usize;
        let fraction = bits & ((1 << 52) - 1);
        let hidden = u64::from(exp != 0) << 52;
        (u128::from(hidden | fraction), exp.saturating_sub(1))
    }

    // Six signed products in units of 2^-2148. The maximum shift is
    // 2*2045 and each product has at most 106 bits. Base 2^30 leaves
    // room in i64 for six chunks shifted by up to 29 bits plus carry.
    const WIDTH: usize = 30;
    let mut digits = [0_i64; (4090_usize + 106).div_ceil(WIDTH)];
    for (x, y) in [(tl, br), (-tr, bl), (z, tr), (z, bl), (-z, tl), (-z, br)] {
        let (a, i) = parts(x);
        let (b, j) = parts(y);
        let mut product = a * b;
        let sign = if x.is_sign_negative() == y.is_sign_negative() {
            1
        } else {
            -1
        };
        let mut index = (i + j) / WIDTH;
        let offset = (i + j) % WIDTH;
        while product != 0 {
            let chunk = (product & ((1 << WIDTH) - 1)) as i64;
            digits[index] += sign * (chunk << offset);
            product >>= WIDTH;
            index += 1;
        }
    }
    // Arithmetic right shift propagates a borrow for negative sums.
    digits
        .into_iter()
        .fold(0_i64, |carry, digit| (carry + digit) >> WIDTH)
        >= 0
}

/// Directed isoline segments with the high side on the right in grid coordinates.
pub(super) fn level_segments(
    mask: u8,
    [tl, tr, br, bl]: [f64; 4],
    z: f64,
    mut emit: impl FnMut(CellEdge, CellEdge),
) {
    let tl_br_connected = || saddle_connected([tl, tr, br, bl], z);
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
    Ok(clean_chain(pts))
}

/// Collapse consecutive duplicate vertices and 180-degree backtracking spikes
/// (`A -> B -> A`, including across the closing seam of closed loops) that arise
/// when a contour level equals adjacent grid nodes along a zero-width ridge.
fn clean_chain(pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    let mut clean: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for p in pts {
        if clean.last() == Some(&p) {
            continue;
        }
        if clean.len() >= 2 && clean[clean.len() - 2] == p {
            clean.pop();
            continue;
        }
        clean.push(p);
    }

    if clean.len() >= 2 && clean.first() == clean.last() {
        clean.pop();
        let mut start = 0usize;
        let mut end = clean.len();
        while end - start >= 2 {
            if clean[start] == clean[end - 1] {
                end -= 1;
            } else if end - start >= 3 && clean[start + 1] == clean[end - 1] {
                start += 1;
            } else if end - start >= 3 && clean[start] == clean[end - 2] {
                end -= 1;
            } else {
                break;
            }
        }
        if end - start < 3 {
            return Vec::new();
        }
        let mut ring = Vec::with_capacity(end - start + 1);
        ring.extend_from_slice(&clean[start..end]);
        ring.push(clean[start]);
        return ring;
    }

    if clean.len() < 2 { Vec::new() } else { clean }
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
