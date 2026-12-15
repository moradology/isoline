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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ContourVertex {
    Corner { row: u32, col: u32 },
    Edge(EdgeKey),
}

#[derive(Debug)]
struct DirSeg {
    u: ContourVertex,
    v: ContourVertex,
    pu: [f64; 2],
    pv: [f64; 2],
    /// Position in `(col_f, row_f)` Y-down grid index space for rightmost-turn disambiguation.
    gu: [f64; 2],
    gv: [f64; 2],
}

/// Inline 2-slot outgoing segment adjacency for a contour vertex.
///
/// Every grid edge has at most 1 outgoing contour half-edge, and every grid corner has at
/// most 2 outgoing non-degenerate contour half-edges (at most two `< z` to `>= z` transitions
/// around its 4-neighbor cycle). Storing up to two segment indices inline eliminates per-vertex
/// `Vec` heap allocations.
///
/// Uses `usize` indices so segment counts on 64-bit grids cannot collide with `EMPTY` or wrap.
#[derive(Debug, Clone, Copy)]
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
                "contour vertex has more than two outgoing segments"
            );
            self.0[1] = seg;
        }
    }

    #[inline]
    fn len(self) -> usize {
        usize::from(self.0[0] != Self::EMPTY) + usize::from(self.0[1] != Self::EMPTY)
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        &self.0[..self.len()]
    }

    #[inline]
    fn remove_matching(&mut self, pred: impl Fn(usize) -> bool) -> Option<usize> {
        if self.0[0] != Self::EMPTY && pred(self.0[0]) {
            let removed = self.0[0];
            self.0[0] = self.0[1];
            self.0[1] = Self::EMPTY;
            return Some(removed);
        }
        if self.0[1] != Self::EMPTY && pred(self.0[1]) {
            let removed = self.0[1];
            self.0[1] = Self::EMPTY;
            return Some(removed);
        }
        None
    }

    #[cfg(test)]
    #[inline]
    fn single(self) -> Option<usize> {
        (self.0[0] != Self::EMPTY && self.0[1] == Self::EMPTY).then_some(self.0[0])
    }
}

/// Reusable contour workspace. Retains capacity for the chunk index, the largest
/// level's segment graph and the longest chain, without borrowing the grid.
#[derive(Debug, Default)]
pub struct ContourScratch {
    ranges: Vec<(f64, f64)>,
    verts: Vec<ContourVertex>,
    pts: Vec<[f64; 2]>,
    g_pts: Vec<[f64; 2]>,
    ring: Vec<[f64; 2]>,
    segs: Vec<DirSeg>,
    canceled: Vec<bool>,
    out_adj: HashMap<ContourVertex, EdgeSlots>,
    in_deg: HashMap<ContourVertex, usize>,
    visited: Vec<bool>,
    open_starts: Vec<(ContourVertex, usize)>,
    junctions: HashMap<ContourVertex, usize>,
}

impl ContourScratch {
    /// Like [`NodeGrid::visit_contours_with_limits`](crate::NodeGrid::visit_contours_with_limits),
    /// reusing this workspace across calls, including after errors.
    pub fn visit<T: Scalar>(
        &mut self,
        grid: &crate::NodeGrid<'_, T>,
        levels: &[f64],
        limits: Limits,
        mut emit: impl FnMut(f64, &[[f64; 2]]),
    ) -> Result<(), Error> {
        visit(&grid.raster, levels, limits, self, |i, line| {
            emit(levels[i], line)
        })
    }

    fn clear(&mut self) {
        self.segs.clear();
        self.canceled.clear();
        self.out_adj.clear();
        self.in_deg.clear();
    }

    #[inline]
    fn push_seg(
        &mut self,
        u: ContourVertex,
        v: ContourVertex,
        pu: [f64; 2],
        pv: [f64; 2],
        gu: [f64; 2],
        gv: [f64; 2],
    ) {
        if u == v {
            return;
        }
        // Cancel exact antiparallel half-edges (e.g. both sides of a zero-width
        // threshold-equal ridge, spike, or bridge between two lobes) before chaining.
        if let Some(rev_slots) = self.out_adj.get_mut(&v)
            && let Some(rev_idx) = rev_slots.remove_matching(|idx| self.segs[idx].v == u)
        {
            self.canceled[rev_idx] = true;
            if let Some(deg) = self.in_deg.get_mut(&u) {
                *deg -= 1;
            }
            return;
        }
        let idx = self.segs.len();
        self.segs.push(DirSeg {
            u,
            v,
            pu,
            pv,
            gu,
            gv,
        });
        self.canceled.push(false);
        self.out_adj
            .entry(u)
            .and_modify(|s| s.push(idx))
            .or_insert_with(|| EdgeSlots::new(idx));
        *self.in_deg.entry(v).or_insert(0) += 1;
    }
}

/// March all requested `levels` across `grid` and stitch segments into topological chains.
///
/// Charge stored segments during collection, including those later canceled. Only
/// surviving lines and rings count toward the vertex cap, including ring closure.
pub(crate) fn march<T: Scalar>(
    grid: &Raster<'_, T>,
    levels: &[f64],
    limits: Limits,
) -> Result<Vec<Contour>, Error> {
    let mut out = Vec::new();
    let mut last = None;
    visit(
        grid,
        levels,
        limits,
        &mut ContourScratch::default(),
        |i, line| {
            // Equal levels at distinct input indices still produce distinct contours.
            if last != Some(i) {
                out.push(Contour {
                    level: levels[i],
                    lines: Vec::new(),
                });
                last = Some(i);
            }
            out.last_mut().unwrap().lines.push(line.to_vec());
        },
    )?;
    Ok(out)
}

fn visit<T: Scalar>(
    grid: &Raster<'_, T>,
    levels: &[f64],
    limits: Limits,
    scratch: &mut ContourScratch,
    mut emit: impl FnMut(usize, &[[f64; 2]]),
) -> Result<(), Error> {
    check_finite(levels)?;
    if levels.is_empty() {
        return Ok(());
    }
    let w = grid.width;
    let h = grid.height;
    let mut budget = Budget::new(limits);

    // Finite (min, max) per (cell-row, CHUNK-column block) over the 2-row node window the
    // cells touch. A level `z` can only produce segments in a chunk if `min < z && z <= max`
    // (mask needs some corner `>= z` and some `< z`); non-finite nodes are ignored, which
    // only widens the range, and an all-non-finite chunk gets an empty range (never matches).
    const CHUNK: usize = 16;
    let chunks_per_row = (w - 1).div_ceil(CHUNK);
    scratch.ranges.clear();
    if levels.len() > 1 {
        scratch.ranges.reserve((h - 1) * chunks_per_row);
        // Each node row is shared by two cell rows. Finish the previous range
        // and seed the next one from a single scan of this row.
        for r in 0..h {
            for c in (0..w - 1).step_by(CHUNK) {
                let start = r * w + c;
                let end = r * w + (c + CHUNK).min(w - 1);
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for i in start..=end {
                    let v = grid.sample(i);
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                if r > 0 {
                    let prev = &mut scratch.ranges[(r - 1) * chunks_per_row + c / CHUNK];
                    prev.0 = prev.0.min(lo);
                    prev.1 = prev.1.max(hi);
                }
                if r < h - 1 {
                    scratch.ranges.push((lo, hi));
                }
            }
        }
    }

    for (index, &z) in levels.iter().enumerate() {
        scratch.clear();

        let edge_vertex = |axis_edge: CellEdge,
                           c: usize,
                           r: usize,
                           tl: f64,
                           tr: f64,
                           br: f64,
                           bl: f64|
         -> (ContourVertex, [f64; 2], [f64; 2]) {
            let (ek, p0, p1, g0, g1, v0, v1) = match axis_edge {
                CellEdge::Top => (
                    EdgeKey {
                        axis: EdgeAxis::H,
                        row: r as u32,
                        col: c as u32,
                    },
                    grid.node_xy(c, r),
                    grid.node_xy(c + 1, r),
                    [c as f64, r as f64],
                    [(c + 1) as f64, r as f64],
                    tl,
                    tr,
                ),
                CellEdge::Right => (
                    EdgeKey {
                        axis: EdgeAxis::V,
                        row: r as u32,
                        col: (c + 1) as u32,
                    },
                    grid.node_xy(c + 1, r),
                    grid.node_xy(c + 1, r + 1),
                    [(c + 1) as f64, r as f64],
                    [(c + 1) as f64, (r + 1) as f64],
                    tr,
                    br,
                ),
                CellEdge::Bottom => (
                    EdgeKey {
                        axis: EdgeAxis::H,
                        row: (r + 1) as u32,
                        col: c as u32,
                    },
                    grid.node_xy(c, r + 1),
                    grid.node_xy(c + 1, r + 1),
                    [c as f64, (r + 1) as f64],
                    [(c + 1) as f64, (r + 1) as f64],
                    bl,
                    br,
                ),
                CellEdge::Left => (
                    EdgeKey {
                        axis: EdgeAxis::V,
                        row: r as u32,
                        col: c as u32,
                    },
                    grid.node_xy(c, r),
                    grid.node_xy(c, r + 1),
                    [c as f64, r as f64],
                    [c as f64, (r + 1) as f64],
                    tl,
                    bl,
                ),
            };
            if v0 == z {
                return (
                    ContourVertex::Corner {
                        row: g0[1] as u32,
                        col: g0[0] as u32,
                    },
                    p0,
                    g0,
                );
            }
            if v1 == z {
                return (
                    ContourVertex::Corner {
                        row: g1[1] as u32,
                        col: g1[0] as u32,
                    },
                    p1,
                    g1,
                );
            }
            (
                ContourVertex::Edge(ek),
                interp_edge(p0, v0, p1, v1, z),
                interp_edge(g0, v0, g1, v1, z),
            )
        };

        for r in 0..h - 1 {
            for start in (0..w - 1).step_by(CHUNK) {
                if levels.len() > 1 {
                    let (lo, hi) = scratch.ranges[r * chunks_per_row + start / CHUNK];
                    if !(lo < z && z <= hi) {
                        continue;
                    }
                }
                for c in start..(start + CHUNK).min(w - 1) {
                    let [tl, tr, br, bl] = grid.corners(r * w + c);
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

                    let before = scratch.segs.len();
                    level_segments(mask, [tl, tr, br, bl], z, |ea, eb| {
                        let (u, pu, gu) = edge_vertex(ea, c, r, tl, tr, br, bl);
                        let (v, pv, gv) = edge_vertex(eb, c, r, tl, tr, br, bl);
                        scratch.push_seg(u, v, pu, pv, gu, gv);
                    });
                    budget.charge_edges(scratch.segs.len() - before)?;
                }
            }
        }
        if !scratch.segs.is_empty() {
            chain_segments(scratch, &mut budget, &mut |line| emit(index, line))?;
        }
    }
    Ok(())
}

fn emit_closed(
    pts: &[[f64; 2]],
    ring: &mut Vec<[f64; 2]>,
    budget: &mut Budget,
    emit: &mut impl FnMut(&[[f64; 2]]),
) -> Result<(), Error> {
    ring.clear();
    for &p in pts {
        if ring.last() != Some(&p) {
            ring.push(p);
        }
    }
    if ring.len() >= 2 && ring.first() == ring.last() {
        ring.pop();
    }
    if ring.len() < 3 {
        return Ok(());
    }
    ring.push(ring[0]);
    budget.charge_vertices(ring.len())?;
    emit(ring);
    Ok(())
}

/// Walk a directed contour chain starting at `start_idx`, splitting off any revisited
/// multi-outgoing pinch junction as its own closed loop.
///
/// Returns `true` if the main walk terminated as an open polyline (`cur_v != start_v`),
/// or `false` if it closed back onto `start_v`.
fn walk_chain(
    scratch: &mut ContourScratch,
    start_idx: usize,
    budget: &mut Budget,
    emit: &mut impl FnMut(&[[f64; 2]]),
) -> Result<bool, Error> {
    let segs = &scratch.segs;
    let out_adj = &scratch.out_adj;
    let visited = &mut scratch.visited;
    let junctions = &mut scratch.junctions;

    visited[start_idx] = true;
    let first = &segs[start_idx];
    let start_v = first.u;
    let verts = &mut scratch.verts;
    verts.clear();
    verts.extend([first.u, first.v]);
    let pts = &mut scratch.pts;
    pts.clear();
    pts.extend([first.pu, first.pv]);
    let g_pts = &mut scratch.g_pts;
    g_pts.clear();
    g_pts.extend([first.gu, first.gv]);
    let mut cur_v = first.v;
    let mut prev_g = first.gu;
    let mut cur_g = first.gv;

    junctions.clear();

    while cur_v != start_v {
        let Some(&slots) = out_adj.get(&cur_v) else {
            break;
        };
        let cands = slots.as_slice();
        if cands.len() > 1 {
            let pos = verts.len() - 1;
            if let Some(&first_pos) = junctions.get(&cur_v) {
                emit_closed(&pts[first_pos..pos], &mut scratch.ring, budget, emit)?;
                for v in &verts[first_pos + 1..pos] {
                    junctions.remove(v);
                }
                verts.truncate(first_pos + 1);
                pts.truncate(first_pos + 1);
                g_pts.truncate(first_pos + 1);
                prev_g = g_pts[first_pos - 1];
            } else {
                junctions.insert(cur_v, pos);
            }
        }
        let Some(next_idx) =
            super::take_rightmost_unvisited(prev_g, cur_g, cands, visited, |i| segs[i].gv)
        else {
            break;
        };
        let ns = &segs[next_idx];
        cur_v = ns.v;
        prev_g = cur_g;
        cur_g = ns.gv;
        if cur_v != start_v {
            verts.push(cur_v);
            pts.push(ns.pv);
            g_pts.push(ns.gv);
        }
    }

    if cur_v == start_v {
        emit_closed(pts, &mut scratch.ring, budget, emit)?;
        Ok(false)
    } else {
        pts.dedup();
        if pts.len() >= 2 {
            budget.charge_vertices(pts.len())?;
            emit(pts);
        }
        Ok(true)
    }
}

fn chain_segments(
    scratch: &mut ContourScratch,
    budget: &mut Budget,
    emit: &mut impl FnMut(&[[f64; 2]]),
) -> Result<(), Error> {
    scratch.visited.clear();
    scratch.visited.extend_from_slice(&scratch.canceled);

    // Pass 1: open polylines anchored at vertices with excess outgoing half-edges
    // (`out_deg > in_deg`), sorted deterministically by topological vertex.
    scratch.open_starts.clear();
    for (&v, &slots) in &scratch.out_adj {
        let out_deg = slots.len();
        let in_deg = scratch.in_deg.get(&v).copied().unwrap_or(0);
        if out_deg > in_deg {
            scratch.open_starts.push((v, out_deg - in_deg));
        }
    }
    scratch.open_starts.sort_unstable_by_key(|&(v, _)| v);

    let open_count = scratch.open_starts.len();
    for i in 0..open_count {
        let (v, mut remaining_open) = scratch.open_starts[i];
        let slots = scratch.out_adj[&v];
        let len = slots.len();
        let mut starts = slots.0;
        if len == 2 && scratch.segs[starts[0]].v > scratch.segs[starts[1]].v {
            starts.swap(0, 1);
        }
        for &seg_i in &starts[..len] {
            if remaining_open == 0 {
                break;
            }
            if !scratch.visited[seg_i] && walk_chain(scratch, seg_i, budget, emit)? {
                remaining_open -= 1;
            }
        }
    }

    // Pass 2: remaining interior closed rings.
    for seg_i in 0..scratch.segs.len() {
        if !scratch.visited[seg_i] {
            walk_chain(scratch, seg_i, budget, emit)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests;
