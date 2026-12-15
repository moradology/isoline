//! Saddle-consistent filled marching-squares isobands.
//!
//! Shares contour interpolation and the bilinear asymptotic decider with the contour
//! extractor. Threshold ties belong to the upper band.

use std::collections::HashMap;

use crate::contours::{CellEdge, EdgeAxis, EdgeKey, interp_edge, level_segments};
use crate::error::check_finite;
use crate::grid::{Raster, Scalar};
use crate::limits::Budget;
use crate::{Error, Isoband, Limits, Polygon};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ThresholdKind {
    Lo,
    Hi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum TopoVertex {
    Corner {
        row: u32,
        col: u32,
    },
    Edge {
        axis: EdgeAxis,
        row: u32,
        col: u32,
        kind: ThresholdKind,
    },
}

struct DirSeg {
    u: TopoVertex,
    v: TopoVertex,
    pu: [f64; 2],
    pv: [f64; 2],
    /// Position in `(col_f, row_f)` Y-down grid index space for rightmost-turn disambiguation.
    gu: [f64; 2],
    gv: [f64; 2],
}

struct BandScratch {
    segs: Vec<DirSeg>,
    canceled: Vec<bool>,
    out_adj: HashMap<TopoVertex, Vec<usize>>,
    visited: Vec<bool>,
}

impl BandScratch {
    fn new() -> Self {
        Self {
            segs: Vec::new(),
            canceled: Vec::new(),
            out_adj: HashMap::new(),
            visited: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.segs.clear();
        self.canceled.clear();
        self.out_adj.clear();
        self.visited.clear();
    }

    #[inline]
    fn push_seg(
        &mut self,
        u: TopoVertex,
        v: TopoVertex,
        pu: [f64; 2],
        pv: [f64; 2],
        gu: [f64; 2],
        gv: [f64; 2],
    ) {
        if u == v {
            return;
        }
        // Cancel exact antiparallel half-edges (e.g. a threshold-tie segment snapped onto a
        // domain/nodata border or shared cell edge in the opposite direction) so zero-width
        // spikes never attach to adjacent polygons.
        if let Some(rev_list) = self.out_adj.get_mut(&v)
            && let Some(pos) = rev_list.iter().position(|&idx| self.segs[idx].v == u)
        {
            let rev_idx = rev_list.swap_remove(pos);
            if rev_list.is_empty() {
                self.out_adj.remove(&v);
            }
            if rev_idx + 1 == self.segs.len() {
                // The partner is the newest segment (typically pushed by the same cell): reclaim
                // it outright so the pair never occupies memory or edge budget.
                self.segs.pop();
                self.canceled.pop();
            } else {
                self.canceled[rev_idx] = true;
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
        self.out_adj.entry(u).or_default().push(idx);
    }
}

/// March filled `[breaks[i], breaks[i+1])` isobands across `grid`.
///
/// The edge budget is charged with the peak number of directed band-boundary segments held in
/// memory (including ones later canceled as exact antiparallel threshold ties but still
/// stored), so noisy grids fail before the full segment graph is materialized. The vertex cap is charged only against
/// the surviving output rings (closing vertex included), since canceled segments and collapsed
/// spikes never reach the output.
pub(crate) fn march<T: Scalar>(
    grid: &Raster<'_, T>,
    breaks: &[f64],
    limits: Limits,
) -> Result<Vec<Isoband>, Error> {
    let mut out: Vec<Isoband> = Vec::new();
    visit(grid, breaks, limits, |lower, upper, polygon| {
        if out.last().is_none_or(|band| band.lower != lower) {
            out.push(Isoband {
                lower,
                upper,
                polygons: Vec::new(),
            });
        }
        out.last_mut().unwrap().polygons.push(polygon);
    })?;
    Ok(out)
}

pub(crate) fn visit<T: Scalar>(
    grid: &Raster<'_, T>,
    breaks: &[f64],
    limits: Limits,
    mut emit: impl FnMut(f64, f64, Polygon),
) -> Result<(), Error> {
    check_finite(breaks)?;
    if let Some(i) = breaks.windows(2).position(|pair| pair[0] >= pair[1]) {
        return Err(Error::UnsortedBreaks { index: i + 1 });
    }
    if breaks.len() < 2 {
        return Ok(());
    }
    let w = grid.width;
    let h = grid.height;
    let mut budget = Budget::new(limits);

    let cell_cols = w - 1;
    let cell_rows = h - 1;
    let mut cell_valid = vec![false; cell_cols * cell_rows];
    for r in 0..cell_rows {
        for c in 0..cell_cols {
            cell_valid[r * cell_cols + c] = grid.corners(r * w + c).into_iter().all(f64::is_finite);
        }
    }

    let mut scratch = BandScratch::new();

    for pair in breaks.windows(2) {
        let [lo, hi] = [pair[0], pair[1]];
        scratch.clear();
        // High-water mark of `scratch.segs` already charged to the edge budget for this band.
        let mut charged = 0usize;

        let edge_pt = |side: CellEdge,
                       c: usize,
                       r: usize,
                       z: f64,
                       kind: ThresholdKind,
                       v0: f64,
                       v1: f64|
         -> (TopoVertex, [f64; 2], [f64; 2]) {
            let (ek, p0, p1, g0, g1) = match side {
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
                ),
            };
            for (value, point, g) in [(v0, p0, g0), (v1, p1, g1)] {
                if value == z {
                    return (
                        TopoVertex::Corner {
                            row: g[1] as u32,
                            col: g[0] as u32,
                        },
                        point,
                        g,
                    );
                }
            }
            let p = interp_edge(p0, v0, p1, v1, z);
            let g = interp_edge(g0, v0, g1, v1, z);
            (
                TopoVertex::Edge {
                    axis: ek.axis,
                    row: ek.row,
                    col: ek.col,
                    kind,
                },
                p,
                g,
            )
        };

        for r in 0..cell_rows {
            let row0 = &grid.values[r * w..(r + 1) * w];
            let row1 = &grid.values[(r + 1) * w..(r + 2) * w];
            for c in 0..cell_cols {
                if !cell_valid[r * cell_cols + c] {
                    continue;
                }
                let tl = row0[c].to_f64();
                let tr = row0[c + 1].to_f64();
                let br = row1[c + 1].to_f64();
                let bl = row1[c].to_f64();

                let corners = [tl, tr, br, bl];
                let above_lo = corners.map(|v| v >= lo);
                let above_hi = corners.map(|v| v >= hi);

                let states = std::array::from_fn(|i| u8::from(above_lo[i]) + u8::from(above_hi[i]));
                let [s_tl, s_tr, s_br, s_bl] = states;
                // All 4 corners strictly below lo or all 4 at or above hi -> empty in this cell.
                if states == [0; 4] || states == [2; 4] {
                    continue;
                }

                // Orient the lower and upper isolines in opposite directions to bound [lo, hi).
                for (z, kind, above) in [
                    (lo, ThresholdKind::Lo, above_lo),
                    (hi, ThresholdKind::Hi, above_hi),
                ] {
                    let [tl_bit, tr_bit, br_bit, bl_bit] = above.map(u8::from);
                    let mask = (tl_bit << 3) | (tr_bit << 2) | (br_bit << 1) | bl_bit;
                    let point = |side| {
                        let (v0, v1) = match side {
                            CellEdge::Top => (tl, tr),
                            CellEdge::Right => (tr, br),
                            CellEdge::Bottom => (bl, br),
                            CellEdge::Left => (tl, bl),
                        };
                        edge_pt(side, c, r, z, kind, v0, v1)
                    };
                    level_segments(mask, corners, z, |a, b| {
                        let (from, to) = if kind == ThresholdKind::Lo {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        let (u, pu, gu) = point(from);
                        let (v, pv, gv) = point(to);
                        scratch.push_seg(u, v, pu, pv, gu, gv);
                    });
                }

                // Emit cell-perimeter segments ONLY on domain or nodata boundaries
                // (shared interior edges between valid cells cancel identically!).
                let boundary_sides = [
                    (
                        CellEdge::Top,
                        r == 0 || !cell_valid[(r - 1) * cell_cols + c],
                        (c, r),
                        (c + 1, r),
                        s_tl,
                        s_tr,
                        (tl, tr),
                    ),
                    (
                        CellEdge::Right,
                        c + 1 == cell_cols || !cell_valid[r * cell_cols + (c + 1)],
                        (c + 1, r),
                        (c + 1, r + 1),
                        s_tr,
                        s_br,
                        (tr, br),
                    ),
                    (
                        CellEdge::Bottom,
                        r + 1 == cell_rows || !cell_valid[(r + 1) * cell_cols + c],
                        (c + 1, r + 1),
                        (c, r + 1),
                        s_br,
                        s_bl,
                        (bl, br),
                    ),
                    (
                        CellEdge::Left,
                        c == 0 || !cell_valid[r * cell_cols + (c - 1)],
                        (c, r + 1),
                        (c, r),
                        s_bl,
                        s_tl,
                        (tl, bl),
                    ),
                ];

                for (side, is_border, (c0, r0), (c1, r1), s0, s1, (v0, v1)) in boundary_sides {
                    if !is_border || (s0 == 0 && s1 == 0) || (s0 == 2 && s1 == 2) {
                        continue;
                    }
                    let k0 = TopoVertex::Corner {
                        row: r0 as u32,
                        col: c0 as u32,
                    };
                    let p0 = grid.node_xy(c0, r0);
                    let g0 = [c0 as f64, r0 as f64];

                    let k1 = TopoVertex::Corner {
                        row: r1 as u32,
                        col: c1 as u32,
                    };
                    let p1 = grid.node_xy(c1, r1);
                    let g1 = [c1 as f64, r1 as f64];

                    match (s0, s1) {
                        (1, 1) => scratch.push_seg(k0, k1, p0, p1, g0, g1),
                        (0, 1) => {
                            let (el, pl, gl) = edge_pt(side, c, r, lo, ThresholdKind::Lo, v0, v1);
                            scratch.push_seg(el, k1, pl, p1, gl, g1);
                        }
                        (1, 0) => {
                            let (el, pl, gl) = edge_pt(side, c, r, lo, ThresholdKind::Lo, v0, v1);
                            scratch.push_seg(k0, el, p0, pl, g0, gl);
                        }
                        (1, 2) => {
                            let (eh, ph, gh) = edge_pt(side, c, r, hi, ThresholdKind::Hi, v0, v1);
                            scratch.push_seg(k0, eh, p0, ph, g0, gh);
                        }
                        (2, 1) => {
                            let (eh, ph, gh) = edge_pt(side, c, r, hi, ThresholdKind::Hi, v0, v1);
                            scratch.push_seg(eh, k1, ph, p1, gh, g1);
                        }
                        (0, 2) => {
                            let (el, pl, gl) = edge_pt(side, c, r, lo, ThresholdKind::Lo, v0, v1);
                            let (eh, ph, gh) = edge_pt(side, c, r, hi, ThresholdKind::Hi, v0, v1);
                            scratch.push_seg(el, eh, pl, ph, gl, gh);
                        }
                        (2, 0) => {
                            let (eh, ph, gh) = edge_pt(side, c, r, hi, ThresholdKind::Hi, v0, v1);
                            let (el, pl, gl) = edge_pt(side, c, r, lo, ThresholdKind::Lo, v0, v1);
                            scratch.push_seg(eh, el, ph, pl, gh, gl);
                        }
                        _ => {}
                    }
                }
                if scratch.segs.len() > charged {
                    budget.charge_edges(scratch.segs.len() - charged)?;
                    charged = scratch.segs.len();
                }
            }
        }

        if scratch.segs.is_empty() {
            continue;
        }

        let rings = trace_closed_rings(&mut scratch);
        for poly in nested_polygons(rings)? {
            budget.charge_vertices(poly.exterior.len())?;
            for hole in &poly.holes {
                budget.charge_vertices(hole.len())?;
            }
            emit(lo, hi, poly);
        }
    }

    Ok(())
}

/// A closed ring traced in both spaces: `world` and `grid` (Y-down `(col, row)` index space)
/// coordinates, with `area2 = 2 * grid area` (`> 0` exterior, `< 0` hole).
pub(crate) struct TracedRing {
    pub(crate) world: Vec<[f64; 2]>,
    pub(crate) grid: Vec<[f64; 2]>,
    pub(crate) area2: f64,
    /// Rounding-error bound of `area2` (see [`shoelace_2x_with_bound`]).
    pub(crate) noise: f64,
    /// `false` if the ring is real in grid space but collapses at world-coordinate precision:
    /// it still takes part in nesting (a hidden exterior swallows its holes) but is not output.
    pub(crate) visible: bool,
}

/// Trace closed directed loops from half-edges, breaking ties at pinch corners via rightmost turn
/// (smallest CCW angle from incoming back-vector in `(col, row)` Y-down space) and splitting
/// revisited multi-outgoing junctions into separate simple rings.
fn trace_closed_rings(scratch: &mut BandScratch) -> Vec<TracedRing> {
    let segs = &scratch.segs;
    let canceled = &scratch.canceled;
    let out_adj = &scratch.out_adj;
    let visited = &mut scratch.visited;
    visited.clear();
    visited.extend_from_slice(canceled);
    let mut rings = Vec::new();
    let mut junctions: HashMap<TopoVertex, usize> = HashMap::new();

    fn emit_ring(world_slice: &[[f64; 2]], grid_slice: &[[f64; 2]], rings: &mut Vec<TracedRing>) {
        // Drop consecutive equal world points and collapse A-B-A out-and-back spikes (which
        // Only the emitted world ring is filtered; the grid ring stays unfiltered so area
        // sign and hole nesting are computed on the true topology.
        // unfiltered so area sign and hole nesting are computed on the true topology.
        let mut keep: Vec<usize> = Vec::with_capacity(world_slice.len());
        for i in 0..world_slice.len() {
            let p = world_slice[i];
            let n = keep.len();
            if n >= 1 && world_slice[keep[n - 1]] == p {
                continue;
            }
            if n >= 2 && world_slice[keep[n - 2]] == p {
                // A-B-A: drop the spike tip B; the first A already stands.
                keep.pop();
                continue;
            }
            keep.push(i);
        }
        // Cyclic wraparound: trim until no duplicate/spike across the seam.
        loop {
            let n = keep.len();
            if n < 3 {
                break;
            }
            let at = |i: usize| world_slice[keep[i]];
            if at(0) == at(n - 1) {
                keep.pop();
            } else if at(1) == at(n - 1) {
                // Seam spike: last, first, second form A-B-A.
                keep.remove(0);
            } else if at(n - 2) == at(0) {
                keep.pop();
            } else {
                break;
            }
        }
        if keep.len() < 3 {
            return;
        }
        let world_vec: Vec<[f64; 2]>;
        let world_slice = if keep.len() == world_slice.len() {
            world_slice
        } else {
            world_vec = keep.iter().map(|&i| world_slice[i]).collect();
            &world_vec[..]
        };
        let (mut g_area2, mut g_noise) = shoelace_2x_with_bound(grid_slice);
        if !(g_area2.is_finite() && g_noise.is_finite() && g_area2.abs() > g_noise) {
            let (exact_area2, exact_sign) = shoelace_2x_exact_f64(grid_slice);
            if exact_sign == 0 {
                return;
            }
            g_area2 = exact_area2;
            g_noise = 4.0 * f64::EPSILON * g_area2.abs();
        }
        // North-up affine (`step_x > 0`, `step_y < 0`) flips orientation.
        // Use power-of-two axis-normalized shoelace so extreme-scale bboxes (<= 1e-160 or
        // >= 1e160) neither underflow to 0 nor overflow to +-inf; fall back to exact
        // expansion shoelace when the fast bound is uncertain (e.g. diagonal long thin bands).
        let (w_area2, w_noise) = crate::geom::shoelace_2x_scaled_f64(world_slice);
        let w_sign = if w_area2.is_finite() && w_noise.is_finite() && w_area2.abs() > w_noise {
            if w_area2 > 0.0 { 1 } else { -1 }
        } else {
            shoelace_2x_exact_f64(world_slice).1
        };
        let g_sign = if g_area2 > 0.0 { 1 } else { -1 };
        let visible = w_sign != 0 && w_sign == -g_sign;
        let mut world = Vec::with_capacity(world_slice.len() + 1);
        world.extend_from_slice(world_slice);
        world.push(world_slice[0]);
        let mut grid = Vec::with_capacity(grid_slice.len() + 1);
        grid.extend_from_slice(grid_slice);
        grid.push(grid_slice[0]);
        rings.push(TracedRing {
            world,
            grid,
            area2: g_area2,
            noise: g_noise,
            visible,
        });
    }

    for start_idx in 0..segs.len() {
        if visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;
        let first = &segs[start_idx];
        let start_v = first.u;
        let mut verts = vec![first.u, first.v];
        let mut pts = vec![first.pu, first.pv];
        let mut g_pts = vec![first.gu, first.gv];
        let mut cur_v = first.v;
        let mut prev_g = first.gu;
        let mut cur_g = first.gv;

        junctions.clear();

        while cur_v != start_v {
            let Some(cands) = out_adj.get(&cur_v) else {
                break;
            };
            if cands.len() > 1 {
                let pos = verts.len() - 1;
                if let Some(&first_pos) = junctions.get(&cur_v) {
                    emit_ring(&pts[first_pos..pos], &g_pts[first_pos..pos], &mut rings);
                    for v in &verts[first_pos + 1..pos] {
                        junctions.remove(v);
                    }
                    verts.truncate(first_pos + 1);
                    pts.truncate(first_pos + 1);
                    g_pts.truncate(first_pos + 1);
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
            emit_ring(&pts, &g_pts, &mut rings);
        }
    }

    rings
}

/// Origin-shifted shoelace `2 * area` together with a locally conditioned arithmetic
/// rounding-error bound `4 * n * EPS * max_dx * max_dy`.
fn shoelace_2x_with_bound(ring: &[[f64; 2]]) -> (f64, f64) {
    let n = ring.len();
    if n < 3 {
        return (0.0, 0.0);
    }
    let [x0, y0] = ring[0];
    let mut prev_dx = ring[1][0] - x0;
    let mut prev_dy = ring[1][1] - y0;
    let mut max_dx = prev_dx.abs();
    let mut max_dy = prev_dy.abs();
    let mut sum = 0.0_f64;
    for &[x, y] in &ring[2..] {
        let cur_dx = x - x0;
        let cur_dy = y - y0;
        max_dx = max_dx.max(cur_dx.abs());
        max_dy = max_dy.max(cur_dy.abs());
        sum += prev_dx * cur_dy - cur_dx * prev_dy;
        prev_dx = cur_dx;
        prev_dy = cur_dy;
    }
    let err = 4.0 * n as f64 * f64::EPSILON * max_dx * max_dy;
    (sum, err)
}

/// Error-free sum `a + b = s + e` (Knuth's TwoSum).
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bv = s - a;
    let e = (a - (s - bv)) + (b - bv);
    (s, e)
}

/// Error-free difference `a - b = s + e` (Knuth's TwoDiff).
#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let s = a - b;
    let bv = a - s;
    let e = (a - (s + bv)) + (bv - b);
    (s, e)
}

/// Error-free product `a * b = p + e` using IEEE 754 FMA.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Add scalar `q` into a non-overlapping Shewchuk floating-point expansion `exp`
/// (increasing magnitude, zero-eliminated).
fn grow_expansion(exp: &mut Vec<f64>, mut q: f64) {
    if q == 0.0 {
        return;
    }
    let mut write = 0;
    for read in 0..exp.len() {
        let (new_q, h) = two_sum(q, exp[read]);
        q = new_q;
        if h != 0.0 {
            exp[write] = h;
            write += 1;
        }
    }
    exp.truncate(write);
    if q != 0.0 {
        exp.push(q);
    }
}

#[inline]
fn pow2_f64(exp: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exp));
    f64::from_bits(((exp + 1023) as u64) << 52)
}

#[inline]
fn scale_by_pow2(mut val: f64, mut exp: i32) -> f64 {
    while exp > 1023 {
        val *= pow2_f64(1023);
        exp -= 1023;
    }
    while exp < -1022 {
        val *= pow2_f64(-1022);
        exp += 1022;
    }
    val * pow2_f64(exp)
}

/// Exact power-of-two normalization for origin-shifted differences along one axis.
#[derive(Clone, Copy)]
struct AxisExactScale {
    halve: bool,
    subnormal_lift: bool,
    scale: f64,
    total_shift: i32,
}

impl AxisExactScale {
    fn from_max_delta(max_delta: f64) -> Self {
        if !max_delta.is_finite() {
            Self {
                halve: true,
                subnormal_lift: false,
                scale: pow2_f64(-1022),
                total_shift: -1023,
            }
        } else if max_delta < f64::MIN_POSITIVE {
            let lifted = max_delta * pow2_f64(512);
            let exp = ((lifted.to_bits() >> 52) & 0x7ff) as i32 - 1023;
            let shift = (-exp).clamp(-1022, 1022);
            Self {
                halve: false,
                subnormal_lift: true,
                scale: pow2_f64(shift),
                total_shift: 512 + shift,
            }
        } else {
            let exp = ((max_delta.to_bits() >> 52) & 0x7ff) as i32 - 1023;
            let shift = (-exp).clamp(-1022, 1022);
            Self {
                halve: false,
                subnormal_lift: false,
                scale: pow2_f64(shift),
                total_shift: shift,
            }
        }
    }

    #[inline]
    fn diff(self, a: f64, a0: f64) -> (f64, f64) {
        let (hi, lo) = if self.halve {
            two_diff(0.5 * a, 0.5 * a0)
        } else {
            two_diff(a, a0)
        };
        if self.subnormal_lift {
            let lift = pow2_f64(512);
            (hi * lift * self.scale, lo * lift * self.scale)
        } else {
            (hi * self.scale, lo * self.scale)
        }
    }
}

/// Exact signed `2 * area` and exact winding sign (`-1`, `0`, `+1`) via origin-shifted,
/// power-of-two normalized Shewchuk expansion arithmetic.
///
/// Zero-width out-and-back rings cancel identically to `(0.0, 0)`, while arbitrarily long,
/// thin, or diagonal non-degenerate rings preserve their exact area and sign without
/// `O(n * L^2)` cancellation noise.
fn shoelace_2x_exact_f64(ring: &[[f64; 2]]) -> (f64, i8) {
    if ring.len() < 3 {
        return (0.0, 0);
    }
    let [x0, y0] = ring[0];
    if !(x0.is_finite() && y0.is_finite()) {
        return (0.0, 0);
    }
    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for &[x, y] in &ring[1..] {
        if !(x.is_finite() && y.is_finite()) {
            return (0.0, 0);
        }
        max_dx = max_dx.max((x - x0).abs());
        max_dy = max_dy.max((y - y0).abs());
    }
    if max_dx == 0.0 || max_dy == 0.0 {
        return (0.0, 0);
    }

    let sx = AxisExactScale::from_max_delta(max_dx);
    let sy = AxisExactScale::from_max_delta(max_dy);

    let mut exp: Vec<f64> = Vec::with_capacity(8);
    let (mut ax_hi, mut ax_lo) = sx.diff(ring[1][0], x0);
    let (mut ay_hi, mut ay_lo) = sy.diff(ring[1][1], y0);
    for &[bx, by] in &ring[2..] {
        let (bx_hi, bx_lo) = sx.diff(bx, x0);
        let (by_hi, by_lo) = sy.diff(by, y0);
        for (u, v) in [
            (ax_hi, by_hi),
            (ax_hi, by_lo),
            (ax_lo, by_hi),
            (ax_lo, by_lo),
            (-bx_hi, ay_hi),
            (-bx_hi, ay_lo),
            (-bx_lo, ay_hi),
            (-bx_lo, ay_lo),
        ] {
            if u != 0.0 && v != 0.0 {
                let (p, e) = two_prod(u, v);
                grow_expansion(&mut exp, p);
                grow_expansion(&mut exp, e);
            }
        }
        ax_hi = bx_hi;
        ax_lo = bx_lo;
        ay_hi = by_hi;
        ay_lo = by_lo;
    }

    let Some(&top) = exp.last() else {
        return (0.0, 0);
    };
    let sign = if top > 0.0 { 1 } else { -1 };
    let scaled_sum: f64 = exp.iter().copied().sum();
    let mut unscaled = scale_by_pow2(scaled_sum, -(sx.total_shift + sy.total_shift));
    if unscaled == 0.0 {
        unscaled = f64::from(sign) * f64::from_bits(1);
    }
    (unscaled, sign)
}

/// A point strictly inside closed `ring`, as far from its boundary as a single scanline
/// allows: the midpoint of the widest inside interval on the horizontal line halfway across
/// the largest gap between vertex `y` values.
///
/// Unlike a point on the boundary, this stays well-conditioned when another ring runs
/// within rounding distance of `ring` (a band narrower than the coordinate resolution).
fn interior_point(ring: &[[f64; 2]]) -> [f64; 2] {
    let mut ys: Vec<f64> = ring.iter().map(|p| p[1]).collect();
    ys.sort_by(f64::total_cmp);
    ys.dedup();
    let y = ys
        .windows(2)
        .max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))
        .map_or(ys[0], |w| 0.5 * (w[0] + w[1]));
    let mut xs: Vec<f64> = ring
        .windows(2)
        .filter(|e| (e[0][1] > y) != (e[1][1] > y))
        .map(|e| {
            let ([xi, yi], [xj, yj]) = (e[0], e[1]);
            xi + (y - yi) * (xj - xi) / (yj - yi)
        })
        .collect();
    xs.sort_by(f64::total_cmp);
    // Crossings alternate entering / leaving the ring: pairs are the inside intervals.
    let x = xs
        .as_chunks::<2>()
        .0
        .iter()
        .max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))
        .map_or(ring[0][0], |w| 0.5 * (w[0] + w[1]));
    [x, y]
}

#[inline]
pub(crate) fn point_in_ring_2d(pt: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let n = if ring.len() >= 2 && ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let px = pt[0];
    let py = pt[1];
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = ring[i];
        let [xj, yj] = ring[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Group traced rings into polygons, assigning each hole to its smallest enclosing exterior.
///
/// Containment is decided in grid index space, so nesting does not depend on the world
/// affine: a hole belongs to the smallest exterior that contains a point strictly inside the
/// hole and is at least as large as the hole (up to rounding), which rules out islands lying
/// inside the hole itself. Hidden rings (see [`TracedRing::visible`]) nest normally and are
/// then left out. Every ring is closed (`first == last`, at least 4 points). A hole without an
/// enclosing exterior is an internal tracing bug and is reported, never silently dropped.
pub(crate) fn nest_rings(rings: Vec<TracedRing>) -> Result<Vec<Polygon>, Error> {
    Ok(nested_polygons(rings)?.collect())
}

fn nested_polygons(rings: Vec<TracedRing>) -> Result<impl Iterator<Item = Polygon>, Error> {
    let mut exteriors: Vec<(Polygon, TracedRing, [f64; 4])> = Vec::new();
    let mut holes: Vec<TracedRing> = Vec::new();

    for mut ring in rings {
        debug_assert!(ring.world.len() >= 4 && ring.world.first() == ring.world.last());
        debug_assert!(ring.grid.len() >= 4 && ring.grid.first() == ring.grid.last());
        if ring.area2 > 0.0 {
            let bbox = ring.grid.iter().fold(
                [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ],
                |[a, b, c, d], &[x, y]| [a.min(x), b.min(y), c.max(x), d.max(y)],
            );
            let mut exterior = std::mem::take(&mut ring.world);
            // Grid tracing yields CW in Y-down (CW in Y-up after reflection); reverse to
            // RFC 7946 CCW exterior in Y-up world coordinates.
            exterior.reverse();
            let polygon = Polygon {
                exterior,
                holes: Vec::new(),
            };
            exteriors.push((polygon, ring, bbox));
        } else {
            holes.push(ring);
        }
    }

    // Sort exteriors ascending by area so each hole matches the tightest enclosing island first.
    exteriors.sort_by(|a, b| a.1.area2.total_cmp(&b.1.area2));

    let index = BboxIndex::new(exteriors.iter().map(|e| e.2).collect());
    let mut candidates: Vec<usize> = Vec::new();
    for mut hole in holes {
        let [x, y] = interior_point(&hole.grid);
        let min_area2 = -hole.area2 - hole.noise;
        // Candidates are exactly the exteriors whose bbox contains the point; scanning them in
        // ascending sorted index reproduces the smallest-area-first linear scan.
        index.query([x, y], &mut candidates);
        candidates.sort_unstable();
        let owner = candidates.iter().copied().find(|&i| {
            let ext = &exteriors[i].1;
            ext.area2 + ext.noise >= min_area2 && point_in_ring_2d([x, y], &ext.grid)
        });
        let Some(owner) = owner else {
            return Err(Error::Topology("hole has no enclosing exterior ring"));
        };
        let poly = &mut exteriors[owner].0;
        if hole.visible {
            // Reverse to RFC 7946 CW hole in Y-up world coordinates.
            hole.world.reverse();
            poly.holes.push(hole.world);
        }
    }

    // Hidden exteriors take their holes with them.
    Ok(exteriors
        .into_iter()
        .filter_map(|(poly, ext, _)| ext.visible.then_some(poly)))
}

/// Static bounding-volume hierarchy over `[min_x, min_y, max_x, max_y]` boxes answering
/// "which boxes contain this point" in `O(log n + k)` for typical (shallowly nested) inputs.
struct BboxIndex {
    boxes: Vec<[f64; 4]>,
    order: Vec<usize>,
    nodes: Vec<BvhNode>,
}

struct BvhNode {
    bbox: [f64; 4],
    start: usize,
    end: usize,
    /// Child node indices, or `None` for a leaf covering `order[start..end]`.
    children: Option<(usize, usize)>,
}

impl BboxIndex {
    const LEAF: usize = 8;

    fn new(boxes: Vec<[f64; 4]>) -> Self {
        let mut index = Self {
            order: (0..boxes.len()).collect(),
            boxes,
            nodes: Vec::new(),
        };
        if !index.boxes.is_empty() {
            index.build(0, index.boxes.len());
        }
        index
    }

    fn build(&mut self, start: usize, end: usize) -> usize {
        let union = self.order[start..end].iter().fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |[a, b, c, d], &i| {
                let r = self.boxes[i];
                [a.min(r[0]), b.min(r[1]), c.max(r[2]), d.max(r[3])]
            },
        );
        let id = self.nodes.len();
        self.nodes.push(BvhNode {
            bbox: union,
            start,
            end,
            children: None,
        });
        if end - start > Self::LEAF {
            let axis = usize::from(union[3] - union[1] > union[2] - union[0]);
            let mid = start + (end - start) / 2;
            let boxes = &self.boxes;
            let center = |i: usize| boxes[i][axis] + boxes[i][axis + 2];
            self.order[start..end]
                .select_nth_unstable_by(mid - start, |&a, &b| center(a).total_cmp(&center(b)));
            let left = self.build(start, mid);
            let right = self.build(mid, end);
            self.nodes[id].children = Some((left, right));
        }
        id
    }

    /// Replace `out` with the indices of every box containing `p` (unordered).
    fn query(&self, p: [f64; 2], out: &mut Vec<usize>) {
        out.clear();
        let contains = |r: &[f64; 4]| p[0] >= r[0] && p[0] <= r[2] && p[1] >= r[1] && p[1] <= r[3];
        let mut stack = Vec::new();
        if !self.nodes.is_empty() {
            stack.push(0);
        }
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            if !contains(&node.bbox) {
                continue;
            }
            match node.children {
                Some((l, r)) => stack.extend([l, r]),
                None => out.extend(
                    self.order[node.start..node.end]
                        .iter()
                        .copied()
                        .filter(|&i| contains(&self.boxes[i])),
                ),
            }
        }
    }
}

#[cfg(test)]
mod tests;
