//! Saddle-consistent filled marching-squares isobands.
//!
//! Shares contour interpolation and the bilinear asymptotic decider with the contour
//! extractor. Threshold ties belong to the upper band.

use std::collections::HashMap;

use crate::contours::{CellEdge, EdgeAxis, EdgeKey, interp_edge, level_segments};
use crate::error::check_finite;
use crate::geom::shoelace_2x_f64;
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
            self.canceled[rev_idx] = true;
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
/// Directed band-boundary segments are charged against the edge budget (and, since every
/// segment becomes at least one output vertex, against the vertex cap) as they are
/// collected, so noisy grids fail before the full segment graph is materialized.
pub(crate) fn march<T: Scalar>(
    grid: &Raster<'_, T>,
    breaks: &[f64],
    limits: Limits,
) -> Result<Vec<Isoband>, Error> {
    check_finite(breaks)?;
    if let Some(i) = breaks.windows(2).position(|pair| pair[0] >= pair[1]) {
        return Err(Error::UnsortedBreaks { index: i + 1 });
    }
    if breaks.len() < 2 {
        return Ok(Vec::new());
    }
    let w = grid.width;
    let h = grid.height;
    let mut budget = Budget::new(limits, true);

    let cell_cols = w - 1;
    let cell_rows = h - 1;
    let mut cell_valid = vec![false; cell_cols * cell_rows];
    for r in 0..cell_rows {
        let row0 = &grid.values[r * w..(r + 1) * w];
        let row1 = &grid.values[(r + 1) * w..(r + 2) * w];
        for c in 0..cell_cols {
            cell_valid[r * cell_cols + c] = row0[c].to_f64().is_finite()
                && row0[c + 1].to_f64().is_finite()
                && row1[c + 1].to_f64().is_finite()
                && row1[c].to_f64().is_finite();
        }
    }

    let mut scratch = BandScratch::new();
    let mut out = Vec::new();

    for pair in breaks.windows(2) {
        let [lo, hi] = [pair[0], pair[1]];
        scratch.clear();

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

                let before = scratch.segs.len();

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
                budget.charge_edges(scratch.segs.len() - before)?;
            }
        }

        if scratch.segs.is_empty() {
            continue;
        }

        let rings = trace_closed_rings(&mut scratch, &mut budget)?;
        let polygons = nest_rings(rings)?;
        if !polygons.is_empty() {
            out.push(Isoband {
                lower: lo,
                upper: hi,
                polygons,
            });
        }
    }

    Ok(out)
}

/// A closed ring traced in both spaces: `world` and `grid` (Y-down `(col, row)` index space)
/// coordinates, with `area2 = 2 * grid area` (`> 0` exterior, `< 0` hole).
pub(crate) struct TracedRing {
    pub(crate) world: Vec<[f64; 2]>,
    pub(crate) grid: Vec<[f64; 2]>,
    pub(crate) area2: f64,
    /// Rounding-error bound of `area2` (see [`area_noise`]).
    pub(crate) noise: f64,
    /// `false` if the ring is real in grid space but collapses at world-coordinate precision:
    /// it still takes part in nesting (a hidden exterior swallows its holes) but is not output.
    pub(crate) visible: bool,
}

/// Trace closed directed loops from half-edges, breaking ties at pinch corners via rightmost turn
/// (smallest CCW angle from incoming back-vector in `(col, row)` Y-down space) and splitting
/// revisited multi-outgoing junctions into separate simple rings.
fn trace_closed_rings(
    scratch: &mut BandScratch,
    budget: &mut Budget,
) -> Result<Vec<TracedRing>, Error> {
    let segs = &scratch.segs;
    let canceled = &scratch.canceled;
    let out_adj = &scratch.out_adj;
    let visited = &mut scratch.visited;
    visited.clear();
    visited.extend_from_slice(canceled);
    let mut rings = Vec::new();
    let mut junctions: HashMap<TopoVertex, usize> = HashMap::new();

    fn emit_ring(
        world_slice: &[[f64; 2]],
        grid_slice: &[[f64; 2]],
        budget: &mut Budget,
        rings: &mut Vec<TracedRing>,
    ) -> Result<(), Error> {
        if world_slice.len() < 3 {
            return Ok(());
        }
        let g_area2 = shoelace_2x_f64(grid_slice);
        let g_noise = area_noise(grid_slice, grid_magnitude(grid_slice));
        if g_area2.abs() > g_noise {
            // North-up affine (`step_x > 0`, `step_y < 0`) flips orientation.
            // Use power-of-two axis-normalized shoelace so extreme-scale bboxes (<= 1e-160 or
            // >= 1e160) neither underflow to 0 nor overflow to +-inf. The world vertices are taken
            // as the represented points, so only the arithmetic error of the shoelace sum itself
            // applies (not the absolute coordinate magnitude, which would erase a small ring far
            // from the origin).
            let (w_area2, w_noise) = crate::geom::shoelace_2x_scaled_f64(world_slice);
            let opposite_sign =
                (w_area2 < 0.0 && g_area2 > 0.0) || (w_area2 > 0.0 && g_area2 < 0.0);
            let visible = opposite_sign && w_area2.abs() > w_noise;
            let mut world = Vec::with_capacity(world_slice.len() + 1);
            world.extend_from_slice(world_slice);
            world.push(world_slice[0]);
            let mut grid = Vec::with_capacity(grid_slice.len() + 1);
            grid.extend_from_slice(grid_slice);
            grid.push(grid_slice[0]);
            budget.charge_vertices(1)?;
            rings.push(TracedRing {
                world,
                grid,
                area2: g_area2,
                noise: g_noise,
                visible,
            });
        }
        Ok(())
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

        budget.charge_vertices(2)?;
        junctions.clear();

        while cur_v != start_v {
            let Some(cands) = out_adj.get(&cur_v) else {
                break;
            };
            if cands.len() > 1 {
                let pos = verts.len() - 1;
                if let Some(&first_pos) = junctions.get(&cur_v) {
                    emit_ring(
                        &pts[first_pos..pos],
                        &g_pts[first_pos..pos],
                        budget,
                        &mut rings,
                    )?;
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
                budget.charge_vertices(1)?;
            }
        }

        if cur_v == start_v {
            emit_ring(&pts, &g_pts, budget, &mut rings)?;
        }
    }

    Ok(rings)
}

/// Error bound of [`shoelace_2x_f64`] on `ring` when every coordinate carries a rounding
/// error of up to `eps * magnitude`: `4 * n * eps * L * (magnitude + L)`, where `L` is the
/// largest offset from `ring[0]` (the shoelace sum is taken relative to `ring[0]`).
///
/// When a band is narrower than the coordinate resolution its two boundaries round onto the
/// same points and tracing yields zero-width, out-and-back rings. Their exact area is zero, so
/// any computed area within this bound is noise and its sign (exterior vs hole) meaningless.
pub(crate) fn area_noise(ring: &[[f64; 2]], magnitude: f64) -> f64 {
    let [x0, y0] = ring[0];
    let l = ring.iter().fold(0.0_f64, |m, &[x, y]| {
        m.max((x - x0).abs()).max((y - y0).abs())
    });
    4.0 * ring.len() as f64 * f64::EPSILON * l * (magnitude + l)
}

/// Largest absolute coordinate of `ring` (the scale of its rounding error).
fn grid_magnitude(ring: &[[f64; 2]]) -> f64 {
    ring.iter()
        .fold(0.0_f64, |m, &[x, y]| m.max(x.abs()).max(y.abs()))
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
    let mut exteriors: Vec<(Polygon, TracedRing, [f64; 4])> = Vec::new();
    let mut holes: Vec<TracedRing> = Vec::new();

    for mut ring in rings {
        debug_assert!(ring.world.len() >= 4 && ring.world.first() == ring.world.last());
        debug_assert!(ring.grid.len() == ring.world.len() && ring.grid.first() == ring.grid.last());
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

    for mut hole in holes {
        let [x, y] = interior_point(&hole.grid);
        let min_area2 = -hole.area2 - hole.noise;
        let owner = exteriors.iter_mut().find(|(_, ext, bbox)| {
            ext.area2 + ext.noise >= min_area2
                && x >= bbox[0]
                && x <= bbox[2]
                && y >= bbox[1]
                && y <= bbox[3]
                && point_in_ring_2d([x, y], &ext.grid)
        });
        let Some((poly, ..)) = owner else {
            return Err(Error::Topology("hole has no enclosing exterior ring"));
        };
        if hole.visible {
            // Reverse to RFC 7946 CW hole in Y-up world coordinates.
            hole.world.reverse();
            poly.holes.push(hole.world);
        }
    }

    // Hidden exteriors take their holes with them.
    Ok(exteriors
        .into_iter()
        .filter_map(|(poly, ext, _)| ext.visible.then_some(poly))
        .collect())
}

#[cfg(test)]
mod tests;
