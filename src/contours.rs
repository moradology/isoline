//! Pure-Rust marching-squares isoline extraction with bilinear saddle disambiguation
//! and canonical grid-edge topological segment chaining (#734).
//!
//! Kept zero-dependency and unsafe-free inside `isoline`.

use std::collections::HashMap;

/// Default hard cap on contour output vertices per request to prevent DoS on noisy grids.
pub const DEFAULT_MAX_CONTOUR_VERTICES: usize = 500_000;

/// Multiplier applied to a vertex cap to derive the default intermediate edge budget
/// (see [`ExtractLimits::from_max_vertices`]).
///
/// Polygonization collects one directed pixel edge per boundary pixel side before collinear
/// runs are merged, so the edge count can legitimately exceed the final vertex count. Eight
/// edges per output vertex leaves room for long straight runs while still bounding peak memory.
pub const DEFAULT_EDGES_PER_VERTEX: usize = 8;

/// Resource caps for grid extraction. A cap of `0` disables that cap (unlimited).
///
/// The edge budget is charged while intermediate segments / directed pixel edges are being
/// collected, so adversarial inputs (e.g. a checkerboard) fail with bounded peak memory
/// instead of building the full edge graph before the vertex cap is checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExtractLimits {
    /// Maximum total output vertices across all levels / classes (`0` = unlimited).
    pub max_vertices: usize,
    /// Maximum total intermediate edges (marching-squares segments or directed pixel edges)
    /// held in memory across all levels / classes (`0` = unlimited).
    pub max_edges: usize,
}

impl ExtractLimits {
    /// No vertex or edge cap.
    pub const UNLIMITED: Self = Self {
        max_vertices: 0,
        max_edges: 0,
    };

    /// Derive limits from a vertex cap, using an edge budget of
    /// `max_vertices * DEFAULT_EDGES_PER_VERTEX` (`0` keeps both caps disabled).
    ///
    /// This is what [`march_contours`], [`crate::march_isobands`], and
    /// [`crate::polygonize_grid`] use for their `max_vertices` argument.
    pub const fn from_max_vertices(max_vertices: usize) -> Self {
        Self {
            max_vertices,
            max_edges: max_vertices.saturating_mul(DEFAULT_EDGES_PER_VERTEX),
        }
    }
}

impl Default for ExtractLimits {
    fn default() -> Self {
        Self::from_max_vertices(DEFAULT_MAX_CONTOUR_VERTICES)
    }
}

#[inline]
pub(crate) const fn cap_or_unlimited(cap: usize) -> usize {
    if cap == 0 { usize::MAX } else { cap }
}

/// Running edge budget charged during intermediate edge collection.
pub(crate) struct EdgeBudget {
    used: usize,
    max_edges: usize,
    /// Whether every collected edge is guaranteed to become at least one output vertex, in
    /// which case exceeding `max_vertices` is also a certain (early) vertex-cap failure.
    vertex_floor: Option<usize>,
    what: &'static str,
    limits: ExtractLimits,
}

impl EdgeBudget {
    pub(crate) fn new(limits: ExtractLimits, what: &'static str, edges_are_vertices: bool) -> Self {
        Self {
            used: 0,
            max_edges: cap_or_unlimited(limits.max_edges),
            vertex_floor: edges_are_vertices.then_some(cap_or_unlimited(limits.max_vertices)),
            what,
            limits,
        }
    }

    /// Charge `n` newly collected edges, failing as soon as a cap is exceeded.
    #[inline]
    pub(crate) fn charge(&mut self, n: usize) -> Result<(), String> {
        self.used = self.used.saturating_add(n);
        if self.used > self.max_edges {
            return Err(format!(
                "{} edge count exceeds cap ({}); increase increment or reduce bbox/max_size",
                self.what, self.limits.max_edges
            ));
        }
        if let Some(max_verts) = self.vertex_floor
            && self.used > max_verts
        {
            return Err(format!(
                "{} vertex count exceeds cap ({}); increase increment or reduce bbox/max_size",
                self.what, self.limits.max_vertices
            ));
        }
        Ok(())
    }
}

/// Typed validation error returned by the `ContourGrid::try_*` constructors.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GridError {
    /// Grid dimensions are below the minimum this constructor accepts.
    TooSmall {
        /// Requested width.
        width: usize,
        /// Requested height.
        height: usize,
        /// Minimum accepted size on each axis.
        min_side: usize,
    },
    /// A grid dimension exceeds the supported `u32` index range.
    TooLarge {
        /// Requested width.
        width: usize,
        /// Requested height.
        height: usize,
    },
    /// `values.len()` does not equal `width * height`.
    LengthMismatch {
        /// Supplied value count.
        len: usize,
        /// Requested width.
        width: usize,
        /// Requested height.
        height: usize,
    },
    /// A bbox coordinate is `NaN` or infinite.
    NonFiniteBbox {
        /// Offending `[minx, miny, maxx, maxy]`.
        bbox: [f64; 4],
    },
    /// The bbox has zero or negative width or height (`maxx <= minx` or `maxy <= miny`).
    EmptyExtent {
        /// Offending `[minx, miny, maxx, maxy]`.
        bbox: [f64; 4],
    },
    /// The derived cell size is non-finite (extent overflows `f64`), zero, or too small to
    /// separate adjacent nodes at the bbox's coordinate magnitude.
    InvalidCellSize {
        /// Derived X step per column.
        step_x: f64,
        /// Derived Y step per row (as a positive magnitude).
        step_y: f64,
    },
}

impl std::fmt::Display for GridError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooSmall {
                width,
                height,
                min_side,
            } => write!(
                f,
                "contour grid must be at least {min_side}x{min_side} (got {width}x{height})"
            ),
            Self::TooLarge { width, height } => write!(
                f,
                "contour grid dimensions {width}x{height} exceed the u32 index range"
            ),
            Self::LengthMismatch { len, width, height } => {
                write!(f, "contour grid value length {len} != {width} * {height}")
            }
            Self::NonFiniteBbox { bbox } => write!(f, "grid bbox {bbox:?} is not finite"),
            Self::EmptyExtent { bbox } => write!(
                f,
                "grid bbox {bbox:?} must have positive width and height (maxx > minx, maxy > miny)"
            ),
            Self::InvalidCellSize { step_x, step_y } => write!(
                f,
                "grid cell size {step_x} x {step_y} must be finite, nonzero, and resolvable at the bbox magnitude"
            ),
        }
    }
}

impl std::error::Error for GridError {}

fn check_dims(width: usize, height: usize, min_side: usize, len: usize) -> Result<(), GridError> {
    if width < min_side || height < min_side {
        return Err(GridError::TooSmall {
            width,
            height,
            min_side,
        });
    }
    if u32::try_from(width).is_err() || u32::try_from(height).is_err() {
        return Err(GridError::TooLarge { width, height });
    }
    if width.checked_mul(height) != Some(len) {
        return Err(GridError::LengthMismatch { len, width, height });
    }
    Ok(())
}

/// Validate `bbox` and derive `(step_x, step_y)` magnitudes for `cols x rows` cells.
fn bbox_steps(bbox: [f64; 4], cols: usize, rows: usize) -> Result<(f64, f64), GridError> {
    if !bbox.iter().all(|v| v.is_finite()) {
        return Err(GridError::NonFiniteBbox { bbox });
    }
    let [minx, miny, maxx, maxy] = bbox;
    if !(maxx > minx && maxy > miny) {
        return Err(GridError::EmptyExtent { bbox });
    }
    let dx = (maxx - minx) / (cols as f64);
    let dy = (maxy - miny) / (rows as f64);
    let resolvable = |step: f64, lo: f64, hi: f64| {
        step.is_finite() && step > 0.0 && step > lo.abs().max(hi.abs()) * (f64::EPSILON / 2.0)
    };
    if !(resolvable(dx, minx, maxx) && resolvable(dy, miny, maxy)) {
        return Err(GridError::InvalidCellSize {
            step_x: dx,
            step_y: dy,
        });
    }
    Ok((dx, dy))
}

/// Regular 2-D row-major grid of elevation/scalar values with affine origin and cell step.
#[derive(Debug, Clone)]
pub struct ContourGrid {
    /// Number of columns (nodes per row).
    pub width: usize,
    /// Number of rows.
    pub height: usize,
    /// X coordinate of node `(col=0, row=0)`.
    pub origin_x: f64,
    /// Y coordinate of node `(col=0, row=0)`.
    pub origin_y: f64,
    /// X coordinate step per column (typically positive).
    pub step_x: f64,
    /// Y coordinate step per row (typically negative for north-up grids).
    pub step_y: f64,
    /// Row-major `width * height` values; non-finite values mark nodata gaps.
    pub values: Vec<f64>,
}

impl ContourGrid {
    /// Wrap a `width x height` raster rendered over `bbox = [minx, miny, maxx, maxy]`
    /// following GDAL's `(col + 0.5, row + 0.5)` pixel-center convention (#734 §1).
    ///
    /// See [`Self::try_from_pixel_centers`] for the typed-error variant and validation rules.
    pub fn from_pixel_centers(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        Self::try_from_pixel_centers(bbox, width, height, values).map_err(|e| e.to_string())
    }

    /// Typed-error variant of [`Self::from_pixel_centers`]; requires at least a 2x2 grid.
    ///
    /// The bbox must be finite with `maxx > minx` and `maxy > miny`, and the derived cell size
    /// must be finite, nonzero, and resolvable at the bbox's coordinate magnitude.
    pub fn try_from_pixel_centers(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, GridError> {
        check_dims(width, height, 2, values.len())?;
        Self::try_from_pixel_classes(bbox, width, height, values)
    }

    /// Like [`Self::from_pixel_centers`] but accepts any non-empty grid, including a single row
    /// or column: polygonization traces pixel edges and needs no 2x2 cell.
    pub fn from_pixel_classes(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        Self::try_from_pixel_classes(bbox, width, height, values).map_err(|e| e.to_string())
    }

    /// Typed-error variant of [`Self::from_pixel_classes`]; requires a non-empty grid and the
    /// same bbox validation as [`Self::try_from_pixel_centers`].
    pub fn try_from_pixel_classes(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, GridError> {
        check_dims(width, height, 1, values.len())?;
        let (dx, dy) = bbox_steps(bbox, width, height)?;
        Ok(Self {
            width,
            height,
            origin_x: bbox[0] + 0.5 * dx,
            origin_y: bbox[3] - 0.5 * dy,
            step_x: dx,
            step_y: -dy,
            values,
        })
    }

    /// Wrap a vertex-aligned `(N+1) x (N+1)` tile-corner lattice spanning exact `bbox` edges
    /// so neighboring tiles evaluate identical boundary vertices (`0` topological gap).
    pub fn from_vertex_corners(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        Self::try_from_vertex_corners(bbox, width, height, values).map_err(|e| e.to_string())
    }

    /// Typed-error variant of [`Self::from_vertex_corners`]; requires at least a 2x2 lattice
    /// and the same bbox validation as [`Self::try_from_pixel_centers`].
    pub fn try_from_vertex_corners(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, GridError> {
        check_dims(width, height, 2, values.len())?;
        let (dx, dy) = bbox_steps(bbox, width - 1, height - 1)?;
        Ok(Self {
            width,
            height,
            origin_x: bbox[0],
            origin_y: bbox[3],
            step_x: dx,
            step_y: -dy,
            values,
        })
    }

    /// Compute finite `[min, max]` across grid nodes (`None` if all nodes are non-finite).
    pub fn finite_min_max(&self) -> Option<(f64, f64)> {
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        let mut any = false;
        for &v in &self.values {
            if v.is_finite() {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
                any = true;
            }
        }
        any.then_some((mn, mx))
    }

    #[inline(always)]
    pub(crate) fn node_xy(&self, col: usize, row: usize) -> [f64; 2] {
        [
            self.origin_x + (col as f64) * self.step_x,
            self.origin_y + (row as f64) * self.step_y,
        ]
    }

    /// Validate that `values` has at least `width * height` elements and that dimensions meet
    /// `min_side` on both axes (guards manually-constructed struct literals against panicking).
    pub(crate) fn validate_backing_slice(&self, min_side: usize) -> Result<(), String> {
        if self.width < min_side || self.height < min_side {
            return Err(format!(
                "contour grid must be at least {min_side}x{min_side} (got {}x{})",
                self.width, self.height
            ));
        }
        if u32::try_from(self.width).is_err() || u32::try_from(self.height).is_err() {
            return Err(GridError::TooLarge {
                width: self.width,
                height: self.height,
            }
            .to_string());
        }
        let Some(expected) = self.width.checked_mul(self.height) else {
            return Err(format!(
                "contour grid dimensions {}x{} overflow usize",
                self.width, self.height
            ));
        };
        if self.values.len() < expected {
            return Err(format!(
                "contour grid value length {} < {} * {} ({expected})",
                self.values.len(),
                self.width,
                self.height
            ));
        }
        Ok(())
    }
}

/// Extracted contour polylines/rings for a single elevation level `z`.
#[derive(Debug, Clone, PartialEq)]
pub struct ContourLevel {
    /// Threshold value `z` this level was extracted at.
    pub elevation: f64,
    /// Connected chains `[ [x, y], ... ]`; closed interior loops satisfy `first == last`.
    pub lines: Vec<Vec<[f64; 2]>>,
}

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

/// March all requested `levels` across `grid` and stitch segments into topological chains,
/// enforcing `max_vertices` to keep noisy grids bounded.
///
/// Passing `max_vertices == 0` disables the vertex cap (unlimited). The intermediate segment
/// budget is derived via [`ExtractLimits::from_max_vertices`]; use
/// [`march_contours_with_limits`] to set it explicitly.
pub fn march_contours(
    grid: &ContourGrid,
    levels: &[f64],
    max_vertices: usize,
) -> Result<Vec<ContourLevel>, String> {
    march_contours_with_limits(grid, levels, ExtractLimits::from_max_vertices(max_vertices))
}

/// [`march_contours`] with explicit vertex and intermediate-segment caps.
///
/// Segments are charged against `limits.max_edges` (and, since every segment becomes at least
/// one output vertex, against `limits.max_vertices`) as they are collected, so noisy grids fail
/// before the full segment graph is materialized.
pub fn march_contours_with_limits(
    grid: &ContourGrid,
    levels: &[f64],
    limits: ExtractLimits,
) -> Result<Vec<ContourLevel>, String> {
    grid.validate_backing_slice(2)?;
    let w = grid.width;
    let h = grid.height;
    let max_verts = cap_or_unlimited(limits.max_vertices);
    let mut budget = EdgeBudget::new(limits, "contour", true);

    let mut out = Vec::with_capacity(levels.len());
    let mut total_vertices = 0usize;

    for &z in levels {
        if !z.is_finite() {
            continue;
        }
        let mut segs: Vec<Segment> = Vec::new();
        let mut adj: HashMap<EdgeKey, Vec<usize>> = HashMap::new();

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
                let tl = row0[c];
                let tr = row0[c + 1];
                let br = row1[c + 1];
                let bl = row1[c];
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
                    adj.entry(k0).or_default().push(idx);
                    adj.entry(k1).or_default().push(idx);
                };

                level_segments(mask, [tl, tr, br, bl], z, &mut push_pair);
                budget.charge(segs.len() - before)?;
            }
        }

        if segs.is_empty() {
            continue;
        }

        let lines = chain_segments(&segs, &adj, &mut total_vertices, max_verts)?;
        if !lines.is_empty() {
            out.push(ContourLevel {
                elevation: z,
                lines,
            });
        }
    }

    Ok(out)
}

fn walk_chain(
    segs: &[Segment],
    adj: &HashMap<EdgeKey, Vec<usize>>,
    visited: &mut [bool],
    start_seg: usize,
    start_edge: EdgeKey,
    total_vertices: &mut usize,
    max_vertices: usize,
) -> Result<Vec<[f64; 2]>, String> {
    visited[start_seg] = true;
    let s0 = &segs[start_seg];
    let (first_pt, mut cur_pt, mut cur_edge) = if s0.e0 == start_edge {
        (s0.p0, s0.p1, s0.e1)
    } else {
        (s0.p1, s0.p0, s0.e0)
    };
    let mut pts = vec![first_pt, cur_pt];
    *total_vertices += 2;
    if *total_vertices > max_vertices {
        return Err(format!(
            "contour vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
        ));
    }

    while let Some(neighbors) = adj.get(&cur_edge) {
        let next_seg = neighbors.iter().copied().find(|&idx| !visited[idx]);
        let Some(ns) = next_seg else {
            if cur_edge == start_edge && pts.len() >= 3 {
                pts.push(pts[0]);
                *total_vertices += 1;
                if *total_vertices > max_vertices {
                    return Err(format!(
                        "contour vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
                    ));
                }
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
            *total_vertices += 1;
            if *total_vertices > max_vertices {
                return Err(format!(
                    "contour vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
                ));
            }
            break;
        }
        pts.push(cur_pt);
        *total_vertices += 1;
        if *total_vertices > max_vertices {
            return Err(format!(
                "contour vertex count exceeds cap ({max_vertices}); increase increment or reduce bbox/max_size"
            ));
        }
    }
    pts.dedup();
    Ok(pts)
}

fn chain_segments(
    segs: &[Segment],
    adj: &HashMap<EdgeKey, Vec<usize>>,
    total_vertices: &mut usize,
    max_vertices: usize,
) -> Result<Vec<Vec<[f64; 2]>>, String> {
    let mut visited = vec![false; segs.len()];
    let mut chains = Vec::new();

    // Pass 1: open polylines anchored at degree-1 boundary / nodata endpoints (sorted deterministically).
    let mut open_starts: Vec<(EdgeKey, usize)> = adj
        .iter()
        .filter_map(|(&ek, list)| (list.len() == 1).then_some((ek, list[0])))
        .collect();
    open_starts.sort_unstable_by_key(|&(ek, seg_i)| {
        let ax = match ek.axis {
            EdgeAxis::H => 0u8,
            EdgeAxis::V => 1u8,
        };
        (ax, ek.row, ek.col, seg_i)
    });
    for (ek, seg_i) in open_starts {
        if !visited[seg_i] {
            chains.push(walk_chain(
                segs,
                adj,
                &mut visited,
                seg_i,
                ek,
                total_vertices,
                max_vertices,
            )?);
        }
    }

    // Pass 2: remaining interior closed rings.
    for (seg_i, seg) in segs.iter().enumerate() {
        if !visited[seg_i] {
            chains.push(walk_chain(
                segs,
                adj,
                &mut visited,
                seg_i,
                seg.e0,
                total_vertices,
                max_vertices,
            )?);
        }
    }

    chains.retain(|line| line.len() >= 2);
    Ok(chains)
}

#[cfg(test)]
mod tests;
