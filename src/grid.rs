//! Validated input grids. Registration is part of the type: [`NodeGrid`] samples values at
//! points (contours, isobands), [`CellGrid`] assigns values to pixel areas (polygonize).

use std::borrow::Cow;

use crate::{ClassPolygons, Contour, Error, Isoband, Limits};

/// Validation error returned by the [`NodeGrid`] and [`CellGrid`] constructors.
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
    /// A grid dimension exceeds the supported index range (`u32` nodes, `i32` pixel corners).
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
                "grid must be at least {min_side}x{min_side} (got {width}x{height})"
            ),
            Self::TooLarge { width, height } => write!(
                f,
                "grid dimensions {width}x{height} exceed the supported index range"
            ),
            Self::LengthMismatch { len, width, height } => {
                write!(f, "grid value length {len} != {width} * {height}")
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

/// Row-major raster with a north-up affine: `(origin_x, origin_y)` is the world position of
/// grid point `(col = 0, row = 0)`, `step_y` is negative.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Raster<'a> {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) origin_x: f64,
    pub(crate) origin_y: f64,
    pub(crate) step_x: f64,
    pub(crate) step_y: f64,
    /// Supplied `[maxx, miny]`, returned verbatim for the outer column / row so adjacent
    /// grids agree on their shared edge even when `origin + n * step` would round.
    far_xy: [f64; 2],
    /// Column / row index lying on the far bbox edge (`usize::MAX` if none, e.g. pixel centres).
    far_idx: [usize; 2],
    pub(crate) values: Cow<'a, [f64]>,
}

/// How grid points relate to the bbox; each registration has its own construction rule.
#[derive(Clone, Copy)]
enum Layout {
    /// Nodes at pixel centres: `n` steps span the bbox, inset by half a step.
    PixelCenters,
    /// Nodes on the bbox edges: `n - 1` steps span the bbox.
    Vertices,
    /// Pixel areas: `n` steps span the bbox; the origin is the `(0, 0)` corner.
    Cells,
}

impl Layout {
    fn min_side(self) -> usize {
        match self {
            Self::PixelCenters | Self::Vertices => 2,
            Self::Cells => 1,
        }
    }

    /// Largest dimension: node indices are `u32`, pixel corners (`0..=n`) are traced as `i32`.
    fn max_side(self) -> usize {
        match self {
            Self::PixelCenters | Self::Vertices => u32::MAX as usize,
            Self::Cells => i32::MAX as usize,
        }
    }

    fn intervals(self, n: usize) -> usize {
        match self {
            Self::Vertices => n - 1,
            Self::PixelCenters | Self::Cells => n,
        }
    }

    fn inset(self) -> f64 {
        match self {
            Self::PixelCenters => 0.5,
            Self::Vertices | Self::Cells => 0.0,
        }
    }
}

impl Raster<'_> {
    /// The single validator: dimensions, index range, backing length, and bbox / cell size.
    fn new<'a>(
        layout: Layout,
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Cow<'a, [f64]>,
    ) -> Result<Raster<'a>, GridError> {
        let min_side = layout.min_side();
        if width < min_side || height < min_side {
            return Err(GridError::TooSmall {
                width,
                height,
                min_side,
            });
        }
        if width > layout.max_side() || height > layout.max_side() {
            return Err(GridError::TooLarge { width, height });
        }
        let len = values.len();
        if width.checked_mul(height) != Some(len) {
            return Err(GridError::LengthMismatch { len, width, height });
        }
        if !bbox.iter().all(|v| v.is_finite()) {
            return Err(GridError::NonFiniteBbox { bbox });
        }
        let [minx, miny, maxx, maxy] = bbox;
        if !(maxx > minx && maxy > miny) {
            return Err(GridError::EmptyExtent { bbox });
        }
        let dx = (maxx - minx) / (layout.intervals(width) as f64);
        let dy = (maxy - miny) / (layout.intervals(height) as f64);
        let resolvable = |step: f64, lo: f64, hi: f64| {
            step.is_finite() && step > 0.0 && step > lo.abs().max(hi.abs()) * (f64::EPSILON / 2.0)
        };
        if !(resolvable(dx, minx, maxx) && resolvable(dy, miny, maxy)) {
            return Err(GridError::InvalidCellSize {
                step_x: dx,
                step_y: dy,
            });
        }
        let inset = layout.inset();
        Ok(Raster {
            width,
            height,
            origin_x: minx + inset * dx,
            origin_y: maxy - inset * dy,
            step_x: dx,
            step_y: -dy,
            far_xy: [maxx, miny],
            far_idx: match layout {
                Layout::PixelCenters => [usize::MAX; 2],
                _ => [layout.intervals(width), layout.intervals(height)],
            },
            values,
        })
    }

    /// World position of grid point `(col, row)` (a node, or a pixel corner for cells).
    #[inline(always)]
    pub(crate) fn node_xy(&self, col: usize, row: usize) -> [f64; 2] {
        [
            if col == self.far_idx[0] {
                self.far_xy[0]
            } else {
                self.origin_x + (col as f64) * self.step_x
            },
            if row == self.far_idx[1] {
                self.far_xy[1]
            } else {
                self.origin_y + (row as f64) * self.step_y
            },
        ]
    }
}

/// Grid of values sampled **at points** (nodes), for [`contours`](Self::contours) and
/// [`isobands`](Self::isobands).
///
/// Values are row-major, north-up (row 0 is the `maxy` edge). Non-finite values mark nodata:
/// every cell touching one is skipped. Construction validates everything once; extraction
/// cannot fail on a malformed grid.
///
/// Input values are borrowed or owned (`&[f64]` or `Vec<f64>`) via [`Cow`].
#[derive(Debug, Clone, PartialEq)]
pub struct NodeGrid<'a> {
    pub(crate) raster: Raster<'a>,
}

impl<'a> NodeGrid<'a> {
    /// Nodes at pixel centres of a `width x height` raster covering
    /// `bbox = [minx, miny, maxx, maxy]` (GDAL's `(col + 0.5, row + 0.5)` convention).
    ///
    /// Requires at least a 2x2 grid and a finite bbox with `maxx > minx`, `maxy > miny`, and
    /// a cell size resolvable at the bbox's coordinate magnitude.
    pub fn pixel_centers(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: impl Into<Cow<'a, [f64]>>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(Layout::PixelCenters, bbox, width, height, values.into())?;
        Ok(Self { raster })
    }

    /// Nodes on a lattice whose outer nodes lie **exactly** on the bbox edges: `width` nodes
    /// span `minx..=maxx`. Neighbouring tiles that share an edge evaluate identical boundary
    /// vertices, so contours line up across tile seams with no gap.
    ///
    /// Requires at least a 2x2 lattice and the same bbox validation as
    /// [`Self::pixel_centers`].
    pub fn vertices(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: impl Into<Cow<'a, [f64]>>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(Layout::Vertices, bbox, width, height, values.into())?;
        Ok(Self { raster })
    }

    /// Number of nodes per row.
    pub fn width(&self) -> usize {
        self.raster.width
    }

    /// Number of rows.
    pub fn height(&self) -> usize {
        self.raster.height
    }

    /// Row-major `width * height` values.
    pub fn values(&self) -> &[f64] {
        &self.raster.values
    }

    /// Finite `(min, max)` across all nodes, or `None` if every node is non-finite.
    pub fn finite_min_max(&self) -> Option<(f64, f64)> {
        self.values()
            .iter()
            .filter(|v| v.is_finite())
            .fold(None, |acc, &v| match acc {
                None => Some((v, v)),
                Some((mn, mx)) => Some((v.min(mn), v.max(mx))),
            })
    }

    /// Marching-squares isolines at each of `levels`, chained into polylines in world
    /// coordinates. Closed loops satisfy `first == last`.
    ///
    /// Returns one [`Contour`] per level that produced at least one line, in input order.
    /// Saddles are resolved with the bilinear asymptotic decider; a node exactly equal to a
    /// level counts as above it.
    ///
    /// # Errors
    ///
    /// [`Error::NonFiniteLevel`] if any level is `NaN` or infinite, and
    /// [`Error::LimitExceeded`] as soon as `limits` is exceeded.
    pub fn contours(&self, levels: &[f64], limits: Limits) -> Result<Vec<Contour>, Error> {
        crate::contours::march(&self.raster, levels, limits)
    }

    /// Filled bands `[breaks[i], breaks[i + 1])` as polygons with nested holes, in world
    /// coordinates. Threshold ties belong to the upper band.
    ///
    /// Returns one [`Isoband`] per non-empty band, in ascending order. Fewer than two breaks
    /// yields no bands.
    ///
    /// # Errors
    ///
    /// [`Error::NonFiniteLevel`] for a `NaN` or infinite break, [`Error::UnsortedBreaks`] if
    /// breaks are not strictly increasing, and [`Error::LimitExceeded`] as soon as `limits`
    /// is exceeded.
    pub fn isobands(&self, breaks: &[f64], limits: Limits) -> Result<Vec<Isoband>, Error> {
        crate::isobands::march(&self.raster, breaks, limits)
    }
}

/// Grid of values covering **pixel areas**, for [`polygonize`](Self::polygonize).
///
/// Values are row-major, north-up (row 0 is the `maxy` edge). Non-finite values mark nodata.
/// Construction validates everything once.
#[derive(Debug, Clone, PartialEq)]
pub struct CellGrid<'a> {
    /// Origin is the `(0, 0)` pixel **corner** (`minx`, `maxy`).
    pub(crate) raster: Raster<'a>,
}

impl<'a> CellGrid<'a> {
    /// A `width x height` raster of pixels covering `bbox = [minx, miny, maxx, maxy]`.
    ///
    /// Requires a non-empty grid (a single row or column is fine) and a finite bbox with
    /// `maxx > minx`, `maxy > miny`, and a resolvable cell size.
    pub fn new(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: impl Into<Cow<'a, [f64]>>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(Layout::Cells, bbox, width, height, values.into())?;
        Ok(Self { raster })
    }

    /// Number of pixels per row.
    pub fn width(&self) -> usize {
        self.raster.width
    }

    /// Number of rows.
    pub fn height(&self) -> usize {
        self.raster.height
    }

    /// Row-major `width * height` values.
    pub fn values(&self) -> &[f64] {
        &self.raster.values
    }

    /// GDAL-style polygonization (4-connectivity) along exact pixel edges.
    ///
    /// Finite values are rounded to `i64` classes; non-finite pixels are nodata and excluded.
    /// Collinear runs are merged, and holes are nested inside their enclosing exterior.
    /// Returns one [`ClassPolygons`] per class, sorted ascending by class.
    ///
    /// # Errors
    ///
    /// [`Error::LimitExceeded`] as soon as `limits` is exceeded, or [`Error::Topology`] on an
    /// internal tracing failure.
    pub fn polygonize(&self, limits: Limits) -> Result<Vec<ClassPolygons>, Error> {
        crate::polygonize::polygonize(&self.raster, limits)
    }
}

#[cfg(test)]
mod tests;
