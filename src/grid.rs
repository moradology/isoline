//! Validated input grids. Registration is part of the type: [`NodeGrid`] samples values at
//! points (contours, isobands), [`CellGrid`] assigns values to pixel areas (polygonize).

use std::borrow::Cow;

use crate::{ClassPolygons, Contour, Error, Isoband, Limits};

mod private {
    pub trait Sealed {}
}

/// Scalar sample type supported by [`NodeGrid`] and [`CellGrid`] (`f64` or `f32`).
///
/// Sealed so extractors can convert `f32` grids on the fly during traversal without
/// allocating an intermediate `Vec<f64>`.
pub trait Scalar: Copy + private::Sealed {
    /// Widen this sample to `f64` for extraction.
    fn to_f64(self) -> f64;
}

impl private::Sealed for f64 {}
impl Scalar for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

impl private::Sealed for f32 {}
impl Scalar for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

/// Backing storage accepted by [`NodeGrid`] and [`CellGrid`] constructors.
///
/// Implemented for borrowed (`&[T]`, `&Vec<T>`, `&[T; N]`, `&Box<[T]>`, `&Cow<[T]>`,
/// `&mut [T]`, `&mut Vec<T>`) and owned (`Vec<T>`, `Box<[T]>`, `Cow<[T]>`) buffers
/// so callers never need `&values[..]` ceremony or unnecessary copies.
pub trait GridValues<'a, T: Scalar>: private::Sealed {
    /// Convert into borrowed or owned slice storage.
    fn into_cow(self) -> Cow<'a, [T]>;
}

impl<T: Scalar> private::Sealed for &[T] {}
impl<'a, T: Scalar> GridValues<'a, T> for &'a [T] {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Borrowed(self)
    }
}

impl<T: Scalar> private::Sealed for &mut [T] {}
impl<'a, T: Scalar> GridValues<'a, T> for &'a mut [T] {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Borrowed(self)
    }
}

impl<T: Scalar> private::Sealed for &Vec<T> {}
impl<'a, T: Scalar> GridValues<'a, T> for &'a Vec<T> {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Borrowed(self.as_slice())
    }
}

impl<T: Scalar> private::Sealed for &mut Vec<T> {}
impl<'a, T: Scalar> GridValues<'a, T> for &'a mut Vec<T> {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Borrowed(self.as_slice())
    }
}

impl<T: Scalar> private::Sealed for Vec<T> {}
impl<'a, T: Scalar> GridValues<'a, T> for Vec<T> {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Owned(self)
    }
}

impl<T: Scalar> private::Sealed for Box<[T]> {}
impl<'a, T: Scalar> GridValues<'a, T> for Box<[T]> {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Owned(self.into_vec())
    }
}

impl<T: Scalar> private::Sealed for &Box<[T]> {}
impl<'a, T: Scalar> GridValues<'a, T> for &'a Box<[T]> {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Borrowed(self.as_ref())
    }
}

impl<T: Scalar> private::Sealed for Cow<'_, [T]> {}
impl<'a, T: Scalar> GridValues<'a, T> for Cow<'a, [T]> {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        self
    }
}

impl<T: Scalar> private::Sealed for &Cow<'_, [T]> {}
impl<'a, 'b, T: Scalar> GridValues<'a, T> for &'a Cow<'b, [T]> {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Borrowed(self.as_ref())
    }
}

impl<T: Scalar, const N: usize> private::Sealed for &[T; N] {}
impl<'a, T: Scalar, const N: usize> GridValues<'a, T> for &'a [T; N] {
    #[inline]
    fn into_cow(self) -> Cow<'a, [T]> {
        Cow::Borrowed(self.as_slice())
    }
}

/// Axis-aligned bounding box `[min_x, min_y, max_x, max_y]` in world coordinates.
///
/// Implements `From<[f64; 4]>` and `Into<[f64; 4]>`, so callers may pass either a named
/// `Bbox { min_x, min_y, max_x, max_y }` or a positional `[min_x, min_y, max_x, max_y]`
/// array wherever a bounding box is expected.
///
/// ```
/// use isoline::Bbox;
///
/// let a = Bbox::new(-10.0, 20.0, 30.0, 50.0);
/// let b: Bbox = [-10.0, 20.0, 30.0, 50.0].into();
/// assert_eq!(a, b);
/// assert_eq!(a, [-10.0, 20.0, 30.0, 50.0]);
/// assert_eq!((a.width(), a.height()), (40.0, 30.0));
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bbox {
    /// Western / minimum X coordinate.
    pub min_x: f64,
    /// Southern / minimum Y coordinate.
    pub min_y: f64,
    /// Eastern / maximum X coordinate.
    pub max_x: f64,
    /// Northern / maximum Y coordinate.
    pub max_y: f64,
}

impl Bbox {
    /// Construct a bounding box from `[min_x, min_y, max_x, max_y]`.
    #[must_use]
    #[inline]
    pub const fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// Horizontal span `max_x - min_x`.
    #[must_use]
    #[inline]
    pub const fn width(&self) -> f64 {
        self.max_x - self.min_x
    }

    /// Vertical span `max_y - min_y`.
    #[must_use]
    #[inline]
    pub const fn height(&self) -> f64 {
        self.max_y - self.min_y
    }

    /// Convert to `[min_x, min_y, max_x, max_y]`.
    #[must_use]
    #[inline]
    pub const fn to_array(self) -> [f64; 4] {
        [self.min_x, self.min_y, self.max_x, self.max_y]
    }
}

impl From<[f64; 4]> for Bbox {
    #[inline]
    fn from([min_x, min_y, max_x, max_y]: [f64; 4]) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }
}

impl From<Bbox> for [f64; 4] {
    #[inline]
    fn from(b: Bbox) -> Self {
        b.to_array()
    }
}

impl PartialEq<[f64; 4]> for Bbox {
    #[inline]
    fn eq(&self, other: &[f64; 4]) -> bool {
        self.to_array() == *other
    }
}

impl PartialEq<Bbox> for [f64; 4] {
    #[inline]
    fn eq(&self, other: &Bbox) -> bool {
        *self == other.to_array()
    }
}

impl std::fmt::Display for Bbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}, {}, {}, {}]",
            self.min_x, self.min_y, self.max_x, self.max_y
        )
    }
}

/// Validation error returned by the [`NodeGrid`] and [`CellGrid`] constructors.
///
/// Floating-point fields use numeric equality, so signed zeros compare equal.
/// All NaNs compare equal regardless of sign or payload.
#[derive(Debug, Clone)]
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
    /// The validity mask must contain one byte per sample.
    MaskLengthMismatch {
        /// Supplied byte count.
        len: usize,
        /// Number of samples.
        expected: usize,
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

fn float_eq(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

impl PartialEq for GridError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::TooSmall {
                    width,
                    height,
                    min_side,
                },
                Self::TooSmall {
                    width: other_width,
                    height: other_height,
                    min_side: other_min_side,
                },
            ) => width == other_width && height == other_height && min_side == other_min_side,
            (
                Self::TooLarge { width, height },
                Self::TooLarge {
                    width: other_width,
                    height: other_height,
                },
            ) => width == other_width && height == other_height,
            (
                Self::LengthMismatch { len, width, height },
                Self::LengthMismatch {
                    len: other_len,
                    width: other_width,
                    height: other_height,
                },
            ) => len == other_len && width == other_width && height == other_height,
            (
                Self::MaskLengthMismatch { len, expected },
                Self::MaskLengthMismatch {
                    len: other_len,
                    expected: other_expected,
                },
            ) => len == other_len && expected == other_expected,
            (
                Self::InvalidCellSize { step_x, step_y },
                Self::InvalidCellSize {
                    step_x: other_step_x,
                    step_y: other_step_y,
                },
            ) => float_eq(*step_x, *other_step_x) && float_eq(*step_y, *other_step_y),
            (Self::NonFiniteBbox { bbox: a }, Self::NonFiniteBbox { bbox: b })
            | (Self::EmptyExtent { bbox: a }, Self::EmptyExtent { bbox: b }) => {
                a.iter().zip(b).all(|(&x, &y)| float_eq(x, y))
            }
            _ => false,
        }
    }
}

impl Eq for GridError {}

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
            Self::MaskLengthMismatch { len, expected } => {
                write!(f, "validity mask length {len} != {expected}")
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
pub(crate) struct Raster<'a, T: Scalar = f64> {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Supplied world bounding box; its `[max_x, min_y]` edges are also returned verbatim for
    /// the outer column / row so adjacent grids agree on their shared edge.
    pub(crate) bbox: Bbox,
    pub(crate) origin_x: f64,
    pub(crate) origin_y: f64,
    pub(crate) step_x: f64,
    pub(crate) step_y: f64,
    /// Column / row index lying on the far bbox edge (`usize::MAX` if none, e.g. pixel centres).
    far_idx: [usize; 2],
    pub(crate) values: Cow<'a, [T]>,
    nodata: Option<f64>,
    validity: Option<&'a [u8]>,
}

/// How grid points relate to the bbox; each registration has its own construction rule.
#[derive(Clone, Copy)]
pub(crate) enum Layout {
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

    fn point_count(self, n: usize) -> usize {
        match self {
            Self::PixelCenters | Self::Vertices => n,
            Self::Cells => n + 1,
        }
    }

    fn inset(self) -> f64 {
        match self {
            Self::PixelCenters => 0.5,
            Self::Vertices | Self::Cells => 0.0,
        }
    }
}

/// Verify that reconstructed coordinates along one axis are strictly monotonic in `f64`
/// (matching [`Raster::node_xy`] including any snapped far-edge endpoint).
fn axis_is_strictly_monotonic(
    lo: f64,
    hi: f64,
    origin: f64,
    signed_step: f64,
    far_idx: usize,
    far_val: f64,
    point_count: usize,
) -> bool {
    let step = signed_step.abs();
    if !(step.is_finite() && step > 0.0) {
        return false;
    }
    // Every reconstructed coordinate lies in `[lo, hi]`, so the local ULP is at most
    // `max_abs - max_abs.next_down()`. Since `point_count - 1 <= u32::MAX < 2^32`,
    // `(i as f64) * signed_step` has relative rounding error at most `2^-21` per step,
    // so `step >= 2 * max_ulp` guarantees strictly distinct adjacent coordinates in O(1).
    let max_abs = lo.abs().max(hi.abs());
    let max_ulp = max_abs - max_abs.next_down();
    // For subnormal steps, division can round up enough to reach the snapped
    // endpoint early, so check the actual coordinates below.
    if step.is_normal() && step >= 2.0 * max_ulp {
        return true;
    }
    let coord = |i: usize| {
        if i == far_idx {
            far_val
        } else {
            origin + (i as f64) * signed_step
        }
    };
    let increasing = signed_step > 0.0;
    let mut prev = coord(0);
    for i in 1..point_count {
        let cur = coord(i);
        let ok = if increasing { cur > prev } else { cur < prev };
        if !ok {
            return false;
        }
        prev = cur;
    }
    true
}

impl<'a, T: Scalar> Raster<'a, T> {
    /// The single validator: dimensions, index range, backing length, and bbox / cell size.
    fn new(
        layout: Layout,
        bbox: Bbox,
        width: usize,
        height: usize,
        values: Cow<'a, [T]>,
    ) -> Result<Self, GridError> {
        Self::registered(layout, bbox, width, height, Some(values))
    }

    // Row input uses the same affine and index checks but stores a sliding window.
    pub(crate) fn registered(
        layout: Layout,
        bbox: Bbox,
        width: usize,
        height: usize,
        values: Option<Cow<'a, [T]>>,
    ) -> Result<Self, GridError> {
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
        if let Some(ref values) = values {
            let len = values.len();
            if width.checked_mul(height) != Some(len) {
                return Err(GridError::LengthMismatch { len, width, height });
            }
        }
        let values = values.unwrap_or_default();
        let arr = bbox.to_array();
        if !arr.iter().all(|v| v.is_finite()) {
            return Err(GridError::NonFiniteBbox { bbox: arr });
        }
        let [minx, miny, maxx, maxy] = arr;
        if !(maxx > minx && maxy > miny) {
            return Err(GridError::EmptyExtent { bbox: arr });
        }
        let dx = (maxx - minx) / (layout.intervals(width) as f64);
        let dy = (maxy - miny) / (layout.intervals(height) as f64);
        let inset = layout.inset();
        let origin_x = minx + inset * dx;
        let origin_y = maxy - inset * dy;
        let far_idx = match layout {
            Layout::PixelCenters => [usize::MAX; 2],
            _ => [layout.intervals(width), layout.intervals(height)],
        };
        if !(axis_is_strictly_monotonic(
            minx,
            maxx,
            origin_x,
            dx,
            far_idx[0],
            maxx,
            layout.point_count(width),
        ) && axis_is_strictly_monotonic(
            miny,
            maxy,
            origin_y,
            -dy,
            far_idx[1],
            miny,
            layout.point_count(height),
        )) {
            return Err(GridError::InvalidCellSize {
                step_x: dx,
                step_y: dy,
            });
        }
        Ok(Raster {
            width,
            height,
            bbox,
            origin_x,
            origin_y,
            step_x: dx,
            step_y: -dy,
            far_idx,
            values,
            nodata: None,
            validity: None,
        })
    }

    /// World position of grid point `(col, row)` (a node, or a pixel corner for cells).
    #[inline(always)]
    pub(crate) fn node_xy(&self, col: usize, row: usize) -> [f64; 2] {
        [
            if col == self.far_idx[0] {
                self.bbox.max_x
            } else {
                self.origin_x + (col as f64) * self.step_x
            },
            if row == self.far_idx[1] {
                self.bbox.min_y
            } else {
                self.origin_y + (row as f64) * self.step_y
            },
        ]
    }

    fn with_validity(mut self, mask: &'a [u8]) -> Result<Self, GridError> {
        if mask.len() != self.values.len() {
            return Err(GridError::MaskLengthMismatch {
                len: mask.len(),
                expected: self.values.len(),
            });
        }
        self.validity = Some(mask);
        Ok(self)
    }

    /// Map excluded samples to the same representation as a pre-masked raster.
    #[inline]
    pub(crate) fn sample(&self, i: usize) -> f64 {
        let v = self.values[i].to_f64();
        if self.nodata == Some(v) || self.validity.is_some_and(|mask| mask[i] == 0) {
            f64::NAN
        } else {
            v
        }
    }

    #[inline]
    pub(crate) fn corners(&self, i: usize) -> [f64; 4] {
        [
            self.sample(i),
            self.sample(i + 1),
            self.sample(i + self.width + 1),
            self.sample(i + self.width),
        ]
    }

    pub(crate) fn finite_min_max(&self) -> Option<(f64, f64)> {
        (0..self.values.len())
            .map(|i| self.sample(i))
            .filter(|v| v.is_finite())
            .fold(None, |acc, v| match acc {
                None => Some((v, v)),
                Some((mn, mx)) => Some((v.min(mn), v.max(mx))),
            })
    }
}

/// Grid of values sampled **at points** (nodes), for [`contours`](Self::contours) and
/// [`isobands`](Self::isobands).
///
/// Values are row-major, north-up (row 0 is the `max_y` edge). Non-finite values mark nodata:
/// every cell touching one is skipped. Construction validates everything once; extraction
/// cannot fail on a malformed grid.
///
/// Input values may be borrowed (`&[T]`, `&Vec<T>`, `&[T; N]`) or owned (`Vec<T>`, `Box<[T]>`,
/// `Cow<[T]>`) via [`GridValues`]. Use [`pixel_centers_f32`](Self::pixel_centers_f32) /
/// [`vertices_f32`](Self::vertices_f32) to work directly on `f32` rasters without copying
/// into `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeGrid<'a, T: Scalar = f64> {
    pub(crate) raster: Raster<'a, T>,
}

impl<'a> NodeGrid<'a, f64> {
    /// Nodes at pixel centres of a `width x height` raster covering
    /// `bbox = [min_x, min_y, max_x, max_y]` (GDAL's `(col + 0.5, row + 0.5)` convention).
    ///
    /// Requires at least a 2x2 grid and a finite bbox with `max_x > min_x`, `max_y > min_y`,
    /// and a cell size resolvable at the bbox's coordinate magnitude.
    pub fn pixel_centers(
        bbox: impl Into<Bbox>,
        width: usize,
        height: usize,
        values: impl GridValues<'a, f64>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(
            Layout::PixelCenters,
            bbox.into(),
            width,
            height,
            values.into_cow(),
        )?;
        Ok(Self { raster })
    }

    /// Nodes on a lattice whose outer nodes lie **exactly** on the bbox edges: `width` nodes
    /// span `min_x..=max_x`. Neighbouring tiles that share an edge evaluate identical boundary
    /// vertices, so contours line up across tile seams with no gap.
    ///
    /// Requires at least a 2x2 lattice and the same bbox validation as
    /// [`Self::pixel_centers`].
    pub fn vertices(
        bbox: impl Into<Bbox>,
        width: usize,
        height: usize,
        values: impl GridValues<'a, f64>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(
            Layout::Vertices,
            bbox.into(),
            width,
            height,
            values.into_cow(),
        )?;
        Ok(Self { raster })
    }
}

impl<'a> NodeGrid<'a, f32> {
    /// Like [`NodeGrid::pixel_centers`], backed directly by `f32` values (widened on the fly
    /// during extraction, avoiding an `f32 -> f64` copy).
    pub fn pixel_centers_f32(
        bbox: impl Into<Bbox>,
        width: usize,
        height: usize,
        values: impl GridValues<'a, f32>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(
            Layout::PixelCenters,
            bbox.into(),
            width,
            height,
            values.into_cow(),
        )?;
        Ok(Self { raster })
    }

    /// Like [`NodeGrid::vertices`], backed directly by `f32` values (widened on the fly during
    /// extraction, avoiding an `f32 -> f64` copy).
    pub fn vertices_f32(
        bbox: impl Into<Bbox>,
        width: usize,
        height: usize,
        values: impl GridValues<'a, f32>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(
            Layout::Vertices,
            bbox.into(),
            width,
            height,
            values.into_cow(),
        )?;
        Ok(Self { raster })
    }
}

impl<'a, T: Scalar> NodeGrid<'a, T> {
    /// Number of nodes per row.
    #[inline]
    pub fn width(&self) -> usize {
        self.raster.width
    }

    /// Number of rows.
    #[inline]
    pub fn height(&self) -> usize {
        self.raster.height
    }

    /// World bounding box supplied at construction.
    #[inline]
    pub fn bbox(&self) -> Bbox {
        self.raster.bbox
    }

    /// Row-major `width * height` values.
    #[inline]
    pub fn values(&self) -> &[T] {
        &self.raster.values
    }

    /// Exclude samples equal to this sentinel in addition to non-finite and masked samples.
    /// Replaces any previous sentinel. The original [values](Self::values) are unchanged.
    #[must_use]
    pub fn with_nodata(mut self, value: T) -> Self {
        self.raster.nodata = Some(value.to_f64());
        self
    }

    /// Borrow a row-major validity mask, replacing any previous mask. Zero excludes a
    /// sample, any nonzero byte permits it unless non-finite or equal to the sentinel.
    /// Returns [`GridError::MaskLengthMismatch`] unless there is one byte per sample.
    pub fn with_validity(self, mask: &'a [u8]) -> Result<Self, GridError> {
        Ok(Self {
            raster: self.raster.with_validity(mask)?,
        })
    }

    /// Finite `(min, max)` across valid samples, or `None` if none remain.
    pub fn finite_min_max(&self) -> Option<(f64, f64)> {
        self.raster.finite_min_max()
    }

    /// Absolute multiples of `interval` that fall within this grid's finite value range,
    /// strictly increasing, ready for [`Self::contours`] or (as breaks) [`Self::isobands`].
    ///
    /// The rounded product `k as f64 * interval` must lie within the inclusive bounds
    /// from [`Self::finite_min_max`] (`NaN` and infinite nodes are ignored).
    /// The result is empty if the grid has no finite value or no multiple lies in range.
    ///
    /// # Why an interval and not a count
    ///
    /// Each level is computed independently as `k as f64 * interval` for an integer `k`, so
    /// it depends only on `interval` and `k`, never on this grid's range. Two adjacent tiles
    /// with different value ranges therefore produce **bit-identical** levels wherever their
    /// ranges overlap, and contours extracted at those levels meet exactly along the shared
    /// seam. A count-based scheme ("N evenly spaced levels between min and max") derives
    /// levels from each tile's own range, so neighbours would disagree and seams would
    /// break.
    ///
    /// ```
    /// use isoline::NodeGrid;
    ///
    /// let g = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.3, f64::NAN, 2.1, 4.9])?;
    /// assert_eq!(g.levels_every(2.0)?, vec![2.0, 4.0]);
    /// let contours = g.contours(&g.levels_every(2.0)?)?;
    /// assert!(contours.len() <= 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInterval`] unless `interval` is finite and `> 0`, and
    /// [`Error::LimitExceeded`] with [`Resource::Levels`](crate::Resource::Levels) if more
    /// than 65 536 levels would be produced or the multiples are too large to enumerate
    /// exactly (`|k| > 2^53`). Nothing is allocated before this check, so a tiny interval
    /// cannot exhaust memory.
    pub fn levels_every(&self, interval: f64) -> Result<Vec<f64>, Error> {
        /// Maximum levels one call may generate.
        const MAX_LEVELS: f64 = 65_536.0;
        /// Largest `|k|` for which consecutive integers are exactly representable.
        const MAX_EXACT_K: f64 = 9_007_199_254_740_992.0;
        if !(interval.is_finite() && interval > 0.0) {
            return Err(Error::InvalidInterval);
        }
        let Some((min, max)) = self.finite_min_max() else {
            return Ok(Vec::new());
        };
        let mut lo = (min / interval).ceil();
        let mut hi = (max / interval).floor();
        // `!(x <= cap)` also rejects NaN/inf from overflowing quotients.
        let exceeded = Error::LimitExceeded {
            resource: crate::Resource::Levels,
            limit: MAX_LEVELS as usize,
        };
        if !(lo.abs() <= MAX_EXACT_K && hi.abs() <= MAX_EXACT_K) {
            return Err(exceeded);
        }
        // Division can round onto an integer whose product is outside the range,
        // or past one whose product lands on the endpoint. Products are monotone,
        // so correct both ends before applying the level limit.
        if lo * interval < min {
            lo += 1.0;
        } else if lo > -MAX_EXACT_K && (lo - 1.0) * interval >= min {
            lo -= 1.0;
        }
        if hi * interval > max {
            hi -= 1.0;
        } else if hi < MAX_EXACT_K && (hi + 1.0) * interval <= max {
            hi += 1.0;
        }
        if hi < lo {
            return Ok(Vec::new());
        }
        if hi - lo >= MAX_LEVELS {
            return Err(exceeded);
        }
        let count = (hi - lo) as usize + 1;
        // `+ 0.0` normalizes `-0.0` so every tile agrees on the zero level bit-for-bit.
        let mut levels: Vec<_> = (0..count)
            .map(|i| (lo + i as f64) * interval + 0.0)
            .filter(|l| (min..=max).contains(l))
            .collect();
        // Distinct integer multiples can round to the same f64.
        levels.dedup();
        Ok(levels)
    }

    /// Marching-squares isolines at each of `levels`, chained into polylines in world
    /// coordinates, using [`Limits::default()`].
    ///
    /// Returns one [`Contour`] per level that produced at least one line, in input order.
    /// Saddles are resolved with the bilinear asymptotic decider; a node exactly equal to a
    /// level counts as above it.
    ///
    /// Use [`Self::contours_with_limits`] to specify custom vertex or edge caps.
    ///
    /// # Errors
    ///
    /// [`Error::NonFiniteLevel`] if any level is `NaN` or infinite, and
    /// [`Error::LimitExceeded`] if the default caps are exceeded.
    pub fn contours(&self, levels: &[f64]) -> Result<Vec<Contour>, Error> {
        self.contours_with_limits(levels, Limits::default())
    }

    /// Marching-squares isolines at each of `levels` with explicit resource [`Limits`].
    ///
    /// See [`Self::contours`] for algorithm semantics.
    ///
    /// # Errors
    ///
    /// [`Error::NonFiniteLevel`] if any level is `NaN` or infinite, and
    /// [`Error::LimitExceeded`] as soon as `limits` is exceeded.
    pub fn contours_with_limits(
        &self,
        levels: &[f64],
        limits: Limits,
    ) -> Result<Vec<Contour>, Error> {
        crate::contours::march(&self.raster, levels, limits)
    }

    /// Call `emit(level, points)` for each polyline in [`Self::contours`] order.
    /// Rings repeat their first point. Scratch is reused across lines and levels.
    /// Uses default limits. See [`Self::visit_contours_with_limits`] for error behavior.
    pub fn visit_contours(
        &self,
        levels: &[f64],
        emit: impl FnMut(f64, &[[f64; 2]]),
    ) -> Result<(), Error> {
        self.visit_contours_with_limits(levels, Limits::default(), emit)
    }

    /// Like [`Self::visit_contours`] with explicit limits across the entire call.
    /// Non-finite levels fail before any callbacks. A limit error may follow successful
    /// callbacks, but no partial line is delivered. For reuse across grids see [`crate::ContourScratch`].
    pub fn visit_contours_with_limits(
        &self,
        levels: &[f64],
        limits: Limits,
        emit: impl FnMut(f64, &[[f64; 2]]),
    ) -> Result<(), Error> {
        crate::ContourScratch::default().visit(self, levels, limits, emit)
    }

    /// Call `emit(lower, upper, polygon)` in [`Self::isobands`] order with default limits.
    /// Ring nesting requires one band's geometry at a time. See
    /// [`Self::visit_isobands_with_limits`] for error behavior.
    pub fn visit_isobands(
        &self,
        breaks: &[f64],
        emit: impl FnMut(f64, f64, &crate::Polygon),
    ) -> Result<(), Error> {
        self.visit_isobands_with_limits(breaks, Limits::default(), emit)
    }

    /// Like [`Self::visit_isobands`] with explicit limits across the entire call.
    /// Invalid breaks fail before any callbacks. Limit or topology errors can follow
    /// successful callbacks, but no partial polygon is delivered.
    pub fn visit_isobands_with_limits(
        &self,
        breaks: &[f64],
        limits: Limits,
        mut emit: impl FnMut(f64, f64, &crate::Polygon),
    ) -> Result<(), Error> {
        crate::isobands::visit(&self.raster, breaks, limits, |lo, hi, poly| {
            emit(lo, hi, &poly)
        })
    }

    /// Filled bands `[breaks[i], breaks[i + 1])` as polygons with nested holes, in world
    /// coordinates, using [`Limits::default()`]. Threshold ties belong to the upper band.
    ///
    /// Returns one [`Isoband`] per non-empty band, in ascending order. Fewer than two breaks
    /// yields no bands. Use [`Self::isobands_with_limits`] to specify custom caps.
    ///
    /// # Errors
    ///
    /// [`Error::NonFiniteLevel`] for a `NaN` or infinite break, [`Error::UnsortedBreaks`] if
    /// breaks are not strictly increasing, and [`Error::LimitExceeded`] if the default caps
    /// are exceeded.
    pub fn isobands(&self, breaks: &[f64]) -> Result<Vec<Isoband>, Error> {
        self.isobands_with_limits(breaks, Limits::default())
    }

    /// Filled bands `[breaks[i], breaks[i + 1])` with explicit resource [`Limits`].
    ///
    /// See [`Self::isobands`] for algorithm semantics.
    ///
    /// # Errors
    ///
    /// [`Error::NonFiniteLevel`] for a `NaN` or infinite break, [`Error::UnsortedBreaks`] if
    /// breaks are not strictly increasing, and [`Error::LimitExceeded`] as soon as `limits`
    /// is exceeded.
    pub fn isobands_with_limits(
        &self,
        breaks: &[f64],
        limits: Limits,
    ) -> Result<Vec<Isoband>, Error> {
        crate::isobands::march(&self.raster, breaks, limits)
    }
}

/// Grid of values covering **pixel areas**, for [`polygonize`](Self::polygonize).
///
/// Values are row-major, north-up (row 0 is the `max_y` edge). Non-finite values (and finite
/// values outside the representable `i64` range `[i64::MIN as f64, 2^63)`) mark nodata.
/// Construction validates everything once.
///
/// Use [`CellGrid::from_f32`] to work directly on `f32` rasters without copying into `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct CellGrid<'a, T: Scalar = f64> {
    /// Origin is the `(0, 0)` pixel **corner** (`min_x`, `max_y`).
    pub(crate) raster: Raster<'a, T>,
}

impl<'a> CellGrid<'a, f64> {
    /// A `width x height` raster of pixels covering `bbox = [min_x, min_y, max_x, max_y]`.
    ///
    /// Requires a non-empty grid (a single row or column is fine) and a finite bbox with
    /// `max_x > min_x`, `max_y > min_y`, and a resolvable cell size.
    pub fn new(
        bbox: impl Into<Bbox>,
        width: usize,
        height: usize,
        values: impl GridValues<'a, f64>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(Layout::Cells, bbox.into(), width, height, values.into_cow())?;
        Ok(Self { raster })
    }
}

impl<'a> CellGrid<'a, f32> {
    /// Like [`CellGrid::new`], backed directly by `f32` values (widened on the fly during
    /// extraction, avoiding an `f32 -> f64` copy).
    pub fn from_f32(
        bbox: impl Into<Bbox>,
        width: usize,
        height: usize,
        values: impl GridValues<'a, f32>,
    ) -> Result<Self, GridError> {
        let raster = Raster::new(Layout::Cells, bbox.into(), width, height, values.into_cow())?;
        Ok(Self { raster })
    }
}

impl<'a, T: Scalar> CellGrid<'a, T> {
    /// Number of pixels per row.
    #[inline]
    pub fn width(&self) -> usize {
        self.raster.width
    }

    /// Number of rows.
    #[inline]
    pub fn height(&self) -> usize {
        self.raster.height
    }

    /// World bounding box supplied at construction.
    #[inline]
    pub fn bbox(&self) -> Bbox {
        self.raster.bbox
    }

    /// Row-major `width * height` values.
    #[inline]
    pub fn values(&self) -> &[T] {
        &self.raster.values
    }

    /// Exclude samples equal to this sentinel in addition to non-finite and masked samples.
    /// Replaces any previous sentinel. The original [values](Self::values) are unchanged.
    #[must_use]
    pub fn with_nodata(mut self, value: T) -> Self {
        self.raster.nodata = Some(value.to_f64());
        self
    }

    /// Borrow a row-major validity mask, replacing any previous mask. Zero excludes a
    /// sample, any nonzero byte permits it unless non-finite or equal to the sentinel.
    /// Returns [`GridError::MaskLengthMismatch`] unless there is one byte per sample.
    pub fn with_validity(self, mask: &'a [u8]) -> Result<Self, GridError> {
        Ok(Self {
            raster: self.raster.with_validity(mask)?,
        })
    }

    /// Finite `(min, max)` across valid samples, or `None` if none remain.
    pub fn finite_min_max(&self) -> Option<(f64, f64)> {
        self.raster.finite_min_max()
    }

    /// GDAL-style polygonization (4-connectivity) along exact pixel edges, using
    /// [`Limits::default()`].
    ///
    /// Finite values in `[i64::MIN as f64, 2^63)` (the representable `i64` range
    /// `[i64::MIN, i64::MAX]`) are rounded to `i64` classes. Non-finite pixels (`NaN`, `±inf`)
    /// **and** finite values outside `[i64::MIN as f64, 2^63)` are treated as nodata and
    /// excluded.
    ///
    /// Collinear runs are merged, and holes are nested inside their enclosing exterior.
    /// Returns one [`ClassPolygons`] per class, sorted ascending by class. Use
    /// [`Self::polygonize_with_limits`] to specify custom caps.
    ///
    /// # Errors
    ///
    /// [`Error::LimitExceeded`] if the default caps are exceeded, or [`Error::Topology`] on
    /// an internal tracing failure.
    pub fn polygonize(&self) -> Result<Vec<ClassPolygons>, Error> {
        self.polygonize_with_limits(Limits::default())
    }

    /// GDAL-style polygonization (4-connectivity) along exact pixel edges with explicit
    /// resource [`Limits`].
    ///
    /// Finite values in `[i64::MIN as f64, 2^63)` are rounded to `i64` classes; non-finite
    /// values and finite values outside that range are treated as nodata and excluded.
    ///
    /// # Errors
    ///
    /// [`Error::LimitExceeded`] as soon as `limits` is exceeded, or [`Error::Topology`] on an
    /// internal tracing failure.
    pub fn polygonize_with_limits(&self, limits: Limits) -> Result<Vec<ClassPolygons>, Error> {
        crate::polygonize::polygonize(&self.raster, limits)
    }
}

#[cfg(test)]
mod tests;
