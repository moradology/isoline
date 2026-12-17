//! Mapbox Vector Tile (MVT 2.1) encoding, written directly as protobuf bytes with no
//! protobuf dependency.
//!
//! Build one [`Layer`] per output layer, push clipped line or polygon features into it, and
//! serialize with [`encode_tile`] (or [`encode_tile_into`] to reuse an output buffer).
//!
//! Use [`Layer::in_world`] to validate a shared bbox once and push extractor outputs
//! directly with [`WorldLayer::push`]. Raw features can also be pushed either in tile space (Y-down, `[0, extent]`) via
//! [`Layer::push_lines`] / [`Layer::push_polygons`], or directly in north-up world
//! coordinates via [`Layer::push_lines_in_bbox`] / [`Layer::push_polygons_in_bbox`], which
//! map world coordinates into tile space on the fly with zero intermediate allocations.
//!
//! Geometry is clipped to the layer's buffer, quantized to integers, sanitized (no
//! zero-length moves, spikes, or degenerate rings), and oriented as MVT 2.1 requires.
//!
//! ```
//! use isoline::mvt::{Layer, Value, encode_tile};
//!
//! let mut layer = Layer::new("contours")?;
//! let written = layer.push_lines(
//!     Some(1),
//!     &[[[0.0, 0.0], [4096.0, 4096.0]]],
//!     [("elevation", Value::from(120.0))],
//! );
//! assert!(written);
//! let tile: Vec<u8> = encode_tile(&[layer])?;
//! assert!(!tile.is_empty());
//! # Ok::<(), isoline::mvt::MvtError>(())
//! ```
//
// Wire schema (MVT 2.1):
// - `Tile { repeated Layer layers = 3 }`
// - `Layer { required string name = 1; repeated Feature features = 2; repeated string keys = 3;
//   repeated Value values = 4; optional uint32 extent = 5; required uint32 version = 15 }`
// - `Feature { optional uint64 id = 1; repeated uint32 tags = 2 [packed];
//   optional GeomType type = 3; repeated uint32 geometry = 4 [packed] }`
// - `Value { string_value = 1; float_value = 2; double_value = 3; int_value = 4;
//   uint_value = 5; sint_value = 6; bool_value = 7 }`

use std::collections::{HashMap, HashSet};

use crate::geom::shoelace_2x_i128;
use crate::varint::{encode_varint_u32, encode_varint_u64};
use crate::{Bbox, ClassPolygons, Contour, Isoband, Polygon};

/// Default layer extent used by [`Layer::new`] (`[0, 4096]` tile units).
pub const DEFAULT_EXTENT: u32 = 4096;

/// Default clip buffer used by [`Layer::new`], in extent units (`64` units = `4` px at a
/// 256 px tile).
pub const DEFAULT_BUFFER: u32 = 64;

/// Largest magnitude of a quantized MVT coordinate (`2^30 - 1`).
///
/// Keeping `extent + buffer <= MAX_COORD` guarantees every coordinate (and the implicit
/// `(0, 0)` cursor origin) stays within `[-MAX_COORD, MAX_COORD]`, so every `MoveTo` /
/// `LineTo` delta fits the MVT `i32` zigzag parameter encoding.
pub const MAX_COORD: u32 = (1 << 30) - 1;

const MVT_COORD_LIMIT: i32 = MAX_COORD as i32;

const CMD_MOVE_TO: u32 = 1;
const CMD_LINE_TO: u32 = 2;
const CMD_CLOSE_PATH: u32 = 7;

const WIRE_VARINT: u32 = 0;
const WIRE_64BIT: u32 = 1;
const WIRE_LEN: u32 = 2;
const WIRE_32BIT: u32 = 5;

/// Error returned by [`Layer::new`], [`Layer::with_extent`], [`Layer::in_world`],
/// [`encode_tile`], and [`encode_tile_into`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MvtError {
    /// `extent` is zero, or `extent + buffer` exceeds [`MAX_COORD`] (`2^30 - 1`).
    InvalidExtent {
        /// Requested extent.
        extent: u32,
        /// Requested buffer.
        buffer: u32,
    },
    /// A layer has an empty name (MVT 2.1 requires one).
    EmptyLayerName,
    /// Two layers in one tile share a name (MVT 2.1 forbids this).
    DuplicateLayerName {
        /// The repeated name.
        name: String,
    },
    /// A world `bbox` is non-finite or has zero/negative width or height.
    InvalidBbox,
}

impl std::fmt::Display for MvtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidExtent { extent, buffer } => write!(
                f,
                "MVT extent {extent} with buffer {buffer} must be nonzero and extent + buffer <= {MAX_COORD}"
            ),
            Self::EmptyLayerName => f.write_str("MVT layer name must not be empty"),
            Self::InvalidBbox => {
                f.write_str("MVT world bbox must be finite with max_x > min_x and max_y > min_y")
            }
            Self::DuplicateLayerName { name } => {
                write!(f, "MVT tile contains more than one layer named {name:?}")
            }
        }
    }
}

impl std::error::Error for MvtError {}

/// MVT 2.1 feature geometry type (`Feature.type = 3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum GeomType {
    /// `LINESTRING` (`2`).
    LineString = 2,
    /// `POLYGON` (`3`).
    Polygon = 3,
}

/// Feature property value (`Layer.values`).
///
/// For signed integers, [`Value::Int`] uses protobuf two's-complement varint encoding (compact
/// for non-negative integers, 10 bytes for negatives) while [`Value::Sint`] uses zigzag varint
/// encoding (compact for small negatives). `Value::from(i64)` and `Value::from(i32)` pick
/// `Int` for non-negative values and `Sint` for negative values automatically.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
    /// `string_value` (field 1).
    String(String),
    /// `float_value` (field 2, 32-bit IEEE 754).
    Float(f32),
    /// `double_value` (field 3, 64-bit IEEE 754).
    Double(f64),
    /// `int_value` (field 4, two's-complement varint; compact for `>= 0`).
    Int(i64),
    /// `uint_value` (field 5, unsigned varint).
    Uint(u64),
    /// `sint_value` (field 6, zigzag varint; compact for small negative values).
    Sint(i64),
    /// `bool_value` (field 7).
    Bool(bool),
}

impl From<&str> for Value {
    #[inline]
    fn from(v: &str) -> Self {
        Self::String(v.to_owned())
    }
}

impl From<String> for Value {
    #[inline]
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<&String> for Value {
    #[inline]
    fn from(v: &String) -> Self {
        Self::String(v.clone())
    }
}

impl From<std::borrow::Cow<'_, str>> for Value {
    #[inline]
    fn from(v: std::borrow::Cow<'_, str>) -> Self {
        Self::String(v.into_owned())
    }
}

impl From<i8> for Value {
    #[inline]
    fn from(v: i8) -> Self {
        Self::from(i64::from(v))
    }
}

impl From<i16> for Value {
    #[inline]
    fn from(v: i16) -> Self {
        Self::from(i64::from(v))
    }
}

impl From<u8> for Value {
    #[inline]
    fn from(v: u8) -> Self {
        Self::from(u64::from(v))
    }
}

impl From<u16> for Value {
    #[inline]
    fn from(v: u16) -> Self {
        Self::from(u64::from(v))
    }
}

impl From<f32> for Value {
    #[inline]
    fn from(v: f32) -> Self {
        Self::Float(v)
    }
}

impl From<f64> for Value {
    #[inline]
    fn from(v: f64) -> Self {
        Self::Double(v)
    }
}

impl From<i64> for Value {
    /// Uses [`Value::Int`] for non-negative values and [`Value::Sint`] (zigzag) for negative
    /// values so small negative integers encode in 1–2 bytes instead of 10.
    #[inline]
    fn from(v: i64) -> Self {
        if v >= 0 { Self::Int(v) } else { Self::Sint(v) }
    }
}

impl From<i32> for Value {
    /// Delegates to `From<i64>` (`Int` for `>= 0`, `Sint` for `< 0`).
    #[inline]
    fn from(v: i32) -> Self {
        Self::from(i64::from(v))
    }
}

impl From<u32> for Value {
    #[inline]
    fn from(v: u32) -> Self {
        Self::Uint(u64::from(v))
    }
}

impl From<u64> for Value {
    #[inline]
    fn from(v: u64) -> Self {
        Self::Uint(v)
    }
}

impl From<bool> for Value {
    #[inline]
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ValueKey {
    String(String),
    Float(u32),
    Double(u64),
    Int(i64),
    Uint(u64),
    Sint(i64),
    Bool(bool),
}

impl Value {
    fn key(&self) -> ValueKey {
        match self {
            Self::String(s) => ValueKey::String(s.clone()),
            Self::Float(v) => {
                let norm = if *v == 0.0 { 0.0 } else { *v };
                ValueKey::Float(norm.to_bits())
            }
            Self::Double(v) => {
                let norm = if *v == 0.0 { 0.0 } else { *v };
                ValueKey::Double(norm.to_bits())
            }
            Self::Int(v) => ValueKey::Int(*v),
            Self::Uint(v) => ValueKey::Uint(*v),
            Self::Sint(v) => ValueKey::Sint(*v),
            Self::Bool(v) => ValueKey::Bool(*v),
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::String(s) => {
                encode_tag(1, WIRE_LEN, out);
                encode_varint_u64(s.len() as u64, out);
                out.extend_from_slice(s.as_bytes());
            }
            Self::Float(v) => {
                encode_tag(2, WIRE_32BIT, out);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::Double(v) => {
                encode_tag(3, WIRE_64BIT, out);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::Int(v) => {
                encode_tag(4, WIRE_VARINT, out);
                encode_varint_u64(*v as u64, out);
            }
            Self::Uint(v) => {
                encode_tag(5, WIRE_VARINT, out);
                encode_varint_u64(*v, out);
            }
            Self::Sint(v) => {
                encode_tag(6, WIRE_VARINT, out);
                encode_varint_u64(zigzag_i64(*v), out);
            }
            Self::Bool(b) => {
                encode_tag(7, WIRE_VARINT, out);
                encode_varint_u64(u64::from(*b), out);
            }
        }
    }
}

/// A single encoded MVT 2.1 `Feature`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Feature {
    /// Optional feature ID (`Feature.id = 1`).
    pub(crate) id: Option<u64>,
    /// Alternating `[key_index, value_index, ...]` into the layer's `keys` / `values` tables.
    pub(crate) tags: Vec<u32>,
    /// Geometry type (`Feature.type = 3`).
    pub(crate) geom_type: GeomType,
    /// Packed MVT command/parameter integer stream (`Feature.geometry = 4`).
    pub(crate) geometry: Vec<u32>,
}

/// Single-axis affine map from world coordinate to tile coordinate `[0, ext]`.
#[derive(Debug, Clone, Copy)]
enum AxisMap {
    /// Fast path: `span = hi - lo` is finite and `scale = ext / span` is finite and normal.
    Scale { origin: f64, scale: f64 },
    /// Fallback when `hi - lo` overflows or `ext / (hi - lo)` overflows/underflows.
    Ratio {
        origin: f64,
        span: f64,
        ext: f64,
        halved: bool,
    },
}

impl AxisMap {
    fn new(lo: f64, hi: f64, ext: f64, invert: bool) -> Self {
        let span = hi - lo;
        if span.is_finite() {
            let scale = ext / span;
            if scale.is_finite() && scale >= f64::MIN_POSITIVE {
                return Self::Scale {
                    origin: if invert { hi } else { lo },
                    scale,
                };
            }
            Self::Ratio {
                origin: if invert { hi } else { lo },
                span,
                ext,
                halved: false,
            }
        } else {
            // `hi - lo` overflowed to `+inf`; halving both operands keeps the span finite and > 0.
            let half_lo = 0.5 * lo;
            let half_hi = 0.5 * hi;
            Self::Ratio {
                origin: if invert { half_hi } else { half_lo },
                span: half_hi - half_lo,
                ext,
                halved: true,
            }
        }
    }

    #[inline(always)]
    fn map_x(self, x: f64) -> f64 {
        match self {
            Self::Scale { origin, scale } => {
                let d = x - origin;
                if d.is_finite() {
                    d * scale
                } else {
                    (0.5 * x - 0.5 * origin) * (2.0 * scale)
                }
            }
            Self::Ratio {
                origin,
                span,
                ext,
                halved,
            } => {
                if halved {
                    ((0.5 * x - origin) / span) * ext
                } else {
                    let d = x - origin;
                    if d.is_finite() {
                        (d / span) * ext
                    } else {
                        ((0.5 * x - 0.5 * origin) / (0.5 * span)) * ext
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn map_y(self, y: f64) -> f64 {
        match self {
            Self::Scale { origin, scale } => {
                let d = origin - y;
                if d.is_finite() {
                    d * scale
                } else {
                    (0.5 * origin - 0.5 * y) * (2.0 * scale)
                }
            }
            Self::Ratio {
                origin,
                span,
                ext,
                halved,
            } => {
                if halved {
                    ((origin - 0.5 * y) / span) * ext
                } else {
                    let d = origin - y;
                    if d.is_finite() {
                        (d / span) * ext
                    } else {
                        ((0.5 * origin - 0.5 * y) / (0.5 * span)) * ext
                    }
                }
            }
        }
    }
}

/// Shift `base` by `frac * (hi - lo)` without overflowing when `hi - lo` exceeds `f64::MAX`,
/// clamping the result to finite `[-f64::MAX, f64::MAX]`.
#[inline]
fn shift_world_bound(base: f64, lo: f64, hi: f64, frac: f64) -> f64 {
    let span = hi - lo;
    let raw = if span.is_finite() {
        base + frac * span
    } else {
        let half_span = 0.5 * hi - 0.5 * lo;
        2.0 * (0.5 * base + frac * half_span)
    };
    raw.clamp(-f64::MAX, f64::MAX)
}

/// Affine transform from north-up world coordinates (`Bbox`) to Y-down MVT tile coordinates
/// (`[0, extent] x [0, extent]`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct WorldToTile {
    bbox: Bbox,
    ext: f64,
    x: AxisMap,
    y: AxisMap,
}

impl WorldToTile {
    fn from_bbox(bbox: Bbox, extent: u32) -> Option<Self> {
        if !(bbox.min_x.is_finite()
            && bbox.min_y.is_finite()
            && bbox.max_x.is_finite()
            && bbox.max_y.is_finite()
            && bbox.max_x > bbox.min_x
            && bbox.max_y > bbox.min_y)
        {
            return None;
        }
        let ext = f64::from(extent);
        Some(Self {
            bbox,
            ext,
            x: AxisMap::new(bbox.min_x, bbox.max_x, ext, false),
            y: AxisMap::new(bbox.min_y, bbox.max_y, ext, true),
        })
    }

    /// World-space clip rectangle strictly containing the preimage of
    /// `[min_b, max_b] x [min_b, max_b]`, padded outward by 1 tile unit and 1 ULP so
    /// pre-clipping in world space never trims geometry inside the tile clip window while
    /// keeping every surviving vertex finite under [`Self::map`].
    fn world_clip_rect(self, min_b: f64, max_b: f64) -> [f64; 4] {
        let t_lo = min_b - 1.0;
        let t_hi = max_b + 1.0;
        let f_lo = t_lo / self.ext;
        let f_hi = (t_hi - self.ext) / self.ext;

        let x_lo = shift_world_bound(self.bbox.min_x, self.bbox.min_x, self.bbox.max_x, f_lo);
        let x_hi = shift_world_bound(self.bbox.max_x, self.bbox.min_x, self.bbox.max_x, f_hi);
        // Y is inverted: tile `t_lo` maps to upper world Y, `t_hi` maps to lower world Y.
        let y_lo = shift_world_bound(self.bbox.min_y, self.bbox.min_y, self.bbox.max_y, -f_hi);
        let y_hi = shift_world_bound(self.bbox.max_y, self.bbox.min_y, self.bbox.max_y, -f_lo);

        [
            if x_lo > -f64::MAX {
                x_lo.next_down()
            } else {
                -f64::MAX
            },
            if y_lo > -f64::MAX {
                y_lo.next_down()
            } else {
                -f64::MAX
            },
            if x_hi < f64::MAX {
                x_hi.next_up()
            } else {
                f64::MAX
            },
            if y_hi < f64::MAX {
                y_hi.next_up()
            } else {
                f64::MAX
            },
        ]
    }

    #[inline(always)]
    fn map(self, p: [f64; 2]) -> [f64; 2] {
        [self.x.map_x(p[0]), self.y.map_y(p[1])]
    }
}

/// Deduplicated feature property list that stays on the stack for `<= 4` distinct keys and
/// spills to a `Vec` + `HashMap` only for larger property sets, preserving O(n) worst-case
/// dedup while avoiding per-feature heap allocations in the common case.
enum SmallProps<'p> {
    Inline {
        buf: [Option<(&'p str, Value)>; 4],
        len: usize,
    },
    Heap {
        kept: Vec<(&'p str, Value)>,
        slots: HashMap<&'p str, usize>,
    },
}

impl<'p> SmallProps<'p> {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            buf: [const { None }; 4],
            len: 0,
        }
    }

    fn insert(&mut self, k: &'p str, v: Value) {
        match self {
            Self::Inline { buf, len } => {
                for slot in &mut buf[..*len] {
                    if let Some((existing_k, existing_v)) = slot
                        && *existing_k == k
                    {
                        *existing_v = v;
                        return;
                    }
                }
                if *len < buf.len() {
                    buf[*len] = Some((k, v));
                    *len += 1;
                    return;
                }
                let mut kept = Vec::with_capacity(buf.len() + 4);
                let mut slots = HashMap::with_capacity(buf.len() + 4);
                for slot in buf.iter_mut() {
                    if let Some((ek, ev)) = slot.take() {
                        slots.insert(ek, kept.len());
                        kept.push((ek, ev));
                    }
                }
                slots.insert(k, kept.len());
                kept.push((k, v));
                *self = Self::Heap { kept, slots };
            }
            Self::Heap { kept, slots } => match slots.get(k) {
                Some(&idx) => kept[idx].1 = v,
                None => {
                    slots.insert(k, kept.len());
                    kept.push((k, v));
                }
            },
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap { kept, .. } => kept.len(),
        }
    }
}

/// One MVT 2.1 layer: a non-empty name, a fixed extent and clip buffer, interned property
/// tables, and encoded features.
///
/// Extent and buffer are fixed at construction because changing them after the first feature
/// would invalidate already-quantized geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    name: String,
    extent: u32,
    buffer: u32,
    keys: Vec<String>,
    values: Vec<Value>,
    features: Vec<Feature>,
    key_index: HashMap<String, u32>,
    value_index: HashMap<ValueKey, u32>,
}

mod private {
    use super::{GeomType, WorldToTile};

    /// Encoding parameters; opaque so the sealed trait exposes no crate-private types.
    #[derive(Debug)]
    pub struct Ctx {
        pub(crate) extent: u32,
        pub(crate) buffer: i32,
        pub(crate) xform: WorldToTile,
    }

    /// Encoded feature geometry.
    #[derive(Debug)]
    pub struct Encoded(pub(crate) GeomType, pub(crate) Vec<u32>);

    /// Seals [`Geometry`](super::Geometry); also carries its encoding hook.
    pub trait Sealed {
        fn encode(&self, ctx: &Ctx) -> Encoded;
    }
}

/// Extractor output that [`WorldLayer::push`] can encode as one MVT feature.
///
/// Implemented for [`Contour`] (linestrings), [`Isoband`] and [`ClassPolygons`]
/// (polygons), as well as slices of lines or polygons and references to these types.
///
/// This trait is sealed. Only the geometry types supported by this crate can implement it.
///
/// ```compile_fail
/// struct Custom;
/// impl isoline::mvt::Geometry for Custom {}
/// ```
pub trait Geometry: private::Sealed {}

impl<G: Geometry + ?Sized> private::Sealed for &G {
    fn encode(&self, c: &private::Ctx) -> private::Encoded {
        (**self).encode(c)
    }
}
impl<G: Geometry + ?Sized> Geometry for &G {}

impl private::Sealed for [Vec<[f64; 2]>] {
    fn encode(&self, c: &private::Ctx) -> private::Encoded {
        let g = encode_lines_with(self, c.extent, c.buffer, Some(c.xform));
        private::Encoded(GeomType::LineString, g)
    }
}
impl Geometry for [Vec<[f64; 2]>] {}

impl private::Sealed for [Polygon] {
    fn encode(&self, c: &private::Ctx) -> private::Encoded {
        let g = encode_polygons_with(self, c.extent, c.buffer, Some(c.xform));
        private::Encoded(GeomType::Polygon, g)
    }
}
impl Geometry for [Polygon] {}

impl private::Sealed for Contour {
    fn encode(&self, c: &private::Ctx) -> private::Encoded {
        self.lines.as_slice().encode(c)
    }
}
impl Geometry for Contour {}

impl private::Sealed for Isoband {
    fn encode(&self, c: &private::Ctx) -> private::Encoded {
        self.polygons.as_slice().encode(c)
    }
}
impl Geometry for Isoband {}

impl private::Sealed for ClassPolygons {
    fn encode(&self, c: &private::Ctx) -> private::Encoded {
        self.polygons.as_slice().encode(c)
    }
}
impl Geometry for ClassPolygons {}

/// A [`Layer`] borrowed together with a validated world `bbox`; see [`Layer::in_world`].
#[derive(Debug)]
pub struct WorldLayer<'a> {
    layer: &'a mut Layer,
    xform: WorldToTile,
}

impl WorldLayer<'_> {
    /// Append `geom` as one feature, mapping its north-up world coordinates through the
    /// layer's `bbox` into tile space (clipped, quantized and oriented like
    /// [`Layer::push_polygons_in_bbox`]).
    ///
    /// Returns `false` (and writes nothing) only if no geometry survives clipping. If a
    /// property key repeats, the last value wins.
    ///
    /// ```
    /// use isoline::{Contour, mvt::Layer};
    ///
    /// let mut layer = Layer::new("c")?;
    /// let mut world = layer.in_world([0.0, 0.0, 10.0, 10.0])?;
    /// let c = Contour { level: 1.0, lines: vec![vec![[1.0, 1.0], [9.0, 9.0]]] };
    /// assert!(world.push(None, &c, []));
    /// let far = Contour { level: 1.0, lines: vec![vec![[1e6, 1e6], [2e6, 2e6]]] };
    /// assert!(!world.push(Some(7), &far, []));
    /// # Ok::<(), isoline::mvt::MvtError>(())
    /// ```
    pub fn push<'p>(
        &mut self,
        id: impl Into<Option<u64>>,
        geom: &(impl Geometry + ?Sized),
        props: impl IntoIterator<Item = (&'p str, Value)>,
    ) -> bool {
        let ctx = private::Ctx {
            extent: self.layer.extent,
            buffer: self.layer.buffer_i32(),
            xform: self.xform,
        };
        let private::Encoded(ty, geometry) = private::Sealed::encode(geom, &ctx);
        self.layer.push_feature(id.into(), ty, geometry, props)
    }
}

impl Layer {
    /// Empty layer with extent [`DEFAULT_EXTENT`] and buffer [`DEFAULT_BUFFER`].
    ///
    /// # Errors
    ///
    /// [`MvtError::EmptyLayerName`] if `name` is empty.
    pub fn new(name: impl Into<String>) -> Result<Self, MvtError> {
        Self::with_extent(name, DEFAULT_EXTENT, DEFAULT_BUFFER)
    }

    /// Empty layer with a custom `extent` (tile coordinates span `[0, extent]`) and clip
    /// `buffer` (geometry is kept within `[-buffer, extent + buffer]`).
    ///
    /// # Errors
    ///
    /// [`MvtError::EmptyLayerName`] if `name` is empty, or [`MvtError::InvalidExtent`] if
    /// `extent == 0` or `extent + buffer > MAX_COORD`.
    pub fn with_extent(
        name: impl Into<String>,
        extent: u32,
        buffer: u32,
    ) -> Result<Self, MvtError> {
        let name = name.into();
        if name.is_empty() {
            return Err(MvtError::EmptyLayerName);
        }
        let limit = u64::from(MAX_COORD);
        if extent == 0 || u64::from(extent) + u64::from(buffer) > limit {
            return Err(MvtError::InvalidExtent { extent, buffer });
        }
        Ok(Self {
            name,
            extent,
            buffer,
            keys: Vec::new(),
            values: Vec::new(),
            features: Vec::new(),
            key_index: HashMap::new(),
            value_index: HashMap::new(),
        })
    }

    /// Layer name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Tile extent (coordinates span `[0, extent]`).
    #[inline]
    pub fn extent(&self) -> u32 {
        self.extent
    }

    /// Clip buffer around `[0, extent]`, in extent units.
    #[inline]
    pub fn buffer(&self) -> u32 {
        self.buffer
    }

    /// Number of features written so far.
    #[inline]
    pub fn len(&self) -> usize {
        self.features.len()
    }

    /// Whether no feature has been written.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// Append a multi-linestring feature in tile space (Y-down, `[0, extent]`).
    ///
    /// Lines are clipped to the buffer, quantized, and sanitized. Non-finite vertices split a
    /// line. If a property key repeats, the last value wins.
    ///
    /// Returns `false` (and writes nothing) if no geometry survives clipping.
    pub fn push_lines<'p, L: AsRef<[[f64; 2]]>>(
        &mut self,
        id: Option<u64>,
        lines: &[L],
        props: impl IntoIterator<Item = (&'p str, Value)>,
    ) -> bool {
        let geom = encode_lines_with(lines, self.extent, self.buffer_i32(), None);
        self.push_feature(id, GeomType::LineString, geom, props)
    }

    /// Append a multi-linestring feature in north-up world coordinates, mapping `bbox` onto
    /// tile space `[0, extent] x [0, extent]` (Y-down) on the fly with zero intermediate
    /// coordinate allocations.
    ///
    /// Returns `false` (and writes nothing) if `bbox` is non-finite/degenerate or if no
    /// geometry survives clipping.
    pub fn push_lines_in_bbox<'p, L: AsRef<[[f64; 2]]>>(
        &mut self,
        id: Option<u64>,
        lines: &[L],
        bbox: impl Into<Bbox>,
        props: impl IntoIterator<Item = (&'p str, Value)>,
    ) -> bool {
        let Some(xform) = WorldToTile::from_bbox(bbox.into(), self.extent) else {
            return false;
        };
        let geom = encode_lines_with(lines, self.extent, self.buffer_i32(), Some(xform));
        self.push_feature(id, GeomType::LineString, geom, props)
    }

    /// Append a multi-polygon feature in tile space (Y-down, `[0, extent]`).
    ///
    /// Rings may be open or closed in any orientation; they are clipped to the buffer,
    /// quantized, sanitized, and oriented (clockwise exteriors, counter-clockwise holes in
    /// Y-down). Non-finite vertices are dropped. If a property key repeats, the last value
    /// wins.
    ///
    /// Returns `false` (and writes nothing) if no geometry survives clipping.
    pub fn push_polygons<'p>(
        &mut self,
        id: Option<u64>,
        polygons: &[Polygon],
        props: impl IntoIterator<Item = (&'p str, Value)>,
    ) -> bool {
        let geom = encode_polygons_with(polygons, self.extent, self.buffer_i32(), None);
        self.push_feature(id, GeomType::Polygon, geom, props)
    }

    /// Append a multi-polygon feature in north-up world coordinates, mapping `bbox` onto
    /// tile space `[0, extent] x [0, extent]` (Y-down) on the fly with zero intermediate
    /// coordinate allocations.
    ///
    /// Returns `false` (and writes nothing) if `bbox` is non-finite/degenerate or if no
    /// geometry survives clipping.
    pub fn push_polygons_in_bbox<'p>(
        &mut self,
        id: Option<u64>,
        polygons: &[Polygon],
        bbox: impl Into<Bbox>,
        props: impl IntoIterator<Item = (&'p str, Value)>,
    ) -> bool {
        let Some(xform) = WorldToTile::from_bbox(bbox.into(), self.extent) else {
            return false;
        };
        let geom = encode_polygons_with(polygons, self.extent, self.buffer_i32(), Some(xform));
        self.push_feature(id, GeomType::Polygon, geom, props)
    }

    /// Borrow this layer as a [`WorldLayer`] that maps north-up world coordinates inside
    /// `bbox` onto tile space, validating `bbox` once.
    ///
    /// Prefer this over [`Self::push_lines_in_bbox`] / [`Self::push_polygons_in_bbox`] when
    /// pushing extractor output ([`Contour`], [`Isoband`], [`ClassPolygons`]) for one tile.
    ///
    /// # Errors
    ///
    /// [`MvtError::InvalidBbox`] if `bbox` is non-finite or has zero or negative width or
    /// height.
    ///
    /// ```
    /// use isoline::NodeGrid;
    /// use isoline::mvt::{Layer, Value, encode_tile};
    ///
    /// let bbox = [0.0, 0.0, 1.0, 1.0];
    /// let grid = NodeGrid::vertices(bbox, 3, 3, vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0])?;
    /// let mut layer = Layer::new("contours")?;
    /// let mut world = layer.in_world(bbox)?;
    /// for c in grid.contours(&grid.levels_every(1.0)?)? {
    ///     world.push(None, &c, [("level", Value::from(c.level))]);
    /// }
    /// let _tile = encode_tile(&[layer])?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn in_world(&mut self, bbox: impl Into<Bbox>) -> Result<WorldLayer<'_>, MvtError> {
        let xform =
            WorldToTile::from_bbox(bbox.into(), self.extent).ok_or(MvtError::InvalidBbox)?;
        Ok(WorldLayer { layer: self, xform })
    }

    #[inline]
    fn buffer_i32(&self) -> i32 {
        // Construction guarantees `buffer <= 2^30 - 1`.
        i32::try_from(self.buffer).unwrap_or(MVT_COORD_LIMIT)
    }

    fn intern_key(&mut self, key: &str) -> u32 {
        if let Some(&idx) = self.key_index.get(key) {
            return idx;
        }
        let idx = self.keys.len() as u32;
        let owned = key.to_string();
        self.keys.push(owned.clone());
        self.key_index.insert(owned, idx);
        idx
    }

    fn intern_value(&mut self, val: Value) -> u32 {
        let vk = val.key();
        if let Some(&idx) = self.value_index.get(&vk) {
            return idx;
        }
        let idx = self.values.len() as u32;
        self.values.push(val);
        self.value_index.insert(vk, idx);
        idx
    }

    fn push_feature<'p>(
        &mut self,
        id: Option<u64>,
        geom_type: GeomType,
        geometry: Vec<u32>,
        props: impl IntoIterator<Item = (&'p str, Value)>,
    ) -> bool {
        if geometry.is_empty() {
            return false;
        }
        // MVT 2.1 §4.4: a key may appear at most once per feature; the last value wins.
        // Dedup first (stack-allocated for <= 8 keys), intern only the surviving values.
        let mut deduped = SmallProps::new();
        for (k, v) in props {
            deduped.insert(k, v);
        }
        let mut tags = Vec::with_capacity(deduped.len() * 2);
        match deduped {
            SmallProps::Inline { mut buf, len } => {
                for slot in &mut buf[..len] {
                    if let Some((k, v)) = slot.take() {
                        let ki = self.intern_key(k);
                        let vi = self.intern_value(v);
                        tags.push(ki);
                        tags.push(vi);
                    }
                }
            }
            SmallProps::Heap { kept, .. } => {
                for (k, v) in kept {
                    let ki = self.intern_key(k);
                    let vi = self.intern_value(v);
                    tags.push(ki);
                    tags.push(vi);
                }
            }
        }
        self.features.push(Feature {
            id,
            tags,
            geom_type,
            geometry,
        });
        true
    }

    /// Serialize this `Layer` into `out` (raw protobuf message bytes, without outer
    /// `Tile.layers` field tag), reusing caller-provided scratch buffers.
    fn encode_into(
        &self,
        out: &mut Vec<u8>,
        feat_buf: &mut Vec<u8>,
        packed_buf: &mut Vec<u8>,
        val_buf: &mut Vec<u8>,
    ) {
        out.clear();
        // Layer.version = 15 (required uint32, MVT 2.1 => 2)
        encode_tag(15, WIRE_VARINT, out);
        encode_varint_u64(2, out);

        // Layer.name = 1 (required string)
        encode_tag(1, WIRE_LEN, out);
        encode_varint_u64(self.name.len() as u64, out);
        out.extend_from_slice(self.name.as_bytes());

        // Layer.features = 2 (repeated Feature)
        for feat in &self.features {
            feat_buf.clear();
            if let Some(fid) = feat.id {
                encode_tag(1, WIRE_VARINT, feat_buf);
                encode_varint_u64(fid, feat_buf);
            }
            if !feat.tags.is_empty() {
                packed_buf.clear();
                for &t in &feat.tags {
                    encode_varint_u32(t, packed_buf);
                }
                encode_tag(2, WIRE_LEN, feat_buf);
                encode_varint_u64(packed_buf.len() as u64, feat_buf);
                feat_buf.extend_from_slice(packed_buf);
            }
            encode_tag(3, WIRE_VARINT, feat_buf);
            encode_varint_u64(feat.geom_type as u64, feat_buf);

            if !feat.geometry.is_empty() {
                packed_buf.clear();
                for &g in &feat.geometry {
                    encode_varint_u32(g, packed_buf);
                }
                encode_tag(4, WIRE_LEN, feat_buf);
                encode_varint_u64(packed_buf.len() as u64, feat_buf);
                feat_buf.extend_from_slice(packed_buf);
            }

            encode_tag(2, WIRE_LEN, out);
            encode_varint_u64(feat_buf.len() as u64, out);
            out.extend_from_slice(feat_buf);
        }

        // Layer.keys = 3 (repeated string)
        for key in &self.keys {
            encode_tag(3, WIRE_LEN, out);
            encode_varint_u64(key.len() as u64, out);
            out.extend_from_slice(key.as_bytes());
        }

        // Layer.values = 4 (repeated Value)
        for val in &self.values {
            val_buf.clear();
            val.encode(val_buf);
            encode_tag(4, WIRE_LEN, out);
            encode_varint_u64(val_buf.len() as u64, out);
            out.extend_from_slice(val_buf);
        }

        // Layer.extent = 5 (optional uint32)
        encode_tag(5, WIRE_VARINT, out);
        encode_varint_u64(u64::from(self.extent), out);
    }
}

/// Encode `layers` into a complete MVT 2.1 `Tile` protobuf payload, appending to `out`.
///
/// Reuses internal encoding scratch buffers across all layers. If validation fails, `out` is
/// left untouched.
///
/// # Errors
///
/// [`MvtError::EmptyLayerName`] or [`MvtError::DuplicateLayerName`]; MVT 2.1 requires every
/// layer in a tile to have a unique, non-empty name.
pub fn encode_tile_into(layers: &[Layer], out: &mut Vec<u8>) -> Result<(), MvtError> {
    if layers.len() <= 8 {
        for (i, layer) in layers.iter().enumerate() {
            if layer.name.is_empty() {
                return Err(MvtError::EmptyLayerName);
            }
            if layers[..i].iter().any(|prev| prev.name == layer.name) {
                return Err(MvtError::DuplicateLayerName {
                    name: layer.name.clone(),
                });
            }
        }
    } else {
        let mut names = HashSet::with_capacity(layers.len());
        for layer in layers {
            if layer.name.is_empty() {
                return Err(MvtError::EmptyLayerName);
            }
            if !names.insert(layer.name.as_str()) {
                return Err(MvtError::DuplicateLayerName {
                    name: layer.name.clone(),
                });
            }
        }
    }

    if layers.is_empty() {
        return Ok(());
    }

    let mut layer_buf = Vec::with_capacity(256);
    let mut feat_buf = Vec::with_capacity(128);
    let mut packed_buf = Vec::with_capacity(128);
    let mut val_buf = Vec::with_capacity(32);

    for layer in layers {
        layer.encode_into(&mut layer_buf, &mut feat_buf, &mut packed_buf, &mut val_buf);
        // Tile.layers = 3 (repeated Layer)
        encode_tag(3, WIRE_LEN, out);
        encode_varint_u64(layer_buf.len() as u64, out);
        out.extend_from_slice(&layer_buf);
    }
    Ok(())
}

/// Encode `layers` into a complete MVT 2.1 `Tile` protobuf payload.
///
/// Use [`encode_tile_into`] to write into an existing reusable buffer.
///
/// # Errors
///
/// [`MvtError::EmptyLayerName`] or [`MvtError::DuplicateLayerName`]; MVT 2.1 requires every
/// layer in a tile to have a unique, non-empty name.
#[must_use = "use the encoded tile bytes or handle the encoding error"]
pub fn encode_tile(layers: &[Layer]) -> Result<Vec<u8>, MvtError> {
    let mut out = if layers.is_empty() {
        Vec::new()
    } else {
        Vec::with_capacity(512)
    };
    encode_tile_into(layers, &mut out)?;
    Ok(out)
}

#[inline(always)]
fn encode_tag(field_number: u32, wire_type: u32, out: &mut Vec<u8>) {
    encode_varint_u32((field_number << 3) | wire_type, out);
}

#[inline(always)]
pub(crate) const fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline(always)]
pub(crate) const fn zigzag_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline(always)]
pub(crate) const fn command_integer(cmd: u32, count: u32) -> u32 {
    (cmd & 0x7) | (count << 3)
}

/// Integer cross product `(b - a) x (c - b)` computed in `i128` (exact for any `i32` inputs).
#[inline]
pub(crate) fn turn_cross_i128(a: [i32; 2], b: [i32; 2], c: [i32; 2]) -> i128 {
    let dx1 = i128::from(b[0]) - i128::from(a[0]);
    let dy1 = i128::from(b[1]) - i128::from(a[1]);
    let dx2 = i128::from(c[0]) - i128::from(b[0]);
    let dy2 = i128::from(c[1]) - i128::from(b[1]);
    dx1 * dy2 - dy1 * dx2
}

/// Clip window `[min_b, max_b]` (applied to both axes) for `extent` / `buffer`, clamped to
/// `±MVT_COORD_LIMIT` so no delta between two in-window points can overflow `i32`.
fn clip_window(extent: u32, buffer: i32) -> (f64, f64) {
    let limit = f64::from(MVT_COORD_LIMIT);
    let min_b = (-f64::from(buffer)).clamp(-limit, limit);
    let max_b = (f64::from(extent) + f64::from(buffer)).clamp(-limit, limit);
    (min_b, max_b)
}

#[inline]
fn is_finite_point(p: [f64; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

/// Round a clipped point onto the integer grid, clamped into the clip window. Returns `None`
/// for non-finite results (e.g. from extent-overflowing input segments).
#[inline]
fn quantize(p: [f64; 2], min_b: f64, max_b: f64) -> Option<[i32; 2]> {
    if !is_finite_point(p) {
        return None;
    }
    let q = |v: f64| v.round().max(min_b).min(max_b) as i32;
    Some([q(p[0]), q(p[1])])
}

/// MVT delta `to - from`, computed in `i64`. Callers keep coordinates inside
/// `±MVT_COORD_LIMIT`, so the result always fits `i32`; saturate defensively otherwise.
#[inline]
fn delta_i32(to: i32, from: i32) -> i32 {
    let d = i64::from(to) - i64::from(from);
    debug_assert!(i32::try_from(d).is_ok(), "MVT delta {d} overflows i32");
    d.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

use crate::geom::{ClipEdge, load_open_finite_ring, sutherland_hodgman_edges};

/// Clip a single segment `p0 -> p1` against `[min_x, min_y, max_x, max_y]` by sequential
/// half-plane clipping with [`ClipEdge::intersect`].
fn clip_segment_rect(
    mut p0: [f64; 2],
    mut p1: [f64; 2],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Option<([f64; 2], [f64; 2])> {
    if !is_finite_point(p0) || !is_finite_point(p1) {
        return None;
    }
    for edge in [
        ClipEdge::Left(min_x),
        ClipEdge::Right(max_x),
        ClipEdge::Top(min_y),
        ClipEdge::Bottom(max_y),
    ] {
        let in0 = edge.inside(p0);
        let in1 = edge.inside(p1);
        match (in0, in1) {
            (true, true) => {}
            (false, false) => return None,
            (true, false) => p1 = edge.intersect(p0, p1),
            (false, true) => p0 = edge.intersect(p0, p1),
        }
    }
    Some((p0, p1))
}

#[inline]
fn point_in_rect(p: [f64; 2], rect: [f64; 4]) -> bool {
    p[0] >= rect[0] && p[0] <= rect[2] && p[1] >= rect[1] && p[1] <= rect[3]
}

/// Sutherland-Hodgman polygon ring clipper against `tile_rect`, optionally pre-clipping in world
/// space before applying [`WorldToTile`] so huge finite world coordinates never overflow to `Inf`.
///
/// Accepts open or closed rings and skips non-finite vertices. On return, `input` holds the
/// clipped open ring in tile space (empty if clipped away).
fn sutherland_hodgman_clip_ring_into(
    ring: &[[f64; 2]],
    world: Option<(WorldToTile, [f64; 4])>,
    tile_rect: [f64; 4],
    input: &mut Vec<[f64; 2]>,
    output: &mut Vec<[f64; 2]>,
) {
    load_open_finite_ring(ring, input);
    if input.is_empty() {
        return;
    }

    if let Some((xform, world_rect)) = world {
        if !input.iter().all(|&p| point_in_rect(p, world_rect)) {
            sutherland_hodgman_edges(world_rect, input, output);
            if input.len() < 3 {
                input.clear();
                return;
            }
        }
        input.retain_mut(|p| {
            *p = xform.map(*p);
            is_finite_point(*p)
        });
        if input.len() < 3 {
            input.clear();
            return;
        }
    }

    sutherland_hodgman_edges(tile_rect, input, output);
}

/// Sanitize a quantized integer polygon ring (open loop, without closing duplicate):
/// deduplicate consecutive/wrap-around identical points, iteratively remove 180-degree spikes and
/// collinear midpoints, and return empty if degenerate (`len < 3` or zero shoelace area).
pub(crate) fn sanitize_int_ring(raw: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut a = raw.to_vec();
    let mut b: Vec<[i32; 2]> = Vec::with_capacity(a.len());
    loop {
        let mut changed = false;
        // 1. Deduplicate consecutive identical points (and wrap-around last == first).
        b.clear();
        for &p in &a {
            if b.last().copied() != Some(p) {
                b.push(p);
            } else {
                changed = true;
            }
        }
        while b.len() > 1 && b.first() == b.last() {
            b.pop();
            changed = true;
        }
        if b.len() < 3 {
            return Vec::new();
        }

        // 2. Remove collinear midpoints and 180-degree backtracking spikes (`cross == 0`).
        let n = b.len();
        a.clear();
        for i in 0..n {
            let prev = b[(i + n - 1) % n];
            let curr = b[i];
            let next = b[(i + 1) % n];
            if turn_cross_i128(prev, curr, next) == 0 {
                changed = true;
                continue;
            }
            a.push(curr);
        }
        if a.len() < 3 {
            return Vec::new();
        }
        if !changed {
            break;
        }
    }
    if shoelace_2x_i128(&a) == 0 {
        return Vec::new();
    }
    a
}

/// Quantize, clip to `[-buffer, extent + buffer]`, sanitize, and encode MVT `LineString`
/// commands, optionally pre-clipping in world space before applying [`WorldToTile`].
fn encode_lines_with<L: AsRef<[[f64; 2]]>>(
    lines: &[L],
    extent: u32,
    buffer: i32,
    xform: Option<WorldToTile>,
) -> Vec<u32> {
    let (min_b, max_b) = clip_window(extent, buffer);
    if min_b > max_b {
        return Vec::new();
    }
    let tile_rect = [min_b, min_b, max_b, max_b];
    let world = xform.map(|x| (x, x.world_clip_rect(min_b, max_b)));
    let mut cmds = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut cur: Vec<[f64; 2]> = Vec::new();
    let mut clean: Vec<[i32; 2]> = Vec::new();

    let mut flush_chain = |cur: &mut Vec<[f64; 2]>, clean: &mut Vec<[i32; 2]>| {
        if cur.len() < 2 {
            cur.clear();
            return;
        }
        clean.clear();
        for &p in cur.iter() {
            let Some(q) = quantize(p, min_b, max_b) else {
                continue;
            };
            while clean.len() >= 2 && clean[clean.len() - 2] == q {
                clean.pop();
            }
            if clean.last().copied() != Some(q) {
                clean.push(q);
            }
        }
        cur.clear();
        if clean.len() < 2 {
            return;
        }
        // MoveTo(1)
        cmds.push(command_integer(CMD_MOVE_TO, 1));
        cmds.push(zigzag_i32(delta_i32(clean[0][0], cx)));
        cmds.push(zigzag_i32(delta_i32(clean[0][1], cy)));
        cx = clean[0][0];
        cy = clean[0][1];

        // LineTo(len - 1)
        cmds.push(command_integer(CMD_LINE_TO, (clean.len() - 1) as u32));
        for &[px, py] in &clean[1..] {
            let dx = delta_i32(px, cx);
            let dy = delta_i32(py, cy);
            debug_assert!(dx != 0 || dy != 0, "MVT LineTo(0, 0) forbidden");
            cmds.push(zigzag_i32(dx));
            cmds.push(zigzag_i32(dy));
            cx = px;
            cy = py;
        }
    };

    for line in lines {
        let pts = line.as_ref();
        if pts.len() < 2 {
            continue;
        }
        let mut prev: Option<[f64; 2]> = None;
        for &raw in pts {
            if !is_finite_point(raw) {
                flush_chain(&mut cur, &mut clean);
                prev = None;
                continue;
            }
            if let Some(raw0) = prev {
                let clipped = if let Some((xform, world_rect)) = world {
                    let w0_in = point_in_rect(raw0, world_rect);
                    let w1_in = point_in_rect(raw, world_rect);
                    let world_seg = if w0_in && w1_in {
                        Some((raw0, raw))
                    } else {
                        clip_segment_rect(
                            raw0,
                            raw,
                            world_rect[0],
                            world_rect[1],
                            world_rect[2],
                            world_rect[3],
                        )
                    };
                    world_seg.and_then(|(wa, wb)| {
                        let t0 = xform.map(wa);
                        let t1 = xform.map(wb);
                        if !is_finite_point(t0) || !is_finite_point(t1) {
                            return None;
                        }
                        let start_in = w0_in && point_in_rect(t0, tile_rect);
                        let end_in = w1_in && point_in_rect(t1, tile_rect);
                        clip_segment_rect(t0, t1, min_b, min_b, max_b, max_b)
                            .map(|(a, b)| (a, b, start_in, end_in))
                    })
                } else {
                    let start_in = point_in_rect(raw0, tile_rect);
                    let end_in = point_in_rect(raw, tile_rect);
                    clip_segment_rect(raw0, raw, min_b, min_b, max_b, max_b)
                        .map(|(a, b)| (a, b, start_in, end_in))
                };

                if let Some((a, b, start_in, end_in)) = clipped {
                    if !start_in {
                        flush_chain(&mut cur, &mut clean);
                    }
                    if cur.is_empty() {
                        cur.push(a);
                    }
                    cur.push(b);
                    if !end_in {
                        flush_chain(&mut cur, &mut clean);
                    }
                } else {
                    flush_chain(&mut cur, &mut clean);
                }
            }
            prev = Some(raw);
        }
        flush_chain(&mut cur, &mut clean);
    }

    cmds
}

#[cfg(test)]
pub(crate) fn encode_lines(lines: &[Vec<[f64; 2]>], extent: u32, buffer: i32) -> Vec<u32> {
    encode_lines_with(lines, extent, buffer, None)
}

#[cfg(test)]
pub(crate) fn encode_polygons(polygons: &[Polygon], extent: u32, buffer: i32) -> Vec<u32> {
    encode_polygons_with(polygons, extent, buffer, None)
}

/// Quantize, Sutherland-Hodgman clip to `[-buffer, extent + buffer]`, sanitize, orient
/// (MVT 2.1 §4.3.4.4 Y-down: CW exterior `area > 0`, CCW hole `area < 0`), and encode
/// `Polygon` commands, optionally pre-clipping in world space before applying [`WorldToTile`].
fn encode_polygons_with(
    polygons: &[Polygon],
    extent: u32,
    buffer: i32,
    xform: Option<WorldToTile>,
) -> Vec<u32> {
    let (min_b, max_b) = clip_window(extent, buffer);
    if min_b > max_b {
        return Vec::new();
    }
    let tile_rect = [min_b, min_b, max_b, max_b];
    let world = xform.map(|x| (x, x.world_clip_rect(min_b, max_b)));
    let mut cmds = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut clip_a: Vec<[f64; 2]> = Vec::new();
    let mut clip_b: Vec<[f64; 2]> = Vec::new();
    let mut seen_scratch: HashSet<[i32; 2]> = HashSet::new();

    // Candidate rings of every polygon of the feature; topology is validated across the whole
    // feature so polygons that overlap or share an edge after quantization are merged.
    let mut feature_polys: Vec<Vec<topology::IntRing>> = Vec::with_capacity(polygons.len());
    for poly in polygons {
        let mut rings = Vec::with_capacity(1 + poly.holes.len());
        let all_rings = std::iter::once(&poly.exterior).chain(&poly.holes);
        for (i, raw) in all_rings.enumerate() {
            sutherland_hodgman_clip_ring_into(raw, world, tile_rect, &mut clip_a, &mut clip_b);
            let mut ring: Vec<[i32; 2]> = Vec::with_capacity(clip_a.len());
            for &p in &clip_a {
                if let Some(q) = quantize(p, min_b, max_b)
                    && ring.last().copied() != Some(q)
                {
                    ring.push(q);
                }
            }
            if ring.first() == ring.last() {
                ring.pop();
            }
            let area = shoelace_2x_i128(&ring);
            if area == 0 {
                if i == 0 {
                    break;
                }
                continue;
            }
            if (area > 0) != (i == 0) {
                ring.reverse();
            }
            rings.push(ring);
        }
        if rings.is_empty() {
            continue;
        }
        feature_polys.push(split_clip_bridge_rings(
            rings,
            min_b as i32,
            max_b as i32,
            &mut seen_scratch,
        ));
    }
    for (ext_c, holes) in topology::validate_and_repair_feature(feature_polys) {
        emit_ring_cmds(&ext_c, &mut cmds, &mut cx, &mut cy);
        for hole in &holes {
            emit_ring_cmds(hole, &mut cmds, &mut cx, &mut cy);
        }
    }
    cmds
}

/// Check whether any vertex appears more than once across `rings` without allocating when the
/// total vertex count is small.
fn has_duplicate_vertex(rings: &[Vec<[i32; 2]>], seen: &mut HashSet<[i32; 2]>) -> bool {
    let total: usize = rings.iter().map(Vec::len).sum();
    if total <= 16 {
        let mut flat = [[0i32; 2]; 16];
        for (n, &p) in rings.iter().flatten().enumerate() {
            if flat[..n].contains(&p) {
                return true;
            }
            flat[n] = p;
        }
        return false;
    }
    seen.clear();
    for &p in rings.iter().flatten() {
        if !seen.insert(p) {
            return true;
        }
    }
    false
}

/// Reconstruct a clipped shell and its holes together, cancelling shared edges along the
/// clip box boundaries `[min_i, max_i] x [min_i, max_i]` into disjoint simple components.
///
/// When a concave polygon (e.g., a U-shape) is clipped to a rectangle by Sutherland-Hodgman,
/// the output is a single ring with opposing collinear segments along the clip edge (e.g.,
/// `(1,0)->(7,0)` overlapping `(5,0)->(3,0)`). Subdividing boundary edges at all incident
/// boundary vertices, cancelling exact opposing pairs `(u->v)` / `(v->u)`, and tracing the
/// remaining directed edges recovers the exact disjoint MVT components.
fn split_clip_bridge_rings(
    rings: Vec<Vec<[i32; 2]>>,
    min_i: i32,
    max_i: i32,
    seen: &mut HashSet<[i32; 2]>,
) -> Vec<Vec<[i32; 2]>> {
    use std::collections::{BTreeMap, BTreeSet};

    // Fast path: check whether any vertex touches the clip boundary before allocating any
    // BTreeSets. Polygons strictly inside `(min_i, max_i)` with no repeated vertices skip
    // boundary subdivision completely.
    let any_on_boundary = rings
        .iter()
        .flatten()
        .any(|&[x, y]| x == min_i || x == max_i || y == min_i || y == max_i);
    let mut needs_split = has_duplicate_vertex(&rings, seen);

    if !any_on_boundary && !needs_split {
        return rings
            .iter()
            .map(|ring| sanitize_int_ring(ring))
            .filter(|ring| !ring.is_empty())
            .collect();
    }

    // Collect all ring vertices on each of the 4 clip boundaries for subdivision AND
    // detection of either opposing boundary edges (U-bridge) or an interior point-contact
    // pinch (e.g. vertex `(4,0)` landing strictly inside boundary edge `(1,0)->(7,0)`).
    let mut on_y_min = BTreeSet::new();
    let mut on_y_max = BTreeSet::new();
    let mut on_x_min = BTreeSet::new();
    let mut on_x_max = BTreeSet::new();
    if any_on_boundary {
        for &[x, y] in rings.iter().flatten() {
            if y == min_i {
                on_y_min.insert(x);
            }
            if y == max_i {
                on_y_max.insert(x);
            }
            if x == min_i {
                on_x_min.insert(y);
            }
            if x == max_i {
                on_x_max.insert(y);
            }
        }
    }

    let edges = || {
        rings.iter().flat_map(|ring| {
            ring.iter()
                .copied()
                .zip(ring.iter().copied().cycle().skip(1))
        })
    };
    let interior = |points: &BTreeSet<i32>, a: i32, b: i32| {
        use std::ops::Bound::Excluded;
        points
            .range((Excluded(a.min(b)), Excluded(a.max(b))))
            .next()
            .is_some()
    };
    if !needs_split && any_on_boundary {
        needs_split = edges().any(|([x, y], [u, v])| {
            (y == v && y == min_i && interior(&on_y_min, x, u))
                || (y == v && y == max_i && interior(&on_y_max, x, u))
                || (x == u && x == min_i && interior(&on_x_min, y, v))
                || (x == u && x == max_i && interior(&on_x_max, y, v))
        });
    }
    if !needs_split {
        return rings
            .iter()
            .map(|ring| sanitize_int_ring(ring))
            .filter(|ring| !ring.is_empty())
            .collect();
    }

    // Subdivide boundary edges and cancel opposing pairs `(u->v)` with `(v->u)`.
    let mut edge_counts: BTreeMap<([i32; 2], [i32; 2]), usize> = BTreeMap::new();
    let mut add_edge = |u: [i32; 2], v: [i32; 2]| {
        if u == v {
            return;
        }
        if let Some(cnt) = edge_counts.get_mut(&(v, u)) {
            *cnt -= 1;
            if *cnt == 0 {
                edge_counts.remove(&(v, u));
            }
        } else {
            *edge_counts.entry((u, v)).or_insert(0) += 1;
        }
    };

    for (a, b) in edges() {
        if a[1] == min_i && b[1] == min_i && a[0] != b[0] {
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            let pts: Vec<i32> = on_y_min.range(lo..=hi).copied().collect();
            if b[0] > a[0] {
                for w in pts.windows(2) {
                    add_edge([w[0], min_i], [w[1], min_i]);
                }
            } else {
                for w in pts.windows(2).rev() {
                    add_edge([w[1], min_i], [w[0], min_i]);
                }
            }
        } else if a[1] == max_i && b[1] == max_i && a[0] != b[0] {
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            let pts: Vec<i32> = on_y_max.range(lo..=hi).copied().collect();
            if b[0] > a[0] {
                for w in pts.windows(2) {
                    add_edge([w[0], max_i], [w[1], max_i]);
                }
            } else {
                for w in pts.windows(2).rev() {
                    add_edge([w[1], max_i], [w[0], max_i]);
                }
            }
        } else if a[0] == min_i && b[0] == min_i && a[1] != b[1] {
            let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
            let pts: Vec<i32> = on_x_min.range(lo..=hi).copied().collect();
            if b[1] > a[1] {
                for w in pts.windows(2) {
                    add_edge([min_i, w[0]], [min_i, w[1]]);
                }
            } else {
                for w in pts.windows(2).rev() {
                    add_edge([min_i, w[1]], [min_i, w[0]]);
                }
            }
        } else if a[0] == max_i && b[0] == max_i && a[1] != b[1] {
            let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
            let pts: Vec<i32> = on_x_max.range(lo..=hi).copied().collect();
            if b[1] > a[1] {
                for w in pts.windows(2) {
                    add_edge([max_i, w[0]], [max_i, w[1]]);
                }
            } else {
                for w in pts.windows(2).rev() {
                    add_edge([max_i, w[1]], [max_i, w[0]]);
                }
            }
        } else {
            add_edge(a, b);
        }
    }

    // Expand the surviving directed edges (in sorted, hence deterministic, order) and index
    // them by tail vertex.
    let mut dir_edges: Vec<([i32; 2], [i32; 2])> = Vec::new();
    for ((u, v), cnt) in edge_counts {
        dir_edges.extend(std::iter::repeat_n((u, v), cnt));
    }
    let mut out_adj: BTreeMap<[i32; 2], Vec<usize>> = BTreeMap::new();
    for (idx, &(u, _)) in dir_edges.iter().enumerate() {
        out_adj.entry(u).or_default().push(idx);
    }

    let emit_if_valid = |pts: &[[i32; 2]], out: &mut Vec<Vec<[i32; 2]>>| {
        let clean = sanitize_int_ring(pts);
        if clean.len() >= 3 && shoelace_2x_i128(&clean) != 0 {
            out.push(clean);
        }
    };

    // Trace closed loops. Every vertex has equal in- and out-degree (the input rings are closed
    // and cancellation removes whole opposing pairs), so each walk starting at an unused edge
    // returns to its start. At a vertex with several unused outgoing edges (a pinch or
    // point-contact) the pairing is well defined: take the rightmost turn relative to the
    // incoming edge (smallest positive turn in Y-down coordinates, ties broken by edge order),
    // which yields the tightest simple loops independent of input ring order.
    let as_f64 = |p: [i32; 2]| [f64::from(p[0]), f64::from(p[1])];
    let mut visited = vec![false; dir_edges.len()];
    let mut out = Vec::new();
    let mut pos_map: HashMap<[i32; 2], usize> = HashMap::new();
    for start_idx in 0..dir_edges.len() {
        if visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;
        let (start, first) = dir_edges[start_idx];
        let mut loop_pts = vec![start];
        pos_map.clear();
        pos_map.insert(start, 0);
        let mut prev = start;
        let mut cur = first;
        loop {
            if cur == start {
                break;
            }
            // Pinch / figure-8 vertex: if `cur` is already on the active walk at `pos`,
            // split off the simple closed lobe `loop_pts[pos..]` so two lobes are emitted as
            // disjoint simple rings rather than one self-touching figure-8.
            if let Some(&pos) = pos_map.get(&cur) {
                let lobe = loop_pts.split_off(pos);
                for p in &lobe {
                    pos_map.remove(p);
                }
                emit_if_valid(&lobe, &mut out);
            }
            pos_map.insert(cur, loop_pts.len());
            loop_pts.push(cur);
            let cands = out_adj.get(&cur).map_or(&[][..], Vec::as_slice);
            let next = super::take_rightmost_unvisited(
                as_f64(prev),
                as_f64(cur),
                cands,
                &mut visited,
                |i| as_f64(dir_edges[i].1),
            );
            let Some(next) = next else {
                debug_assert!(false, "unbalanced clip-bridge edge graph at {cur:?}");
                return out;
            };
            prev = cur;
            cur = dir_edges[next].1;
        }
        emit_if_valid(&loop_pts, &mut out);
    }
    out
}

#[cfg(test)]
fn point_in_or_on_int_ring(pt: [i32; 2], ring: &[[i32; 2]]) -> bool {
    let n = ring.len();
    let px = f64::from(pt[0]);
    let py = f64::from(pt[1]);
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        // Exact integer point-on-segment check so vertices snapped onto a ring's edge are
        // recognized as on the boundary (half-open ray-casting excludes right/top edges).
        let cross = (i128::from(pt[0]) - i128::from(ring[j][0]))
            * (i128::from(ring[i][1]) - i128::from(ring[j][1]))
            - (i128::from(pt[1]) - i128::from(ring[j][1]))
                * (i128::from(ring[i][0]) - i128::from(ring[j][0]));
        if cross == 0
            && pt[0] >= ring[i][0].min(ring[j][0])
            && pt[0] <= ring[i][0].max(ring[j][0])
            && pt[1] >= ring[i][1].min(ring[j][1])
            && pt[1] <= ring[i][1].max(ring[j][1])
        {
            return true;
        }
        let xi = f64::from(ring[i][0]);
        let yi = f64::from(ring[i][1]);
        let xj = f64::from(ring[j][0]);
        let yj = f64::from(ring[j][1]);
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn emit_ring_cmds(ring: &[[i32; 2]], cmds: &mut Vec<u32>, cx: &mut i32, cy: &mut i32) {
    // MoveTo(1)
    cmds.push(command_integer(CMD_MOVE_TO, 1));
    cmds.push(zigzag_i32(delta_i32(ring[0][0], *cx)));
    cmds.push(zigzag_i32(delta_i32(ring[0][1], *cy)));
    *cx = ring[0][0];
    *cy = ring[0][1];

    // LineTo(ring.len() - 1)
    cmds.push(command_integer(CMD_LINE_TO, (ring.len() - 1) as u32));
    for &[px, py] in &ring[1..] {
        let dx = delta_i32(px, *cx);
        let dy = delta_i32(py, *cy);
        debug_assert!(dx != 0 || dy != 0, "MVT polygon LineTo(0, 0) forbidden");
        cmds.push(zigzag_i32(dx));
        cmds.push(zigzag_i32(dy));
        *cx = px;
        *cy = py;
    }

    // ClosePath(1): cursor remains at `ring.last()` per MVT 2.1 §4.3.4!
    cmds.push(command_integer(CMD_CLOSE_PATH, 1));
}

mod topology;

#[cfg(test)]
mod tests;
