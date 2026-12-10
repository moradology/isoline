//! Mapbox Vector Tile (MVT 2.1) encoding, written directly as protobuf bytes with no
//! protobuf dependency.
//!
//! Build one [`Layer`] per output layer, push clipped line or polygon features into it, and
//! serialize with [`encode_tile`]. Feature geometry is in tile space (Y-down, `[0, extent]`),
//! clipped to the layer's buffer, quantized to integers, sanitized (no zero-length moves,
//! spikes, or degenerate rings), and oriented as MVT 2.1 requires.
//!
//! ```
//! use isoline::mvt::{Layer, Value, encode_tile};
//!
//! let mut layer = Layer::new("contours");
//! let written = layer.push_lines(
//!     Some(1),
//!     &[vec![[0.0, 0.0], [4096.0, 4096.0]]],
//!     [("elevation", Value::from(120.0))],
//! );
//! assert!(written);
//! let tile: Vec<u8> = encode_tile(&[layer]).unwrap();
//! assert!(!tile.is_empty());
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

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::Polygon;
use crate::geom::shoelace_2x_i128;
use crate::varint::{encode_varint_u32, encode_varint_u64};

/// Default layer extent used by [`Layer::new`] (`[0, 4096]` tile units).
pub const DEFAULT_EXTENT: u32 = 4096;

/// Default clip buffer used by [`Layer::new`], in extent units (`64` units = `4` px at a
/// 256 px tile).
pub const DEFAULT_BUFFER: u32 = 64;

const CMD_MOVE_TO: u32 = 1;
const CMD_LINE_TO: u32 = 2;
const CMD_CLOSE_PATH: u32 = 7;

const WIRE_VARINT: u32 = 0;
const WIRE_64BIT: u32 = 1;
const WIRE_LEN: u32 = 2;

/// Error returned by [`Layer::with_extent`] and [`encode_tile`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MvtError {
    /// `extent` is zero, or `extent + buffer` exceeds `2^30 - 1` (the largest coordinate
    /// whose deltas are guaranteed to fit the MVT `i32` parameter encoding).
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
}

impl std::fmt::Display for MvtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidExtent { extent, buffer } => write!(
                f,
                "MVT extent {extent} with buffer {buffer} must be nonzero and extent + buffer <= {MVT_COORD_LIMIT}"
            ),
            Self::EmptyLayerName => f.write_str("MVT layer name must not be empty"),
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
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
    /// `string_value` (field 1).
    String(String),
    /// `double_value` (field 3).
    Double(f64),
    /// `int_value` (field 4, two's-complement varint).
    Int(i64),
    /// `uint_value` (field 5).
    Uint(u64),
    /// `sint_value` (field 6, zigzag varint).
    Sint(i64),
    /// `bool_value` (field 7).
    Bool(bool),
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Self::String(v.to_owned())
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Self::Double(v)
    }
}

impl From<u64> for Value {
    fn from(v: u64) -> Self {
        Self::Uint(v)
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ValueKey {
    String(String),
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

/// One MVT 2.1 layer: a name, a fixed extent and clip buffer, interned property tables, and
/// encoded features.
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

impl Layer {
    /// Empty layer with extent [`DEFAULT_EXTENT`] and buffer [`DEFAULT_BUFFER`].
    pub fn new(name: impl Into<String>) -> Self {
        Self::unchecked(name.into(), DEFAULT_EXTENT, DEFAULT_BUFFER)
    }

    /// Empty layer with a custom `extent` (tile coordinates span `[0, extent]`) and clip
    /// `buffer` (geometry is kept within `[-buffer, extent + buffer]`).
    ///
    /// # Errors
    ///
    /// [`MvtError::InvalidExtent`] if `extent == 0` or `extent + buffer > 2^30 - 1`.
    pub fn with_extent(
        name: impl Into<String>,
        extent: u32,
        buffer: u32,
    ) -> Result<Self, MvtError> {
        let limit = MVT_COORD_LIMIT as u64;
        if extent == 0 || u64::from(extent) + u64::from(buffer) > limit {
            return Err(MvtError::InvalidExtent { extent, buffer });
        }
        Ok(Self::unchecked(name.into(), extent, buffer))
    }

    fn unchecked(name: String, extent: u32, buffer: u32) -> Self {
        Self {
            name,
            extent,
            buffer,
            keys: Vec::new(),
            values: Vec::new(),
            features: Vec::new(),
            key_index: HashMap::new(),
            value_index: HashMap::new(),
        }
    }

    /// Layer name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Tile extent (coordinates span `[0, extent]`).
    pub fn extent(&self) -> u32 {
        self.extent
    }

    /// Clip buffer around `[0, extent]`, in extent units.
    pub fn buffer(&self) -> u32 {
        self.buffer
    }

    /// Number of features written so far.
    pub fn len(&self) -> usize {
        self.features.len()
    }

    /// Whether no feature has been written.
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// Append a multi-linestring feature.
    ///
    /// `lines` are in tile space (Y-down, `[0, extent]`); they are clipped to the buffer,
    /// quantized, and sanitized. Non-finite vertices split a line. If a property key repeats,
    /// the last value wins.
    ///
    /// Returns `false` (and writes nothing) if no geometry survives clipping.
    pub fn push_lines<'p>(
        &mut self,
        id: Option<u64>,
        lines: &[Vec<[f64; 2]>],
        props: impl IntoIterator<Item = (&'p str, Value)>,
    ) -> bool {
        let geom = encode_lines(lines, self.extent, self.buffer_i32());
        self.push_feature(id, GeomType::LineString, geom, props)
    }

    /// Append a multi-polygon feature.
    ///
    /// Rings are in tile space (Y-down, `[0, extent]`) and may be open or closed; they are
    /// clipped to the buffer, quantized, sanitized, and oriented (clockwise exteriors,
    /// counter-clockwise holes in Y-down). Non-finite vertices are dropped. If a property
    /// key repeats, the last value wins.
    ///
    /// Returns `false` (and writes nothing) if no geometry survives clipping.
    pub fn push_polygons<'p>(
        &mut self,
        id: Option<u64>,
        polygons: &[Polygon],
        props: impl IntoIterator<Item = (&'p str, Value)>,
    ) -> bool {
        let geom = encode_polygons(polygons, self.extent, self.buffer_i32());
        self.push_feature(id, GeomType::Polygon, geom, props)
    }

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
        // Dedup first (ordered vector + key -> slot map), intern only the surviving values.
        let mut slots: HashMap<&str, usize> = HashMap::new();
        let mut kept: Vec<(&str, Value)> = Vec::new();
        for (k, v) in props {
            match slots.get(k) {
                Some(&slot) => kept[slot].1 = v,
                None => {
                    slots.insert(k, kept.len());
                    kept.push((k, v));
                }
            }
        }
        let mut pairs: Vec<[u32; 2]> = Vec::with_capacity(kept.len());
        for (k, v) in kept {
            let ki = self.intern_key(k);
            let vi = self.intern_value(v);
            pairs.push([ki, vi]);
        }
        let tags = pairs.into_iter().flatten().collect();
        self.features.push(Feature {
            id,
            tags,
            geom_type,
            geometry,
        });
        true
    }

    /// Serialize this `Layer` as raw protobuf message bytes (without outer `Tile.layers` field tag).
    fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        // Layer.version = 15 (required uint32, MVT 2.1 => 2)
        encode_tag(15, WIRE_VARINT, &mut out);
        encode_varint_u64(2, &mut out);

        // Layer.name = 1 (required string)
        encode_tag(1, WIRE_LEN, &mut out);
        encode_varint_u64(self.name.len() as u64, &mut out);
        out.extend_from_slice(self.name.as_bytes());

        // Layer.features = 2 (repeated Feature)
        let mut feat_buf = Vec::with_capacity(128);
        let mut packed_buf = Vec::with_capacity(128);
        for feat in &self.features {
            feat_buf.clear();
            if let Some(fid) = feat.id {
                encode_tag(1, WIRE_VARINT, &mut feat_buf);
                encode_varint_u64(fid, &mut feat_buf);
            }
            if !feat.tags.is_empty() {
                packed_buf.clear();
                for &t in &feat.tags {
                    encode_varint_u32(t, &mut packed_buf);
                }
                encode_tag(2, WIRE_LEN, &mut feat_buf);
                encode_varint_u64(packed_buf.len() as u64, &mut feat_buf);
                feat_buf.extend_from_slice(&packed_buf);
            }
            encode_tag(3, WIRE_VARINT, &mut feat_buf);
            encode_varint_u64(feat.geom_type as u64, &mut feat_buf);

            if !feat.geometry.is_empty() {
                packed_buf.clear();
                for &g in &feat.geometry {
                    encode_varint_u32(g, &mut packed_buf);
                }
                encode_tag(4, WIRE_LEN, &mut feat_buf);
                encode_varint_u64(packed_buf.len() as u64, &mut feat_buf);
                feat_buf.extend_from_slice(&packed_buf);
            }

            encode_tag(2, WIRE_LEN, &mut out);
            encode_varint_u64(feat_buf.len() as u64, &mut out);
            out.extend_from_slice(&feat_buf);
        }

        // Layer.keys = 3 (repeated string)
        for key in &self.keys {
            encode_tag(3, WIRE_LEN, &mut out);
            encode_varint_u64(key.len() as u64, &mut out);
            out.extend_from_slice(key.as_bytes());
        }

        // Layer.values = 4 (repeated Value)
        let mut val_buf = Vec::with_capacity(32);
        for val in &self.values {
            val_buf.clear();
            val.encode(&mut val_buf);
            encode_tag(4, WIRE_LEN, &mut out);
            encode_varint_u64(val_buf.len() as u64, &mut out);
            out.extend_from_slice(&val_buf);
        }

        // Layer.extent = 5 (optional uint32)
        encode_tag(5, WIRE_VARINT, &mut out);
        encode_varint_u64(u64::from(self.extent), &mut out);

        out
    }
}

/// Encode `layers` into a complete MVT 2.1 `Tile` protobuf payload.
///
/// # Errors
///
/// [`MvtError::EmptyLayerName`] or [`MvtError::DuplicateLayerName`]; MVT 2.1 requires every
/// layer in a tile to have a unique, non-empty name.
pub fn encode_tile(layers: &[Layer]) -> Result<Vec<u8>, MvtError> {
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
    let mut out = Vec::with_capacity(512);
    for layer in layers {
        let layer_bytes = layer.encode_bytes();
        // Tile.layers = 3 (repeated Layer)
        encode_tag(3, WIRE_LEN, &mut out);
        encode_varint_u64(layer_bytes.len() as u64, &mut out);
        out.extend_from_slice(&layer_bytes);
    }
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

/// Largest magnitude of a quantized MVT coordinate. Keeping every coordinate (and the implicit
/// `(0, 0)` cursor origin) inside `[-MVT_COORD_LIMIT, MVT_COORD_LIMIT]` guarantees every
/// `MoveTo` / `LineTo` delta fits the `i32` zigzag parameter encoding.
pub(crate) const MVT_COORD_LIMIT: i32 = (1 << 30) - 1;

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

/// Liang-Barsky clip of a single segment `p0 -> p1` against `[min_x, min_y, max_x, max_y]`.
fn clip_segment_rect(
    p0: [f64; 2],
    p1: [f64; 2],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [
        (-dx, p0[0] - min_x),
        (dx, max_x - p0[0]),
        (-dy, p0[1] - min_y),
        (dy, max_y - p0[1]),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((
        [p0[0] + t0 * dx, p0[1] + t0 * dy],
        [p0[0] + t1 * dx, p0[1] + t1 * dy],
    ))
}

/// Clip a polyline against `[min_x, min_y, max_x, max_y]`, splitting at exits into contiguous pieces.
pub(crate) fn clip_polyline_rect(
    pts: &[[f64; 2]],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Vec<Vec<[f64; 2]>> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let mut chains: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    for seg in pts.windows(2) {
        if let Some((a, b)) = clip_segment_rect(seg[0], seg[1], min_x, min_y, max_x, max_y) {
            if let Some(&last) = cur.last() {
                if (last[0] - a[0]).abs() <= 1e-9 && (last[1] - a[1]).abs() <= 1e-9 {
                    cur.push(b);
                } else {
                    if cur.len() >= 2 {
                        chains.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                    cur.push(a);
                    cur.push(b);
                }
            } else {
                cur.push(a);
                cur.push(b);
            }
        } else if cur.len() >= 2 {
            chains.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        chains.push(cur);
    }
    chains
}

#[derive(Clone, Copy)]
enum ClipEdge {
    Left(f64),
    Right(f64),
    Top(f64),
    Bottom(f64),
}

impl ClipEdge {
    #[inline]
    fn inside(self, p: [f64; 2]) -> bool {
        match self {
            Self::Left(x) => p[0] >= x,
            Self::Right(x) => p[0] <= x,
            Self::Top(y) => p[1] >= y,
            Self::Bottom(y) => p[1] <= y,
        }
    }

    #[inline]
    fn intersect(self, a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
        match self {
            Self::Left(x) | Self::Right(x) => {
                let dx = b[0] - a[0];
                let t = if dx.abs() <= 1e-30 {
                    0.5
                } else {
                    ((x - a[0]) / dx).clamp(0.0, 1.0)
                };
                [x, a[1] + t * (b[1] - a[1])]
            }
            Self::Top(y) | Self::Bottom(y) => {
                let dy = b[1] - a[1];
                let t = if dy.abs() <= 1e-30 {
                    0.5
                } else {
                    ((y - a[1]) / dy).clamp(0.0, 1.0)
                };
                [a[0] + t * (b[0] - a[0]), y]
            }
        }
    }
}

/// Sutherland-Hodgman polygon ring clipper against `[min_x, min_y, max_x, max_y]`.
/// Accepts open or closed rings; returns an open ring, or empty if clipped away.
fn sutherland_hodgman_clip_ring(
    ring: &[[f64; 2]],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Vec<[f64; 2]> {
    let open_len = if ring.len() >= 2 && ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    if open_len < 3 {
        return Vec::new();
    }
    let mut output: Vec<[f64; 2]> = ring[..open_len].to_vec();
    for edge in [
        ClipEdge::Left(min_x),
        ClipEdge::Right(max_x),
        ClipEdge::Top(min_y),
        ClipEdge::Bottom(max_y),
    ] {
        if output.len() < 3 {
            return Vec::new();
        }
        let input = std::mem::take(&mut output);
        let Some(&last) = input.last() else {
            return Vec::new();
        };
        let mut prev = last;
        let mut prev_in = edge.inside(prev);
        for &curr in &input {
            let curr_in = edge.inside(curr);
            if curr_in {
                if !prev_in {
                    output.push(edge.intersect(prev, curr));
                }
                output.push(curr);
            } else if prev_in {
                output.push(edge.intersect(prev, curr));
            }
            prev = curr;
            prev_in = curr_in;
        }
    }
    output
}

/// Sanitize a quantized integer polyline:
/// deduplicate consecutive points and iteratively remove 180-degree backtracking spikes (`p[i-1] == p[i+1]`).
pub(crate) fn sanitize_int_line(raw: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut pts: Vec<[i32; 2]> = Vec::with_capacity(raw.len());
    for &p in raw {
        while pts.len() >= 2 && pts[pts.len() - 2] == p {
            pts.pop();
        }
        if pts.last().copied() != Some(p) {
            pts.push(p);
        }
    }
    if pts.len() < 2 {
        pts.clear();
    }
    pts
}

/// Sanitize a quantized integer polygon ring (open loop, without closing duplicate):
/// deduplicate consecutive/wrap-around identical points, iteratively remove 180-degree spikes and
/// collinear midpoints, and return empty if degenerate (`len < 3` or zero shoelace area).
pub(crate) fn sanitize_int_ring(raw: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut pts = raw.to_vec();
    loop {
        let mut changed = false;
        // 1. Deduplicate consecutive identical points (and wrap-around last == first).
        let mut dedup: Vec<[i32; 2]> = Vec::with_capacity(pts.len());
        for p in pts {
            if dedup.last().copied() != Some(p) {
                dedup.push(p);
            } else {
                changed = true;
            }
        }
        while dedup.len() > 1 && dedup.first() == dedup.last() {
            dedup.pop();
            changed = true;
        }
        if dedup.len() < 3 {
            return Vec::new();
        }

        // 2. Remove collinear midpoints and 180-degree backtracking spikes (`cross == 0`).
        let n = dedup.len();
        let mut filtered: Vec<[i32; 2]> = Vec::with_capacity(n);
        for i in 0..n {
            let prev = dedup[(i + n - 1) % n];
            let curr = dedup[i];
            let next = dedup[(i + 1) % n];
            if turn_cross_i128(prev, curr, next) == 0 {
                changed = true;
                continue;
            }
            filtered.push(curr);
        }
        pts = filtered;
        if pts.len() < 3 {
            return Vec::new();
        }
        if !changed {
            break;
        }
    }
    if shoelace_2x_i128(&pts) == 0 {
        return Vec::new();
    }
    pts
}

/// Quantize, clip to `[-buffer, extent + buffer]`, sanitize, and encode MVT `LineString` commands.
///
/// The clip window is additionally clamped to `±(2^30 - 1)` so every encoded delta fits the
/// MVT `i32` parameter encoding even for extreme `extent` / `buffer` values. Non-finite
/// vertices split the line.
pub(crate) fn encode_lines(lines: &[Vec<[f64; 2]>], extent: u32, buffer: i32) -> Vec<u32> {
    let (min_b, max_b) = clip_window(extent, buffer);
    let mut cmds = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;

    // Non-finite vertices split a line into separately clipped runs.
    let runs = lines
        .iter()
        .flat_map(|line| line.split(|p| !is_finite_point(*p)));
    for run in runs {
        for piece in clip_polyline_rect(run, min_b, min_b, max_b, max_b) {
            let quantized: Vec<[i32; 2]> = piece
                .into_iter()
                .filter_map(|p| quantize(p, min_b, max_b))
                .collect();
            let clean = sanitize_int_line(&quantized);
            if clean.len() < 2 {
                continue;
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
        }
    }
    cmds
}

/// Quantize, Sutherland-Hodgman clip to `[-buffer, extent + buffer]`, sanitize, orient
/// (MVT 2.1 §4.3.4.4 Y-down: CW exterior `area > 0`, CCW hole `area < 0`), and encode `Polygon` commands.
///
/// The clip window is additionally clamped to `±(2^30 - 1)` so every encoded delta fits the
/// MVT `i32` parameter encoding even for extreme `extent` / `buffer` values. Non-finite
/// vertices are dropped.
pub(crate) fn encode_polygons(polygons: &[Polygon], extent: u32, buffer: i32) -> Vec<u32> {
    let (min_b, max_b) = clip_window(extent, buffer);
    let mut cmds = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;

    for poly in polygons {
        let mut rings = Vec::with_capacity(1 + poly.holes.len());
        let all_rings = std::iter::once(&poly.exterior).chain(&poly.holes);
        for (i, raw) in all_rings.enumerate() {
            let finite: Cow<'_, [[f64; 2]]> = if raw.iter().all(|&p| is_finite_point(p)) {
                Cow::Borrowed(raw)
            } else {
                Cow::Owned(
                    raw.iter()
                        .copied()
                        .filter(|&p| is_finite_point(p))
                        .collect(),
                )
            };
            let clipped = sutherland_hodgman_clip_ring(&finite, min_b, min_b, max_b, max_b);
            let mut ring: Vec<_> = clipped
                .into_iter()
                .filter_map(|p| quantize(p, min_b, max_b))
                .collect();
            ring.dedup();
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
        let (ext_components, sanitized_holes): (Vec<_>, Vec<_>) =
            split_clip_bridge_rings(rings, min_b as i32, max_b as i32)
                .into_iter()
                .partition(|ring| shoelace_2x_i128(ring) > 0);

        if ext_components.len() == 1 {
            emit_ring_cmds(&ext_components[0], &mut cmds, &mut cx, &mut cy);
            for hole in &sanitized_holes {
                emit_ring_cmds(hole, &mut cmds, &mut cx, &mut cy);
            }
        } else {
            // Multiple disjoint exterior components: assign each hole to the exterior component
            // that contains all of its vertices (interior or boundary), falling back to any
            // vertex inside/on the boundary so integer-snapped holes are never silently dropped.
            let mut hole_owner: Vec<Option<usize>> = vec![None; sanitized_holes.len()];
            for (hi, hole) in sanitized_holes.iter().enumerate() {
                hole_owner[hi] = ext_components
                    .iter()
                    .position(|ext_c| hole.iter().all(|&p| point_in_or_on_int_ring(p, ext_c)))
                    .or_else(|| {
                        ext_components.iter().position(|ext_c| {
                            hole.iter().any(|&p| point_in_or_on_int_ring(p, ext_c))
                        })
                    });
            }
            for (ei, ext_c) in ext_components.iter().enumerate() {
                emit_ring_cmds(ext_c, &mut cmds, &mut cx, &mut cy);
                for (hi, hole) in sanitized_holes.iter().enumerate() {
                    if hole_owner[hi] == Some(ei) {
                        emit_ring_cmds(hole, &mut cmds, &mut cx, &mut cy);
                    }
                }
            }
        }
    }
    cmds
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
) -> Vec<Vec<[i32; 2]>> {
    use std::collections::{BTreeMap, BTreeSet};

    // Collect all ring vertices on each of the 4 clip boundaries for subdivision AND fast-path
    // detection of either opposing boundary edges (U-bridge) or an interior point-contact pinch
    // (e.g. vertex `(4,0)` landing strictly inside boundary edge `(1,0)->(7,0)`).
    let mut on_y_min = BTreeSet::new();
    let mut on_y_max = BTreeSet::new();
    let mut on_x_min = BTreeSet::new();
    let mut on_x_max = BTreeSet::new();
    let mut seen = std::collections::HashSet::new();
    let mut needs_split = false;
    for &[x, y] in rings.iter().flatten() {
        needs_split |= !seen.insert([x, y]);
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
    if !needs_split
        && !edges().any(|([x, y], [u, v])| {
            (y == v && y == min_i && interior(&on_y_min, x, u))
                || (y == v && y == max_i && interior(&on_y_max, x, u))
                || (x == u && x == min_i && interior(&on_x_min, y, v))
                || (x == u && x == max_i && interior(&on_x_max, y, v))
        })
    {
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
    let mut pos_map: std::collections::HashMap<[i32; 2], usize> = std::collections::HashMap::new();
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

#[cfg(test)]
mod tests;
