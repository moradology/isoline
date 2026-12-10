//! Fuzz MVT line / polygon encoding against an independent tile decoder.
//!
//! Inputs: arbitrary lines and polygons with extreme `i32`, fractional, huge, and non-finite
//! coordinates under default, maximal, minimal, zero, and invalid `extent` / `buffer`.
//!
//! Invariants:
//! - `Layer::with_extent` accepts exactly `0 < extent` and `extent + buffer <= 2^30 - 1`;
//! - no panic or integer overflow: every decoded coordinate stays inside the clip window,
//!   so every delta fits `i32` (wrapping and widened decoders agree);
//! - `push_*` returns `true` exactly when a feature with non-empty geometry was written;
//! - delta encoding never emits `LineTo(0, 0)` and command counts match parameters;
//! - polygon winding: each polygon starts with a CW (Y-down, area > 0) exterior followed by CCW
//!   holes;
//! - `decode(encode(g)) == g` exactly for canonical integer lines and for valid polygons (from
//!   `CellGrid::polygonize`, scaled / offset to extreme coordinates) inside the window; clipped
//!   valid polygons are a fixed point: re-encoding decoded polygons decodes to the same rings.
#![no_main]

use arbitrary::Arbitrary;
use isoline::mvt::{Layer, MAX_COORD, MvtError, Value, encode_tile};
use isoline::{CellGrid, Limits, Polygon};
use libfuzzer_sys::fuzz_target;

/// Largest `extent + buffer` the encoder accepts (`2^30 - 1`).
const LIMIT: u32 = MAX_COORD;

const EXTREMES: [i32; 12] = [
    i32::MIN,
    i32::MIN + 1,
    -(1 << 30),
    -(1 << 30) + 1,
    -4096,
    -1,
    0,
    1,
    4096,
    (1 << 30) - 1,
    i32::MAX - 1,
    i32::MAX,
];

#[derive(Arbitrary, Debug, Clone, Copy)]
enum Coord {
    Int(i32, i32),
    Extreme(u8, u8),
    Small(i16, i16),
    Frac(i16, i16, u8),
    Raw(u64, u64),
}

impl Coord {
    fn to_f64(self) -> [f64; 2] {
        match self {
            Self::Int(x, y) => [f64::from(x), f64::from(y)],
            Self::Extreme(x, y) => [x, y].map(|i| f64::from(EXTREMES[usize::from(i) % 12])),
            Self::Small(x, y) => [f64::from(x), f64::from(y)],
            Self::Frac(x, y, f) => {
                let f = f64::from(f) / 256.0;
                [f64::from(x) + f, f64::from(y) - f]
            }
            Self::Raw(x, y) => [f64::from_bits(x), f64::from_bits(y)],
        }
    }

    fn to_i32(self) -> [i32; 2] {
        match self {
            Self::Int(x, y) => [x, y],
            Self::Extreme(x, y) => [x, y].map(|i| EXTREMES[usize::from(i) % 12]),
            Self::Small(x, y) | Self::Frac(x, y, _) => [i32::from(x), i32::from(y)],
            Self::Raw(x, y) => [x as i32, y as i32],
        }
    }
}

#[derive(Arbitrary, Debug)]
enum Extent {
    Default,
    Max,
    Any(u32),
}

#[derive(Arbitrary, Debug)]
enum Buffer {
    Default,
    Zero,
    /// The largest buffer valid for the extent.
    Max,
    Any(u32),
}

#[derive(Arbitrary, Debug)]
struct Input {
    extent: Extent,
    buffer: Buffer,
    lines: Vec<Vec<Coord>>,
    polygons: Vec<Vec<Vec<Coord>>>,
    valid: ValidPolygons,
}

/// Valid polygons (with holes, islands, and corner pinches) from a small class raster, mapped
/// to `offset + corner * scale`.
#[derive(Arbitrary, Debug)]
struct ValidPolygons {
    width: u8,
    classes: Vec<u8>,
    offset: Coord,
    scale_x: Scale,
    scale_y: Scale,
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum Scale {
    Unit,
    Small(u8),
    Large(u16),
    Huge(u8),
}

impl Scale {
    fn factor(self) -> i64 {
        match self {
            Self::Unit => 1,
            Self::Small(s) => 1 + i64::from(s % 16),
            Self::Large(s) => 1 + i64::from(s),
            Self::Huge(s) => 1 << (20 + s % 12),
        }
    }
}

fn window(extent: u32, buffer: u32) -> (i64, i64) {
    (-i64::from(buffer), i64::from(extent) + i64::from(buffer))
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    for shift in (0..64).step_by(7) {
        let b = bytes[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return val;
        }
    }
    panic!("varint too long");
}

/// `(field, payload)` for every field of a protobuf message; varint payloads are returned as
/// their raw bytes, fixed64 as its 8 bytes.
fn fields(bytes: &[u8]) -> Vec<(u64, &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos);
        let start = pos;
        let payload = match tag & 7 {
            0 => {
                read_varint(bytes, &mut pos);
                &bytes[start..pos]
            }
            1 => {
                pos += 8;
                &bytes[start..pos]
            }
            2 => {
                let len = read_varint(bytes, &mut pos) as usize;
                pos += len;
                &bytes[pos - len..pos]
            }
            5 => {
                pos += 4;
                &bytes[start..pos]
            }
            other => panic!("unexpected wire type {other}"),
        };
        out.push((tag >> 3, payload));
    }
    out
}

/// Geometry command streams of every feature in a single-layer tile, checking the layer's
/// extent and each feature's type.
fn tile_geometries(tile: &[u8], extent: u32, geom_type: u64) -> Vec<Vec<u32>> {
    let [(3, layer)] = fields(tile)[..] else {
        panic!("tile must hold exactly one layer");
    };
    let mut out = Vec::new();
    for (field, payload) in fields(layer) {
        match field {
            2 => {
                let mut geometry = Vec::new();
                for (f, p) in fields(payload) {
                    if f == 3 {
                        assert_eq!(read_varint(p, &mut 0), geom_type);
                    }
                    if f == 4 {
                        let mut pos = 0;
                        while pos < p.len() {
                            geometry.push(read_varint(p, &mut pos) as u32);
                        }
                    }
                }
                assert!(!geometry.is_empty(), "feature without geometry");
                out.push(geometry);
            }
            5 => assert_eq!(read_varint(payload, &mut 0), u64::from(extent)),
            _ => {}
        }
    }
    out
}

/// Encode through the public API: one layer, one feature. Returns the feature's geometry, or
/// an empty stream if nothing survived clipping.
fn encode_lines(lines: &[Vec<[f64; 2]>], extent: u32, buffer: u32) -> Vec<u32> {
    let mut layer = Layer::with_extent("l", extent, buffer).unwrap();
    let written = layer.push_lines(None, lines, []);
    assert_eq!(written, layer.len() == 1);
    let mut geoms = tile_geometries(&encode_tile(&[layer]).unwrap(), extent, 2);
    assert_eq!(geoms.len(), usize::from(written));
    geoms.pop().unwrap_or_default()
}

fn encode_polygons(polygons: &[Vec<Vec<[f64; 2]>>], extent: u32, buffer: u32) -> Vec<u32> {
    let polygons: Vec<Polygon> = polygons
        .iter()
        .filter_map(|rings| {
            let (exterior, holes) = rings.split_first()?;
            Some(Polygon {
                exterior: exterior.clone(),
                holes: holes.to_vec(),
            })
        })
        .collect();
    let mut layer = Layer::with_extent("p", extent, buffer).unwrap();
    let written = layer.push_polygons(None, &polygons, []);
    assert_eq!(written, layer.len() == 1);
    let mut geoms = tile_geometries(&encode_tile(&[layer]).unwrap(), extent, 3);
    assert_eq!(geoms.len(), usize::from(written));
    geoms.pop().unwrap_or_default()
}

/// Signed `2 * area` (exact), `> 0` for CW rings in Y-down tile space.
fn shoelace_2x_i128(ring: &[[i32; 2]]) -> i128 {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            i128::from(a[0]) * i128::from(b[1]) - i128::from(b[0]) * i128::from(a[1])
        })
        .sum()
}

fn unzigzag(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

/// Decode a command stream into `(command, points)` paths, checking structural invariants and
/// that the wrapping `i32` cursor never diverges from a widened `i64` cursor.
fn decode(geom: &[u32], polygon: bool, (lo, hi): (i64, i64)) -> Vec<Vec<[i32; 2]>> {
    let mut paths: Vec<Vec<[i32; 2]>> = Vec::new();
    let (mut cx, mut cy) = (0i64, 0i64);
    let (mut wx, mut wy) = (0i32, 0i32);
    let mut i = 0;
    let mut expect_close = false;
    while i < geom.len() {
        let (cmd, count) = (geom[i] & 7, (geom[i] >> 3) as usize);
        i += 1;
        match cmd {
            1 => {
                assert!(!expect_close, "MoveTo before ClosePath");
                assert_eq!(count, 1);
                paths.push(Vec::new());
            }
            2 => {
                assert!(count > usize::from(polygon), "LineTo count {count}");
                assert_eq!(
                    paths.last().map(Vec::len),
                    Some(1),
                    "LineTo must follow MoveTo"
                );
                expect_close = polygon;
            }
            7 => {
                assert!(
                    polygon && expect_close && count == 1,
                    "unexpected ClosePath"
                );
                expect_close = false;
                continue;
            }
            other => panic!("unknown command {other}"),
        }
        for _ in 0..count {
            let (dx, dy) = (unzigzag(geom[i]), unzigzag(geom[i + 1]));
            i += 2;
            if cmd == 2 {
                assert!(dx != 0 || dy != 0, "LineTo(0, 0)");
            }
            cx += i64::from(dx);
            cy += i64::from(dy);
            wx = wx.wrapping_add(dx);
            wy = wy.wrapping_add(dy);
            assert!(
                (lo..=hi).contains(&cx) && (lo..=hi).contains(&cy),
                "({cx},{cy}) escapes [{lo},{hi}]"
            );
            assert_eq!(
                (i64::from(wx), i64::from(wy)),
                (cx, cy),
                "delta overflowed i32"
            );
            paths.last_mut().unwrap().push([wx, wy]);
        }
    }
    assert!(!expect_close, "unterminated polygon ring");
    paths
}

/// Group decoded rings into `[exterior, holes...]` polygons, checking winding.
fn group(rings: Vec<Vec<[i32; 2]>>) -> Vec<Vec<Vec<[i32; 2]>>> {
    let mut polys: Vec<Vec<Vec<[i32; 2]>>> = Vec::new();
    for ring in rings {
        assert!(ring.len() >= 3);
        let area = shoelace_2x_i128(&ring);
        assert!(area != 0, "degenerate ring emitted");
        if area > 0 {
            polys.push(vec![ring]);
        } else {
            polys
                .last_mut()
                .expect("hole before any exterior")
                .push(ring);
        }
    }
    polys
}

fn to_f64_polys(polys: &[Vec<Vec<[i32; 2]>>]) -> Vec<Vec<Vec<[f64; 2]>>> {
    polys
        .iter()
        .map(|p| {
            p.iter()
                .map(|r| {
                    let mut ring: Vec<[f64; 2]> = r.iter().map(|q| q.map(f64::from)).collect();
                    ring.push(ring[0]);
                    ring
                })
                .collect()
        })
        .collect()
}

fn canonical(polys: &[Vec<Vec<[i32; 2]>>]) -> Vec<Vec<Vec<[i32; 2]>>> {
    let rotate = |r: &Vec<[i32; 2]>| {
        let k = (0..r.len()).min_by_key(|&k| r[k]).unwrap();
        let mut out = r[k..].to_vec();
        out.extend_from_slice(&r[..k]);
        out
    };
    let mut out: Vec<Vec<Vec<[i32; 2]>>> = polys
        .iter()
        .map(|p| {
            let mut holes: Vec<_> = p[1..].iter().map(rotate).collect();
            holes.sort();
            let mut poly = vec![rotate(&p[0])];
            poly.extend(holes);
            poly
        })
        .collect();
    out.sort();
    out
}

fuzz_target!(|input: Input| {
    let extent = match input.extent {
        Extent::Default => 4096,
        Extent::Max => LIMIT,
        Extent::Any(e) => e,
    };
    let buffer = match input.buffer {
        Buffer::Default => 64,
        Buffer::Zero => 0,
        Buffer::Max => LIMIT.saturating_sub(extent),
        Buffer::Any(b) => b,
    };
    let valid_extent = extent > 0 && u64::from(extent) + u64::from(buffer) <= u64::from(LIMIT);
    match Layer::with_extent("x", extent, buffer) {
        Ok(layer) => {
            assert!(valid_extent);
            assert_eq!((layer.extent(), layer.buffer()), (extent, buffer));
        }
        Err(err) => {
            assert!(!valid_extent);
            assert_eq!(err, MvtError::InvalidExtent { extent, buffer });
            return;
        }
    }
    let win = window(extent, buffer);
    // Arbitrary lines: structural invariants only.
    let lines: Vec<Vec<[f64; 2]>> = input
        .lines
        .iter()
        .take(16)
        .map(|l| l.iter().take(64).map(|c| c.to_f64()).collect())
        .collect();
    let line_geom = encode_lines(&lines, extent, buffer);
    let _ = decode(&line_geom, false, win);

    // Canonical integer lines inside the window round-trip exactly.
    let (lo, hi) = win;
    let canon: Vec<Vec<[i32; 2]>> = input
        .lines
        .iter()
        .take(16)
        .map(|l| {
            let mut pts: Vec<[i32; 2]> = Vec::new();
            for c in l.iter().take(64) {
                let p = c.to_i32().map(|v| i64::from(v).clamp(lo, hi) as i32);
                if pts.last() != Some(&p) && (pts.len() < 2 || pts[pts.len() - 2] != p) {
                    pts.push(p);
                }
            }
            pts
        })
        .filter(|l| l.len() >= 2)
        .collect();
    let as_f64: Vec<Vec<[f64; 2]>> = canon
        .iter()
        .map(|l| l.iter().map(|p| p.map(f64::from)).collect())
        .collect();
    let decoded = decode(&encode_lines(&as_f64, extent, buffer), false, win);
    assert_eq!(decoded, canon, "line round-trip mismatch");

    // Valid polygons: exact round-trip inside the window, fixed point when clipped.
    let v = &input.valid;
    let w = usize::from(v.width % 12) + 1;
    let h = (v.classes.len().min(144) / w).max(1);
    let values: Vec<f64> = (0..w * h)
        .map(|i| v.classes.get(i).map_or(0.0, |&c| f64::from(c % 4)))
        .collect();
    let grid = CellGrid::new([0.0, 0.0, w as f64, h as f64], w, h, values).unwrap();
    let classes = grid.polygonize_with_limits(Limits::UNLIMITED).unwrap();
    let [ox, oy] = v.offset.to_i32().map(i64::from);
    let (sx, sy) = (v.scale_x.factor(), v.scale_y.factor());
    // Corner `(c, r)` sits at world `(c, h - r)`; map back to Y-down corner indices first.
    let map = |p: [f64; 2]| [ox + p[0] as i64 * sx, oy + (h as f64 - p[1]) as i64 * sy];
    for class in &classes {
        let mapped: Vec<Vec<Vec<[i64; 2]>>> = class
            .polygons
            .iter()
            .map(|poly| {
                std::iter::once(&poly.exterior)
                    .chain(&poly.holes)
                    .map(|r| r.iter().map(|&p| map(p)).collect())
                    .collect()
            })
            .collect();
        let as_f64: Vec<Vec<Vec<[f64; 2]>>> = mapped
            .iter()
            .map(|poly| {
                poly.iter()
                    .map(|r| r.iter().map(|p| p.map(|c| c as f64)).collect())
                    .collect()
            })
            .collect();
        let first = group(decode(&encode_polygons(&as_f64, extent, buffer), true, win));
        let in_window = mapped
            .iter()
            .flatten()
            .flatten()
            .all(|p| p.iter().all(|c| (lo..=hi).contains(c)));
        if in_window {
            let expected: Vec<Vec<Vec<[i32; 2]>>> = mapped
                .iter()
                .map(|poly| {
                    poly.iter()
                        .map(|r| {
                            // `polygonize` emits RFC 7946 (CCW ext / CW hole in Y-up); flipping Y
                            // produces CCW ext / CW hole in Y-down, which MVT reverses to CW / CCW.
                            let mut ring: Vec<[i32; 2]> = r[..r.len() - 1]
                                .iter()
                                .map(|p| p.map(|c| c as i32))
                                .collect();
                            ring.reverse();
                            ring
                        })
                        .collect()
                })
                .collect();
            assert_eq!(
                canonical(&first),
                canonical(&expected),
                "valid polygon round-trip"
            );
        }
        let again = group(decode(
            &encode_polygons(&to_f64_polys(&first), extent, buffer),
            true,
            win,
        ));
        assert_eq!(
            canonical(&again),
            canonical(&first),
            "clipped polygons not a fixed point"
        );
    }

    // Arbitrary (possibly invalid) polygons: winding, window, and delta invariants.
    let polys: Vec<Vec<Vec<[f64; 2]>>> = input
        .polygons
        .iter()
        .take(8)
        .map(|p| {
            p.iter()
                .take(4)
                .map(|r| r.iter().take(32).map(|c| c.to_f64()).collect())
                .collect()
        })
        .collect();
    let _ = group(decode(&encode_polygons(&polys, extent, buffer), true, win));

    // Whole-tile path with properties (including Float and signed integers) must not panic.
    let mut layer = Layer::with_extent("fuzz", extent, buffer).unwrap();
    layer.push_lines(
        Some(1),
        &lines,
        [("k", Value::Double(f64::NAN)), ("f", Value::from(1.25_f32))],
    );
    let polys: Vec<Polygon> = polys
        .into_iter()
        .filter_map(|mut rings| {
            if rings.is_empty() {
                return None;
            }
            let exterior = rings.remove(0);
            Some(Polygon {
                exterior,
                holes: rings,
            })
        })
        .collect();
    layer.push_polygons(
        None,
        &polys,
        [("k", Value::from(i64::MIN)), ("k", Value::from("x"))],
    );
    let _ = encode_tile(&[layer]).unwrap();
});
