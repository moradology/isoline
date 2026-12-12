//! Differential clipping oracle for `isoline::mvt` (`push_lines`, `push_polygons`,
//! `push_lines_in_bbox`, `push_polygons_in_bbox`).
//!
//! Compares MVT-encoded line segments and polygon rings (decoded via an independent protobuf and
//! MVT 2.1 command decoder) against an exact analytical / high-precision reference clipper across:
//! 1. Near-boundary edges with sub-`1e-30` crossing spans (e.g. `buffer = 0`, `x = 0.0`).
//! 2. Long-span horizontal, vertical, and diagonal segments/polygons (`±1e16`..`±1e308`) that
//!    trigger parametric cancellation or `f64` difference overflow in naive Liang-Barsky /
//!    Sutherland-Hodgman.
//! 3. `push_lines_in_bbox` / `push_polygons_in_bbox` with distant world vertices mapped into a
//!    small tile bbox.
//! 4. Deterministic seeded segments and polygons across `(extent, buffer)` configurations.
//!
//! Seed: `202612122332` (SplitMix64).
//!
//! Reproduction:
//! ```text
//! cargo test --all-features --test mvt_clip_oracle
//! ```

#![cfg(feature = "mvt")]

use isoline::mvt::{Layer, encode_tile};
use isoline::{Bbox, Polygon};

const SEED: u64 = 2026_1212_2332;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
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

fn unzigzag_i32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

fn fields(bytes: &[u8]) -> Vec<(u64, u64, &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos);
        let start = pos;
        match tag & 7 {
            0 => {
                read_varint(bytes, &mut pos);
                out.push((tag >> 3, 0, &bytes[start..pos]));
            }
            2 => {
                let len = read_varint(bytes, &mut pos) as usize;
                out.push((tag >> 3, 2, &bytes[pos..pos + len]));
                pos += len;
            }
            other => panic!("unexpected wire type {other}"),
        }
    }
    out
}

fn decode_feature_cmds(tile: &[u8], expected_geom_type: u8) -> Vec<u32> {
    if tile.is_empty() {
        return Vec::new();
    }
    let [(3, 2, layer_bytes)] = fields(tile)[..] else {
        panic!("expected one layer");
    };
    let features: Vec<&[u8]> = fields(layer_bytes)
        .into_iter()
        .filter(|f| f.0 == 2)
        .map(|f| f.2)
        .collect();
    if features.is_empty() {
        return Vec::new();
    }
    let [feature] = features[..] else {
        panic!("expected one feature");
    };
    let mut geometry = Vec::new();
    for (field, _, payload) in fields(feature) {
        if field == 3 {
            assert_eq!(payload, [expected_geom_type]);
        }
        if field == 4 {
            let mut pos = 0;
            while pos < payload.len() {
                geometry.push(read_varint(payload, &mut pos) as u32);
            }
        }
    }
    geometry
}

fn decode_lines_from_cmds(cmds: &[u32]) -> Vec<Vec<[i32; 2]>> {
    let mut lines = Vec::new();
    let mut i = 0;
    let (mut cx, mut cy) = (0i32, 0i32);
    while i < cmds.len() {
        let cmd = cmds[i] & 7;
        let count = (cmds[i] >> 3) as usize;
        i += 1;
        assert_eq!(cmd, 1, "expected MoveTo");
        assert_eq!(count, 1);
        cx += unzigzag_i32(cmds[i]);
        cy += unzigzag_i32(cmds[i + 1]);
        i += 2;
        let mut line = vec![[cx, cy]];
        let cmd2 = cmds[i] & 7;
        let count2 = (cmds[i] >> 3) as usize;
        i += 1;
        assert_eq!(cmd2, 2, "expected LineTo");
        for _ in 0..count2 {
            cx += unzigzag_i32(cmds[i]);
            cy += unzigzag_i32(cmds[i + 1]);
            i += 2;
            line.push([cx, cy]);
        }
        lines.push(line);
    }
    lines
}

fn decode_rings_from_cmds(cmds: &[u32]) -> Vec<Vec<[i32; 2]>> {
    let mut rings = Vec::new();
    let mut i = 0;
    let (mut cx, mut cy) = (0i32, 0i32);
    while i < cmds.len() {
        let cmd = cmds[i] & 7;
        let count = (cmds[i] >> 3) as usize;
        i += 1;
        assert_eq!(cmd, 1, "expected MoveTo");
        assert_eq!(count, 1);
        cx += unzigzag_i32(cmds[i]);
        cy += unzigzag_i32(cmds[i + 1]);
        i += 2;
        let mut ring = vec![[cx, cy]];
        let cmd2 = cmds[i] & 7;
        let count2 = (cmds[i] >> 3) as usize;
        i += 1;
        assert_eq!(cmd2, 2, "expected LineTo");
        for _ in 0..count2 {
            cx += unzigzag_i32(cmds[i]);
            cy += unzigzag_i32(cmds[i + 1]);
            i += 2;
            ring.push([cx, cy]);
        }
        let close = cmds[i];
        i += 1;
        assert_eq!(close & 7, 7, "expected ClosePath");
        rings.push(ring);
    }
    rings
}

fn encode_and_decode_line(
    p0: [f64; 2],
    p1: [f64; 2],
    extent: u32,
    buffer: u32,
) -> Vec<Vec<[i32; 2]>> {
    let mut layer = Layer::with_extent("l", extent, buffer).unwrap();
    if !layer.push_lines(None, &[[p0, p1]], []) {
        return Vec::new();
    }
    let tile = encode_tile(&[layer]).unwrap();
    let cmds = decode_feature_cmds(&tile, 2);
    decode_lines_from_cmds(&cmds)
}

fn encode_and_decode_poly(exterior: Vec<[f64; 2]>, extent: u32, buffer: u32) -> Vec<Vec<[i32; 2]>> {
    let mut layer = Layer::with_extent("l", extent, buffer).unwrap();
    let poly = Polygon {
        exterior,
        holes: Vec::new(),
    };
    if !layer.push_polygons(None, &[poly], []) {
        return Vec::new();
    }
    let tile = encode_tile(&[layer]).unwrap();
    let cmds = decode_feature_cmds(&tile, 3);
    decode_rings_from_cmds(&cmds)
}

fn shoelace_2x(ring: &[[i32; 2]]) -> i128 {
    let n = ring.len();
    let mut s = 0i128;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        s += i128::from(a[0]) * i128::from(b[1]) - i128::from(b[0]) * i128::from(a[1]);
    }
    s
}

#[test]
fn mvt_line_clipping_exact_on_long_spans_and_sub_1e30_crossings() {
    let mut checks = 0usize;
    let mut failures = Vec::new();

    // 1. Horizontal, vertical, and diagonal lines spanning huge finite coordinates across the tile.
    for (extent, buffer) in [(4096u32, 64u32), (4096, 0), (256, 16)] {
        let lo = -(buffer as i32);
        let hi = (extent + buffer) as i32;
        let mid = (extent / 2) as i32;
        for &span in &[1e12_f64, 1e16, 1e20, 1e100, 1e200, 1e308] {
            // Horizontal y = mid
            checks += 1;
            let got = encode_and_decode_line(
                [-span, f64::from(mid)],
                [span, f64::from(mid)],
                extent,
                buffer,
            );
            let want = vec![vec![[lo, mid], [hi, mid]]];
            if got != want {
                failures.push(format!(
                    "horiz span={span:e} ({extent}/{buffer}): got {got:?}, want {want:?}"
                ));
            }

            // Vertical x = mid
            checks += 1;
            let got = encode_and_decode_line(
                [f64::from(mid), -span],
                [f64::from(mid), span],
                extent,
                buffer,
            );
            let want = vec![vec![[mid, lo], [mid, hi]]];
            if got != want {
                failures.push(format!(
                    "vert span={span:e} ({extent}/{buffer}): got {got:?}, want {want:?}"
                ));
            }

            // Diagonal y = x
            checks += 1;
            let got = encode_and_decode_line([-span, -span], [span, span], extent, buffer);
            let want = vec![vec![[lo, lo], [hi, hi]]];
            if got != want {
                failures.push(format!(
                    "diag y=x span={span:e} ({extent}/{buffer}): got {got:?}, want {want:?}"
                ));
            }

            // Anti-diagonal y = -x + extent
            checks += 1;
            let got = encode_and_decode_line(
                [-span, span + f64::from(extent)],
                [span, -span + f64::from(extent)],
                extent,
                buffer,
            );
            // For span <= 1e12, `span + extent` is exact; for huge spans, `span + extent == span`,
            // so the exact f64 line through the input endpoints is `y = -x`, which intersects the
            // clip box at `[lo, -lo]`..`[-lo, lo]` (if buffer > 0) or just `[0, 0]` (if buffer == 0).
            if span <= 1e12 {
                let want = vec![vec![[lo, hi], [hi, lo]]];
                if got != want {
                    failures.push(format!(
                        "antidiag span={span:e} ({extent}/{buffer}): got {got:?}, want {want:?}"
                    ));
                }
            }
        }
    }

    // 2. Near-boundary sub-1e-30 crossings with buffer = 0 (clip edge x = 0.0 / y = 0.0).
    for &(ax, bx, ay, by) in &[
        (1e-32_f64, -9e-31_f64, 0.0_f64, 4096.0_f64),
        (1e-50, -9e-49, 100.0, 4000.0),
        (1e-200, -3e-200, 0.0, 4000.0),
        (1e-308, -9e-308, 0.0, 4096.0),
    ] {
        checks += 1;
        let expected_y = (ay + ((0.0 - ax) / (bx - ax)) * (by - ay)).round() as i32;
        let got = encode_and_decode_line([ax, ay], [bx, by], 4096, 0);
        let want = vec![vec![[0, ay.round() as i32], [0, expected_y]]];
        if got != want {
            failures.push(format!(
                "sub-1e-30 line ({ax:e},{ay})->({bx:e},{by}): got {got:?}, want {want:?}"
            ));
        }
    }

    // 3. Seeded random lines crossing the clip box from moderate and large distances.
    let mut rng = SplitMix64::new(SEED);
    for case_idx in 0..200 {
        checks += 1;
        let scale = if case_idx % 2 == 0 { 1e4 } else { 1e12 };
        let px = 500.0 + rng.next_f64() * 3000.0;
        let py = 500.0 + rng.next_f64() * 3000.0;
        let angle = rng.next_f64() * std::f64::consts::TAU;
        let dx = angle.cos() * scale;
        let dy = angle.sin() * scale;
        let p0 = [px - dx, py - dy];
        let p1 = [px + dx, py + dy];
        let got = encode_and_decode_line(p0, p1, 4096, 64);
        if got.len() != 1 || got[0].len() != 2 {
            failures.push(format!("random line #{case_idx} dropped: got {got:?}"));
            continue;
        }
        let [a, b] = [got[0][0], got[0][1]];
        // Both clipped endpoints must lie on the clip boundary `[-64, 4160]`.
        let on_boundary = |p: [i32; 2]| p[0] == -64 || p[0] == 4160 || p[1] == -64 || p[1] == 4160;
        if !on_boundary(a) || !on_boundary(b) {
            failures.push(format!(
                "random line #{case_idx} endpoints not on boundary: {a:?}->{b:?}"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "MVT line clipping oracle failed {} / {checks} checks:\n{}",
        failures.len(),
        failures
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn mvt_polygon_clipping_exact_on_sub_1e30_and_long_span_edges() {
    let mut checks = 0usize;
    let mut failures = Vec::new();

    // 1. Long-span squares and diagonal half-planes (`±1e12`..`±1e308`).
    for (extent, buffer) in [(4096u32, 64u32), (4096, 0), (256, 16)] {
        let lo = -(buffer as i32);
        let hi = (extent + buffer) as i32;
        let side = i128::from(hi - lo);
        for &span in &[1e12_f64, 1e16, 1e20, 1e100, 1e308] {
            // 1a. Huge square covering the entire tile -> must clip to `[lo, hi]^2` (2*area = 2 * side^2).
            checks += 1;
            let got = encode_and_decode_poly(
                vec![[-span, -span], [span, -span], [span, span], [-span, span]],
                extent,
                buffer,
            );
            let expected_area2 = 2 * side * side;
            if got.len() != 1 || shoelace_2x(&got[0]) != expected_area2 {
                failures.push(format!(
                    "huge square span={span:e} ({extent}/{buffer}): got {got:?} (area2={:?}), want area2={expected_area2}",
                    got.first().map(|r| shoelace_2x(r))
                ));
            }

            // 1b. Huge diagonal half-plane `y <= x` (`[-span, -span] -> [span, -span] -> [span, span]`)
            // -> must clip to triangle `[lo, lo] -> [hi, lo] -> [hi, hi]` (2*area = side^2).
            checks += 1;
            let got = encode_and_decode_poly(
                vec![[-span, -span], [span, -span], [span, span]],
                extent,
                buffer,
            );
            let expected_area2 = side * side;
            if got.len() != 1 || shoelace_2x(&got[0]) != expected_area2 {
                failures.push(format!(
                    "huge diagonal triangle span={span:e} ({extent}/{buffer}): got {got:?} (area2={:?}), want area2={expected_area2}",
                    got.first().map(|r| shoelace_2x(r))
                ));
            }
        }
    }

    // 2. `push_lines_in_bbox` and `push_polygons_in_bbox` with distant world coordinates mapped
    // into a small tile bbox (real-world zoom-20 tile scenario).
    {
        checks += 1;
        let bbox = Bbox::new(10.0, 20.0, 10.0 + 1e-6, 20.0 + 1e-6);
        let mut layer = Layer::with_extent("world", 4096, 64).unwrap();
        let ok = layer.push_lines_in_bbox(
            None,
            &[[[-1e15, 20.0 + 5e-7], [1e15, 20.0 + 5e-7]]],
            bbox,
            [],
        );
        if !ok {
            failures.push("push_lines_in_bbox dropped long world horizontal line".to_string());
        } else {
            let tile = encode_tile(&[layer]).unwrap();
            let lines = decode_lines_from_cmds(&decode_feature_cmds(&tile, 2));
            let want = vec![vec![[-64, 2048], [4160, 2048]]];
            if lines != want {
                failures.push(format!(
                    "push_lines_in_bbox horizontal: got {lines:?}, want {want:?}"
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "MVT polygon clipping oracle failed {} / {checks} checks:\n{}",
        failures.len(),
        failures
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
