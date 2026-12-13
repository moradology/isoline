//! Backfilled oracle repros for open `isoline` issues (#34, #35, #36, #44, #45).
//!
//! Each test is `#[ignore = "tracks #<N>: ..."]` so default `cargo test` passes while
//! `cargo test --test issue_backfill_oracle -- --ignored` proves each bug reproduces on `main`.

use isoline::{CellGrid, GridError, Limits, NodeGrid};

#[cfg(feature = "mvt")]
mod mvt_helpers {
    use isoline::Polygon;
    use isoline::mvt::{Layer, encode_tile};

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

    fn zigzag(v: u32) -> i64 {
        i64::from((v >> 1) as i32 ^ -((v & 1) as i32))
    }

    pub fn decode_single_feature_geometry(layer: Layer) -> Vec<u32> {
        let tile = encode_tile(&[layer]).unwrap();
        let [(3, 2, layer_bytes)] = fields(&tile)[..] else {
            panic!("tile must hold exactly one layer");
        };
        let features: Vec<&[u8]> = fields(layer_bytes)
            .into_iter()
            .filter(|f| f.0 == 2)
            .map(|f| f.2)
            .collect();
        let [feature] = features[..] else {
            panic!("layer must hold exactly one feature");
        };
        let mut geometry = Vec::new();
        for (field, _, payload) in fields(feature) {
            if field == 4 {
                let mut p = 0;
                while p < payload.len() {
                    geometry.push(read_varint(payload, &mut p) as u32);
                }
            }
        }
        geometry
    }

    pub fn decode_polygon_rings(cmds: &[u32]) -> Vec<Vec<[i64; 2]>> {
        let mut rings = Vec::new();
        let mut cur = Vec::new();
        let mut x = 0i64;
        let mut y = 0i64;
        let mut i = 0;
        while i < cmds.len() {
            let id = cmds[i] & 7;
            let count = (cmds[i] >> 3) as usize;
            i += 1;
            match id {
                1 => {
                    assert_eq!(count, 1);
                    x += zigzag(cmds[i]);
                    y += zigzag(cmds[i + 1]);
                    i += 2;
                    cur = vec![[x, y]];
                }
                2 => {
                    for _ in 0..count {
                        x += zigzag(cmds[i]);
                        y += zigzag(cmds[i + 1]);
                        i += 2;
                        cur.push([x, y]);
                    }
                }
                7 => {
                    assert_eq!(count, 1);
                    rings.push(std::mem::take(&mut cur));
                }
                other => panic!("unexpected MVT command id {other}"),
            }
        }
        rings
    }

    pub fn decode_lines(cmds: &[u32]) -> Vec<Vec<[i64; 2]>> {
        let mut lines = Vec::new();
        let mut cur: Vec<[i64; 2]> = Vec::new();
        let mut x = 0i64;
        let mut y = 0i64;
        let mut i = 0;
        while i < cmds.len() {
            let id = cmds[i] & 7;
            let count = (cmds[i] >> 3) as usize;
            i += 1;
            match id {
                1 => {
                    assert_eq!(count, 1);
                    if !cur.is_empty() {
                        lines.push(std::mem::take(&mut cur));
                    }
                    x += zigzag(cmds[i]);
                    y += zigzag(cmds[i + 1]);
                    i += 2;
                    cur.push([x, y]);
                }
                2 => {
                    for _ in 0..count {
                        x += zigzag(cmds[i]);
                        y += zigzag(cmds[i + 1]);
                        i += 2;
                        cur.push([x, y]);
                    }
                }
                other => panic!("unexpected MVT line command id {other}"),
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
        lines
    }

    fn orient(a: [i64; 2], b: [i64; 2], c: [i64; 2]) -> i128 {
        i128::from(b[0] - a[0]) * i128::from(c[1] - a[1])
            - i128::from(b[1] - a[1]) * i128::from(c[0] - a[0])
    }

    fn proper_intersect(a: [i64; 2], b: [i64; 2], c: [i64; 2], d: [i64; 2]) -> bool {
        let o1 = orient(a, b, c).signum();
        let o2 = orient(a, b, d).signum();
        let o3 = orient(c, d, a).signum();
        let o4 = orient(c, d, b).signum();
        o1 != 0 && o2 != 0 && o3 != 0 && o4 != 0 && o1 != o2 && o3 != o4
    }

    pub fn ring_has_self_intersection(ring: &[[i64; 2]]) -> bool {
        let n = ring.len();
        if n < 4 {
            return false;
        }
        for i in 0..n {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            for j in (i + 2)..n {
                if i == 0 && j + 1 == n {
                    continue;
                }
                let c = ring[j];
                let d = ring[(j + 1) % n];
                if proper_intersect(a, b, c, d) {
                    return true;
                }
            }
        }
        false
    }

    pub fn push_single_poly(exterior: Vec<[f64; 2]>) -> Option<Vec<Vec<[i64; 2]>>> {
        let mut layer = Layer::new("oracle").unwrap();
        let poly = Polygon {
            exterior,
            holes: Vec::new(),
        };
        if !layer.push_polygons(None, &[poly], []) {
            return None;
        }
        let cmds = decode_single_feature_geometry(layer);
        Some(decode_polygon_rings(&cmds))
    }
}

#[cfg(feature = "mvt")]
#[test]
#[ignore = "tracks #34: integer quantization can turn valid polygons into self-intersecting MVT 2.1 rings"]
fn issue_34_mvt_quantization_must_not_emit_self_intersecting_ring() {
    let exterior = vec![
        [1.0, 1.0],
        [11.0, 5.0],
        [11.0, 11.0],
        [4.0, 2.3],
        [1.0, 11.0],
        [1.0, 1.0],
    ];
    if let Some(rings) = mvt_helpers::push_single_poly(exterior) {
        for ring in &rings {
            assert!(
                !mvt_helpers::ring_has_self_intersection(ring),
                "emitted self-intersecting MVT ring: {ring:?}"
            );
        }
    }
}

#[cfg(feature = "mvt")]
#[test]
#[ignore = "tracks #35: AxisMap overflows finite world coordinates to Inf before clipping"]
fn issue_35_mvt_in_bbox_must_clip_huge_finite_world_coords_without_overflow() {
    use isoline::mvt::Layer;

    let bbox = [0.0, 0.0, 1.0, 1.0];
    let mut layer = Layer::with_extent("oracle", 4096, 0).unwrap();
    let written = layer.push_lines_in_bbox(None, &[vec![[-1e308, 0.5], [1e308, 0.5]]], bbox, []);
    assert!(
        written,
        "finite world-space line crossing tile bbox should be clipped and written, not dropped via Inf overflow"
    );
}

#[test]
#[ignore = "tracks #36: resolvable step check accepts coincident cell boundaries and emits zero-area polygons"]
fn issue_36_grid_must_reject_unresolvable_step_producing_coincident_boundaries() {
    let e = f64::EPSILON;
    let res = CellGrid::new([1.0, 0.0, 1.0 + 2.0 * e, 1.0], 3, 1, &[1.0, 2.0, 3.0]);
    assert!(
        matches!(res, Err(GridError::InvalidCellSize { .. })),
        "expected GridError::InvalidCellSize for coincident reconstructed X boundaries, got {res:?}"
    );
}

#[test]
#[ignore = "tracks #44: grid-space area_noise bound scales as n * L^2 and discards valid long thin isobands"]
fn issue_44_isobands_must_not_discard_valid_long_thin_band() {
    let w = 32769;
    let mut values = vec![0.0; w];
    values.extend(vec![1.0; w]);
    let grid = NodeGrid::vertices([0.0, 0.0, 32768.0, 1.0], w, 2, values).unwrap();
    let bands = grid
        .isobands_with_limits(&[0.5, 0.5 + 2f64.powi(-20)], Limits::UNLIMITED)
        .unwrap();
    assert!(
        !bands.is_empty() && bands.iter().any(|b| !b.polygons.is_empty()),
        "valid long thin isoband with exact area 0.03125 should not be discarded by O(n*L^2) area_noise"
    );
}

#[cfg(feature = "mvt")]
#[test]
#[ignore = "tracks #45: line clipping joins exit and re-entry segments across quantization boundary"]
fn issue_45_mvt_line_clipping_must_not_join_exit_and_reentry_across_quantization_boundary() {
    use isoline::mvt::Layer;

    let mut layer = Layer::with_extent("oracle", 8, 0).unwrap();
    let eps = 2f64.powi(-31);
    let line = vec![[1.0, 1.5 - eps], [-1.0, 1.5], [1.0, 1.5 + eps]];
    assert!(layer.push_lines(None, &[line], []));
    let cmds = mvt_helpers::decode_single_feature_geometry(layer);
    let lines = mvt_helpers::decode_lines(&cmds);
    assert_eq!(
        lines.len(),
        2,
        "exit at (0,1) and re-entry at (0,2) must stay two disconnected polylines, got {lines:?}"
    );
}
