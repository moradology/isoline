//! Empirical Oracle #4: Polygonize & MVT clipping topology oracle.
//!
//! Verifies that:
//! 1. Clipping a concave U-polygon whose connecting bar lies outside the clip box splits into
//!    two disjoint, positive-area CW exterior rings (not one degenerate self-touching ring
//!    retracing the clip edge).
//! 2. Round-tripping an 8x8 categorical grid with holes, nested islands, border shapes, and
//!    nodata through `CellGrid::polygonize` -> `mvt::Layer::push_polygons` -> `encode_tile`
//!    -> independent protobuf and command decoding -> independent point-in-ring
//!    rasterization recovers the exact class and multiplicity 1 at every cell center.

#![cfg(feature = "mvt")]
use isoline::mvt::{Layer, encode_tile};
use isoline::{CellGrid, Limits, NodeGrid, Polygon};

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

/// Iterate `(field, wire_type, payload)` of a protobuf message (varint and length-delimited
/// fields only, which is all MVT tiles without doubles contain).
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

/// Encode `[exterior, holes...]` polygons as one feature of an `extent` / `buffer` layer and
/// return that feature's raw geometry command stream (empty if nothing survived clipping).
fn encode_polys(polys: &[Vec<Vec<[f64; 2]>>], extent: u32, buffer: u32) -> Vec<u32> {
    let polys: Vec<Polygon> = polys
        .iter()
        .map(|rings| Polygon {
            exterior: rings[0].clone(),
            holes: rings[1..].to_vec(),
        })
        .collect();
    let mut layer = Layer::with_extent("oracle", extent, buffer).unwrap();
    if !layer.push_polygons(None, &polys, []) {
        return Vec::new();
    }
    single_feature_geometry(layer)
}

/// Encode a layer holding exactly one polygon feature and return that feature's raw geometry
/// command stream.
fn single_feature_geometry(layer: Layer) -> Vec<u32> {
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
        if field == 3 {
            assert_eq!(payload, [3], "feature type must be POLYGON");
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

/// Signed `2 * area` (shoelace), `> 0` for CW rings in Y-down tile space.
fn shoelace_2x_i64(ring: &[[i32; 2]]) -> i64 {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            i64::from(a[0]) * i64::from(b[1]) - i64::from(b[0]) * i64::from(a[1])
        })
        .sum()
}

fn unzigzag(n: u32) -> i32 {
    ((n >> 1) as i32) ^ -((n & 1) as i32)
}

/// Independent MVT 2.1 Polygon command decoder returning open rings (no repeated closing
/// vertex), one per `ClosePath`.
fn decode_mvt_polygon_rings(cmds: &[u32]) -> Vec<Vec<[i32; 2]>> {
    let mut rings = Vec::new();
    let mut cur: Vec<[i32; 2]> = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0usize;
    while i < cmds.len() {
        let cmd_int = cmds[i];
        let id = cmd_int & 0x7;
        let count = (cmd_int >> 3) as usize;
        i += 1;
        match id {
            1 => {
                // MoveTo
                assert_eq!(count, 1, "Polygon MoveTo must have count=1");
                assert!(cur.is_empty(), "unclosed ring before MoveTo");
                cx += unzigzag(cmds[i]);
                cy += unzigzag(cmds[i + 1]);
                i += 2;
                cur.push([cx, cy]);
            }
            2 => {
                // LineTo
                for _ in 0..count {
                    let dx = unzigzag(cmds[i]);
                    let dy = unzigzag(cmds[i + 1]);
                    i += 2;
                    assert!(dx != 0 || dy != 0, "zero-length LineTo forbidden in MVT");
                    cx += dx;
                    cy += dy;
                    cur.push([cx, cy]);
                }
            }
            7 => {
                // ClosePath
                assert_eq!(count, 1, "ClosePath must have count=1");
                assert!(
                    cur.len() >= 3,
                    "ring must have >= 3 vertices before ClosePath"
                );
                rings.push(std::mem::take(&mut cur));
            }
            other => panic!("unexpected MVT command id {other}"),
        }
    }
    assert!(
        cur.is_empty(),
        "dangling unclosed ring at end of MVT commands"
    );
    rings
}

fn ring_bbox(ring: &[[i32; 2]]) -> ([i32; 2], [i32; 2]) {
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for &[x, y] in ring {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    ([min_x, min_y], [max_x, max_y])
}

/// Independent ray-casting point-in-ring test (for half-integer cell centers, no vertex hits).
fn point_in_ring(px: f64, py: f64, ring: &[[i32; 2]]) -> bool {
    let n = ring.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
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

#[test]
fn mvt_clipping_concave_u_polygon_splits_into_two_disjoint_exteriors() {
    // U-shaped polygon whose connecting bar lies in y in [-2, -1], outside clip box [0,8]x[0,8].
    // GEOS intersection with [0,8]x[0,8] is MultiPolygon of two 2x6 rectangles (area 12 each):
    //   rect 1: [1, 0]..[3, 6]
    //   rect 2: [5, 0]..[7, 6]
    let u_ring = vec![
        [1.0, -2.0],
        [7.0, -2.0],
        [7.0, 6.0],
        [5.0, 6.0],
        [5.0, -1.0],
        [3.0, -1.0],
        [3.0, 6.0],
        [1.0, 6.0],
        [1.0, -2.0],
    ];
    let cmds = encode_polys(&[vec![u_ring]], 8, 0);
    let rings = decode_mvt_polygon_rings(&cmds);

    assert_eq!(
        rings.len(),
        2,
        "clipped U-polygon must emit 2 disjoint exterior rings (not 1 ring retracing clip edge), got {rings:?}"
    );

    let mut bboxes: Vec<([i32; 2], [i32; 2])> = Vec::new();
    for ring in &rings {
        let area2 = shoelace_2x_i64(ring);
        assert_eq!(
            area2, 24,
            "each clipped U-arm must be CW (area2=+24, area=12), got area2={area2} ring={ring:?}"
        );
        bboxes.push(ring_bbox(ring));
    }
    bboxes.sort();
    assert_eq!(
        bboxes,
        vec![([1, 0], [3, 6]), ([5, 0], [7, 6])],
        "clipped U-arm bboxes must match GEOS exact intersection"
    );
}

#[test]
fn mvt_clipping_point_contact_pinch_and_boundary_touching_hole_rotation_invariance() {
    // 1. Point-contact pinch: vertex `(4,0)` lands strictly inside clip boundary edge `(1,0)->(7,0)`.
    let pinch = vec![
        [1.0, -2.0],
        [7.0, -2.0],
        [7.0, 6.0],
        [6.0, 6.0],
        [4.0, 0.0],
        [2.0, 6.0],
        [1.0, 6.0],
        [1.0, -2.0],
    ];
    let pinch_cmds = encode_polys(&[vec![pinch]], 8, 0);
    let pinch_rings = decode_mvt_polygon_rings(&pinch_cmds);
    assert_eq!(
        pinch_rings.len(),
        2,
        "point-contact pinch along y=0 must split into 2 disjoint CW lobes, got {pinch_rings:?}"
    );
    for r in &pinch_rings {
        assert!(
            shoelace_2x_i64(r) > 0,
            "each pinched lobe must be CW: {r:?}"
        );
    }

    // 2. Widened U with a hole whose first vertex quantizes onto the bottom edge midpoint `(5, 10)`:
    // emitting the hole must NOT depend on which vertex starts the hole ring!
    let wide_u = vec![
        [1.0, -2.0],
        [15.0, -2.0],
        [15.0, 10.0],
        [11.0, 10.0],
        [11.0, -1.0],
        [9.0, -1.0],
        [9.0, 10.0],
        [1.0, 10.0],
        [1.0, -2.0],
    ];
    let hole_v0 = vec![[5.0, 9.8], [6.0, 7.0], [4.0, 7.0], [5.0, 9.8]];
    let hole_v1 = vec![[6.0, 7.0], [4.0, 7.0], [5.0, 9.8], [6.0, 7.0]];

    let rings_v0 = decode_mvt_polygon_rings(&encode_polys(&[vec![wide_u.clone(), hole_v0]], 16, 0));
    let rings_v1 = decode_mvt_polygon_rings(&encode_polys(&[vec![wide_u, hole_v1]], 16, 0));

    let hole_count = |rs: &[Vec<[i32; 2]>]| rs.iter().filter(|r| shoelace_2x_i64(r) < 0).count();
    assert_eq!(
        hole_count(&rings_v0),
        1,
        "hole starting on quantized edge midpoint must be preserved: {rings_v0:?}"
    );
    assert_eq!(
        hole_count(&rings_v1),
        1,
        "rotated hole must also be preserved: {rings_v1:?}"
    );
}

#[test]
fn polygonize_to_mvt_roundtrip_recovers_exact_cells_holes_and_nested_islands() {
    // 8x8 categorical grid:
    // - Class 1: outer ring [1..7, 1..7] with a 3x3 hole [2..5, 2..5]
    // - Class 2: nested island at (3,3) inside class 1's hole (surrounded by NaN moat)
    // - Class 3: L-shape touching the top-left border
    // - NaN: background and moat around island
    let n = f64::NAN;
    #[rustfmt::skip]
    let grid_vals: Vec<f64> = vec![
        3.0, 3.0,   n,   n,   n,   n,   n,   n,
        3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,   n,
          n, 1.0,   n,   n,   n, 1.0, 1.0,   n,
          n, 1.0,   n, 2.0,   n, 1.0, 1.0,   n,
          n, 1.0,   n,   n,   n, 1.0, 1.0,   n,
          n, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,   n,
          n, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,   n,
          n,   n,   n,   n,   n,   n,   n,   n,
    ];
    let grid = CellGrid::new([0.0, 0.0, 8.0, 8.0], 8, 8, &grid_vals).unwrap();
    let classes = grid.polygonize_with_limits(Limits::UNLIMITED).unwrap();
    assert_eq!(classes.len(), 3, "expected 3 discrete classes (1, 2, 3)");

    // Map polygonized world coords [0..8] (north-up y=8..0) to MVT Y-down [0..8].
    let mut decoded_by_class: Vec<(i64, Vec<Vec<[i32; 2]>>)> = Vec::new();
    for cls in &classes {
        let tile_polys: Vec<Vec<Vec<[f64; 2]>>> = cls
            .polygons
            .iter()
            .map(|poly| {
                std::iter::once(&poly.exterior)
                    .chain(&poly.holes)
                    .map(|ring| ring.iter().map(|&[x, y]| [x, 8.0 - y]).collect())
                    .collect()
            })
            .collect();
        let cmds = encode_polys(&tile_polys, 8, 0);
        let rings = decode_mvt_polygon_rings(&cmds);
        assert!(!rings.is_empty(), "class {} produced empty MVT", cls.class);
        decoded_by_class.push((cls.class, rings));
    }

    // Verify class 1 has at least 1 CW exterior AND 1 CCW hole.
    let (_, cls1_rings) = decoded_by_class.iter().find(|(v, _)| *v == 1).unwrap();
    assert!(
        cls1_rings.iter().any(|r| shoelace_2x_i64(r) > 0)
            && cls1_rings.iter().any(|r| shoelace_2x_i64(r) < 0),
        "class 1 donut must have both CW exterior and CCW hole, got {cls1_rings:?}"
    );

    // Rasterize decoded MVT rings at every cell center (c + 0.5, r + 0.5) and verify exact
    // class identity and multiplicity == 1 (or 0 for NaN).
    for r in 0..8usize {
        for c in 0..8usize {
            let px = c as f64 + 0.5;
            let py = r as f64 + 0.5;
            let expected = if grid_vals[r * 8 + c].is_nan() {
                None
            } else {
                Some(grid_vals[r * 8 + c] as i64)
            };
            let mut hits: Vec<i64> = Vec::new();
            for (cls_val, rings) in &decoded_by_class {
                // MVT polygon coverage = (# enclosing CW exteriors) - (# enclosing CCW holes)
                let mut cov = 0i32;
                for ring in rings {
                    if point_in_ring(px, py, ring) {
                        if shoelace_2x_i64(ring) > 0 {
                            cov += 1;
                        } else {
                            cov -= 1;
                        }
                    }
                }
                assert!(
                    cov == 0 || cov == 1,
                    "cell ({r},{c}) class {cls_val} invalid multiplicity {cov}"
                );
                if cov == 1 {
                    hits.push(*cls_val);
                }
            }
            match expected {
                None => assert!(
                    hits.is_empty(),
                    "nodata cell ({r},{c}) should not be covered, got classes {hits:?}"
                ),
                Some(exp_cls) => assert_eq!(
                    hits,
                    vec![exp_cls],
                    "cell ({r},{c}) expected class {exp_cls}, got {hits:?}"
                ),
            }
        }
    }
}

#[test]
fn mvt_u_clip_handles_over_100k_vertex_ring_without_shredding() {
    // Build a U-shaped polygon whose bottom bar extends above y=0 (into y=-10) so clipping to
    // [0, 60_000] splits it into 2 arms, with >110k distinct integer vertices along the arms.
    let extent = 60_000u32;
    let mut ext = Vec::with_capacity(112_000);
    // Left arm outer edge going down (y = 0 -> 55_000) with 55_000 steps
    for y in 0..=55_000 {
        ext.push([1000.0 + (y % 2) as f64, y as f64]);
    }
    ext.push([10_000.0, 55_000.0]);
    // Left arm inner edge going up (y = 55_000 -> 1000) with 54_000 steps
    for y in (1000..=55_000).rev() {
        ext.push([10_000.0 - (y % 2) as f64, y as f64]);
    }
    // Bridge outside clip box (y = -10) over to right arm
    ext.push([10_000.0, -10.0]);
    ext.push([40_000.0, -10.0]);
    ext.push([40_000.0, 55_000.0]);
    ext.push([50_000.0, 55_000.0]);
    ext.push([50_000.0, -20.0]);
    ext.push([1000.0, -20.0]);

    let cmds = encode_polys(&[vec![ext]], extent, 0);
    let rings = decode_mvt_polygon_rings(&cmds);
    assert_eq!(
        rings.len(),
        2,
        "110k-vertex U-ring must split into exactly 2 clean exterior arms, got {} rings",
        rings.len()
    );
    for ring in &rings {
        assert!(shoelace_2x_i64(ring) > 0, "each arm must be CW exterior");
    }
}

#[test]
fn mvt_u_clip_preserves_hole_whose_first_vertex_snaps_onto_arm_edge() {
    // U-shape clipped at y=0 into left arm [1..=3, 0..=7] and right arm [5..=7, 0..=7].
    // The hole inside the left arm has its first vertex at x=2.8, which rounds to x=3, so the
    // quantized hole `[2..=3] x [3..=5]` shares the 1D edge `(3,3)-(3,5)` with the arm's right
    // vertical edge. A hole sharing an edge with its shell is not a valid OGC polygon (#70), so
    // the hole's area must be kept as a notch carved into the arm, not as a hole ring and not
    // silently dropped.
    let poly = vec![
        vec![
            [1.0, -2.0],
            [7.0, -2.0],
            [7.0, 7.0],
            [5.0, 7.0],
            [5.0, -1.0],
            [3.0, -1.0],
            [3.0, 7.0],
            [1.0, 7.0],
        ],
        vec![
            [2.8, 3.0], // rounds to (3, 3), right on the left arm's vertical edge x=3!
            [2.8, 5.0],
            [1.6, 5.0],
            [1.6, 3.0],
        ],
    ];
    let cmds = encode_polys(&[poly], 8, 0);
    let rings = decode_mvt_polygon_rings(&cmds);
    let exteriors: Vec<_> = rings.iter().filter(|r| shoelace_2x_i64(r) > 0).collect();
    let holes: Vec<_> = rings.iter().filter(|r| shoelace_2x_i64(r) < 0).collect();
    assert_eq!(
        exteriors.len(),
        2,
        "expected 2 split exterior arms, got {rings:?}"
    );
    assert!(
        holes.is_empty(),
        "edge-sharing hole must become a notch of its exterior, got {rings:?}"
    );
    let mut areas: Vec<i64> = exteriors.iter().map(|r| shoelace_2x_i64(r)).collect();
    areas.sort_unstable();
    assert_eq!(
        areas,
        [2 * (14 - 2), 2 * 14],
        "edge-snapped hole area must not be silently dropped, got {rings:?}"
    );
    assert!(
        exteriors
            .iter()
            .any(|r| r.contains(&[2, 3]) && r.contains(&[2, 5])),
        "left arm must carry the notch, got {rings:?}"
    );
}

#[test]
fn mvt_narrow_mouthed_bay_stays_open_as_hole_not_solid_exterior() {
    // Reviewer reproduction: valid simple polygon whose narrow bay mouth (y 9.8..10.2 at x=2)
    // snaps to the single integer vertex (2, 10) while the top notch at (16, 0) triggers
    // bridge/pinch splitting. The bay triangle (10,6)-(10,14)-(2,10) is a VOID and must be
    // emitted as a CCW interior hole (never reversed into a solid CW exterior that fills the bay).
    let poly = vec![vec![
        [2.0, -4.0],
        [30.0, -4.0],
        [30.0, 20.0],
        [20.0, 20.0],
        [16.0, 0.0],
        [12.0, 20.0],
        [2.0, 20.0],
        [2.0, 10.2],
        [10.0, 14.0],
        [10.0, 6.0],
        [2.0, 9.8],
        [2.0, -4.0],
    ]];
    let cmds = encode_polys(&[poly], 32, 0);
    let rings = decode_mvt_polygon_rings(&cmds);
    let exteriors: Vec<_> = rings.iter().filter(|r| shoelace_2x_i64(r) > 0).collect();
    let holes: Vec<_> = rings.iter().filter(|r| shoelace_2x_i64(r) < 0).collect();
    assert!(
        !exteriors.is_empty(),
        "expected solid exterior components, got {rings:?}"
    );
    assert_eq!(
        holes.len(),
        1,
        "pinched bay void must be emitted as 1 CCW hole, not flipped to an exterior; rings={rings:?}"
    );

    // Net signed coverage at (8.0, 10.0) inside the bay must be 0 (open void, NOT filled!).
    let cov_at = |px: f64, py: f64| -> i32 {
        rings
            .iter()
            .filter(|r| point_in_ring(px, py, r))
            .map(|r| if shoelace_2x_i64(r) > 0 { 1 } else { -1 })
            .sum()
    };
    assert_eq!(
        cov_at(8.0, 10.0),
        0,
        "narrow-mouthed bay must stay open (cov=0), got rings={rings:?}"
    );
    assert_eq!(cov_at(25.0, 10.0), 1, "right solid body must be covered");
    assert_eq!(
        cov_at(5.0, 18.0),
        1,
        "left solid body outside bay must be covered"
    );
}

/// Regression oracle for #49: integer quantization can move a hole vertex (`[4, 2.3]` -> `[4, 2]`)
/// outside its exterior diagonal (`y = 2.2` at `x = 4`), causing the hole to cross the exterior
/// while both individual rings stay simple.
#[test]
fn mvt_quantization_hole_stays_inside_exterior_49() {
    let exterior = vec![
        [1.0, 1.0],
        [11.0, 5.0],
        [11.0, 11.0],
        [1.0, 11.0],
        [1.0, 1.0],
    ];
    let hole = vec![[4.0, 2.3], [3.0, 6.0], [6.0, 6.0], [4.0, 2.3]];
    let geom = encode_polys(&[vec![exterior, hole]], 4096, 64);
    let rings = decode_mvt_polygon_rings(&geom);
    let exteriors: Vec<&Vec<[i32; 2]>> = rings.iter().filter(|r| shoelace_2x_i64(r) > 0).collect();
    let holes: Vec<&Vec<[i32; 2]>> = rings.iter().filter(|r| shoelace_2x_i64(r) < 0).collect();
    assert_eq!(exteriors.len(), 1);
    for h in &holes {
        for &[hx, hy] in *h {
            let inside_or_boundary = point_in_ring(hx as f64, hy as f64, exteriors[0])
                || exteriors[0].contains(&[hx, hy]);
            assert!(
                inside_or_boundary,
                "quantized hole vertex ({hx}, {hy}) escaped exterior {:?}",
                exteriors[0]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// #70: independent OGC Simple Features validity oracle for decoded integer rings
// ---------------------------------------------------------------------------

fn orient_i64(a: [i32; 2], b: [i32; 2], c: [i32; 2]) -> i64 {
    (i64::from(b[0]) - i64::from(a[0])) * (i64::from(c[1]) - i64::from(a[1]))
        - (i64::from(b[1]) - i64::from(a[1])) * (i64::from(c[0]) - i64::from(a[0]))
}

/// `p` lies on the closed segment `a-b`.
fn on_closed_segment(p: [i32; 2], a: [i32; 2], b: [i32; 2]) -> bool {
    orient_i64(a, b, p) == 0
        && p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
}

/// Segments `a-b` and `c-d` properly cross in their interiors.
fn segments_cross(a: [i32; 2], b: [i32; 2], c: [i32; 2], d: [i32; 2]) -> bool {
    let (o1, o2) = (orient_i64(a, b, c).signum(), orient_i64(a, b, d).signum());
    let (o3, o4) = (orient_i64(c, d, a).signum(), orient_i64(c, d, b).signum());
    o1 * o2 < 0 && o3 * o4 < 0
}

/// Segments `a-b` and `c-d` are collinear and share a 1D piece of positive length.
fn segments_overlap_1d(a: [i32; 2], b: [i32; 2], c: [i32; 2], d: [i32; 2]) -> bool {
    if orient_i64(a, b, c) != 0 || orient_i64(a, b, d) != 0 {
        return false;
    }
    let axis = usize::from(a[0] == b[0]);
    a[axis].min(b[axis]).max(c[axis].min(d[axis])) < a[axis].max(b[axis]).min(c[axis].max(d[axis]))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    Outside,
    Boundary,
    Inside,
}

/// Exact location of the doubled-coordinate point `pt2 = 2 * p` relative to an open ring.
fn locate_2x(pt2: [i64; 2], ring: &[[i32; 2]]) -> Side {
    let n = ring.len();
    let mut inside = false;
    for i in 0..n {
        let a = [i64::from(ring[i][0]) * 2, i64::from(ring[i][1]) * 2];
        let b = [
            i64::from(ring[(i + 1) % n][0]) * 2,
            i64::from(ring[(i + 1) % n][1]) * 2,
        ];
        let cross = (b[0] - a[0]) * (pt2[1] - a[1]) - (b[1] - a[1]) * (pt2[0] - a[0]);
        if cross == 0
            && pt2[0] >= a[0].min(b[0])
            && pt2[0] <= a[0].max(b[0])
            && pt2[1] >= a[1].min(b[1])
            && pt2[1] <= a[1].max(b[1])
        {
            return Side::Boundary;
        }
        if (a[1] > pt2[1]) != (b[1] > pt2[1]) {
            // Sign of `x_at(pt.y) - pt.x`, scaled by `(b.y - a.y)`.
            let lhs = (b[0] - a[0]) * (pt2[1] - a[1]) - (pt2[0] - a[0]) * (b[1] - a[1]);
            if (lhs > 0) == (b[1] > a[1]) {
                inside = !inside;
            }
        }
    }
    if inside { Side::Inside } else { Side::Outside }
}

fn edges_of(ring: &[[i32; 2]]) -> impl Iterator<Item = ([i32; 2], [i32; 2])> + '_ {
    (0..ring.len()).map(move |i| (ring[i], ring[(i + 1) % ring.len()]))
}

/// Doubled-coordinate sample points covering every piece of `ring`'s boundary that can lie on
/// a different side of the other rings: all vertices, plus the midpoint of every sub-segment
/// obtained by cutting each edge at the vertices of `others` lying on it.
///
/// Given that `ring` neither crosses nor shares a 1D piece with any of `others`, its boundary
/// only meets them at vertices of either ring, so each sub-segment's open interior lies
/// strictly inside or strictly outside each of them. Plain edge midpoints are not enough: a
/// midpoint can coincide with a touching vertex of another ring.
fn boundary_samples_2x(ring: &[[i32; 2]], others: &[&[[i32; 2]]]) -> Vec<[i64; 2]> {
    let mut samples = Vec::new();
    for (a, b) in edges_of(ring) {
        samples.push([i64::from(a[0]) * 2, i64::from(a[1]) * 2]);
        let mut cuts = vec![a, b];
        for other in others {
            if std::ptr::eq(other.as_ptr(), ring.as_ptr()) {
                continue;
            }
            cuts.extend(other.iter().filter(|&&v| on_closed_segment(v, a, b)));
        }
        // All cuts are collinear with `a-b`, so lexicographic order is order along the edge.
        cuts.sort_unstable();
        cuts.dedup();
        for w in cuts.windows(2) {
            samples.push([
                i64::from(w[0][0]) + i64::from(w[1][0]),
                i64::from(w[0][1]) + i64::from(w[1][1]),
            ]);
        }
    }
    samples
}

/// Check that decoded MVT polygon rings (open, exterior followed by its holes) form a valid
/// OGC `Polygon` / `MultiPolygon`, i.e. what `shapely.is_valid` accepts:
///
/// - every ring is simple (no repeated vertex, no self-touch, no self-crossing, no spike),
/// - no two rings cross or share a 1D collinear piece (they may touch at isolated points),
/// - every hole lies inside its exterior and outside its sibling holes,
/// - no polygon lies inside the solid area of another polygon, and
/// - every polygon's interior is connected (rings touching at points never form a cycle).
fn mvt_validity_error(rings: &[Vec<[i32; 2]>]) -> Option<String> {
    let rings: Vec<&[[i32; 2]]> = rings.iter().map(Vec::as_slice).collect();

    for (ri, ring) in rings.iter().enumerate() {
        let n = ring.len();
        if n < 3 || shoelace_2x_i64(ring) == 0 {
            return Some(format!("ring {ri} is degenerate: {ring:?}"));
        }
        for i in 0..n {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            if orient_i64(ring[(i + n - 1) % n], a, b) == 0 {
                return Some(format!(
                    "ring {ri} has a spike or collinear vertex at {a:?}"
                ));
            }
            for j in (i + 1)..n {
                if ring[j] == a {
                    return Some(format!("ring {ri} repeats vertex {a:?}"));
                }
                let (c, d) = (ring[j], ring[(j + 1) % n]);
                let adjacent = j == i + 1 || (i == 0 && j == n - 1);
                if segments_cross(a, b, c, d)
                    || segments_overlap_1d(a, b, c, d)
                    || (!adjacent
                        && (on_closed_segment(c, a, b)
                            || on_closed_segment(d, a, b)
                            || on_closed_segment(a, c, d)
                            || on_closed_segment(b, c, d)))
                {
                    return Some(format!(
                        "ring {ri} self-intersects at edges {a:?}-{b:?} / {c:?}-{d:?}"
                    ));
                }
            }
        }
    }

    for (ri, r1) in rings.iter().enumerate() {
        for (rj, r2) in rings.iter().enumerate().skip(ri + 1) {
            for (a, b) in edges_of(r1) {
                for (c, d) in edges_of(r2) {
                    if segments_cross(a, b, c, d) {
                        return Some(format!(
                            "rings {ri} and {rj} cross at {a:?}-{b:?} / {c:?}-{d:?}"
                        ));
                    }
                    if segments_overlap_1d(a, b, c, d) {
                        return Some(format!(
                            "rings {ri} and {rj} share a 1D edge along {a:?}-{b:?} / {c:?}-{d:?}"
                        ));
                    }
                }
            }
        }
    }

    // Group into polygons: a CW (`area > 0`) ring starts a polygon, CCW rings are its holes.
    let mut polys: Vec<Vec<&[[i32; 2]]>> = Vec::new();
    for ring in &rings {
        if shoelace_2x_i64(ring) > 0 {
            polys.push(vec![ring]);
        } else {
            match polys.last_mut() {
                Some(poly) => poly.push(ring),
                None => return Some("hole ring precedes every exterior".to_string()),
            }
        }
    }

    for (pi, poly) in polys.iter().enumerate() {
        let (ext, holes) = (poly[0], &poly[1..]);
        for (hi, hole) in holes.iter().enumerate() {
            let samples = boundary_samples_2x(hole, &rings);
            if samples.iter().any(|&p| locate_2x(p, ext) == Side::Outside)
                || samples.iter().all(|&p| locate_2x(p, ext) != Side::Inside)
            {
                return Some(format!("polygon {pi} hole {hi} is not inside its exterior"));
            }
            for (hj, other) in holes.iter().enumerate() {
                if hi != hj && samples.iter().any(|&p| locate_2x(p, other) == Side::Inside) {
                    return Some(format!("polygon {pi} holes {hi} and {hj} are nested"));
                }
            }
        }
        let ext_samples = boundary_samples_2x(ext, &rings);
        for (qi, other) in polys.iter().enumerate() {
            if pi == qi {
                continue;
            }
            let in_solid = |p: [i64; 2]| {
                locate_2x(p, other[0]) == Side::Inside
                    && other[1..].iter().all(|h| locate_2x(p, h) == Side::Outside)
            };
            if ext_samples.iter().copied().any(in_solid) {
                return Some(format!(
                    "polygon {pi} overlaps the solid area of polygon {qi}"
                ));
            }
        }

        // Interior connectivity: in the bipartite graph of rings and the points where two or
        // more rings of the polygon touch, any cycle disconnects the polygon's interior.
        let mut touch_points: Vec<[i32; 2]> = Vec::new();
        for (ri, r1) in poly.iter().enumerate() {
            for (rj, r2) in poly.iter().enumerate() {
                if ri != rj {
                    for &v in r1.iter() {
                        if edges_of(r2).any(|(a, b)| on_closed_segment(v, a, b)) {
                            touch_points.push(v);
                        }
                    }
                }
            }
        }
        touch_points.sort_unstable();
        touch_points.dedup();
        let mut parent: Vec<usize> = (0..poly.len() + touch_points.len()).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for (ti, &p) in touch_points.iter().enumerate() {
            for (ri, ring) in poly.iter().enumerate() {
                if edges_of(ring).any(|(a, b)| on_closed_segment(p, a, b)) {
                    let (x, y) = (find(&mut parent, ri), find(&mut parent, poly.len() + ti));
                    if x == y {
                        return Some(format!(
                            "polygon {pi} interior is disconnected by rings touching at {p:?}"
                        ));
                    }
                    parent[x] = y;
                }
            }
        }
    }
    None
}

fn assert_valid_mvt_feature(rings: &[Vec<[i32; 2]>], ctx: &str) {
    if let Some(err) = mvt_validity_error(rings) {
        panic!("{ctx}: invalid MVT polygon feature: {err}\nrings: {rings:?}");
    }
}

/// Net `2 * area` of a decoded feature (holes subtract).
fn net_area_2x(rings: &[Vec<[i32; 2]>]) -> i64 {
    rings.iter().map(|r| shoelace_2x_i64(r)).sum()
}

fn count_exteriors_holes(rings: &[Vec<[i32; 2]>]) -> (usize, usize) {
    let ext = rings.iter().filter(|r| shoelace_2x_i64(r) > 0).count();
    (ext, rings.len() - ext)
}

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

/// The validity oracle itself must reject every invalid shape class #70 is about.
#[test]
fn mvt_validity_oracle_rejects_known_invalid_shapes_70() {
    let ring = |pts: &[[i32; 2]]| pts.to_vec();
    let shell = ring(&[[0, 0], [8, 0], [8, 8], [0, 8]]);
    // The issue's exact decoded output: hole edge collinear with the exterior edge.
    let issue = [
        ring(&[[0, 0], [4, 0], [6, 3], [2, 3], [0, 1]]),
        ring(&[[3, 3], [5, 3], [4, 1]]),
    ];
    assert!(
        mvt_validity_error(&issue)
            .unwrap()
            .contains("share a 1D edge")
    );
    // Two holes sharing an edge.
    let holes_share = [
        shell.clone(),
        ring(&[[2, 2], [2, 5], [4, 5], [4, 2]]),
        ring(&[[4, 2], [4, 5], [6, 5], [6, 2]]),
    ];
    assert!(
        mvt_validity_error(&holes_share)
            .unwrap()
            .contains("share a 1D edge")
    );
    // Two polygons sharing an edge, and two overlapping polygons.
    let parts_share = [shell.clone(), ring(&[[8, 2], [12, 2], [12, 6], [8, 6]])];
    assert!(
        mvt_validity_error(&parts_share)
            .unwrap()
            .contains("share a 1D edge")
    );
    let nested = [shell.clone(), ring(&[[2, 2], [4, 2], [4, 4], [2, 4]])];
    assert!(
        mvt_validity_error(&nested)
            .unwrap()
            .contains("overlaps the solid area")
    );
    // Overlapping polygons without any crossing or shared edge, where every edge midpoint of
    // the square lies on the star's boundary (at its concave vertices) and every edge
    // midpoint of the star lies outside the square: only the square's vertices and the halves
    // of its edges are strictly inside the star.
    let star = ring(&[
        [0, 0],
        [4, 2],
        [8, 0],
        [6, 4],
        [8, 8],
        [4, 6],
        [0, 8],
        [2, 4],
    ]);
    let square = ring(&[[2, 2], [6, 2], [6, 6], [2, 6]]);
    for pair in [
        [star.clone(), square.clone()],
        [square.clone(), star.clone()],
    ] {
        assert!(
            mvt_validity_error(&pair)
                .unwrap()
                .contains("overlaps the solid area"),
            "got {:?}",
            mvt_validity_error(&pair)
        );
    }
    // The same square as a hole of the star lies inside it but touches it at four points.
    let mut square_hole = square.clone();
    square_hole.reverse();
    assert!(
        mvt_validity_error(&[star.clone(), square_hole])
            .unwrap()
            .contains("disconnected")
    );
    // Sibling holes nested in each other, with the same midpoint-on-boundary contacts.
    let big = ring(&[[-4, -4], [12, -4], [12, 12], [-4, 12]]);
    let mut star_hole = star.clone();
    star_hole.reverse();
    let mut square_hole = square.clone();
    square_hole.reverse();
    for holes in [
        [star_hole.clone(), square_hole.clone()],
        [square_hole, star_hole],
    ] {
        let rings = [big.clone(), holes[0].clone(), holes[1].clone()];
        assert!(mvt_validity_error(&rings).unwrap().contains("nested"));
    }
    let crossing = [shell.clone(), ring(&[[6, 2], [12, 2], [12, 6], [6, 6]])];
    assert!(mvt_validity_error(&crossing).unwrap().contains("cross"));
    // A hole touching its exterior at two points disconnects the interior.
    let disconnected = [shell.clone(), ring(&[[0, 4], [4, 8], [8, 4], [4, 1]])];
    assert!(
        mvt_validity_error(&disconnected)
            .unwrap()
            .contains("disconnected")
    );
    // A hole outside its exterior, and a self-touching (bow-tie) ring.
    let outside = [shell.clone(), ring(&[[10, 2], [10, 4], [12, 4], [12, 2]])];
    assert!(mvt_validity_error(&outside).unwrap().contains("not inside"));
    let bowtie = [ring(&[[0, 0], [4, 4], [8, 0], [8, 8], [4, 4], [0, 8]])];
    assert!(mvt_validity_error(&bowtie).unwrap().contains("ring 0"));
    // Valid: hole touching the exterior at one point, island inside a hole, parts touching
    // at a point.
    let valid = [
        shell.clone(),
        ring(&[[0, 4], [2, 6], [6, 6], [6, 2], [2, 2]]),
        ring(&[[3, 3], [5, 3], [5, 5], [3, 5]]),
        ring(&[[8, 8], [12, 8], [12, 12], [8, 12]]),
    ];
    assert_eq!(mvt_validity_error(&valid), None);
}

/// Exact minimal reproducer of #70: quantization moves the hole edge `y = 2.6` onto `y = 3`,
/// collinear with the exterior edge `(6, 3)-(2, 3)`. The hole must be carved out of the
/// exterior as a notch instead of being emitted as an edge-sharing hole ring.
#[test]
fn mvt_quantized_hole_sharing_edge_with_exterior_is_repaired_70() {
    let exterior = vec![[0.0, 0.0], [4.0, 0.0], [6.0, 3.0], [2.0, 3.0], [0.0, 1.0]];
    let hole = vec![[3.0, 2.6], [5.0, 2.6], [4.0, 1.0]];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[vec![exterior, hole]], 8, 0));
    assert_valid_mvt_feature(&rings, "minimal #70 reproducer");
    // Exterior `2 * area` is 26, the quantized hole `(3,3) (5,3) (4,1)` removes 4.
    assert_eq!(net_area_2x(&rings), 26 - 4, "got {rings:?}");
    assert_eq!(count_exteriors_holes(&rings), (1, 0), "got {rings:?}");
    let ext = &rings[0];
    for v in [
        [0, 0],
        [4, 0],
        [6, 3],
        [5, 3],
        [4, 1],
        [3, 3],
        [2, 3],
        [0, 1],
    ] {
        assert!(
            ext.contains(&v),
            "notched exterior must keep {v:?}, got {ext:?}"
        );
    }
    assert_eq!(ext.len(), 8, "got {ext:?}");
}

/// End-to-end reproducer of #70: `NodeGrid::isobands` -> `push_polygons_in_bbox`.
#[test]
fn mvt_isobands_3x4_grid_reproducer_is_valid_70() {
    #[rustfmt::skip]
    let values = [
        -0.8, -0.2, 0.8,
         0.7, -1.1, 0.9,
        -1.6,  1.5, 2.3,
         0.1,  1.4, -1.5,
    ];
    let bbox = [0.0, 0.0, 2.0, 3.0];
    let grid = NodeGrid::vertices(bbox, 3, 4, &values[..]).unwrap();
    for extent in [8, 16, 64, 4096] {
        let bands = grid.isobands(&[-0.7, -0.3]).unwrap();
        assert_eq!(bands.len(), 1);
        let mut layer = Layer::with_extent("b", extent, 0).unwrap();
        assert!(layer.push_polygons_in_bbox(None, &bands[0].polygons, bbox, []));
        let rings = decode_mvt_polygon_rings(&single_feature_geometry(layer));
        assert_valid_mvt_feature(&rings, &format!("3x4 grid at extent {extent}"));
        assert!(net_area_2x(&rings) > 0);
    }
}

/// Two holes whose quantized rings share a 1D edge (fully or partially) disconnect the
/// polygon's boundary structure in OGC terms and must be merged into one hole.
#[test]
fn mvt_quantized_holes_sharing_edge_are_merged_70() {
    let exterior = rect(0.0, 0.0, 8.0, 8.0);
    // Right hole's left side `x = 4.3` rounds onto the left hole's right side `x = 4`.
    for (right_hole, what) in [
        (rect(4.3, 2.0, 6.0, 5.0), "full shared edge"),
        (rect(4.3, 3.0, 6.0, 6.0), "partially shared edge"),
        (rect(4.3, 1.0, 6.0, 7.0), "shared edge with T-junctions"),
    ] {
        let area_right = (right_hole[2][1] - right_hole[0][1]) as i64 * 2;
        let poly = vec![exterior.clone(), rect(2.0, 2.0, 4.0, 5.0), right_hole];
        let rings = decode_mvt_polygon_rings(&encode_polys(&[poly], 8, 0));
        assert_valid_mvt_feature(&rings, what);
        assert_eq!(
            count_exteriors_holes(&rings),
            (1, 1),
            "{what}: got {rings:?}"
        );
        assert_eq!(
            net_area_2x(&rings),
            2 * (64 - 6 - area_right),
            "{what}: got {rings:?}"
        );
    }

    // Holes that only touch at a single shared vertex are valid and must stay separate.
    let poly = vec![exterior, rect(2.0, 2.0, 4.0, 4.0), rect(4.3, 4.0, 6.0, 6.0)];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[poly], 8, 0));
    assert_valid_mvt_feature(&rings, "corner-touching holes");
    assert_eq!(count_exteriors_holes(&rings), (1, 2), "got {rings:?}");
    assert_eq!(net_area_2x(&rings), 2 * (64 - 4 - 4));
}

/// A hole touching its exterior at two separate points (or two holes chained between
/// exterior touches) disconnects the interior; the polygon must be split into valid parts.
#[test]
fn mvt_quantized_hole_touching_exterior_twice_splits_polygon_70() {
    // Diamond hole whose left/right tips `x = 0.4` / `x = 7.6` round onto the exterior sides.
    let poly = vec![
        rect(0.0, 0.0, 8.0, 8.0),
        vec![[0.4, 4.0], [4.0, 6.0], [7.6, 4.0], [4.0, 2.0]],
    ];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[poly], 8, 0));
    assert_valid_mvt_feature(&rings, "hole touching exterior twice");
    assert_eq!(count_exteriors_holes(&rings), (2, 0), "got {rings:?}");
    assert_eq!(net_area_2x(&rings), 2 * (64 - 16), "got {rings:?}");

    // A single T-junction touch keeps the polygon and its hole intact.
    let poly = vec![
        rect(0.0, 0.0, 8.0, 8.0),
        vec![[0.4, 4.0], [4.0, 6.0], [6.0, 4.0], [4.0, 2.0]],
    ];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[poly], 8, 0));
    assert_valid_mvt_feature(&rings, "hole touching exterior once");
    assert_eq!(count_exteriors_holes(&rings), (1, 1), "got {rings:?}");
    assert_eq!(net_area_2x(&rings), 2 * (64 - 12), "got {rings:?}");
}

/// Polygons of one `MultiPolygon` feature that share a 1D edge or overlap after quantization
/// must be merged across the whole feature.
#[test]
fn mvt_multipolygon_parts_sharing_edge_or_overlapping_are_merged_70() {
    // Disjoint in world space (`x <= 4.3` vs `x >= 4.4`), both sides round to `x = 4`.
    let a = vec![rect(0.0, 0.0, 4.3, 4.0)];
    let b = vec![rect(4.4, 1.0, 7.0, 3.0)];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[a.clone(), b], 8, 0));
    assert_valid_mvt_feature(&rings, "parts sharing an edge");
    assert_eq!(count_exteriors_holes(&rings), (1, 0), "got {rings:?}");
    assert_eq!(net_area_2x(&rings), 2 * (16 + 6), "got {rings:?}");

    // Disjoint in world space, but vertex `(3.4, 1.6)` rounds to `(3, 2)` strictly inside the
    // slanted polygon (its edge `(1,1)-(11,5)` passes `y = 1.8` at `x = 3`).
    let slanted = vec![vec![[1.0, 1.0], [11.0, 5.0], [11.0, 11.0], [1.0, 11.0]]];
    let poking = vec![vec![[3.4, 1.6], [5.0, 0.0], [3.0, 0.0]]];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[slanted, poking], 16, 0));
    assert_valid_mvt_feature(&rings, "parts overlapping after quantization");
    // Snap-rounding puts the crossing at `(3, 2)`: the slanted part loses the sliver
    // `(1,1) (3,2) (11,5)` (`2 * area = 2`) and the parts meet at that single vertex.
    assert_eq!(count_exteriors_holes(&rings), (2, 0), "got {rings:?}");
    assert_eq!(net_area_2x(&rings), 160 - 2 + 4, "got {rings:?}");

    // Overlapping and nested parts are unioned.
    let rings = decode_mvt_polygon_rings(&encode_polys(
        &[a.clone(), vec![rect(2.0, 2.0, 6.0, 6.0)]],
        8,
        0,
    ));
    assert_valid_mvt_feature(&rings, "overlapping parts");
    assert_eq!(count_exteriors_holes(&rings), (1, 0), "got {rings:?}");
    assert_eq!(net_area_2x(&rings), 2 * (16 + 16 - 4), "got {rings:?}");
    let rings = decode_mvt_polygon_rings(&encode_polys(&[a, vec![rect(1.0, 1.0, 3.0, 3.0)]], 8, 0));
    assert_valid_mvt_feature(&rings, "nested parts");
    assert_eq!(count_exteriors_holes(&rings), (1, 0), "got {rings:?}");
    assert_eq!(net_area_2x(&rings), 2 * 16, "got {rings:?}");

    // An island polygon filling another polygon's hole up to a shared edge: the hole shrinks
    // to what the island leaves open.
    let donut = vec![rect(0.0, 0.0, 8.0, 8.0), rect(2.0, 2.0, 6.0, 6.0)];
    let island = vec![rect(2.3, 3.0, 4.0, 5.0)];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[donut.clone(), island], 8, 0));
    assert_valid_mvt_feature(&rings, "island sharing an edge with the enclosing hole");
    assert_eq!(count_exteriors_holes(&rings), (1, 1), "got {rings:?}");
    assert_eq!(net_area_2x(&rings), 2 * (64 - 16 + 4), "got {rings:?}");
}

/// Mixed-scale `MultiPolygon`: 800 disjoint unit squares, one distant 100,000-unit square and
/// two distant rectangles sharing part of an edge. The huge square must not degrade the
/// search for interacting edges among the tiny ones (a mean-edge-length grid put all 3,200
/// square edges in one bucket and ran out of its pair budget before reaching the rectangles,
/// then emitted them unrepaired).
#[test]
fn mvt_mixed_scale_multipolygon_with_shared_partial_edge_is_valid_70() {
    let mut polys: Vec<Vec<Vec<[f64; 2]>>> = Vec::new();
    for row in 0..20 {
        for col in 0..40 {
            let (x, y) = (f64::from(col) * 2.0, f64::from(row) * 2.0);
            polys.push(vec![rect(x, y, x + 1.0, y + 1.0)]);
        }
    }
    polys.push(vec![rect(100_000.0, 100_000.0, 200_000.0, 200_000.0)]);
    // Share `x = 1010` for `1005 <= y <= 1010`.
    polys.push(vec![rect(1000.0, 1000.0, 1010.0, 1010.0)]);
    polys.push(vec![rect(1010.0, 1005.0, 1020.0, 1015.0)]);

    let rings = decode_mvt_polygon_rings(&encode_polys(&polys, 262_144, 0));
    assert_valid_mvt_feature(&rings, "mixed-scale multipolygon");
    // The rectangles are merged into one exterior; nothing else changes and nothing is lost.
    assert_eq!(count_exteriors_holes(&rings), (802, 0));
    assert_eq!(
        net_area_2x(&rings),
        2 * (800 + 100_000 * 100_000 + 100 + 100)
    );
    let merged = rings
        .iter()
        .find(|r| r.contains(&[1010, 1005]))
        .expect("merged rectangle ring");
    assert_eq!(shoelace_2x_i64(merged), 2 * 200, "got {merged:?}");
    assert_eq!(merged.len(), 8, "got {merged:?}");
}

/// Clean features (no touching rings, no overlapping parts) must pass through untouched:
/// same rings, same order, same start vertices, same winding.
#[test]
fn mvt_clean_multipolygon_with_island_in_hole_is_preserved_exactly_70() {
    let donut = vec![rect(0.0, 0.0, 8.0, 8.0), rect(1.0, 1.0, 7.0, 7.0)];
    let island = vec![rect(2.0, 2.0, 6.0, 6.0), rect(3.0, 3.0, 5.0, 5.0)];
    let far = vec![rect(10.0, 10.0, 12.0, 12.0)];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[donut, island, far], 16, 0));
    assert_valid_mvt_feature(&rings, "clean nested multipolygon");
    let ring = |pts: [[i32; 2]; 4]| pts.to_vec();
    assert_eq!(
        rings,
        [
            ring([[0, 0], [8, 0], [8, 8], [0, 8]]),
            ring([[1, 7], [7, 7], [7, 1], [1, 1]]),
            ring([[2, 2], [6, 2], [6, 6], [2, 6]]),
            ring([[3, 5], [5, 5], [5, 3], [3, 3]]),
            ring([[10, 10], [12, 10], [12, 12], [10, 12]]),
        ]
    );
}

/// Deterministic multi-grid sweep: every isoband feature of 480 seeded random grids encoded at
/// coarse extents must decode to a valid OGC `MultiPolygon`, and bands must tile the tile.
#[test]
fn mvt_isobands_multi_grid_sweep_emits_only_valid_features_70() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let mut features = 0usize;
    let mut failures = Vec::new();
    for case in 0..480 {
        let w = 3 + next(7) as usize;
        let h = 3 + next(7) as usize;
        let values: Vec<f64> = (0..w * h)
            .map(|_| (next(51) as f64 - 25.0) / 10.0)
            .collect();
        // Breaks span the whole value range so the bands tile the grid exactly.
        let mut breaks = vec![-3.0, 3.0];
        for _ in 0..1 + next(3) {
            breaks.push((next(41) as f64 - 20.0) / 10.0);
        }
        breaks.sort_by(f64::total_cmp);
        breaks.dedup();
        let bbox = [0.0, 0.0, (w - 1) as f64, (h - 1) as f64];
        let grid = NodeGrid::vertices(bbox, w, h, &values[..]).unwrap();
        let bands = grid.isobands(&breaks).unwrap();
        for extent in [8u32, 16] {
            let mut total_area_2x = 0i64;
            for (bi, band) in bands.iter().enumerate() {
                let mut layer = Layer::with_extent("b", extent, 0).unwrap();
                if !layer.push_polygons_in_bbox(None, &band.polygons, bbox, []) {
                    continue;
                }
                let rings = decode_mvt_polygon_rings(&single_feature_geometry(layer));
                features += 1;
                total_area_2x += net_area_2x(&rings);
                if let Some(err) = mvt_validity_error(&rings) {
                    failures.push(format!(
                        "case {case} ({w}x{h}) extent {extent} band {bi}: {err}\n  {rings:?}"
                    ));
                }
                for ring in &rings {
                    for &[x, y] in ring {
                        assert!(
                            (0..=extent as i32).contains(&x) && (0..=extent as i32).contains(&y),
                            "case {case}: vertex ({x}, {y}) outside extent {extent}"
                        );
                    }
                }
            }
            if total_area_2x != 2 * i64::from(extent) * i64::from(extent) {
                failures.push(format!(
                    "case {case} ({w}x{h}) extent {extent}: bands cover 2*area {total_area_2x}"
                ));
            }
        }
    }
    assert!(
        features > 1500,
        "sweep must exercise many features, got {features}"
    );
    assert!(
        failures.is_empty(),
        "{} of {features} features invalid:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn mvt_isobands_gap_rounds_to_shared_edge_73() {
    let values = [1.0, -0.0001, 1.0, 1.0, -0.0001, 1.0];
    let bbox = [0.0, 0.0, 2.0, 1.0];
    let grid = NodeGrid::vertices(bbox, 3, 2, &values[..]).unwrap();
    let bands = grid.isobands(&[0.0, 2.0]).unwrap();
    let polys = &bands[0].polygons;
    assert_eq!(polys.len(), 2);
    assert!(polys.iter().all(|p| p.holes.is_empty()));
    let mut layer = Layer::with_extent("b", 4096, 0).unwrap();
    assert!(layer.push_polygons_in_bbox(None, polys, bbox, []));
    let rings = decode_mvt_polygon_rings(&single_feature_geometry(layer));
    assert_valid_mvt_feature(&rings, "gap rounded to x = 2048");
    assert_eq!(count_exteriors_holes(&rings), (1, 0));
    assert_eq!(net_area_2x(&rings), 2 * 4096 * 4096);
}

#[test]
fn mvt_shared_edge_union_keeps_both_holes_73() {
    let left = vec![rect(0.0, 0.0, 4.9, 6.0), rect(1.0, 1.0, 3.0, 3.0)];
    let right = vec![rect(5.1, 0.0, 10.0, 6.0), rect(6.0, 2.0, 9.0, 5.0)];
    let rings = decode_mvt_polygon_rings(&encode_polys(&[left, right], 16, 0));
    assert_valid_mvt_feature(&rings, "shared edge with holes on both sides");
    assert_eq!(count_exteriors_holes(&rings), (1, 2));
    assert_eq!(net_area_2x(&rings), 2 * (60 - 4 - 9));
}
