use super::*;

/// Encode `[exterior, holes...]` ring lists through the internal polygon encoder.
fn encode_polys(polys: &[Vec<Vec<[f64; 2]>>], extent: u32, buffer: i32) -> Vec<u32> {
    let polys: Vec<Polygon> = polys
        .iter()
        .map(|rings| Polygon {
            exterior: rings[0].clone(),
            holes: rings[1..].to_vec(),
        })
        .collect();
    encode_polygons(&polys, extent, buffer)
}

fn decode_varint(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return val;
        }
        shift += 7;
    }
}

fn unzigzag_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

#[derive(Debug)]
struct DecodedFeature {
    id: Option<u64>,
    tags: Vec<u32>,
    geom_type: u32,
    geometry: Vec<u32>,
}

#[derive(Debug)]
struct DecodedLayer {
    version: u32,
    name: String,
    extent: u32,
    keys: Vec<String>,
    values: Vec<Value>,
    features: Vec<DecodedFeature>,
}

fn decode_mvt_tile(bytes: &[u8]) -> Vec<DecodedLayer> {
    let mut layers = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = decode_varint(bytes, &mut pos) as u32;
        let field = tag >> 3;
        let wire = tag & 0x7;
        assert_eq!(field, 3, "Tile must only emit field 3 (layers)");
        assert_eq!(wire, 2);
        let len = decode_varint(bytes, &mut pos) as usize;
        layers.push(decode_layer(&bytes[pos..pos + len]));
        pos += len;
    }
    layers
}

fn decode_layer(bytes: &[u8]) -> DecodedLayer {
    let mut out = DecodedLayer {
        version: 0,
        name: String::new(),
        extent: 4096,
        keys: Vec::new(),
        values: Vec::new(),
        features: Vec::new(),
    };
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = decode_varint(bytes, &mut pos) as u32;
        let field = tag >> 3;
        let wire = tag & 0x7;
        match (field, wire) {
            (1, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                out.name = String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap();
                pos += l;
            }
            (2, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                out.features.push(decode_feature(&bytes[pos..pos + l]));
                pos += l;
            }
            (3, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                out.keys
                    .push(String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap());
                pos += l;
            }
            (4, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                out.values.push(decode_value(&bytes[pos..pos + l]));
                pos += l;
            }
            (5, 0) => out.extent = decode_varint(bytes, &mut pos) as u32,
            (15, 0) => out.version = decode_varint(bytes, &mut pos) as u32,
            other => panic!("unexpected layer tag {other:?}"),
        }
    }
    out
}

fn decode_feature(bytes: &[u8]) -> DecodedFeature {
    let mut f = DecodedFeature {
        id: None,
        tags: Vec::new(),
        geom_type: 0,
        geometry: Vec::new(),
    };
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = decode_varint(bytes, &mut pos) as u32;
        match (tag >> 3, tag & 0x7) {
            (1, 0) => f.id = Some(decode_varint(bytes, &mut pos)),
            (2, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                let end = pos + l;
                while pos < end {
                    f.tags.push(decode_varint(bytes, &mut pos) as u32);
                }
            }
            (3, 0) => f.geom_type = decode_varint(bytes, &mut pos) as u32,
            (4, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                let end = pos + l;
                while pos < end {
                    f.geometry.push(decode_varint(bytes, &mut pos) as u32);
                }
            }
            other => panic!("unexpected feature tag {other:?}"),
        }
    }
    f
}

fn decode_value(bytes: &[u8]) -> Value {
    let mut pos = 0;
    let tag = decode_varint(bytes, &mut pos) as u32;
    match (tag >> 3, tag & 0x7) {
        (1, 2) => {
            let l = decode_varint(bytes, &mut pos) as usize;
            Value::String(String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap())
        }
        (2, 5) => {
            let raw: [u8; 4] = bytes[pos..pos + 4].try_into().unwrap();
            Value::Float(f32::from_le_bytes(raw))
        }
        (3, 1) => {
            let raw: [u8; 8] = bytes[pos..pos + 8].try_into().unwrap();
            Value::Double(f64::from_le_bytes(raw))
        }
        (4, 0) => Value::Int(decode_varint(bytes, &mut pos) as i64),
        (5, 0) => Value::Uint(decode_varint(bytes, &mut pos)),
        (6, 0) => {
            let u = decode_varint(bytes, &mut pos);
            let s = ((u >> 1) as i64) ^ -((u & 1) as i64);
            Value::Sint(s)
        }
        (7, 0) => Value::Bool(decode_varint(bytes, &mut pos) != 0),
        other => panic!("unexpected value tag {other:?}"),
    }
}

fn decode_polygon_rings(geom: &[u32]) -> Vec<Vec<[i32; 2]>> {
    let mut rings = Vec::new();
    let mut cur_ring = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0;
    while i < geom.len() {
        let cmd_int = geom[i];
        i += 1;
        let cmd = cmd_int & 0x7;
        let count = (cmd_int >> 3) as usize;
        match cmd {
            CMD_MOVE_TO => {
                assert_eq!(count, 1);
                cx += unzigzag_i32(geom[i]);
                cy += unzigzag_i32(geom[i + 1]);
                i += 2;
                cur_ring.push([cx, cy]);
            }
            CMD_LINE_TO => {
                assert!(count >= 1);
                for _ in 0..count {
                    let dx = unzigzag_i32(geom[i]);
                    let dy = unzigzag_i32(geom[i + 1]);
                    i += 2;
                    assert!(dx != 0 || dy != 0, "zero-delta LineTo(0, 0) forbidden");
                    cx += dx;
                    cy += dy;
                    cur_ring.push([cx, cy]);
                }
            }
            CMD_CLOSE_PATH => {
                assert_eq!(count, 1);
                rings.push(std::mem::take(&mut cur_ring));
            }
            other => panic!("unexpected MVT cmd {other}"),
        }
    }
    assert!(cur_ring.is_empty());
    rings
}

#[test]
fn clipping_cancels_full_and_partial_hole_edges() {
    let rect = |lo, hi, y0, y1| vec![[lo, y0], [hi, y0], [hi, y1], [lo, y1]];
    let shell = rect(-5.0, 15.0, -5.0, 15.0);
    assert!(encode_polys(&[vec![shell.clone(), rect(-2.0, 12.0, -2.0, 12.0)]], 10, 0).is_empty());
    let commands = encode_polys(&[vec![shell, rect(2.0, 8.0, -2.0, 4.0)]], 10, 0);
    let rings = decode_polygon_rings(&commands);
    assert_eq!(rings.len(), 1);
    assert_eq!(shoelace_2x_i128(&rings[0]), 2 * (100 - 24));
}

#[test]
fn interior_quantized_pinch_splits_into_two_squares() {
    let ring = vec![
        [2.0, 2.0],
        [5.0, 2.0],
        [5.2, 4.8],
        [8.0, 5.0],
        [8.0, 8.0],
        [5.0, 8.0],
        [4.8, 5.2],
        [2.0, 5.0],
    ];
    let rings = decode_polygon_rings(&encode_polys(&[vec![ring]], 10, 0));
    assert_eq!(rings.len(), 2);
    for r in rings {
        assert_eq!(r.len(), 4);
        assert_eq!(shoelace_2x_i128(&r), 18);
    }
}

#[test]
fn wire_schema_varints_zigzag_and_deduplication_match_mvt_2_1() {
    assert_eq!(zigzag_i32(0), 0);
    assert_eq!(zigzag_i32(-1), 1);
    assert_eq!(zigzag_i32(1), 2);
    assert_eq!(zigzag_i32(-2), 3);
    assert_eq!(command_integer(CMD_MOVE_TO, 1), 9);
    assert_eq!(command_integer(CMD_LINE_TO, 3), 26);
    assert_eq!(command_integer(CMD_CLOSE_PATH, 1), 15);

    let mut layer = Layer::new("contours").unwrap();
    layer.push_lines(
        Some(1),
        &[vec![[0.0, 100.0], [1000.0, 100.0], [2000.0, 200.0]]],
        [("elevation", Value::Double(500.0))],
    );
    layer.push_lines(
        Some(2),
        &[vec![[100.0, 300.0], [200.0, 400.0]]],
        [("elevation", Value::Double(500.0))],
    );

    let wire = encode_tile(&[layer]).unwrap();
    let decoded = decode_mvt_tile(&wire);
    assert_eq!(decoded.len(), 1);
    let l = &decoded[0];
    assert_eq!(l.version, 2);
    assert_eq!(l.name, "contours");
    assert_eq!(l.extent, 4096);
    assert_eq!(l.keys, vec!["elevation"]);
    assert_eq!(l.values, vec![Value::Double(500.0)]);
    assert_eq!(l.features.len(), 2);
    assert_eq!(l.features[0].id, Some(1));
    assert_eq!(l.features[0].geom_type, GeomType::LineString as u32);
    assert_eq!(l.features[0].tags, vec![0, 0]);
    assert_eq!(l.features[1].tags, vec![0, 0]);
}

#[test]
fn line_sanitizer_never_emits_zero_delta_lineto_and_drops_spikes() {
    let mut layer = Layer::new("contours").unwrap();
    // Sub-unit steps collapse to identical integer points, plus a 180-deg spike.
    let written = layer.push_lines(
        Some(7),
        &[
            vec![[10.1, 10.2], [10.3, 10.1], [20.0, 10.0], [10.2, 10.4]],
            vec![[50.0, 50.0], [50.2, 50.1]],
        ],
        [("elevation", Value::Double(100.0))],
    );
    assert!(!written);
    // First line [10,10] -> [20,10] -> [10,10] collapses to a spike and drops;
    // second line [50,50] -> [50,50] drops.
    assert!(layer.is_empty());

    // Valid multi-segment line with repeated midpoints must strip duplicates and keep non-zero deltas.
    let written = layer.push_lines(
        Some(8),
        &[vec![
            [10.1, 10.2],
            [10.3, 10.4],
            [50.0, 60.0],
            [50.2, 60.1],
            [100.0, 80.0],
        ]],
        [("elevation", Value::Double(200.0))],
    );
    assert!(written);
    assert_eq!(layer.len(), 1);
    let geom = &layer.features[0].geometry;
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0;
    let mut pts = Vec::new();
    while i < geom.len() {
        let ci = geom[i];
        i += 1;
        let cmd = ci & 0x7;
        let cnt = (ci >> 3) as usize;
        for _ in 0..cnt {
            let dx = unzigzag_i32(geom[i]);
            let dy = unzigzag_i32(geom[i + 1]);
            i += 2;
            if cmd == CMD_LINE_TO {
                assert!(dx != 0 || dy != 0);
            }
            cx += dx;
            cy += dy;
            pts.push([cx, cy]);
        }
    }
    assert_eq!(pts, vec![[10, 10], [50, 60], [100, 80]]);
}

#[test]
fn polygon_clipper_enforces_buffer_bounds_cw_exterior_ccw_hole_and_cursor_persistence() {
    // Exterior supplied CCW in Y-down, spanning outside [-64, 4160] on the left and bottom.
    let ext = vec![
        [-200.0, 100.0],
        [-200.0, 5000.0],
        [2000.0, 5000.0],
        [2000.0, 100.0],
        [-200.0, 100.0],
    ];
    // Hole supplied CW in Y-down (opposite of required CCW) inside the clipped area.
    let hole = vec![
        [500.0, 500.0],
        [1500.0, 500.0],
        [1500.0, 1500.0],
        [500.0, 1500.0],
        [500.0, 500.0],
    ];

    let mut layer = Layer::new("isobands").unwrap();
    layer.push_polygons(
        Some(1),
        &[Polygon {
            exterior: ext,
            holes: vec![hole],
        }],
        [
            ("min_elevation", Value::Double(100.0)),
            ("max_elevation", Value::Double(200.0)),
        ],
    );

    let wire = encode_tile(&[layer]).unwrap();
    let decoded = decode_mvt_tile(&wire);
    assert_eq!(decoded[0].features.len(), 1);
    let feat = &decoded[0].features[0];
    assert_eq!(feat.geom_type, GeomType::Polygon as u32);
    let rings = decode_polygon_rings(&feat.geometry);
    assert_eq!(rings.len(), 2);

    // Exterior must be clipped to [-64, 4160] and oriented CW (area > 0 in Y-down).
    assert!(
        shoelace_2x_i128(&rings[0]) > 0,
        "exterior must be CW in Y-down"
    );
    for &[x, y] in &rings[0] {
        assert!((-64..=4160).contains(&x), "x={x} outside [-64, 4160]");
        assert!((-64..=4160).contains(&y), "y={y} outside [-64, 4160]");
    }
    assert!(rings[0].contains(&[-64, 100]));
    assert!(rings[0].contains(&[-64, 4160]));
    assert!(rings[0].contains(&[2000, 4160]));
    assert!(rings[0].contains(&[2000, 100]));

    // Hole must be oriented CCW (area < 0 in Y-down) and match exact coordinates (verifying cursor persistence).
    assert!(
        shoelace_2x_i128(&rings[1]) < 0,
        "hole must be CCW in Y-down"
    );
    let min_x = rings[1].iter().map(|p| p[0]).min().unwrap();
    let max_x = rings[1].iter().map(|p| p[0]).max().unwrap();
    let min_y = rings[1].iter().map(|p| p[1]).min().unwrap();
    let max_y = rings[1].iter().map(|p| p[1]).max().unwrap();
    assert_eq!((min_x, max_x, min_y, max_y), (500, 1500, 500, 1500));
}

#[test]
fn integer_ring_predicates_handle_extreme_coordinates() {
    let (lo, hi) = (i32::MIN, i32::MAX);
    let tri = [[lo, lo], [hi, lo], [lo, hi]];
    assert_eq!(sanitize_int_ring(&tri), tri.to_vec());
    assert!(point_in_or_on_int_ring([0, lo], &tri));
    assert!(point_in_or_on_int_ring([lo + 1, lo + 1], &tri));
    assert!(!point_in_or_on_int_ring([hi, hi], &tri));
}

/// Decode `LineString` geometry with `i64` cursor arithmetic (no wrap-around).
fn decode_lines_i64(geom: &[u32]) -> Vec<Vec<[i64; 2]>> {
    let mut lines = Vec::new();
    let (mut cx, mut cy) = (0i64, 0i64);
    let mut i = 0;
    while i < geom.len() {
        let (cmd, count) = (geom[i] & 7, (geom[i] >> 3) as usize);
        i += 1;
        if cmd == CMD_MOVE_TO {
            lines.push(Vec::new());
        }
        for _ in 0..count {
            cx += i64::from(unzigzag_i32(geom[i]));
            cy += i64::from(unzigzag_i32(geom[i + 1]));
            i += 2;
            lines.last_mut().unwrap().push([cx, cy]);
        }
    }
    lines
}

#[test]
fn extreme_extent_and_buffer_keep_deltas_within_i32() {
    let limit = i64::from(MVT_COORD_LIMIT);
    let lines = vec![
        vec![[-1e12, -1e12], [1e12, 1e12]],
        vec![[1e12, -1e12], [-1e12, 1e12]],
    ];
    let geom = encode_lines(&lines, u32::MAX, i32::MAX);
    let decoded = decode_lines_i64(&geom);
    assert_eq!(
        decoded,
        vec![
            vec![[-limit, -limit], [limit, limit]],
            vec![[limit, -limit], [-limit, limit]],
        ]
    );

    let square = vec![vec![
        [-1e12, -1e12],
        [1e12, -1e12],
        [1e12, 1e12],
        [-1e12, 1e12],
        [-1e12, -1e12],
    ]];
    let geom = encode_polys(&[square], u32::MAX, i32::MAX);
    let rings = decode_polygon_rings(&geom);
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].len(), 4);
    assert!(shoelace_2x_i128(&rings[0]) > 0, "exterior must stay CW");
    for p in &rings[0] {
        assert!(p.iter().all(|v| v.abs() == MVT_COORD_LIMIT));
    }

    // A buffer of i32::MIN inverts the clip window: nothing is emitted, nothing overflows.
    assert!(encode_lines(&lines, 0, i32::MIN).is_empty());
}

#[test]
fn non_finite_and_overflowing_vertices_never_leave_the_clip_window() {
    let lines = vec![vec![
        [10.0, 10.0],
        [20.0, 10.0],
        [f64::NAN, 5.0],
        [30.0, 30.0],
        [40.0, 30.0],
        [f64::INFINITY, f64::NEG_INFINITY],
    ]];
    let geom = encode_lines(&lines, 100, 0);
    let decoded = decode_lines_i64(&geom);
    assert_eq!(
        decoded,
        vec![vec![[10, 10], [20, 10]], vec![[30, 30], [40, 30]]]
    );

    // Segment deltas that overflow f64 must not produce NaN -> (0, 0) vertices.
    let lines = vec![vec![[-f64::MAX, 50.0], [f64::MAX, 50.0]]];
    for line in decode_lines_i64(&encode_lines(&lines, 100, -10)) {
        for p in line {
            assert!(
                (10..=90).contains(&p[0]) && (10..=90).contains(&p[1]),
                "{p:?}"
            );
        }
    }
    let polys = vec![vec![vec![
        [-f64::MAX, -f64::MAX],
        [f64::MAX, -f64::MAX],
        [f64::NAN, 0.0],
        [f64::MAX, f64::MAX],
        [-f64::MAX, f64::MAX],
    ]]];
    for ring in decode_polygon_rings(&encode_polys(&polys, 100, -10)) {
        for p in ring {
            assert!(
                (10..=90).contains(&p[0]) && (10..=90).contains(&p[1]),
                "{p:?}"
            );
        }
    }
}

fn canonical_rings(commands: &[u32]) -> Vec<Vec<[i32; 2]>> {
    let mut rings: Vec<Vec<[i32; 2]>> = decode_polygon_rings(commands)
        .into_iter()
        .map(|mut r| {
            let m = (0..r.len()).min_by_key(|&i| r[i]).unwrap();
            r.rotate_left(m);
            r
        })
        .collect();
    rings.sort();
    rings
}

#[test]
fn pinch_pairing_is_independent_of_ring_start_and_edge_order() {
    // Bow-tie of two squares touching at (5, 5): the pinch vertex has two outgoing edges.
    let base = vec![
        [2.0, 2.0],
        [5.0, 2.0],
        [5.0, 5.0],
        [8.0, 5.0],
        [8.0, 8.0],
        [5.0, 8.0],
        [5.0, 5.0],
        [2.0, 5.0],
    ];
    let expected = canonical_rings(&encode_polys(&[vec![base.clone()]], 10, 0));
    assert_eq!(expected.len(), 2);
    for r in &expected {
        assert_eq!(shoelace_2x_i128(r), 18);
    }
    for k in 1..base.len() {
        let mut ring = base.clone();
        ring.rotate_left(k);
        assert_eq!(
            canonical_rings(&encode_polys(&[vec![ring]], 10, 0)),
            expected,
            "rotation {k}"
        );
    }
}

#[test]
fn hole_touching_shell_at_a_vertex_keeps_both_rings() {
    // Hole vertex (5, 0) lies exactly on the shell edge; no ring may be dropped.
    let shell = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
    let hole = vec![[5.0, 0.0], [8.0, 5.0], [2.0, 5.0]];
    let rings = decode_polygon_rings(&encode_polys(&[vec![shell, hole]], 10, 0));
    let total: i128 = rings.iter().map(|r| shoelace_2x_i128(r)).sum();
    assert_eq!(total, 2 * 100 - 30, "{rings:?}");
}

#[test]
fn layer_extent_and_buffer_are_validated_at_construction() {
    let layer = Layer::new("a").unwrap();
    assert_eq!(
        (layer.name(), layer.extent(), layer.buffer()),
        ("a", DEFAULT_EXTENT, DEFAULT_BUFFER)
    );
    assert_eq!(Layer::new(""), Err(MvtError::EmptyLayerName));
    assert_eq!(
        Layer::with_extent("", DEFAULT_EXTENT, DEFAULT_BUFFER),
        Err(MvtError::EmptyLayerName)
    );
    assert!(Layer::with_extent("a", 512, 0).is_ok());
    let limit = MAX_COORD;
    assert!(Layer::with_extent("a", limit - 10, 10).is_ok());
    for (extent, buffer) in [(0, 0), (limit, 1), (u32::MAX, 0), (1, u32::MAX)] {
        assert_eq!(
            Layer::with_extent("a", extent, buffer),
            Err(MvtError::InvalidExtent { extent, buffer })
        );
    }
    // The buffer is the clip window: a line 20 units outside survives only with buffer >= 20.
    let line = [[[-20.0, 5.0], [-20.0, 9.0]]];
    let mut tight = Layer::with_extent("a", 10, 0).unwrap();
    assert!(!tight.push_lines(None, &line, []));
    let mut loose = Layer::with_extent("a", 10, 20).unwrap();
    assert!(loose.push_lines(None, &line, []));
}

#[test]
fn tile_rejects_empty_and_duplicate_layer_names() {
    assert_eq!(encode_tile(&[]), Ok(Vec::new()));
    assert_eq!(
        encode_tile(&[
            Layer::new("a").unwrap(),
            Layer::new("b").unwrap(),
            Layer::new("a").unwrap()
        ]),
        Err(MvtError::DuplicateLayerName {
            name: "a".to_owned()
        })
    );
    let tile = encode_tile(&[Layer::new("a").unwrap(), Layer::new("b").unwrap()]).unwrap();
    let names: Vec<String> = decode_mvt_tile(&tile).into_iter().map(|l| l.name).collect();
    assert_eq!(names, ["a", "b"]);

    // `encode_tile_into` matches `encode_tile` and leaves `out` untouched on error.
    let mut buf = vec![0xAA];
    let err = encode_tile_into(
        &[Layer::new("dup").unwrap(), Layer::new("dup").unwrap()],
        &mut buf,
    );
    assert_eq!(
        err,
        Err(MvtError::DuplicateLayerName {
            name: "dup".to_owned()
        })
    );
    assert_eq!(buf, [0xAA]);

    buf.clear();
    encode_tile_into(
        &[Layer::new("a").unwrap(), Layer::new("b").unwrap()],
        &mut buf,
    )
    .unwrap();
    assert_eq!(buf, tile);
}

#[test]
fn properties_are_interned_and_repeated_keys_keep_the_last_value() {
    let mut layer = Layer::new("p").unwrap();
    let square = Polygon {
        exterior: vec![[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0], [1.0, 1.0]],
        holes: Vec::new(),
    };
    assert!(layer.push_polygons(
        Some(3),
        std::slice::from_ref(&square),
        [
            ("class", Value::from("water")),
            ("depth", Value::from(2.5)),
            ("class", Value::from("lake")),
        ],
    ));
    assert!(layer.push_polygons(
        None,
        &[square],
        [("ok", Value::from(true)), ("n", Value::from(7_u64))],
    ));
    // Nothing survives clipping: no feature, no interned properties.
    let far = Polygon {
        exterior: vec![[1e6, 1e6], [2e6, 1e6], [2e6, 2e6]],
        holes: Vec::new(),
    };
    assert!(!layer.push_polygons(None, &[far], [("unused", Value::from(0.0))]));
    assert_eq!(layer.len(), 2);

    let decoded = &decode_mvt_tile(&encode_tile(&[layer]).unwrap())[0];
    assert_eq!(decoded.keys, ["class", "depth", "ok", "n"]);
    assert_eq!(
        decoded.values,
        [
            Value::String("lake".into()),
            Value::Double(2.5),
            Value::Bool(true),
            Value::Uint(7),
        ]
    );
    assert_eq!(decoded.features[0].id, Some(3));
    assert_eq!(decoded.features[0].tags, [0, 0, 1, 1]);
    assert_eq!(decoded.features[1].id, None);
    assert_eq!(decoded.features[1].tags, [2, 2, 3, 3]);
    assert_eq!(decoded.features[1].geom_type, GeomType::Polygon as u32);
}

#[test]
fn overwritten_duplicate_property_values_are_not_interned() {
    let mut layer = Layer::new("l").unwrap();
    let line = [[[0.0, 0.0], [10.0, 10.0]]];
    let props = (0..1000)
        .map(|i| ("k", Value::Int(i)))
        .chain([("other", Value::Bool(true))]);
    assert!(layer.push_lines(None, &line, props));
    assert_eq!(layer.values.len(), 2);
    assert_eq!(layer.features[0].tags.len(), 4);
    assert_eq!(
        layer.values[layer.features[0].tags[1] as usize],
        Value::Int(999)
    );
}

#[test]
fn many_distinct_property_keys_are_kept_in_order() {
    let mut layer = Layer::new("l").unwrap();
    let line = [[[0.0, 0.0], [10.0, 10.0]]];
    let keys: Vec<String> = (0..10_000).map(|i| format!("k{i}")).collect();
    let props = keys.iter().map(|k| (k.as_str(), Value::Bool(true)));
    assert!(layer.push_lines(None, &line, props));
    let tags = &layer.features[0].tags;
    assert_eq!(tags.len(), 20_000);
    assert!(tags.chunks(2).enumerate().all(|(i, p)| p[0] as usize == i));
}

#[test]
fn value_from_numeric_types_and_float_wire_roundtrip() {
    assert_eq!(Value::from(42_i64), Value::Int(42));
    assert_eq!(Value::from(0_i64), Value::Int(0));
    assert_eq!(Value::from(-7_i64), Value::Sint(-7));
    assert_eq!(Value::from(12_i32), Value::Int(12));
    assert_eq!(Value::from(-3_i32), Value::Sint(-3));
    assert_eq!(Value::from(99_u32), Value::Uint(99));
    assert_eq!(Value::from(1.5_f32), Value::Float(1.5));

    let mut layer = Layer::new("nums").unwrap();
    let seg = [[[0.0, 0.0], [100.0, 100.0]]];
    assert!(layer.push_lines(
        Some(1),
        &seg,
        [
            ("pos_i64", Value::from(42_i64)),
            ("neg_i64", Value::from(-7_i64)),
            ("pos_i32", Value::from(12_i32)),
            ("neg_i32", Value::from(-3_i32)),
            ("u32", Value::from(99_u32)),
            ("f32", Value::from(1.5_f32)),
            ("zero_pos", Value::from(0.0_f32)),
            ("zero_neg", Value::from(-0.0_f32)),
        ],
    ));
    let tile = encode_tile(&[layer]).unwrap();
    let decoded = &decode_mvt_tile(&tile)[0];
    // -0.0f32 and +0.0f32 deduplicate into one interned Value::Float(0.0).
    assert_eq!(decoded.values.len(), 7);
    assert_eq!(
        decoded.values,
        [
            Value::Int(42),
            Value::Sint(-7),
            Value::Int(12),
            Value::Sint(-3),
            Value::Uint(99),
            Value::Float(1.5),
            Value::Float(0.0),
        ]
    );
}

#[test]
fn push_in_bbox_matches_manual_world_to_tile_transform_exactly() {
    let bbox = Bbox::new(100.0, 200.0, 200.0, 400.0);
    let extent = 4096u32;
    let world_lines = [
        vec![[100.0, 400.0], [150.0, 300.0], [200.0, 200.0]],
        vec![[125.0, 350.0], [175.0, 250.0]],
    ];
    let tile_lines: Vec<Vec<[f64; 2]>> = world_lines
        .iter()
        .map(|l| {
            l.iter()
                .map(|&[x, y]| {
                    [
                        (x - bbox.min_x) * (f64::from(extent) / bbox.width()),
                        (bbox.max_y - y) * (f64::from(extent) / bbox.height()),
                    ]
                })
                .collect()
        })
        .collect();

    let mut direct = Layer::with_extent("c", extent, 64).unwrap();
    let mut manual = Layer::with_extent("c", extent, 64).unwrap();
    assert!(direct.push_lines_in_bbox(Some(1), &world_lines, bbox, [("z", Value::from(10.0))]));
    assert!(manual.push_lines(Some(1), &tile_lines, [("z", Value::from(10.0))]));
    assert_eq!(
        encode_tile(&[direct]).unwrap(),
        encode_tile(&[manual]).unwrap()
    );

    let world_poly = Polygon {
        exterior: vec![
            [110.0, 220.0],
            [190.0, 220.0],
            [190.0, 380.0],
            [110.0, 380.0],
            [110.0, 220.0],
        ],
        holes: vec![vec![
            [130.0, 260.0],
            [130.0, 340.0],
            [170.0, 340.0],
            [170.0, 260.0],
            [130.0, 260.0],
        ]],
    };
    let map_ring = |r: &[[f64; 2]]| -> Vec<[f64; 2]> {
        r.iter()
            .map(|&[x, y]| {
                [
                    (x - bbox.min_x) * (f64::from(extent) / bbox.width()),
                    (bbox.max_y - y) * (f64::from(extent) / bbox.height()),
                ]
            })
            .collect()
    };
    let tile_poly = Polygon {
        exterior: map_ring(&world_poly.exterior),
        holes: world_poly.holes.iter().map(|h| map_ring(h)).collect(),
    };

    let mut direct_p = Layer::with_extent("p", extent, 64).unwrap();
    let mut manual_p = Layer::with_extent("p", extent, 64).unwrap();
    assert!(direct_p.push_polygons_in_bbox(Some(2), std::slice::from_ref(&world_poly), bbox, []));
    assert!(manual_p.push_polygons(Some(2), &[tile_poly], []));
    assert_eq!(
        encode_tile(&[direct_p]).unwrap(),
        encode_tile(&[manual_p]).unwrap()
    );

    // Invalid / inverted / non-finite bbox returns false without adding a feature.
    let mut bad = Layer::new("bad").unwrap();
    assert!(!bad.push_lines_in_bbox(None, &world_lines, [10.0, 0.0, 10.0, 10.0], []));
    assert!(!bad.push_lines_in_bbox(None, &world_lines, [f64::NAN, 0.0, 1.0, 1.0], []));
    assert!(!bad.push_polygons_in_bbox(None, &[world_poly], [0.0, 10.0, 10.0, 0.0], []));
    assert!(bad.is_empty());
}

#[test]
fn push_in_bbox_handles_extreme_finite_bboxes() {
    // Overflowing X span: `max_x - min_x = +inf`, so `extent / span` underflows to 0.0.
    // A line from [-1e308, 0.5] to [0, 0.5] must still project to tile X 0..2048 at Y = 2048.
    let mut layer = Layer::with_extent("wide_x", 4096, 64).unwrap();
    let line_x = [[[-1e308, 0.5], [0.0, 0.5]]];
    assert!(layer.push_lines_in_bbox(Some(1), &line_x, [-1e308, 0.0, 1e308, 1.0], []));
    let tile = encode_tile(&[layer]).unwrap();
    let decoded = &decode_mvt_tile(&tile)[0];
    assert_eq!(
        decode_lines_i64(&decoded.features[0].geometry),
        vec![vec![[0, 2048], [2048, 2048]]]
    );

    // Overflowing Y span (inverted axis): [0.5, 1e308] -> [0.5, 0] spans tile Y 0..2048.
    let mut layer_y = Layer::with_extent("wide_y", 4096, 64).unwrap();
    let line_y = [[[0.5, 1e308], [0.5, 0.0]]];
    assert!(layer_y.push_lines_in_bbox(Some(2), &line_y, [0.0, -1e308, 1.0, 1e308], []));
    let tile_y = encode_tile(&[layer_y]).unwrap();
    let decoded_y = &decode_mvt_tile(&tile_y)[0];
    assert_eq!(
        decode_lines_i64(&decoded_y.features[0].geometry),
        vec![vec![[2048, 0], [2048, 2048]]]
    );

    // Tiny subnormal X span: `extent / span` overflows to `+inf`, so ratio fallback is needed.
    let mut layer_tiny = Layer::with_extent("tiny_x", 4096, 64).unwrap();
    let line_tiny = [[[0.0, 0.5], [0.5e-310, 0.5]]];
    assert!(layer_tiny.push_lines_in_bbox(Some(3), &line_tiny, [0.0, 0.0, 1e-310, 1.0], []));
    let tile_tiny = encode_tile(&[layer_tiny]).unwrap();
    let decoded_tiny = &decode_mvt_tile(&tile_tiny)[0];
    assert_eq!(
        decode_lines_i64(&decoded_tiny.features[0].geometry),
        vec![vec![[0, 2048], [2048, 2048]]]
    );
}

#[test]
fn clip_segment_and_edge_intersect_avoid_cancellation_and_overflow() {
    // 1. Long-span horizontal and diagonal segments previously collapsed or dropped due to
    //    parametric Liang-Barsky `t0 == t1 == 0.5` and `p1 - p0` overflow.
    assert_eq!(
        clip_segment_rect(
            [-1e20, 2000.0],
            [1e20, 2000.0],
            -64.0,
            -64.0,
            4160.0,
            4160.0
        ),
        Some(([-64.0, 2000.0], [4160.0, 2000.0]))
    );
    assert_eq!(
        clip_segment_rect([-1e20, -1e20], [1e20, 1e20], -64.0, -64.0, 4160.0, 4160.0),
        Some(([-64.0, -64.0], [4160.0, 4160.0]))
    );
    assert_eq!(
        clip_segment_rect(
            [-1e308, -1e308],
            [1e308, 1e308],
            -64.0,
            -64.0,
            4160.0,
            4160.0
        ),
        Some(([-64.0, -64.0], [4160.0, 4160.0]))
    );

    // 2. Sub-1e-30 crossing at x = 0.0 previously snapped to midpoint t = 0.5 (y = 1600.0)
    //    instead of exact t = 0.1 (y = 400.0).
    let p = ClipEdge::Left(0.0).intersect([-1e-35, 100.0], [9e-35, 3100.0]);
    assert_eq!(p[0], 0.0);
    assert!((p[1] - 400.0).abs() <= 1e-12, "got y = {}", p[1]);

    // 3. Long-span polygon edge intersection at x = 4160.0 previously cancelled to y = 0.0.
    let q = ClipEdge::Right(4160.0).intersect([-1e20, -1e20], [1e20, 1e20]);
    assert_eq!(q, [4160.0, 4160.0]);
}

#[test]
fn push_in_bbox_clips_huge_world_lines_and_polygons_before_normalization() {
    let bbox = [0.0, 0.0, 1.0, 1.0];

    // Huge horizontal line crossing [0, 1]^2 at y = 0.5 -> tile [0, 2048] -> [4096, 2048].
    let mut line_layer = Layer::with_extent("l", 4096, 0).unwrap();
    assert!(line_layer.push_lines_in_bbox(None, &[[[-1e308, 0.5], [1e308, 0.5]]], bbox, []));
    let tile = encode_tile(&[line_layer]).unwrap();
    let decoded = &decode_mvt_tile(&tile)[0];
    assert_eq!(
        decode_lines_i64(&decoded.features[0].geometry),
        vec![vec![[0, 2048], [4096, 2048]]]
    );

    // Huge square covering [0, 1]^2 -> full tile square [0, 4096]^2.
    let mut poly_layer = Layer::with_extent("p", 4096, 0).unwrap();
    let huge_square = Polygon {
        exterior: vec![
            [-1e308, -1e308],
            [1e308, -1e308],
            [1e308, 1e308],
            [-1e308, 1e308],
            [-1e308, -1e308],
        ],
        holes: Vec::new(),
    };
    assert!(poly_layer.push_polygons_in_bbox(None, &[huge_square], bbox, []));
    let tile = encode_tile(&[poly_layer]).unwrap();
    let decoded = &decode_mvt_tile(&tile)[0];
    let rings = decode_polygon_rings(&decoded.features[0].geometry);
    assert_eq!(rings.len(), 1);
    assert_eq!(shoelace_2x_i128(&rings[0]), 2 * 4096 * 4096);
}

#[test]
fn line_clipping_preserves_separate_fragments_on_exit_and_reentry() {
    // Exit and re-entry at the exact same quantized boundary coordinate (0, 1) must stay
    // two separate fragments instead of merging and collapsing as a spike.
    let mut layer = Layer::with_extent("l", 8, 0).unwrap();
    let line = vec![[2.0, 1.4], [-1.0, 1.4], [2.0, 1.4]];
    assert!(layer.push_lines(None, &[line], []));
    let tile = encode_tile(&[layer]).unwrap();
    let decoded = &decode_mvt_tile(&tile)[0];
    assert_eq!(
        decode_lines_i64(&decoded.features[0].geometry),
        vec![vec![[2, 1], [0, 1]], vec![[0, 1], [2, 1]]]
    );

    // Same in world coordinates with a huge exterior vertex that would overflow AxisMap.
    let mut world_layer = Layer::with_extent("w", 8, 0).unwrap();
    let world_line = vec![[0.25, 0.5], [-1e308, 0.5], [0.25, 0.5]];
    assert!(world_layer.push_lines_in_bbox(None, &[world_line], [0.0, 0.0, 1.0, 1.0], []));
    let tile = encode_tile(&[world_layer]).unwrap();
    let decoded = &decode_mvt_tile(&tile)[0];
    assert_eq!(
        decode_lines_i64(&decoded.features[0].geometry),
        vec![vec![[2, 4], [0, 4]], vec![[0, 4], [2, 4]]]
    );
}

#[test]
fn quantization_repair_retains_valid_geometry_and_fixes_self_intersections() {
    // Positive control: unambiguous valid polygons (concave shell + interior hole) must be
    // preserved with exact CW/CCW winding and exact area (never dropped or altered).
    let valid_ext = vec![
        [10.0, 10.0],
        [90.0, 10.0],
        [90.0, 90.0],
        [50.0, 60.0],
        [10.0, 90.0],
        [10.0, 10.0],
    ];
    let valid_hole = vec![
        [30.0, 20.0],
        [70.0, 20.0],
        [70.0, 40.0],
        [30.0, 40.0],
        [30.0, 20.0],
    ];
    let valid_rings = decode_polygon_rings(&encode_polys(&[vec![valid_ext, valid_hole]], 4096, 64));
    assert_eq!(
        valid_rings.len(),
        2,
        "valid exterior + hole must be retained"
    );
    assert_eq!(
        shoelace_2x_i128(&valid_rings[0]),
        2 * (80 * 80 - 40 * 30),
        "valid exterior must preserve exact CW area"
    );
    assert_eq!(
        shoelace_2x_i128(&valid_rings[1]),
        -2 * (40 * 20),
        "valid hole must preserve exact CCW area"
    );

    // Issue #34: quantization moves (4.0, 2.3) -> (4, 2) across diagonal (1,1)->(11,5).
    // Repair must NOT drop the polygon; it must split at (4, 2) into two simple CW arms
    // with total 2*area = 30 + 42 = 72 (area 36, matching original ~35).
    let chevron = vec![
        [1.0, 1.0],
        [11.0, 5.0],
        [11.0, 11.0],
        [4.0, 2.3],
        [1.0, 11.0],
        [1.0, 1.0],
    ];
    let repaired = decode_polygon_rings(&encode_polys(&[vec![chevron]], 4096, 64));
    assert_eq!(
        repaired.len(),
        2,
        "repaired #34 chevron must retain both solid arms, got {repaired:?}"
    );
    let mut areas: Vec<i128> = repaired.iter().map(|r| shoelace_2x_i128(r)).collect();
    areas.sort();
    assert_eq!(areas, vec![30, 42], "repaired #34 arm areas: {repaired:?}");
}

#[test]
fn quantization_repair_handles_escaped_holes_and_overlapping_holes() {
    // 1. Hole poking deeply outside the exterior is clipped cleanly into a notch on the shell.
    let shell = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
    let poked_hole = vec![[4.0, -2.0], [2.0, 6.0], [6.0, 6.0]];
    let notched = decode_polygon_rings(&encode_polys(&[vec![shell.clone(), poked_hole]], 64, 8));
    assert_eq!(
        notched.len(),
        1,
        "hole poking outside top edge must become a notched exterior, got {notched:?}"
    );
    assert!(shoelace_2x_i128(&notched[0]) > 0);
    for &[x, y] in &notched[0] {
        assert!(
            (0..=10).contains(&x) && (0..=10).contains(&y),
            "escaped hole vertex ({x}, {y}) must not survive outside exterior"
        );
    }

    // 2. Hole completely outside the exterior (no edge crossings) is dropped while shell stays.
    let stray_hole = vec![[20.0, 20.0], [25.0, 20.0], [25.0, 25.0], [20.0, 25.0]];
    let kept = decode_polygon_rings(&encode_polys(&[vec![shell.clone(), stray_hole]], 64, 8));
    assert_eq!(
        kept.len(),
        1,
        "stray outside hole must be dropped: {kept:?}"
    );
    assert_eq!(shoelace_2x_i128(&kept[0]), 200);

    // 3. Two overlapping holes inside the exterior merge into one simple CCW hole with union area.
    let h1 = vec![[2.0, 2.0], [6.0, 2.0], [6.0, 6.0], [2.0, 6.0]];
    let h2 = vec![[4.0, 4.0], [8.0, 4.0], [8.0, 8.0], [4.0, 8.0]];
    let merged = decode_polygon_rings(&encode_polys(&[vec![shell, h1, h2]], 64, 8));
    let exts: Vec<_> = merged.iter().filter(|r| shoelace_2x_i128(r) > 0).collect();
    let holes: Vec<_> = merged.iter().filter(|r| shoelace_2x_i128(r) < 0).collect();
    assert_eq!(exts.len(), 1);
    assert_eq!(
        holes.len(),
        1,
        "overlapping holes must merge into 1 hole: {merged:?}"
    );
    // Union of two 4x4 squares overlapping on a 2x2 square has area 16 + 16 - 4 = 28 -> 2*area = -56.
    assert_eq!(shoelace_2x_i128(holes[0]), -56);
}

#[test]
fn in_world_matches_push_in_bbox_for_all_geometry_kinds() {
    use crate::{ClassPolygons, Contour, Isoband};
    let bbox = [0.0, 0.0, 10.0, 10.0];
    let poly = Polygon {
        exterior: vec![[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0], [1.0, 1.0]],
        holes: vec![vec![
            [4.0, 4.0],
            [4.0, 6.0],
            [6.0, 6.0],
            [6.0, 4.0],
            [4.0, 4.0],
        ]],
    };
    let contour = Contour {
        level: 2.0,
        lines: vec![vec![[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]]],
    };
    let band = Isoband {
        lower: 0.0,
        upper: 1.0,
        polygons: vec![poly.clone()],
    };
    let class = ClassPolygons {
        class: 3,
        polygons: vec![poly.clone()],
    };

    let mut expected = Layer::new("l").unwrap();
    assert!(expected.push_lines_in_bbox(None, &contour.lines, bbox, [("a", Value::from(1))]));
    assert!(expected.push_polygons_in_bbox(Some(5), &band.polygons, bbox, []));
    assert!(expected.push_polygons_in_bbox(None, &class.polygons, bbox, []));

    let mut actual = Layer::new("l").unwrap();
    let mut w = actual.in_world(bbox).unwrap();
    assert!(w.push(None, &contour, [("a", Value::from(1))]));
    assert!(w.push(5u64, &band, []));
    assert!(w.push(None, &class, []));
    assert_eq!(actual, expected);

    let mut slices = Layer::new("l").unwrap();
    let mut w = slices.in_world(Bbox::from(bbox)).unwrap();
    assert!(w.push(None, contour.lines.as_slice(), [("a", Value::from(1))]));
    assert!(w.push(Some(5), band.polygons.as_slice(), []));
    assert!(w.push(None, &&class, []));
    assert_eq!(encode_tile(&[slices]), encode_tile(&[expected]));
}

#[test]
fn in_world_rejects_bad_bbox_and_reports_clipped_as_false() {
    use crate::Contour;
    let mut layer = Layer::new("l").unwrap();
    for bad in [
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [f64::NAN, 0.0, 1.0, 1.0],
        [0.0, 0.0, f64::INFINITY, 1.0],
    ] {
        assert_eq!(layer.in_world(bad).unwrap_err(), MvtError::InvalidBbox);
    }
    assert!(!MvtError::InvalidBbox.to_string().is_empty());
    let mut w = layer.in_world([0.0, 0.0, 1.0, 1.0]).unwrap();
    let outside = Contour {
        level: 0.0,
        lines: vec![vec![[50.0, 50.0], [60.0, 60.0]]],
    };
    assert!(!w.push(None, &outside, []));
    assert!(!w.push(None, &Contour::default(), []));
    assert!(layer.is_empty());
}

#[test]
fn small_integer_and_string_conversions() {
    use std::borrow::Cow;
    assert_eq!(Value::from(u8::MAX), Value::Uint(255));
    assert_eq!(Value::from(u16::MAX), Value::Uint(65535));
    assert_eq!(Value::from(i8::MIN), Value::Sint(-128));
    assert_eq!(Value::from(i16::MIN), Value::Sint(-32768));
    assert_eq!(Value::from(1_i16), Value::Int(1));
    let s = String::from("road");
    let expected = Value::String(s.clone());
    assert_eq!(Value::from(&s), expected);
    assert_eq!(Value::from(Cow::Borrowed(s.as_str())), expected);
    assert_eq!(Value::from(Cow::Owned(s)), expected);
}
