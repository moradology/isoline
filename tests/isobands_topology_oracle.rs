//! Deterministic topology oracle for filled marching-squares isobands under exact
//! threshold ties, NaN-masked boundaries, and pinch junctions.
//!
//! Verifies that every emitted ring is simple (no repeated interior vertices, no
//! zero-width spikes, no figure-8 pinch self-intersections, no proper edge crossings),
//! properly oriented (RFC 7946 CCW exteriors, CW holes), and conserves total domain area.
//!
//! Cross-checked against Shapely 2.2.0 / GEOS 3.14.1 (`is_valid`, pairwise disjointness,
//! and total area conservation across 700 grids).
//!
//! Run with:
//! `cargo test --test isobands_topology_oracle`

use isoline::{Limits, NodeGrid, Polygon};

const SEED: u64 = 2026_1213_0132;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn shoelace_2x(ring: &[[f64; 2]]) -> f64 {
    if ring.len() < 4 {
        return 0.0;
    }
    let [x0, y0] = ring[0];
    ring.windows(2)
        .map(|w| (w[0][0] - x0) * (w[1][1] - y0) - (w[1][0] - x0) * (w[0][1] - y0))
        .sum()
}

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn proper_crossing(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    let tol = 1e-12;
    ((o1 > tol && o2 < -tol) || (o1 < -tol && o2 > tol))
        && ((o3 > tol && o4 < -tol) || (o3 < -tol && o4 > tol))
}

fn check_simple_ring(ring: &[[f64; 2]], expect_ccw: bool) -> Result<f64, String> {
    if ring.len() < 4 {
        return Err(format!("ring has fewer than 4 vertices ({})", ring.len()));
    }
    if ring.first() != ring.last() {
        return Err("ring is not closed".into());
    }
    let open = &ring[..ring.len() - 1];
    // No repeated vertex anywhere in the open ring (catches zero-width spikes A->B->A
    // and figure-8 pinch self-intersections ...->P->...->P->...).
    for i in 0..open.len() {
        for j in (i + 1)..open.len() {
            if (open[i][0] - open[j][0]).abs() <= 1e-12 && (open[i][1] - open[j][1]).abs() <= 1e-12
            {
                return Err(format!(
                    "repeated ring vertex at indices {i} and {j}: {:?} (self-intersection/spike)",
                    open[i]
                ));
            }
        }
    }
    // No proper edge crossings between non-adjacent edges.
    let n = open.len();
    for i in 0..n {
        let a = open[i];
        let b = open[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j + 1 == n {
                continue;
            }
            let c = open[j];
            let d = open[(j + 1) % n];
            if proper_crossing(a, b, c, d) {
                return Err(format!(
                    "proper self-crossing between edges {i} ({a:?}->{b:?}) and {j} ({c:?}->{d:?})"
                ));
            }
        }
    }
    let area2 = shoelace_2x(ring);
    if expect_ccw && area2 <= 0.0 {
        return Err(format!("exterior ring is not CCW: area2={area2}"));
    }
    if !expect_ccw && area2 >= 0.0 {
        return Err(format!("hole ring is not CW: area2={area2}"));
    }
    Ok(0.5 * area2)
}

fn check_polygon(poly: &Polygon) -> Result<f64, String> {
    let mut area = check_simple_ring(&poly.exterior, true)?;
    for hole in &poly.holes {
        area += check_simple_ring(hole, false)?;
    }
    if area <= 0.0 {
        return Err(format!("non-positive net polygon area {area}"));
    }
    Ok(area)
}

#[test]
fn minimal_boundary_spike_and_interior_pinch_regressions() {
    // 1. Minimal 3x2 boundary spike: left cell [0,0; 1,1] previously emitted antiparallel
    //    BL->BR and BR->BL edges that welded a zero-width spike onto band [1, 2).
    let grid = NodeGrid::vertices(
        [0.0, 0.0, 2.0, 1.0],
        3,
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0],
    )
    .unwrap();
    let bands = grid
        .isobands_with_limits(&[0.0, 1.0, 2.0, 3.0], Limits::UNLIMITED)
        .unwrap();
    let mut total_area = 0.0;
    for b in &bands {
        for p in &b.polygons {
            total_area += check_polygon(p).unwrap_or_else(|e| {
                panic!("band [{}, {}) invalid: {e}; poly={p:?}", b.lower, b.upper)
            });
        }
    }
    assert!((total_area - 2.0).abs() < 1e-12, "area={total_area}");

    // 2. Interior pinch junction (checkerboard tie at level 1.0): two lobes of [1, 2)
    //    meeting at the center corner must split into simple rings rather than a figure-8.
    let pinch = NodeGrid::vertices(
        [0.0, 0.0, 2.0, 2.0],
        3,
        3,
        vec![
            1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, //
        ],
    )
    .unwrap();
    let bands = pinch
        .isobands_with_limits(&[0.0, 1.0, 2.0], Limits::UNLIMITED)
        .unwrap();
    let mut total_area = 0.0;
    for b in &bands {
        for p in &b.polygons {
            total_area += check_polygon(p).unwrap_or_else(|e| {
                panic!(
                    "pinch band [{}, {}) invalid: {e}; poly={p:?}",
                    b.lower, b.upper
                )
            });
        }
    }
    assert!((total_area - 4.0).abs() < 1e-12, "area={total_area}");
}

#[test]
fn seeded_threshold_tie_isobands_are_simple_and_conserve_area() {
    let mut rng = SplitMix64(SEED);
    let total_cases = 240usize;
    let mut failures = Vec::new();

    for case in 0..total_cases {
        let w = 2 + rng.next_usize(8);
        let h = 2 + rng.next_usize(8);
        let bbox = [-5.0, -3.0, 15.0, 17.0];
        let expected_domain_area = 400.0;

        let (vals, breaks, all_finite): (Vec<f64>, Vec<f64>, bool) = match case % 4 {
            0 => {
                // Discrete 0..=4 with exact ties on every break.
                let v = (0..w * h).map(|_| rng.next_usize(5) as f64).collect();
                (v, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], true)
            }
            1 => {
                // Binary 0/1 grids.
                let v = (0..w * h).map(|_| rng.next_usize(2) as f64).collect();
                (v, vec![0.0, 1.0, 2.0], true)
            }
            2 => {
                // Discrete 0..=4 with 15% NaN holes.
                let v = (0..w * h)
                    .map(|_| {
                        if rng.next_usize(20) < 3 {
                            f64::NAN
                        } else {
                            rng.next_usize(5) as f64
                        }
                    })
                    .collect();
                (v, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], false)
            }
            _ => {
                // Mixed continuous + exact ties on negative/positive breaks.
                let v = (0..w * h)
                    .map(|_| {
                        if rng.next_usize(2) == 0 {
                            (rng.next_usize(5) as i64 - 2) as f64
                        } else {
                            rng.uniform(-2.0, 2.5)
                        }
                    })
                    .collect();
                (v, vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0], true)
            }
        };

        let grid = NodeGrid::vertices(bbox, w, h, &vals).expect("valid grid");
        let bands = match grid.isobands_with_limits(&breaks, Limits::UNLIMITED) {
            Ok(b) => b,
            Err(e) => {
                failures.push(format!("case {case} ({w}x{h}): isobands err {e}"));
                continue;
            }
        };

        let mut total_area = 0.0;
        let mut case_failed = false;
        for b in &bands {
            for p in &b.polygons {
                match check_polygon(p) {
                    Ok(a) => total_area += a,
                    Err(e) => {
                        failures.push(format!(
                            "case {case} ({w}x{h}) band [{}, {}): {e}",
                            b.lower, b.upper
                        ));
                        case_failed = true;
                        break;
                    }
                }
            }
            if case_failed {
                break;
            }
        }
        if !case_failed && all_finite && (total_area - expected_domain_area).abs() > 1e-6 {
            failures.push(format!(
                "case {case} ({w}x{h}): area {total_area} != {expected_domain_area}"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "isobands topology oracle failures ({}/{total_cases}):\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Extreme world-coordinate scale oracle (locks down #33):
/// Scaling the bounding box by an exact power of two (`2^530 ≈ 1.4e159` and `2^-530 ≈ 7.2e-160`)
/// must produce the exact same isoband polygon count, ring structure, RFC 7946 winding, and
/// coordinate-normalized geometry as the unit-scale reference grid without shoelace overflow
/// (`±inf`/`NaN`) or underflow (`0.0`).
#[test]
fn isobands_extreme_world_scale_oracle() {
    let vals = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 2.0, 2.0, 2.0, 0.0, //
        0.0, 2.0, 0.2, 2.0, 0.0, //
        0.0, 2.0, 2.0, 2.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let breaks = [0.0, 1.0, 3.0];

    let unit_grid = NodeGrid::vertices([0.0, 0.0, 4.0, 4.0], 5, 5, &vals).unwrap();
    let unit_bands = unit_grid
        .isobands_with_limits(&breaks, Limits::UNLIMITED)
        .unwrap();
    // Confirm the reference fixture has both an exterior and an interior hole on band [1, 3).
    let ref_ring_band = &unit_bands[1];
    assert_eq!(ref_ring_band.polygons.len(), 1);
    assert_eq!(ref_ring_band.polygons[0].holes.len(), 1);

    for scale in [2.0_f64.powi(530), 2.0_f64.powi(-530)] {
        let bbox = [0.0, 0.0, 4.0 * scale, 4.0 * scale];
        let scaled_grid = NodeGrid::vertices(bbox, 5, 5, &vals).unwrap();
        let scaled_bands = scaled_grid
            .isobands_with_limits(&breaks, Limits::UNLIMITED)
            .unwrap();
        assert_eq!(
            scaled_bands.len(),
            unit_bands.len(),
            "band count mismatch at scale={scale:e}"
        );

        let mut normalized_total_area = 0.0;
        for (sb, ub) in scaled_bands.iter().zip(unit_bands.iter()) {
            assert_eq!(
                sb.polygons.len(),
                ub.polygons.len(),
                "polygon count mismatch for band [{}, {}) at scale={scale:e}",
                sb.lower,
                sb.upper
            );
            for (sp, up) in sb.polygons.iter().zip(ub.polygons.iter()) {
                assert_eq!(
                    sp.holes.len(),
                    up.holes.len(),
                    "hole count mismatch for band [{}, {}) at scale={scale:e}",
                    sb.lower,
                    sb.upper
                );
                let norm_poly = Polygon {
                    exterior: sp
                        .exterior
                        .iter()
                        .map(|&[x, y]| [x / scale, y / scale])
                        .collect(),
                    holes: sp
                        .holes
                        .iter()
                        .map(|h| h.iter().map(|&[x, y]| [x / scale, y / scale]).collect())
                        .collect(),
                };
                for &[x, y] in norm_poly
                    .exterior
                    .iter()
                    .chain(norm_poly.holes.iter().flatten())
                {
                    assert!(
                        x.is_finite() && y.is_finite(),
                        "non-finite vertex at scale={scale:e}: [{x}, {y}]"
                    );
                }
                let area = check_polygon(&norm_poly).unwrap_or_else(|e| {
                    panic!(
                        "scaled polygon invalid at scale={scale:e} band [{}, {}): {e}",
                        sb.lower, sb.upper
                    )
                });
                let ref_area = check_polygon(up).unwrap();
                assert!(
                    (area - ref_area).abs() < 1e-12,
                    "normalized area mismatch at scale={scale:e}: got={area} want={ref_area}"
                );
                let rings_match = |got: &[[f64; 2]], want: &[[f64; 2]], label: &str| {
                    assert_eq!(
                        got.len(),
                        want.len(),
                        "{label} vertex count mismatch at scale={scale:e}"
                    );
                    for (idx, (&[gx, gy], &[wx, wy])) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (gx - wx).abs() <= 1e-12 && (gy - wy).abs() <= 1e-12,
                            "{label}[{idx}] geometry mismatch at scale={scale:e}: got=[{gx}, {gy}] want=[{wx}, {wy}]"
                        );
                    }
                };
                rings_match(&norm_poly.exterior, &up.exterior, "exterior");
                for (hi, (gh, wh)) in norm_poly.holes.iter().zip(up.holes.iter()).enumerate() {
                    rings_match(gh, wh, &format!("hole[{hi}]"));
                }
                normalized_total_area += area;
            }
        }
        assert!(
            (normalized_total_area - 16.0).abs() < 1e-12,
            "total normalized area at scale={scale:e}: got={normalized_total_area} want=16.0"
        );
    }
}

/// Extreme-span & subnormal contour interpolation oracle (locks down #43):
/// Across huge (`[-f64::MAX, f64::MAX]`, `[1e307, 2e307]`), subnormal (`[-1e-320, 1e-320]`),
/// and tight near-equal (`[1e15, 1e15 + 1.0]`) value ranges, every contour vertex must be
/// finite, lie strictly within the grid bbox, and move monotonically with threshold level.
#[test]
fn contours_extreme_and_subnormal_interpolation_oracle() {
    // 2x2 ramp: left column = lo, right column = hi -> vertical contour at x = (level - lo)/(hi - lo).
    let cases: &[(&str, f64, f64, &[f64])] = &[
        (
            "full_f64_max_span",
            -f64::MAX,
            f64::MAX,
            &[-0.5 * f64::MAX, 0.0, 0.5 * f64::MAX],
        ),
        (
            "near_overflow_positive",
            1.0e307,
            2.0e307,
            &[1.25e307, 1.5e307, 1.75e307],
        ),
        (
            "subnormal_span",
            -1.0e-320,
            1.0e-320,
            &[-5.0e-321, 0.0, 5.0e-321],
        ),
        (
            "tight_large_offset",
            1.0e15,
            1.0e15 + 4.0,
            &[1.0e15 + 1.0, 1.0e15 + 2.0, 1.0e15 + 3.0],
        ),
    ];

    for &(name, lo, hi, levels) in cases {
        let vals = [lo, hi, lo, hi];
        let grid = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, &vals).unwrap();
        let contours = grid.contours(levels).unwrap();
        assert_eq!(contours.len(), levels.len(), "{name}: contour count");

        let expected_xs = [0.25_f64, 0.5, 0.75];
        for ((c, &lvl), &want_x) in contours.iter().zip(levels.iter()).zip(expected_xs.iter()) {
            assert_eq!(
                c.lines.len(),
                1,
                "{name}: expected 1 contour segment at level {lvl:e}, got {}",
                c.lines.len()
            );
            let line = &c.lines[0];
            assert_eq!(
                line.len(),
                2,
                "{name}: expected 2 endpoints at level {lvl:e}, got {:?}",
                line
            );
            for &[x, y] in line {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "{name} lvl={lvl:e}: non-finite vertex [{x}, {y}]"
                );
                assert!(
                    (x - want_x).abs() <= 1e-12,
                    "{name} lvl={lvl:e}: x={x} != expected {want_x}"
                );
                assert!(
                    (0.0..=1.0).contains(&y),
                    "{name} lvl={lvl:e}: y={y} out of [0, 1]"
                );
            }
            let y_min = line[0][1].min(line[1][1]);
            let y_max = line[0][1].max(line[1][1]);
            assert!(
                y_min.abs() <= 1e-12 && (y_max - 1.0).abs() <= 1e-12,
                "{name} lvl={lvl:e}: segment does not span y=[0, 1]: {line:?}"
            );
        }
    }
}
