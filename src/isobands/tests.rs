use super::*;
use crate::geom::shoelace_2x_f64;
use crate::{NodeGrid, Resource};

#[test]
fn plateau_belongs_to_the_band_starting_at_its_value() {
    let cell = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![1.0; 4]).unwrap();
    let bands = cell
        .isobands_with_limits(&[0.0, 1.0, 2.0], Limits::UNLIMITED)
        .unwrap();
    assert_eq!(bands.len(), 1);
    assert_eq!((bands[0].lower, bands[0].upper), (1.0, 2.0));
    assert_eq!(shoelace_2x_f64(&bands[0].polygons[0].exterior).abs(), 2.0);
}

#[test]
fn analytical_gaussian_hill_isobands_conserve_domain_area_and_nest_donuts() {
    let n = 65usize;
    let mut vals = Vec::with_capacity(n * n);
    for r in 0..n {
        let y = 1.0 - (r as f64) * (2.0 / ((n - 1) as f64));
        for c in 0..n {
            let x = -1.0 + (c as f64) * (2.0 / ((n - 1) as f64));
            vals.push(100.0 * (-3.0 * (x * x + y * y)).exp());
        }
    }
    let grid = NodeGrid::vertices([-1.0, -1.0, 1.0, 1.0], n, n, vals).unwrap();
    let breaks = [0.0, 20.0, 40.0, 60.0, 80.0, 120.0];
    let bands = grid
        .isobands_with_limits(&breaks, Limits::vertices(500_000))
        .unwrap();
    assert_eq!(bands.len(), 5);

    // Bands [20,40), [40,60), [60,80) are donuts -> 1 exterior + 1 hole!
    for b in &bands[1..=3] {
        assert_eq!(b.polygons.len(), 1);
        assert_eq!(
            b.polygons[0].holes.len(),
            1,
            "band [{}, {}) should have 1 exterior + 1 hole",
            b.lower,
            b.upper
        );
    }
    // Top peak [80, 120) has 1 exterior + 0 holes.
    assert_eq!(bands[4].polygons.len(), 1);
    assert!(bands[4].polygons[0].holes.is_empty());

    // Exact area conservation across [-1, 1] x [-1, 1] (domain area = 4.0):
    let mut total_area = 0.0f64;
    for band in &bands {
        for poly in &band.polygons {
            let ext_a = (shoelace_2x_f64(&poly.exterior) * 0.5).abs();
            let hole_a: f64 = poly
                .holes
                .iter()
                .map(|h| (shoelace_2x_f64(h) * 0.5).abs())
                .sum();
            assert!(ext_a > hole_a);
            total_area += ext_a - hole_a;
        }
    }
    assert!(
        (total_area - 4.0).abs() < 1e-9,
        "isobands area {total_area} != domain area 4.0"
    );
}

#[test]
fn saddle_and_double_saddle_isobands_conserve_area_with_zero_gaps() {
    // Explicit 2x2 saddle: TL=0, TR=10, BR=0, BL=10 -> center=5.0
    let grid = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.0, 10.0, 10.0, 0.0]).unwrap();
    let breaks = [-1.0, 3.0, 7.0, 11.0];
    let bands = grid
        .isobands_with_limits(&breaks, Limits::vertices(10_000))
        .unwrap();
    assert_eq!(bands.len(), 3);
    // Middle band [3, 7) spans the double saddle cleanly into 1 octagon.
    assert_eq!(bands[1].polygons.len(), 1);
    assert_eq!(bands[1].polygons[0].exterior.len(), 9); // 8 vertices + closing vertex

    let mut total_area = 0.0;
    for b in &bands {
        for poly in &b.polygons {
            let ext_a = (shoelace_2x_f64(&poly.exterior) * 0.5).abs();
            total_area += ext_a;
        }
    }
    assert!(
        (total_area - 1.0).abs() < 1e-12,
        "double-saddle area {total_area} != 1.0"
    );
}

#[test]
fn checkerboard_isobands_fail_during_segment_collection() {
    let n = 256;
    let vals: Vec<f64> = (0..n * n).map(|i| ((i / n + i % n) % 2) as f64).collect();
    let grid = NodeGrid::vertices([0.0, 0.0, n as f64, n as f64], n, n, vals).unwrap();
    assert_eq!(
        grid.isobands_with_limits(&[0.5, 2.0], Limits::UNLIMITED.with_max_edges(1_000)),
        Err(Error::LimitExceeded {
            resource: Resource::Edges,
            limit: 1_000
        })
    );
    // `Limits::vertices` derives an edge budget (`8 * max`), which bounds collection memory
    // before any output vertex exists.
    assert_eq!(
        grid.isobands_with_limits(&[0.5, 2.0], Limits::vertices(1_000)),
        Err(Error::LimitExceeded {
            resource: Resource::Edges,
            limit: 8_000
        })
    );
    // With the edge cap lifted, the vertex cap still trips on the surviving output rings.
    assert_eq!(
        grid.isobands_with_limits(
            &[0.5, 2.0],
            Limits::vertices(1_000).with_max_edges(usize::MAX)
        ),
        Err(Error::LimitExceeded {
            resource: Resource::Vertices,
            limit: 1_000
        })
    );
}

#[test]
fn breaks_must_be_finite_and_strictly_increasing() {
    let grid = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    let run = |breaks: &[f64]| grid.isobands_with_limits(breaks, Limits::UNLIMITED);
    assert_eq!(
        run(&[0.0, f64::NAN]),
        Err(Error::NonFiniteLevel { index: 1 })
    );
    assert_eq!(
        run(&[f64::NEG_INFINITY, 1.0]),
        Err(Error::NonFiniteLevel { index: 0 })
    );
    assert_eq!(
        run(&[0.0, 2.0, 1.0]),
        Err(Error::UnsortedBreaks { index: 2 })
    );
    assert_eq!(
        run(&[0.0, 1.0, 1.0]),
        Err(Error::UnsortedBreaks { index: 2 })
    );
    assert_eq!(run(&[]), Ok(Vec::new()));
    assert_eq!(run(&[1.0]), Ok(Vec::new()));
    assert_eq!(run(&[-1.0, 10.0]).unwrap().len(), 1);
}

#[test]
fn exteriors_are_ccw_and_holes_cw_in_world_space_rfc7946() {
    // A ring of 1s around a 0 centre: the [0.5, 2) band is a donut.
    let vals = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 1.0, 1.0, 0.0, //
        0.0, 1.0, 0.0, 1.0, 0.0, //
        0.0, 1.0, 1.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let grid = NodeGrid::vertices([0.0, 0.0, 4.0, 4.0], 5, 5, vals).unwrap();
    let bands = grid
        .isobands_with_limits(&[0.5, 2.0], Limits::UNLIMITED)
        .unwrap();
    let poly = &bands[0].polygons[0];
    assert_eq!(poly.holes.len(), 1);
    assert!(
        shoelace_2x_f64(&poly.exterior) > 0.0,
        "exterior must be CCW (RFC 7946, Y-up)"
    );
    assert!(
        shoelace_2x_f64(&poly.holes[0]) < 0.0,
        "hole must be CW (RFC 7946, Y-up)"
    );
}

#[test]
fn collapsed_band_cancels_coincident_boundaries_and_keeps_resolvable_sliver() {
    // Concentric 0/1 rings. Both thresholds round to the same corners except
    // along x=0 and y=0. Coincident shells and holes must cancel (#88).
    let n = 8;
    let vals: Vec<f64> = (0..n * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            (r.min(c).min(n - 1 - r).min(n - 1 - c) % 2) as f64
        })
        .collect();
    let breaks = [
        -1000.0,
        f64::from_bits(95),
        f64::from_bits(531_424_751_801_860_096),
    ];
    let grid = NodeGrid::vertices([0.0, 0.0, 7.0, 7.0], n, n, vals).unwrap();
    let bands = grid
        .isobands_with_limits(&breaks, Limits::UNLIMITED)
        .unwrap();
    let thin = &bands[1];
    assert_eq!(thin.polygons.len(), 1);
    let sliver = &thin.polygons[0];
    assert!(sliver.holes.is_empty());
    // Two length-5 strips, two half-width end triangles and the diagonal
    // corner (width minus a negligible quadratic correction).
    let width = breaks[2] - breaks[1];
    assert_eq!(shoelace_2x_exact_f64(&sliver.exterior).0, 24.0 * width);
}

#[test]
fn band_narrower_than_coordinate_resolution_yields_no_noise_polygons() {
    // No node equals 0, so both boundaries of [0, 1.3e-320) round onto the 0-isoline and the
    // traced rings are zero-width out-and-back paths whose computed area is rounding noise.
    let cells = [
        -34.5, -34.5, -34.5, 49.5, 49.5, 49.5, 49.5, 49.5, 49.5, 49.5, -44.5,
    ];
    let n = 20;
    let vals: Vec<f64> = (0..n * n).map(|i| cells[i % cells.len()]).collect();
    let grid = NodeGrid::vertices([0.0, 0.0, 19.0, 19.0], n, n, vals).unwrap();
    let bands = grid
        .isobands_with_limits(&[-23.0, 0.0, f64::from_bits(2562)], Limits::UNLIMITED)
        .unwrap();
    assert_eq!(bands.len(), 1);
    assert_eq!((bands[0].lower, bands[0].upper), (-23.0, 0.0));
}

#[test]
fn hair_thin_annulus_nests_its_hole_despite_near_coincident_boundaries() {
    // Breaks just above 0 make the [lo, hi) band a hair-thin annulus around the 0-valued
    // nodes: its outer and inner rings coincide except for denormal offsets along col 0, so
    // a test point on the hole's boundary is ill-conditioned.
    let cells = [43.5, -64.0, -0.5, -0.5, -0.5, -0.5, 0.0, 47.5];
    let (w, h) = (11, 17);
    let vals: Vec<f64> = (0..w * h).map(|i| cells[i % cells.len()]).collect();
    let grid = NodeGrid::vertices([0.0, 0.0, 10.0, 16.0], w, h, vals).unwrap();
    let breaks = [
        -1000.0,
        f64::from_bits(1_090_543_598),
        f64::from_bits(254_396_807_995),
        1000.0,
    ];
    let bands = grid
        .isobands_with_limits(&breaks, Limits::UNLIMITED)
        .unwrap();
    let total: f64 = bands
        .iter()
        .flat_map(|b| &b.polygons)
        .map(|p| {
            let net = shoelace_2x_f64(&p.exterior)
                + p.holes.iter().map(|h| shoelace_2x_f64(h)).sum::<f64>();
            assert!(
                net >= -1e-9,
                "polygon area must be non-negative (CCW, Y-up): {net}"
            );
            0.5 * net
        })
        .sum();
    assert!((total - 160.0).abs() < 1e-9, "area {total} != 160");
}

#[test]
fn rings_that_collapse_in_world_coordinates_are_not_emitted() {
    // A 1.45e-101 offset survives next to grid row 0 in index space but vanishes in north-up
    // world space (`top - 1e-101 == top`): such rings must not come out with zero area.
    let (w, h) = (9, 6);
    let vals: Vec<f64> = (0..w * h).map(|i| ((i / w + i % w) % 2) as f64).collect();
    let grid = NodeGrid::vertices([0.0, 0.0, 8.0, 5.0], w, h, vals).unwrap();
    let tiny = f64::from_bits(3_098_544_980_684_046_336);
    let bands = grid
        .isobands_with_limits(&[-1000.0, tiny, 1000.0], Limits::UNLIMITED)
        .unwrap();
    for poly in bands.iter().flat_map(|b| &b.polygons) {
        assert!(shoelace_2x_f64(&poly.exterior) > 0.0, "{poly:?}");
        for hole in &poly.holes {
            assert!(shoelace_2x_f64(hole) < 0.0, "{poly:?}");
        }
    }
}

#[test]
fn translated_grid_keeps_its_isoband() {
    let off = (1u64 << 50) as f64;
    let grid = NodeGrid::vertices([off, 0.0, off + 1.0, 1.0], 2, 2, vec![0.5; 4]).unwrap();
    let bands = grid
        .isobands_with_limits(&[0.0, 1.0], Limits::UNLIMITED)
        .unwrap();
    assert_eq!(bands.len(), 1);
    assert_eq!(bands[0].polygons.len(), 1);
    assert_eq!(shoelace_2x_f64(&bands[0].polygons[0].exterior).abs(), 2.0);
}

#[test]
fn empty_output_does_not_reserve_per_break_pair() {
    let grid = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.0; 4]).unwrap();
    let breaks: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    let out = grid
        .isobands_with_limits(&breaks, Limits::vertices(0))
        .unwrap();
    assert!(out.is_empty());
    assert_eq!(out.capacity(), 0);
}

#[test]
fn threshold_tie_cancels_antiparallel_border_spike_and_splits_pinch_junctions() {
    // 3x2 grid where the left cell [0,0; 1,1] has a threshold tie on the bottom border.
    // Antiparallel half-edges (BL->BR from lo=1 and BR->BL from border) must cancel so
    // band [1, 2) emits a clean triangle with no repeated vertex or zero-width spike.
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
    let band12 = bands
        .iter()
        .find(|b| b.lower == 1.0 && b.upper == 2.0)
        .expect("band [1, 2)");
    assert_eq!(band12.polygons.len(), 1);
    let ext = &band12.polygons[0].exterior;
    assert_eq!(ext.len(), 4, "expected simple triangle, got {ext:?}");
}

#[test]
fn extreme_scale_bboxes_preserve_isobands() {
    for bbox in [
        [0.0, 0.0, 1e-200, 1e-200],
        [0.0, 0.0, 1e200, 1e200],
        [-1e300, -1e300, 1e300, 1e300],
        [0.0, 0.0, 1e-200, 1e200],
    ] {
        // 3x3 peak in the center: produces a hole in band [0, 1) and an exterior in [1, 2).
        let vals = vec![
            0.5, 0.5, 0.5, //
            0.5, 1.5, 0.5, //
            0.5, 0.5, 0.5,
        ];
        let grid = NodeGrid::vertices(bbox, 3, 3, vals).unwrap();
        let bands = grid
            .isobands_with_limits(&[0.0, 1.0, 2.0], Limits::UNLIMITED)
            .unwrap();
        assert_eq!(bands.len(), 2, "expected 2 bands for bbox={bbox:?}");
        for band in &bands {
            assert_eq!(
                band.polygons.len(),
                1,
                "expected 1 polygon for band {:?} in bbox={bbox:?}",
                (band.lower, band.upper)
            );
            for poly in &band.polygons {
                assert_eq!(
                    crate::geom::shoelace_sign_f64(&poly.exterior),
                    1,
                    "exterior must be CCW for bbox={bbox:?}"
                );
                for hole in &poly.holes {
                    assert_eq!(
                        crate::geom::shoelace_sign_f64(hole),
                        -1,
                        "hole must be CW for bbox={bbox:?}"
                    );
                }
            }
        }
        assert_eq!(
            bands[0].polygons[0].holes.len(),
            1,
            "outer band should contain 1 hole for bbox={bbox:?}"
        );
        assert!(
            bands[1].polygons[0].holes.is_empty(),
            "inner peak band should have no holes for bbox={bbox:?}"
        );
    }
}

#[test]
fn long_thin_axis_aligned_and_diagonal_bands_are_preserved_while_zero_area_rings_are_rejected() {
    // Axis-aligned long thin band (32768 x 2^-20, exact area 0.03125).
    let w = 32769;
    let mut values = vec![0.0; w];
    values.extend(vec![1.0; w]);
    let grid = NodeGrid::vertices([0.0, 0.0, 32768.0, 1.0], w, 2, values).unwrap();
    let bands = grid
        .isobands_with_limits(&[0.5, 0.5 + 2f64.powi(-20)], Limits::UNLIMITED)
        .unwrap();
    assert_eq!(bands.len(), 1);
    assert_eq!(bands[0].polygons.len(), 1);
    let area = 0.5 * shoelace_2x_f64(&bands[0].polygons[0].exterior);
    assert!((area - 0.03125).abs() < 1e-12, "area {area} != 0.03125");

    // Diagonal long thin band where `max_dx * max_dy ~ L^2` triggers the exact expansion path.
    let n = 513usize;
    let mut diag = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            diag.push((r as f64) - (c as f64));
        }
    }
    let diag_grid = NodeGrid::vertices([0.0, 0.0, 512.0, 512.0], n, n, diag).unwrap();
    let eps = 2f64.powi(-40);
    let diag_bands = diag_grid
        .isobands_with_limits(&[0.5, 0.5 + eps], Limits::UNLIMITED)
        .unwrap();
    assert_eq!(diag_bands.len(), 1);
    assert_eq!(diag_bands[0].polygons.len(), 1);
    assert_eq!(
        crate::geom::shoelace_sign_f64(&diag_bands[0].polygons[0].exterior),
        1
    );

    // Exact out-and-back zero-area diagonal ring must still cancel identically to 0.
    let mut out_and_back = Vec::with_capacity(200);
    for i in 0..100 {
        let x = i as f64 + 0.3;
        out_and_back.push([x, x + 0.7]);
    }
    for i in (1..99).rev() {
        let x = i as f64 + 0.3;
        out_and_back.push([x, x + 0.7]);
    }
    assert_eq!(shoelace_2x_exact_f64(&out_and_back), (0.0, 0));
}

#[test]
fn bbox_index_matches_brute_force_containment() {
    // Deterministic LCG boxes, including nested, duplicate, and degenerate ones.
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) as f64 / f64::from(1u32 << 31) * 100.0
    };
    let mut boxes = Vec::new();
    for _ in 0..500 {
        let (x, y, w, h) = (next(), next(), next() * 0.2, next() * 0.2);
        boxes.push([x, y, x + w, y + h]);
    }
    boxes.push([0.0, 0.0, 200.0, 200.0]);
    boxes.push(boxes[3]);
    boxes.push([50.0, 50.0, 50.0, 50.0]);
    let index = BboxIndex::new(boxes.clone());
    let mut got = Vec::new();
    for _ in 0..2_000 {
        let p = [next() * 1.1, next() * 1.1];
        index.query(p, &mut got);
        got.sort_unstable();
        let want: Vec<usize> = (0..boxes.len())
            .filter(|&i| {
                let r = boxes[i];
                p[0] >= r[0] && p[0] <= r[2] && p[1] >= r[1] && p[1] <= r[3]
            })
            .collect();
        assert_eq!(got, want, "p={p:?}");
    }
    index.query([50.0, 50.0], &mut got);
    assert!(got.contains(&(boxes.len() - 1)));
    index.query([f64::NAN, 1.0], &mut got);
    assert!(got.is_empty());
    BboxIndex::new(Vec::new()).query([0.0, 0.0], &mut got);
    assert!(got.is_empty());
}

#[test]
fn extreme_fill_has_no_duplicate_vertices_or_spikes() {
    let bands = NodeGrid::vertices(
        [0., 0., 2., 2.],
        3,
        3,
        vec![0.5, 5., -3.4028e38, 0.5, 5., -3.4028e38, 0.5, 0.5, 0.5],
    )
    .unwrap()
    .isobands(&[0., 1.])
    .unwrap();
    for band in &bands {
        for poly in &band.polygons {
            for ring in std::iter::once(&poly.exterior).chain(&poly.holes) {
                for w in ring.windows(2) {
                    assert_ne!(w[0], w[1], "duplicate consecutive vertex in {ring:?}");
                }
                for w in ring.windows(3) {
                    assert_ne!(w[0], w[2], "A-B-A spike in {ring:?}");
                }
                // Closed ring: also check across the seam.
                let n = ring.len();
                if n > 3 {
                    assert_ne!(ring[n - 2], ring[1], "A-B-A spike across seam in {ring:?}");
                }
            }
        }
    }
}

/// Total output vertices (closing vertex included) across every ring of every band.
fn output_vertices(bands: &[Isoband]) -> usize {
    bands
        .iter()
        .flat_map(|b| &b.polygons)
        .map(|p| p.exterior.len() + p.holes.iter().map(Vec::len).sum::<usize>())
        .sum()
}

fn total_area(bands: &[Isoband]) -> f64 {
    bands
        .iter()
        .flat_map(|b| &b.polygons)
        .map(|p| {
            shoelace_2x_f64(&p.exterior).abs()
                - p.holes
                    .iter()
                    .map(|h| shoelace_2x_f64(h).abs())
                    .sum::<f64>()
        })
        .sum::<f64>()
        / 2.0
}

#[test]
fn issue_46_canceled_antiparallel_ties_do_not_consume_vertex_budget() {
    let grid =
        NodeGrid::vertices([0.0, 0.0, 2.0, 1.0], 3, 2, &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    for max in [0, 1] {
        let bands = grid
            .isobands_with_limits(&[1.0, 2.0], Limits::vertices(max))
            .unwrap();
        assert_eq!(output_vertices(&bands), 0);
    }
}

#[test]
fn issue_46_canceled_ties_still_charge_the_edge_budget() {
    // A tie column shared by two cells: each half-edge is cancelled by its partner from the
    // neighbouring cell, so the earlier half stays stored until ring assembly. No vertex is
    // output, but the stored segments are real memory and must still hit the edge cap.
    let grid =
        NodeGrid::vertices([0.0, 0.0, 2.0, 1.0], 3, 2, &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
    let breaks = [1.0, 2.0];
    let unlimited = grid
        .isobands_with_limits(&breaks, Limits::UNLIMITED)
        .unwrap();
    assert_eq!(output_vertices(&unlimited), 0);
    let only_vertices = Limits::vertices(0).with_max_edges(usize::MAX);
    assert_eq!(
        output_vertices(&grid.isobands_with_limits(&breaks, only_vertices).unwrap()),
        0
    );
    let edge_err = |limit| Error::LimitExceeded {
        resource: Resource::Edges,
        limit,
    };
    assert_eq!(
        grid.isobands_with_limits(&breaks, Limits::vertices(0)),
        Err(edge_err(0))
    );
    let mut first_ok = None;
    for cap in 0..64 {
        match grid.isobands_with_limits(&breaks, Limits::UNLIMITED.with_max_edges(cap)) {
            Ok(bands) => {
                assert_eq!(bands, unlimited);
                first_ok.get_or_insert(cap);
            }
            Err(e) => {
                assert_eq!(e, edge_err(cap));
                assert!(first_ok.is_none(), "edge cap must be monotone");
            }
        }
    }
    assert!(first_ok.unwrap() > 0);
}

#[test]
fn isoband_vertex_cap_is_exact_on_surviving_output_vertices() {
    let lcg = |seed: u64, n: usize, levels: u64| -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((x >> 33) % levels) as f64
            })
            .collect()
    };
    let mut cases: Vec<(NodeGrid<'static, f64>, Vec<f64>)> = vec![
        // #46: everything cancels.
        (
            NodeGrid::vertices(
                [0.0, 0.0, 2.0, 1.0],
                3,
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            )
            .unwrap(),
            vec![1.0, 2.0],
        ),
        // Tie column cancelled across cells (segments stored, nothing output).
        (
            NodeGrid::vertices(
                [0.0, 0.0, 2.0, 1.0],
                3,
                2,
                vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            )
            .unwrap(),
            vec![0.0, 1.0, 2.0],
        ),
        // Canceled border tie alongside a surviving triangle.
        (
            NodeGrid::vertices(
                [0.0, 0.0, 2.0, 1.0],
                3,
                2,
                vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            )
            .unwrap(),
            vec![0.0, 1.0, 2.0],
        ),
        // Plateau with a dip (band with a hole) and integer threshold ties.
        (
            NodeGrid::vertices(
                [0.0, 0.0, 4.0, 4.0],
                5,
                5,
                vec![
                    2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 0.0, 1.0, 2.0, 2.0,
                    1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
                ],
            )
            .unwrap(),
            vec![0.0, 0.5, 1.0, 2.0, 3.0],
        ),
    ];
    for seed in 0..12u64 {
        let (w, h) = (3 + (seed as usize % 5), 3 + (seed as usize % 4));
        let vals = lcg(seed, w * h, 3 + seed % 3);
        let breaks = vec![0.0, 1.0, 2.0, 3.0, 5.0];
        cases.push((
            NodeGrid::vertices([0.0, 0.0, w as f64, h as f64], w, h, vals).unwrap(),
            breaks,
        ));
    }

    let mut saw_zero = false;
    let mut saw_positive = false;
    for (i, (grid, breaks)) in cases.iter().enumerate() {
        let unlimited = grid
            .isobands_with_limits(breaks, Limits::UNLIMITED)
            .unwrap();
        let v = output_vertices(&unlimited);
        let at_cap = grid
            .isobands_with_limits(breaks, Limits::vertices(v))
            .unwrap_or_else(|e| panic!("case {i}: vertices({v}) failed: {e}"));
        assert_eq!(at_cap, unlimited, "case {i}");
        assert_eq!(total_area(&at_cap), total_area(&unlimited), "case {i}");
        if v == 0 {
            saw_zero = true;
        } else {
            saw_positive = true;
            assert_eq!(
                grid.isobands_with_limits(breaks, Limits::vertices(v - 1)),
                Err(Error::LimitExceeded {
                    resource: Resource::Vertices,
                    limit: v - 1
                }),
                "case {i}: V = {v}"
            );
        }
    }
    assert!(saw_zero && saw_positive);
}

#[test]
fn issue_46_immediate_cancellation_reclaims_empty_adj_buckets() {
    let mut scratch = BandScratch::new();
    for col in 0..256u32 {
        let u = TopoVertex::Corner { row: 1, col };
        let v = TopoVertex::Corner {
            row: 1,
            col: col + 1,
        };
        let pu = [col as f64, 1.0];
        let pv = [(col + 1) as f64, 1.0];
        scratch.push_seg(u, v, pu, pv, pu, pv);
        scratch.push_seg(v, u, pv, pu, pv, pu);
    }
    assert!(scratch.segs.is_empty());
    assert!(scratch.canceled.is_empty());
    assert!(
        scratch.out_adj.is_empty(),
        "empty adjacency buckets must be removed on cancellation"
    );
}

#[test]
fn rounded_band_pinch_retains_both_world_triangles() {
    // Both boundaries round to (1,1). A single polygon would visit that
    // point twice. Keep both lobes, even the one with a sub-pixel base.
    let grid = NodeGrid::vertices(
        [0., 0., 1., 3.],
        2,
        4,
        vec![0.0, 0.0, 0.1 + 0.2, 0.0, 1e20, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let bands = grid.isobands(&[0.3, 0.6]).expect("must not fail topology");
    let polys = &bands[0].polygons;
    assert_eq!(polys.len(), 2);
    for p in polys {
        assert!(p.holes.is_empty());
        assert_eq!(p.exterior.len(), 4);
        assert!(p.exterior.contains(&[1.0, 1.0]));
    }
    let mut areas = polys
        .iter()
        .map(|p| shoelace_2x_exact_f64(&p.exterior).0)
        .collect::<Vec<_>>();
    areas.sort_by(f64::total_cmp);
    let v = 0.1 + 0.2;
    assert_eq!(areas, [0.3 / 1e20, (v - 0.3) / v]);
}

#[test]
fn grid_rounding_preserves_world_triangle_73() {
    let values = [-1.0, -1.0, 0.0, 1e-17];
    let grid = NodeGrid::vertices([0.0, 0.0, 1.0, 1e17], 2, 2, &values[..]).unwrap();
    let bands = grid.isobands(&[0.0, 1.0]).unwrap();
    assert_eq!(bands.len(), 1);
    assert_eq!(bands[0].polygons.len(), 1);
    let poly = &bands[0].polygons[0];
    assert!(poly.holes.is_empty());
    assert_eq!(poly.exterior.len(), 4);
    assert_eq!(poly.exterior.first(), poly.exterior.last());
    assert_eq!(shoelace_2x_f64(&poly.exterior), 1.0);

    // Translating the same triangle makes its unit height vanish in world space too.
    let shifted = NodeGrid::vertices([0.0, 1e17, 1.0, 2e17], 2, 2, &values[..]).unwrap();
    assert!(shifted.isobands(&[0.0, 1.0]).unwrap().is_empty());
}

#[test]
fn grid_rounding_preserves_complementary_island_and_hole_73() {
    // All four crossings round to (1, 1) in the grid but form a diamond around
    // the world origin. Its two windings must cancel across neighboring bands.
    let mut values = [1.0; 9];
    values[4] = -1e-17;
    let grid = NodeGrid::vertices([-1e17, -1e17, 1e17, 1e17], 3, 3, &values[..]).unwrap();
    let bands = grid.isobands(&[-1.0, 0.0, 2.0]).unwrap();
    assert_eq!(bands.len(), 2);
    assert_eq!(bands[0].polygons.len(), 1);
    assert_eq!(bands[1].polygons.len(), 1);
    let island = &bands[0].polygons[0];
    let shell = &bands[1].polygons[0];
    assert_eq!(shell.holes.len(), 1);
    assert_eq!(shoelace_2x_f64(&island.exterior), 4.0);
    assert_eq!(shoelace_2x_f64(&shell.holes[0]), -4.0);
}

#[test]
fn grid_rounding_preserves_collapsed_annulus_73() {
    for n in [3, 5] {
        let mut values = vec![1.0; n * n];
        values[n * n / 2] = -3e-17;
        let grid = NodeGrid::vertices([-1e17, -1e17, 1e17, 1e17], n, n, values).unwrap();
        let bands = grid.isobands(&[-2e-17, -1e-17]).unwrap();
        assert_eq!(bands.len(), 1);
        assert_eq!(bands[0].polygons.len(), 1);
        let annulus = &bands[0].polygons[0];
        assert_eq!(annulus.holes.len(), 1);

        // The inner and outer diamonds have radii 1 and 2 on the 3x3 grid,
        // halved on the 5x5 grid. Twice a diamond's area is 4r².
        let inner = if n == 3 { 4.0 } else { 1.0 };
        assert!((shoelace_2x_f64(&annulus.exterior) - 4.0 * inner).abs() < 1e-13);
        assert!((shoelace_2x_f64(&annulus.holes[0]) + inner).abs() < 1e-13);
        for &p in &annulus.holes[0] {
            assert!(point_in_ring_2d(p, &annulus.exterior));
        }

        let full = grid.isobands(&[-4e-17, -2e-17, -1e-17, 2.0]).unwrap();
        assert_eq!(full.len(), 3);
        assert_eq!(full[1], bands[0]);
        assert_eq!(full[0].polygons.len(), 1);
        assert_eq!(full[2].polygons.len(), 1);
        assert!(full[0].polygons[0].holes.is_empty());
        assert_eq!(full[2].polygons[0].holes.len(), 1);
        assert!((shoelace_2x_f64(&full[0].polygons[0].exterior) - inner).abs() < 1e-13);
        assert!((shoelace_2x_f64(&full[2].polygons[0].holes[0]) + 4.0 * inner).abs() < 1e-13);
    }
}

#[test]
fn collapsed_holes_choose_the_smallest_enclosing_world_ring() {
    // Two concentric annuli project to the same grid node. The outer hole's
    // interior point also lies in the smaller island, which cannot own it.
    fn diamond(r: f64, hole: bool) -> TracedRing {
        let mut world = vec![[r, 0.0], [0.0, -r], [-r, 0.0], [0.0, r], [r, 0.0]];
        if hole {
            world.reverse();
        }
        TracedRing {
            world,
            grid: vec![[1.0, 1.0]; 5],
            area2: if hole { -0.0 } else { 0.0 },
            noise: 0.0,
            visible: true,
        }
    }

    let polygons = nest_rings(vec![
        diamond(4.0, false),
        diamond(3.0, true),
        diamond(2.0, false),
        diamond(1.0, true),
    ])
    .unwrap();
    assert_eq!(polygons.len(), 2);
    for poly in polygons {
        assert_eq!(poly.holes.len(), 1);
        let outer = poly.exterior[0][0];
        assert_eq!(poly.holes[0][0][0], outer - 1.0);
    }
}

#[test]
fn exhaustive_isoband_cell_and_pair_topology() {
    let levels = [0.0_f64, 1.5, 3.0];
    let check_grid = |w: usize, h: usize, vals: &[f64]| {
        let grid =
            NodeGrid::vertices([0.0, 0.0, (w - 1) as f64, (h - 1) as f64], w, h, vals).unwrap();
        let bands = grid.isobands(&[1.0, 2.0]).unwrap();
        for band in &bands {
            for poly in &band.polygons {
                assert!(poly.exterior.len() >= 4, "short exterior for {vals:?}");
                assert_eq!(poly.exterior.first(), poly.exterior.last());
                assert!(
                    shoelace_2x_with_bound(&poly.exterior).0 > 0.0,
                    "exterior not CCW for {vals:?}"
                );
                for hole in &poly.holes {
                    assert!(hole.len() >= 4, "short hole for {vals:?}");
                    assert_eq!(hole.first(), hole.last());
                    assert!(
                        shoelace_2x_with_bound(hole).0 < 0.0,
                        "hole not CW for {vals:?}"
                    );
                }
            }
        }
    };

    // All 3^4 = 81 single-cell band class patterns.
    for mut code in 0..81usize {
        let mut vals = [0.0; 4];
        for v in &mut vals {
            *v = levels[code % 3];
            code /= 3;
        }
        check_grid(2, 2, &vals);
    }

    // All 3^6 = 729 horizontal (3x2) and 729 vertical (2x3) adjacent-cell band pairs.
    for mut code in 0..729usize {
        let mut vals = [0.0; 6];
        for v in &mut vals {
            *v = levels[code % 3];
            code /= 3;
        }
        check_grid(3, 2, &vals);
        check_grid(2, 3, &vals);
    }
}

#[test]
fn outgoing_edges_preserve_swap_order_across_overflow() {
    assert_eq!(size_of::<OutEdges>(), size_of::<Vec<usize>>());
    let mut edges = OutEdges::default();
    edges.push(7);
    assert!(matches!(edges, OutEdges::One(7)));
    edges.push(3);
    assert!(matches!(edges, OutEdges::Two([7, 3])));
    edges.push(9);
    assert!(matches!(edges, OutEdges::Many(_)));
    edges.push(4);
    assert_eq!(edges.swap_remove(1), 3);
    assert_eq!(edges.as_slice(), &[7, 4, 9]);
    assert_eq!(edges.swap_remove(0), 7);
    assert!(matches!(edges, OutEdges::Two([9, 4])));
    assert_eq!(edges.swap_remove(0), 9);
    assert_eq!(edges.as_slice(), &[4]);
    edges.push(5);
    assert_eq!(edges.swap_remove(1), 5);
    assert_eq!(edges.swap_remove(0), 4);
    assert!(edges.as_slice().is_empty());
}
