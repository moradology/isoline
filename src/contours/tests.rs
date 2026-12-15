use crate::{CellGrid, Error, Limits, NodeGrid, Resource};

fn bilinear_sample_grid(grid: &NodeGrid<'_>, x: f64, y: f64) -> f64 {
    let r = &grid.raster;
    let fx = (x - r.origin_x) / r.step_x;
    let fy = (y - r.origin_y) / r.step_y;
    let c0 = (fx.floor() as isize).clamp(0, (grid.width() - 2) as isize) as usize;
    let r0 = (fy.floor() as isize).clamp(0, (grid.height() - 2) as isize) as usize;
    let tx = (fx - (c0 as f64)).clamp(0.0, 1.0);
    let ty = (fy - (r0 as f64)).clamp(0.0, 1.0);
    let w = grid.width();
    let v00 = grid.values()[r0 * w + c0];
    let v10 = grid.values()[r0 * w + c0 + 1];
    let v01 = grid.values()[(r0 + 1) * w + c0];
    let v11 = grid.values()[(r0 + 1) * w + c0 + 1];
    (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
}

#[test]
fn offset_ramp_and_asymmetric_saddle_cross_the_expected_edges() {
    let cell = |values| NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, values).unwrap();
    let z = 1e9;
    let ramp = cell(vec![z - 0.5, z + 0.5, z - 0.5, z + 0.5]);
    let lines = &ramp.contours_with_limits(&[z], Limits::UNLIMITED).unwrap()[0].lines;
    // Directed isoline keeps the high side (`x = 1`) on the right -> bottom to top.
    assert_eq!(lines, &[vec![[0.5, 0.0], [0.5, 1.0]]]);

    for scale in [1.0, 1e-200, 1e200] {
        let saddle = cell(vec![10.0 * scale, -4.0 * scale, -4.0 * scale, scale]);
        let levels = saddle
            .contours_with_limits(&[0.0], Limits::UNLIMITED)
            .unwrap();
        assert_eq!(levels[0].lines.len(), 2);
        for line in &levels[0].lines {
            assert_eq!(line.len(), 2);
            assert!(
                line.iter().any(|p| p[1] == 1.0) && line.iter().any(|p| p[0] == 0.0)
                    || line.iter().any(|p| p[1] == 0.0) && line.iter().any(|p| p[0] == 1.0)
            );
        }
        assert_eq!(
            saddle
                .isobands_with_limits(&[0.0, 11.0 * scale], Limits::UNLIMITED)
                .unwrap()[0]
                .polygons
                .len(),
            2
        );
    }
}

#[test]
fn analytical_gaussian_hill_produces_closed_rings_within_1e4() {
    let n = 81usize;
    let mut vals = Vec::with_capacity(n * n);
    for r in 0..n {
        let y = 1.0 - (r as f64) * (2.0 / ((n - 1) as f64));
        for c in 0..n {
            let x = -1.0 + (c as f64) * (2.0 / ((n - 1) as f64));
            vals.push(100.0 * (-3.0 * (x * x + y * y)).exp());
        }
    }
    let grid = NodeGrid::vertices([-1.0, -1.0, 1.0, 1.0], n, n, vals).unwrap();
    let levels = [20.0, 40.0, 60.0, 80.0];
    let extracted = grid.contours(&levels).unwrap();
    assert_eq!(extracted.len(), 4);
    for lvl in &extracted {
        assert_eq!(
            lvl.lines.len(),
            1,
            "level {} should yield 1 closed ring",
            lvl.level
        );
        let ring = &lvl.lines[0];
        assert!(ring.len() >= 8);
        assert_eq!(ring.first(), ring.last(), "ring must close topologically");
        for &[x, y] in ring {
            let bval = bilinear_sample_grid(&grid, x, y);
            assert!(
                (bval - lvl.level).abs() < 1e-4,
                "vertex ({x}, {y}) bilinear={bval} vs target={}",
                lvl.level
            );
        }
    }
}

#[test]
fn saddle_quad_disambiguates_and_nodata_holes_break_cleanly() {
    // Explicit 2x2 saddle `5` (`TR=10, BL=10, TL=0, BR=0` -> center=5.0)
    // At z=4.0 (< center=5.0), high ridge bridges TR-BL cleanly into 2 non-crossing lines.
    let saddle =
        NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.0, 10.0, 10.0, 0.0]).unwrap();
    let res_low = saddle
        .contours_with_limits(&[4.0], Limits::vertices(1000))
        .unwrap();
    assert_eq!(res_low[0].lines.len(), 2);

    // Nodata hole breaks loop cleanly into open chain without NaN coordinates.
    let vals = vec![
        0.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        10.0,
        f64::NAN,
        0.0, //
        0.0,
        10.0,
        10.0,
        0.0, //
        0.0,
        0.0,
        0.0,
        0.0, //
    ];
    let hole_grid = NodeGrid::vertices([0.0, 0.0, 3.0, 3.0], 4, 4, vals).unwrap();
    let res_hole = hole_grid
        .contours_with_limits(&[5.0], Limits::vertices(1000))
        .unwrap();
    assert!(!res_hole.is_empty());
    for line in &res_hole[0].lines {
        assert!(line.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
        assert_ne!(line.first(), line.last(), "hole must leave open polyline");
    }
}

#[test]
fn adjacent_vertex_aligned_tiles_share_exact_boundary_coordinates() {
    // Analytical tilted plane z(x, y) = 100*x + 50*y evaluated over two adjacent [0..1] and [1..2] tiles
    let n = 17usize;
    let eval_tile = |x0: f64, x1: f64| -> NodeGrid<'static> {
        let mut vals = Vec::with_capacity(n * n);
        for r in 0..n {
            let y = 1.0 - (r as f64) / ((n - 1) as f64);
            for c in 0..n {
                let x = x0 + (x1 - x0) * (c as f64) / ((n - 1) as f64);
                vals.push(100.0 * x + 50.0 * y);
            }
        }
        NodeGrid::vertices([x0, 0.0, x1, 1.0], n, n, vals).unwrap()
    };
    let g_left = eval_tile(0.0, 1.0);
    let g_right = eval_tile(1.0, 2.0);
    let c_left = g_left
        .contours_with_limits(&[125.0], Limits::vertices(10_000))
        .unwrap();
    let c_right = g_right
        .contours_with_limits(&[125.0], Limits::vertices(10_000))
        .unwrap();

    let left_seam = c_left[0]
        .lines
        .iter()
        .flat_map(|l| l.iter())
        .find(|p| (p[0] - 1.0).abs() < 1e-12)
        .expect("crossing on shared edge x=1.0 in left tile");
    let right_seam = c_right[0]
        .lines
        .iter()
        .flat_map(|l| l.iter())
        .find(|p| (p[0] - 1.0).abs() < 1e-12)
        .expect("crossing on shared edge x=1.0 in right tile");
    assert!((left_seam[0] - right_seam[0]).abs() < 1e-12);
    assert!((left_seam[1] - right_seam[1]).abs() < 1e-12);
}

fn checkerboard(n: usize) -> Vec<f64> {
    (0..n * n).map(|i| ((i / n + i % n) % 2) as f64).collect()
}

#[test]
fn non_finite_levels_are_rejected_with_their_index() {
    let grid = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            grid.contours_with_limits(&[0.5, bad], Limits::UNLIMITED),
            Err(Error::NonFiniteLevel { index: 1 })
        );
    }
    // Unsorted and repeated levels are fine for contours.
    let out = grid
        .contours_with_limits(&[0.75, 0.25, 0.25], Limits::UNLIMITED)
        .unwrap();
    let levels: Vec<f64> = out.iter().map(|c| c.level).collect();
    assert_eq!(levels, [0.75, 0.25, 0.25]);
}

#[test]
fn checkerboard_contours_fail_during_segment_collection() {
    let n = 256;
    let grid = NodeGrid::vertices([0.0, 0.0, n as f64, n as f64], n, n, checkerboard(n)).unwrap();
    let edges = Error::LimitExceeded {
        resource: Resource::Edges,
        limit: 1_000,
    };
    // Edge cap alone (vertex cap disabled) must trip during collection.
    let only_edges = Limits::UNLIMITED.with_max_edges(1_000);
    assert_eq!(grid.contours_with_limits(&[0.5], only_edges), Err(edges));
    // The derived edge cap also trips before any chains are emitted.
    assert_eq!(
        grid.contours_with_limits(&[0.5], Limits::vertices(1_000)),
        Err(Error::LimitExceeded {
            resource: Resource::Edges,
            limit: 8_000
        })
    );
    // Unlimited still succeeds on a small checkerboard.
    let small = NodeGrid::vertices([0.0, 0.0, 8.0, 8.0], 8, 8, checkerboard(8)).unwrap();
    assert!(
        !small
            .contours_with_limits(&[0.5], Limits::UNLIMITED)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn vertex_cap_is_enforced_uniformly_across_extractors() {
    // Edge cap disabled, so only the output-vertex budget can trip.
    let limits = Limits::vertices(5).with_max_edges(usize::MAX);
    let n = 8;
    let vals: Vec<f64> = checkerboard(n);
    let bbox = [0.0, 0.0, n as f64, n as f64];
    let vgrid = NodeGrid::vertices(bbox, n, n, &vals).unwrap();
    let pgrid = CellGrid::new(bbox, n, n, &vals).unwrap();

    let err = Error::LimitExceeded {
        resource: Resource::Vertices,
        limit: 5,
    };
    assert_eq!(vgrid.contours_with_limits(&[0.5], limits).unwrap_err(), err);
    assert_eq!(
        vgrid.isobands_with_limits(&[0.5, 2.0], limits).unwrap_err(),
        err
    );
    assert_eq!(pgrid.polygonize_with_limits(limits).unwrap_err(), err);

    let off = Limits::UNLIMITED;
    assert!(vgrid.contours_with_limits(&[0.5], off).is_ok());
    assert!(vgrid.isobands_with_limits(&[0.5, 2.0], off).is_ok());
    assert!(pgrid.polygonize_with_limits(off).is_ok());
}

#[test]
fn empty_output_does_not_reserve_per_level() {
    let grid = crate::NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.0; 4]).unwrap();
    let levels = vec![1.0; 1_000_000];
    let out = grid
        .contours_with_limits(&levels, crate::Limits::vertices(0))
        .unwrap();
    assert!(out.is_empty());
    assert_eq!(out.capacity(), 0);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn edge_slots_preserves_indices_at_and_above_u32_max() {
    use super::EdgeSlots;

    let at_u32_max = u32::MAX as usize;
    let above_u32_max = at_u32_max + 1;

    let mut slots = EdgeSlots::new(at_u32_max);
    assert_eq!(slots.single(), Some(at_u32_max));

    slots.push(above_u32_max);
    assert_eq!(slots.single(), None);
    assert_eq!(slots.0, [at_u32_max, above_u32_max]);
}

#[test]
fn nearly_equal_diagonals_preserve_saddle_topology() {
    // (n - 1)(n + 1) < n², although both products round to n².
    let n = 134_217_728.0;
    for scale in [1.0, 2.0_f64.powi(-600), 2.0_f64.powi(600)] {
        for (values, reflected) in [
            ([n - 1.0, -n, -n, n + 1.0], false),
            ([-n, n - 1.0, n + 1.0, -n], true),
        ] {
            let grid =
                NodeGrid::vertices([0., 0., 1., 1.], 2, 2, values.map(|v| v * scale).to_vec())
                    .unwrap();
            let lines = &grid.contours(&[0.]).unwrap()[0].lines;
            assert_eq!(lines.len(), 2);
            let top = lines
                .iter()
                .find(|line| line.iter().any(|p| p[1] == 1.))
                .unwrap();
            assert!(top.iter().any(|p| p[0] == if reflected { 1. } else { 0. }));
            let bands = grid.isobands(&[0., (n + 2.) * scale]).unwrap();
            assert_eq!(bands[0].polygons.len(), 2);
        }
    }
}

#[test]
fn saddle_accounts_for_rounding_when_subtracting_level() {
    let tiny = f64::from_bits(1);
    for v in [1.0, f64::MAX] {
        let corners = [v, -v, v, -v];
        // At zero the diagonals tie. Raising the level makes the
        // negative diagonal dominant even when v - tiny rounds to v.
        assert!(super::saddle_connected(corners, 0.));
        assert!(!super::saddle_connected(corners, tiny));
        assert!(super::saddle_connected(corners, -tiny));
    }
    assert!(super::saddle_connected([tiny, -tiny, tiny, -tiny], 0.));
    assert!(!super::saddle_connected(
        [tiny, -tiny, tiny, -2. * tiny],
        0.
    ));
}

#[test]
fn interp_edge_avoids_cancellation_near_far_endpoint_and_handles_overflow() {
    // Issue #37 reproduction: exact level-1 crossing on [-1e20, 0] with v0=1e20, v1=0 is x = -1.0.
    let grid =
        NodeGrid::vertices([-1e20, 0.0, 0.0, 1.0], 2, 2, vec![1e20, 0.0, 1e20, 0.0]).unwrap();
    let contours = grid.contours(&[1.0]).unwrap();
    assert_eq!(contours.len(), 1);
    assert_eq!(contours[0].lines.len(), 1);
    for pt in &contours[0].lines[0] {
        assert_eq!(
            pt[0], -1.0,
            "expected exact crossing at x = -1.0, got {pt:?}"
        );
    }

    // Isoband boundary vertices share the exact same crossing at x = -1.0 (use square aspect
    // so the world-space ring area is well above coordinate-magnitude shoelace noise).
    let band_grid =
        NodeGrid::vertices([-1e20, 0.0, 0.0, 1e20], 2, 2, vec![1e20, 0.0, 1e20, 0.0]).unwrap();
    let bands = band_grid.isobands(&[1.0, 1e21]).unwrap();
    assert_eq!(bands[0].polygons.len(), 1);
    assert!(
        bands[0].polygons[0].exterior.iter().any(|p| p[0] == -1.0),
        "expected isoband vertex at x = -1.0, got {:?}",
        bands[0].polygons[0].exterior
    );

    // Symmetry: swapping endpoints gives the exact same crossing when z is strictly closer to one side.
    let a = super::interp_edge([-1e20, 0.0], 1e20, [0.0, 1.0], 0.0, 1.0);
    let b = super::interp_edge([0.0, 1.0], 0.0, [-1e20, 0.0], 1e20, 1.0);
    assert_eq!(a, b);
    assert_eq!(a[0], -1.0);

    // Overflowing value span (v1 - v0 == inf) stays finite and accurate near either endpoint.
    let mid = super::interp_edge([0.0, 0.0], -f64::MAX, [10.0, 20.0], f64::MAX, 0.0);
    assert_eq!(mid, [5.0, 10.0]);
    let near_hi = super::interp_edge([0.0, 0.0], -f64::MAX, [1.0, 0.0], f64::MAX, f64::MAX * 0.75);
    assert!((near_hi[0] - 0.875).abs() < 1e-12, "got {near_hi:?}");

    // Overflowing coordinate span (p1 - p0 == inf) stays finite via convex combination.
    let wide = super::interp_edge([-f64::MAX, 0.0], 0.0, [f64::MAX, 0.0], 1.0, 0.25);
    assert!(wide[0].is_finite() && (wide[0] + 0.5 * f64::MAX).abs() < 1e295);

    // Monotonicity across the midpoint for both opposite-sign and same-sign coordinates.
    let e = f64::EPSILON;
    let m0 = super::interp_edge([-1.0, 0.0], -1.0, [1.0 + 3.0 * e, 0.0], 1.0 + e, 0.0);
    let m1 = super::interp_edge([-1.0, 0.0], -1.0, [1.0 + 3.0 * e, 0.0], 1.0 + e, e);
    assert!(
        m0[0] <= m1[0],
        "non-monotonic across midpoint: {m0:?} > {m1:?}"
    );
    // Endpoint-swap symmetry holds even at the midpoint.
    let m0_rev = super::interp_edge([1.0 + 3.0 * e, 0.0], 1.0 + e, [-1.0, 0.0], -1.0, 0.0);
    assert_eq!(m0, m0_rev);

    let s0 = super::interp_edge([5.0, 0.0], 0.0, [6.0, 0.0], 1.0, 0.500_000_000_000_000_6);
    let s1 = super::interp_edge([5.0, 0.0], 0.0, [6.0, 0.0], 1.0, 0.500_000_000_000_000_7);
    assert!(s0[0] <= s1[0], "same-sign non-monotonic: {s0:?} > {s1:?}");

    let sm0 = super::interp_edge([0.001, 0.0], -1.0, [4.0, 0.0], 1.0 + e, 0.0);
    let sm1 = super::interp_edge([0.001, 0.0], -1.0, [4.0, 0.0], 1.0 + e, e);
    assert!(
        sm0[0] <= sm1[0],
        "same-sign midpoint non-monotonic: {sm0:?} > {sm1:?}"
    );
    let sm0_rev = super::interp_edge([4.0, 0.0], 1.0 + e, [0.001, 0.0], -1.0, 0.0);
    assert_eq!(sm0, sm0_rev);

    // Same-sign cancellation resistance near the smaller-magnitude endpoint.
    let same_sign_far = super::interp_edge([1e20, 0.0], 1e20, [1.0, 0.0], 0.0, 1.0);
    assert_eq!(same_sign_far[0], 2.0);

    // Avoid both complete and partial (subnormal) underflow when d / span is subnormal or zero.
    let underflow = super::interp_edge([0.0, 0.0], 0.0, [1e300, 0.0], 1e300, 1e-100);
    assert_eq!(underflow[0], 1e-100);
    let subnormal_w = super::interp_edge([0.0, 0.0], 0.0, [1e300, 0.0], 1e300, 3e-24);
    assert_eq!(subnormal_w[0], 3e-24);

    // Subnormal weight combined with huge coordinate and span < 1 must not overflow `coord / span`.
    let tiny = f64::from_bits(1);
    let sub_overflow = super::interp_edge([0.0, 0.0], 0.0, [f64::MAX, 0.0], 0.5, tiny);
    assert!(
        (sub_overflow[0] - (tiny * 2.0) * f64::MAX).abs() <= 1e-29,
        "expected ~1.776e-15, got {sub_overflow:?}"
    );
    let sub_overflow_hi = super::interp_edge([0.0, 0.0], 0.0, [f64::MAX, 0.0], 0.5, 1e-300);
    assert!(
        sub_overflow[0] < sub_overflow_hi[0],
        "expected monotonic growth: {sub_overflow:?} vs {sub_overflow_hi:?}"
    );

    // When both `d / span` and `coord / span` are subnormal, stay monotonic across the
    // normal/subnormal weight boundary.
    let small_b = 2.0_f64.powi(-51);
    let sub_ratio_lo = super::interp_edge([0.0, 0.0], 0.0, [small_b, 0.0], f64::MAX, 3.0);
    let sub_ratio_hi = super::interp_edge([0.0, 0.0], 0.0, [small_b, 0.0], f64::MAX, 4.0);
    assert!(
        sub_ratio_lo[0] <= sub_ratio_hi[0],
        "subnormal-ratio non-monotonic: {sub_ratio_lo:?} > {sub_ratio_hi:?}"
    );
    assert_eq!(sub_ratio_lo[0], 2.0 * tiny);
    assert_eq!(sub_ratio_hi[0], 2.0 * tiny);

    // Subnormal value spans interpolate accurately.
    let sub = super::interp_edge([0.0, 0.0], 0.0, [4.0, 8.0], 4.0 * tiny, tiny);
    assert_eq!(sub, [1.0, 2.0]);
}

#[test]
fn threshold_tie_ridges_do_not_emit_degenerate_loops_or_spikes() {
    // 2-node ridge at exact contour level surrounded by lower values.
    let ridge = NodeGrid::vertices(
        [0.0, 0.0, 3.0, 2.0],
        4,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, //
        ],
    )
    .unwrap();
    assert!(ridge.contours(&[1.0]).unwrap().is_empty());

    // Real contour loop with an attached threshold-tie spike at z=1.0.
    let spiked = NodeGrid::vertices(
        [0.0, 0.0, 4.0, 3.0],
        5,
        4,
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, //
            0.0, 2.0, 1.0, 1.0, 0.0, //
            0.0, 2.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, 0.0, //
        ],
    )
    .unwrap();
    let res = spiked.contours(&[1.0]).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].lines.len(), 1);
    let ring = &res[0].lines[0];
    assert!(ring.len() >= 4);
    assert_eq!(ring.first(), ring.last());
    assert!(!ring.windows(3).any(|w| w[0] == w[2]));
    assert_ne!(ring[1], ring[ring.len() - 2]);
}

#[test]
fn contour_budget_corner_touch_has_no_output_vertices() {
    let grid = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    for limits in [
        Limits::vertices(1),
        Limits::vertices(0).with_max_edges(usize::MAX),
    ] {
        assert_eq!(grid.contours_with_limits(&[1.0], limits), Ok(vec![]));
    }
}

#[test]
fn contour_budget_collapsed_segment_still_costs_an_edge() {
    // Distinct edge crossings round to the same world coordinate at the high corner.
    let grid = NodeGrid::vertices([1.0, 1.0, 2.0, 2.0], 2, 2, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    let levels = [1.0_f64.next_down()];
    assert_eq!(
        grid.contours_with_limits(&levels, Limits::UNLIMITED),
        Ok(vec![])
    );
    assert_eq!(
        grid.contours_with_limits(&levels, Limits::UNLIMITED.with_max_edges(0)),
        Err(Error::LimitExceeded {
            resource: Resource::Edges,
            limit: 0
        })
    );
    assert_eq!(
        grid.contours_with_limits(&levels, Limits::vertices(0).with_max_edges(1)),
        Ok(vec![])
    );
}

#[test]
fn contour_budget_matches_surviving_vertices() {
    fn check(n: usize, values: &[f64], levels: &[f64]) {
        let grid = NodeGrid::vertices([1.0, 1.0, 2.0, 2.0], n, n, values).unwrap();
        let expected = grid
            .contours_with_limits(levels, Limits::UNLIMITED)
            .unwrap();
        let v: usize = expected.iter().flat_map(|c| &c.lines).map(Vec::len).sum();
        assert_eq!(
            grid.contours_with_limits(levels, Limits::vertices(v)),
            Ok(expected),
            "{values:?}"
        );
        if v > 0 {
            assert_eq!(
                grid.contours_with_limits(levels, Limits::vertices(v - 1)),
                Err(Error::LimitExceeded {
                    resource: Resource::Vertices,
                    limit: v - 1
                }),
                "{values:?}"
            );
        }
    }

    check(2, &[1., 0., 0., 0.], &[1.]);
    check(2, &[1., 0., 0., 1.], &[0.5]);
    check(2, &[0., 1., 0., 1.], &[0.25, 0.75]);
    // An open line with consecutive crossings that round to the center node.
    check(
        3,
        &[1., 1., 0., 0., 1., 0., 0., 0., 0.],
        &[1.0_f64.next_down()],
    );
    // A closed ring followed by a collapsed ring at the same peak.
    check(
        3,
        &[0., 0., 0., 0., 1., 0., 0., 0., 0.],
        &[0.5, 1.0_f64.next_down()],
    );
    let mut seed = 40_u32;
    for _ in 0..32 {
        let values = [(); 36].map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 30) as f64
        });
        check(6, &values, &[1., 2., 3.]);
    }
}

#[test]
fn exhaustive_level_segments_topology() {
    use super::{CellEdge, level_segments};

    let corners_for = |mask: u8, high: f64| -> [f64; 4] {
        let bit = |shift: u8| if (mask >> shift) & 1 != 0 { high } else { 0.0 };
        [bit(3), bit(2), bit(1), bit(0)]
    };
    let z = 1.0;

    // All 16 masks x both saddle center polarities (high=1.5 => avg < 1.0; high=2.5 => avg > 1.0).
    for mask in 0u8..16 {
        for high in [1.5, 2.5] {
            let c = corners_for(mask, high);
            let mut segs = Vec::new();
            level_segments(mask, c, z, |u, v| segs.push((u, v)));

            let mut counts = [0usize; 4];
            for &(u, v) in &segs {
                assert_ne!(
                    u as usize, v as usize,
                    "degenerate segment for mask={mask} high={high}"
                );
                counts[u as usize] += 1;
                counts[v as usize] += 1;
            }
            let crosses = [
                (c[0] >= z) != (c[1] >= z), // Top
                (c[1] >= z) != (c[2] >= z), // Right
                (c[2] >= z) != (c[3] >= z), // Bottom
                (c[3] >= z) != (c[0] >= z), // Left
            ];
            for edge in 0..4 {
                assert_eq!(
                    counts[edge],
                    usize::from(crosses[edge]),
                    "edge count mismatch mask={mask} high={high} edge={edge}"
                );
            }
        }
    }

    // All 256 horizontal and 256 vertical adjacent-cell corner assignments x saddle polarities:
    // the shared interior edge must have matching opposite-direction crossings.
    for bits in 0u8..=255 {
        let b = |i: u8| ((bits >> i) & 1) != 0;
        let to_mask = |tl: bool, tr: bool, br: bool, bl: bool| -> u8 {
            ((tl as u8) << 3) | ((tr as u8) << 2) | ((br as u8) << 1) | (bl as u8)
        };
        for high in [1.5, 2.5] {
            // Horizontal pair: left cell (0,1,4,3), right cell (1,2,5,4); shared edge Right/Left.
            let ml = to_mask(b(0), b(1), b(4), b(3));
            let mr = to_mask(b(1), b(2), b(5), b(4));
            let (mut l_out, mut l_in, mut r_out, mut r_in) = (0, 0, 0, 0);
            level_segments(ml, corners_for(ml, high), z, |u, v| {
                if matches!(u, CellEdge::Right) {
                    l_in += 1;
                }
                if matches!(v, CellEdge::Right) {
                    l_out += 1;
                }
            });
            level_segments(mr, corners_for(mr, high), z, |u, v| {
                if matches!(u, CellEdge::Left) {
                    r_in += 1;
                }
                if matches!(v, CellEdge::Left) {
                    r_out += 1;
                }
            });
            assert_eq!(l_out, r_in, "horiz out/in mismatch bits={bits} high={high}");
            assert_eq!(r_out, l_in, "horiz in/out mismatch bits={bits} high={high}");

            // Vertical pair: top cell (0,1,3,2), bottom cell (2,3,5,4); shared edge Bottom/Top.
            let mt = to_mask(b(0), b(1), b(3), b(2));
            let mb = to_mask(b(2), b(3), b(5), b(4));
            let (mut t_out, mut t_in, mut b_out, mut b_in) = (0, 0, 0, 0);
            level_segments(mt, corners_for(mt, high), z, |u, v| {
                if matches!(u, CellEdge::Bottom) {
                    t_in += 1;
                }
                if matches!(v, CellEdge::Bottom) {
                    t_out += 1;
                }
            });
            level_segments(mb, corners_for(mb, high), z, |u, v| {
                if matches!(u, CellEdge::Top) {
                    b_in += 1;
                }
                if matches!(v, CellEdge::Top) {
                    b_out += 1;
                }
            });
            assert_eq!(t_out, b_in, "vert out/in mismatch bits={bits} high={high}");
            assert_eq!(b_out, t_in, "vert in/out mismatch bits={bits} high={high}");
        }
    }
}
