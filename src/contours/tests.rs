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
    assert_eq!(lines, &[vec![[0.5, 1.0], [0.5, 0.0]]]);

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
    let vertices = Error::LimitExceeded {
        resource: Resource::Vertices,
        limit: 1_000,
    };
    // Edge cap alone (vertex cap disabled) must trip during collection.
    let only_edges = Limits::UNLIMITED.with_max_edges(1_000);
    assert_eq!(grid.contours_with_limits(&[0.5], only_edges), Err(edges));
    // The vertex cap also trips early (every segment yields >= 1 vertex).
    assert_eq!(
        grid.contours_with_limits(&[0.5], Limits::vertices(1_000)),
        Err(vertices)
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
