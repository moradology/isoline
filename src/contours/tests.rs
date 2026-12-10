use super::*;

fn bilinear_sample_grid(grid: &ContourGrid, x: f64, y: f64) -> f64 {
    let fx = (x - grid.origin_x) / grid.step_x;
    let fy = (y - grid.origin_y) / grid.step_y;
    let c0 = (fx.floor() as isize).clamp(0, (grid.width - 2) as isize) as usize;
    let r0 = (fy.floor() as isize).clamp(0, (grid.height - 2) as isize) as usize;
    let tx = (fx - (c0 as f64)).clamp(0.0, 1.0);
    let ty = (fy - (r0 as f64)).clamp(0.0, 1.0);
    let w = grid.width;
    let v00 = grid.values[r0 * w + c0];
    let v10 = grid.values[r0 * w + c0 + 1];
    let v01 = grid.values[(r0 + 1) * w + c0];
    let v11 = grid.values[(r0 + 1) * w + c0 + 1];
    (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
}

#[test]
fn offset_ramp_and_asymmetric_saddle_cross_the_expected_edges() {
    let cell =
        |values| ContourGrid::from_vertex_corners([0.0, 0.0, 1.0, 1.0], 2, 2, values).unwrap();
    let z = 1e9;
    let ramp = cell(vec![z - 0.5, z + 0.5, z - 0.5, z + 0.5]);
    let lines = &march_contours(&ramp, &[z], 0).unwrap()[0].lines;
    assert_eq!(lines, &[vec![[0.5, 1.0], [0.5, 0.0]]]);

    for scale in [1.0, 1e-200, 1e200] {
        let saddle = cell(vec![10.0 * scale, -4.0 * scale, -4.0 * scale, scale]);
        let levels = march_contours(&saddle, &[0.0], 0).unwrap();
        assert_eq!(levels[0].lines.len(), 2);
        for line in &levels[0].lines {
            assert_eq!(line.len(), 2);
            assert!(
                line.iter().any(|p| p[1] == 1.0) && line.iter().any(|p| p[0] == 0.0)
                    || line.iter().any(|p| p[1] == 0.0) && line.iter().any(|p| p[0] == 1.0)
            );
        }
        assert_eq!(
            crate::march_isobands(&saddle, &[0.0, 11.0 * scale], 0).unwrap()[0]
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
    let grid = ContourGrid::from_vertex_corners([-1.0, -1.0, 1.0, 1.0], n, n, vals).unwrap();
    let levels = [20.0, 40.0, 60.0, 80.0];
    let extracted = march_contours(&grid, &levels, DEFAULT_MAX_CONTOUR_VERTICES).unwrap();
    assert_eq!(extracted.len(), 4);
    for lvl in &extracted {
        assert_eq!(
            lvl.lines.len(),
            1,
            "level {} should yield 1 closed ring",
            lvl.elevation
        );
        let ring = &lvl.lines[0];
        assert!(ring.len() >= 8);
        assert_eq!(ring.first(), ring.last(), "ring must close topologically");
        for &[x, y] in ring {
            let bval = bilinear_sample_grid(&grid, x, y);
            assert!(
                (bval - lvl.elevation).abs() < 1e-4,
                "vertex ({x}, {y}) bilinear={bval} vs target={}",
                lvl.elevation
            );
        }
    }
}

#[test]
fn saddle_quad_disambiguates_and_nodata_holes_break_cleanly() {
    // Explicit 2x2 saddle `5` (`TR=10, BL=10, TL=0, BR=0` -> center=5.0)
    // At z=4.0 (< center=5.0), high ridge bridges TR-BL cleanly into 2 non-crossing lines.
    let saddle =
        ContourGrid::from_vertex_corners([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.0, 10.0, 10.0, 0.0])
            .unwrap();
    let res_low = march_contours(&saddle, &[4.0], 1000).unwrap();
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
    let hole_grid = ContourGrid::from_vertex_corners([0.0, 0.0, 3.0, 3.0], 4, 4, vals).unwrap();
    let res_hole = march_contours(&hole_grid, &[5.0], 1000).unwrap();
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
    let eval_tile = |x0: f64, x1: f64| -> ContourGrid {
        let mut vals = Vec::with_capacity(n * n);
        for r in 0..n {
            let y = 1.0 - (r as f64) / ((n - 1) as f64);
            for c in 0..n {
                let x = x0 + (x1 - x0) * (c as f64) / ((n - 1) as f64);
                vals.push(100.0 * x + 50.0 * y);
            }
        }
        ContourGrid::from_vertex_corners([x0, 0.0, x1, 1.0], n, n, vals).unwrap()
    };
    let g_left = eval_tile(0.0, 1.0);
    let g_right = eval_tile(1.0, 2.0);
    let c_left = march_contours(&g_left, &[125.0], 10_000).unwrap();
    let c_right = march_contours(&g_right, &[125.0], 10_000).unwrap();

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

#[test]
fn malformed_contour_grid_struct_literals_return_err_without_panicking() {
    let short_values = ContourGrid {
        width: 4,
        height: 4,
        origin_x: 0.0,
        origin_y: 4.0,
        step_x: 1.0,
        step_y: -1.0,
        values: vec![1.0, 2.0, 3.0],
    };
    assert!(march_contours(&short_values, &[1.5], 0).is_err());
    assert!(crate::march_isobands(&short_values, &[0.0, 2.0], 0).is_err());
    assert!(crate::polygonize_grid(&short_values, 0).is_err());

    let tiny = ContourGrid {
        width: 1,
        height: 1,
        origin_x: 0.0,
        origin_y: 1.0,
        step_x: 1.0,
        step_y: -1.0,
        values: vec![5.0],
    };
    assert!(march_contours(&tiny, &[5.0], 0).is_err());
    assert!(crate::march_isobands(&tiny, &[0.0, 10.0], 0).is_err());
    // 1x1 grid is valid for discrete pixel polygonization.
    assert_eq!(crate::polygonize_grid(&tiny, 0).unwrap().len(), 1);

    let zero = ContourGrid {
        width: 0,
        height: 0,
        origin_x: 0.0,
        origin_y: 0.0,
        step_x: 1.0,
        step_y: -1.0,
        values: Vec::new(),
    };
    assert!(march_contours(&zero, &[0.0], 0).is_err());
    assert!(crate::march_isobands(&zero, &[0.0, 1.0], 0).is_err());
    assert!(crate::polygonize_grid(&zero, 0).unwrap().is_empty());
}

fn checkerboard(n: usize) -> Vec<f64> {
    (0..n * n).map(|i| ((i / n + i % n) % 2) as f64).collect()
}

#[test]
fn bbox_validation_rejects_nonfinite_collapsed_inverted_and_overflowing_extents() {
    let vals = || vec![0.0; 4];
    type Ctor = fn([f64; 4], usize, usize, Vec<f64>) -> Result<ContourGrid, GridError>;
    let ctors: [Ctor; 3] = [
        ContourGrid::try_from_pixel_centers,
        ContourGrid::try_from_pixel_classes,
        ContourGrid::try_from_vertex_corners,
    ];
    for ctor in ctors {
        assert!(ctor([0.0, 0.0, 2.0, 2.0], 2, 2, vals()).is_ok());
        for bad in [
            [f64::NAN, 0.0, 2.0, 2.0],
            [0.0, f64::NEG_INFINITY, 2.0, 2.0],
            [0.0, 0.0, f64::INFINITY, 2.0],
            [0.0, 0.0, 2.0, f64::NAN],
        ] {
            assert!(matches!(
                ctor(bad, 2, 2, vals()),
                Err(GridError::NonFiniteBbox { .. })
            ));
        }
        for bad in [
            [1.0, 0.0, 1.0, 2.0], // zero width
            [0.0, 1.0, 2.0, 1.0], // zero height
            [2.0, 0.0, 0.0, 2.0], // inverted x
            [0.0, 2.0, 2.0, 0.0], // inverted y
        ] {
            assert!(matches!(
                ctor(bad, 2, 2, vals()),
                Err(GridError::EmptyExtent { .. })
            ));
        }
        // Extent overflows f64 -> infinite cell size.
        assert!(matches!(
            ctor([-f64::MAX, 0.0, f64::MAX, 2.0], 2, 2, vals()),
            Err(GridError::InvalidCellSize { .. })
        ));
        // Subnormal extent underflows to a zero cell size.
        assert!(matches!(
            ctor([0.0, 0.0, 2.0, f64::from_bits(1)], 4, 4, vec![0.0; 16]),
            Err(GridError::InvalidCellSize { .. })
        ));
        // Nodes exactly one ulp apart (2^52 and 2^52 + 1) are representable and must be accepted.
        let big = 4_503_599_627_370_496.0_f64;
        assert!(
            ContourGrid::try_from_vertex_corners([big, 0.0, big + 1.0, 2.0], 2, 2, vals()).is_ok()
        );
        // Cell size below the f64 resolution at the bbox magnitude collapses adjacent nodes.
        assert!(matches!(
            ctor([1e17, 0.0, 1e17 + 16.0, 2.0], 4, 4, vec![0.0; 16]),
            Err(GridError::InvalidCellSize { .. })
        ));
    }
    // The legacy String-error constructors apply the same validation.
    assert!(ContourGrid::from_pixel_centers([0.0, 0.0, 0.0, 2.0], 2, 2, vals()).is_err());
    assert!(ContourGrid::from_pixel_classes([0.0, 0.0, f64::NAN, 2.0], 2, 2, vals()).is_err());
    assert!(ContourGrid::from_vertex_corners([0.0, 0.0, 2.0, -1.0], 2, 2, vals()).is_err());
}

#[test]
fn grid_dimension_validation_returns_typed_errors() {
    let bbox = [0.0, 0.0, 1.0, 1.0];
    assert_eq!(
        ContourGrid::try_from_pixel_centers(bbox, 1, 2, vec![0.0; 2]).unwrap_err(),
        GridError::TooSmall {
            width: 1,
            height: 2,
            min_side: 2
        }
    );
    assert_eq!(
        ContourGrid::try_from_pixel_classes(bbox, 0, 0, Vec::new()).unwrap_err(),
        GridError::TooSmall {
            width: 0,
            height: 0,
            min_side: 1
        }
    );
    assert_eq!(
        ContourGrid::try_from_vertex_corners(bbox, 2, 2, vec![0.0; 3]).unwrap_err(),
        GridError::LengthMismatch {
            len: 3,
            width: 2,
            height: 2
        }
    );
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        ContourGrid::try_from_pixel_classes(bbox, usize::MAX, 1, Vec::new()).unwrap_err(),
        GridError::TooLarge {
            width: usize::MAX,
            height: 1
        }
    );
}

#[test]
fn checkerboard_contours_fail_during_segment_collection() {
    let n = 256;
    let grid =
        ContourGrid::from_vertex_corners([0.0, 0.0, n as f64, n as f64], n, n, checkerboard(n))
            .unwrap();
    // Edge cap alone (vertex cap disabled) must trip during collection.
    let err = march_contours_with_limits(
        &grid,
        &[0.5],
        ExtractLimits {
            max_vertices: 0,
            max_edges: 1_000,
        },
    )
    .unwrap_err();
    assert!(err.contains("edge count exceeds cap (1000)"), "{err}");
    // Legacy vertex cap also trips early (every segment yields >= 1 vertex).
    let err = march_contours(&grid, &[0.5], 1_000).unwrap_err();
    assert!(err.contains("vertex count exceeds cap (1000)"), "{err}");
    // Unlimited still succeeds on a small checkerboard.
    let small =
        ContourGrid::from_vertex_corners([0.0, 0.0, 8.0, 8.0], 8, 8, checkerboard(8)).unwrap();
    assert!(
        !march_contours_with_limits(&small, &[0.5], ExtractLimits::UNLIMITED)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn extract_limits_derive_edge_budget_from_vertex_cap() {
    assert_eq!(
        ExtractLimits::from_max_vertices(10),
        ExtractLimits {
            max_vertices: 10,
            max_edges: 10 * DEFAULT_EDGES_PER_VERTEX
        }
    );
    assert_eq!(
        ExtractLimits::from_max_vertices(0),
        ExtractLimits::UNLIMITED
    );
    assert_eq!(
        ExtractLimits::from_max_vertices(usize::MAX).max_edges,
        usize::MAX
    );
    assert_eq!(
        ExtractLimits::default().max_vertices,
        DEFAULT_MAX_CONTOUR_VERTICES
    );
}

#[test]
fn vertex_cap_is_enforced_uniformly_across_extractors() {
    // Edge cap disabled, so only the output-vertex budget can trip.
    let limits = ExtractLimits {
        max_vertices: 5,
        max_edges: 0,
    };
    let n = 8;
    let vals: Vec<f64> = checkerboard(n);
    let bbox = [0.0, 0.0, n as f64, n as f64];
    let vgrid = ContourGrid::from_vertex_corners(bbox, n, n, vals.clone()).unwrap();
    let pgrid = ContourGrid::from_pixel_classes(bbox, n, n, vals).unwrap();

    let msg = "vertex count exceeds cap (5)";
    let err = march_contours_with_limits(&vgrid, &[0.5], limits).unwrap_err();
    assert!(err.starts_with("contour ") && err.contains(msg), "{err}");
    let err = crate::march_isobands_with_limits(&vgrid, &[0.5, 2.0], limits).unwrap_err();
    assert!(err.starts_with("isoband ") && err.contains(msg), "{err}");
    let err = crate::polygonize_grid_with_limits(&pgrid, limits).unwrap_err();
    assert!(err.starts_with("polygonize ") && err.contains(msg), "{err}");

    // `max_vertices == 0` disables the cap on every path.
    let off = ExtractLimits::UNLIMITED;
    assert!(march_contours_with_limits(&vgrid, &[0.5], off).is_ok());
    assert!(crate::march_isobands_with_limits(&vgrid, &[0.5, 2.0], off).is_ok());
    assert!(crate::polygonize_grid_with_limits(&pgrid, off).is_ok());
}
