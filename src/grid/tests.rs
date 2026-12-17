use super::*;

#[test]
fn grid_error_equality_ignores_zero_sign_and_nan_sign_and_payload() {
    for (a, b) in [
        (-0.0, 0.0),
        (f64::NAN, -f64::NAN),
        (f64::NAN, f64::from_bits(f64::NAN.to_bits() ^ 1)),
    ] {
        let bbox = |x| GridError::NonFiniteBbox {
            bbox: [f64::INFINITY, x, 1.0, 1.0],
        };
        let steps = |x| GridError::InvalidCellSize {
            step_x: x,
            step_y: x,
        };
        assert_eq!(bbox(a), bbox(b));
        assert_eq!(steps(a), steps(b));
    }
}

type Ctor = fn([f64; 4], usize, usize, Vec<f64>) -> Result<Raster<'static>, GridError>;

const CTORS: [Ctor; 3] = [
    |b, w, h, v| NodeGrid::pixel_centers(b, w, h, v).map(|g| g.raster),
    |b, w, h, v| NodeGrid::vertices(b, w, h, v).map(|g| g.raster),
    |b, w, h, v| CellGrid::new(b, w, h, v).map(|g| g.raster),
];

#[test]
fn bbox_validation_rejects_nonfinite_collapsed_inverted_and_overflowing_extents() {
    let vals = || vec![0.0; 4];
    for ctor in CTORS {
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
        // Cell size below the f64 resolution at the bbox magnitude collapses adjacent nodes.
        assert!(matches!(
            ctor([1e17, 0.0, 1e17 + 16.0, 2.0], 4, 4, vec![0.0; 16]),
            Err(GridError::InvalidCellSize { .. })
        ));
    }
    // Nodes exactly one ulp apart (2^52 and 2^52 + 1) are representable and must be accepted.
    let big = 4_503_599_627_370_496.0_f64;
    assert!(NodeGrid::vertices([big, 0.0, big + 1.0, 2.0], 2, 2, vals()).is_ok());
}

#[test]
fn grid_dimension_validation_returns_typed_errors() {
    let bbox = [0.0, 0.0, 1.0, 1.0];
    assert_eq!(
        NodeGrid::pixel_centers(bbox, 1, 2, vec![0.0; 2]).unwrap_err(),
        GridError::TooSmall {
            width: 1,
            height: 2,
            min_side: 2
        }
    );
    assert_eq!(
        NodeGrid::vertices(bbox, 2, 1, vec![0.0; 2]).unwrap_err(),
        GridError::TooSmall {
            width: 2,
            height: 1,
            min_side: 2
        }
    );
    assert_eq!(
        CellGrid::new(bbox, 0, 0, Vec::<f64>::new()).unwrap_err(),
        GridError::TooSmall {
            width: 0,
            height: 0,
            min_side: 1
        }
    );
    assert_eq!(
        NodeGrid::vertices(bbox, 2, 2, vec![0.0; 3]).unwrap_err(),
        GridError::LengthMismatch {
            len: 3,
            width: 2,
            height: 2
        }
    );
    // Too large is checked before the (impossible) backing length.
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(
            CellGrid::new(bbox, usize::MAX, 1, Vec::<f64>::new()).unwrap_err(),
            GridError::TooLarge {
                width: usize::MAX,
                height: 1
            }
        );
        let i32_limit = i32::MAX as usize + 1;
        assert!(matches!(
            CellGrid::new(bbox, i32_limit, 1, Vec::<f64>::new()),
            Err(GridError::TooLarge { .. })
        ));
        // Node grids accept the full u32 range (this one fails on length instead).
        assert!(matches!(
            NodeGrid::vertices(bbox, i32_limit, 2, Vec::<f64>::new()),
            Err(GridError::LengthMismatch { .. })
        ));
    }
}

#[test]
fn single_row_and_column_are_valid_cell_grids_but_not_node_grids() {
    let bbox = [0.0, 0.0, 3.0, 1.0];
    let cells = CellGrid::new(bbox, 3, 1, [1.0, 2.0, 2.0].as_slice()).unwrap();
    assert_eq!((cells.width(), cells.height()), (3, 1));
    assert_eq!(cells.values(), [1.0, 2.0, 2.0]);
    let classes = cells
        .polygonize_with_limits(crate::Limits::UNLIMITED)
        .unwrap();
    assert_eq!(classes.len(), 2);
    assert!(NodeGrid::vertices(bbox, 3, 1, [1.0, 2.0, 2.0].as_slice()).is_err());
    let one = CellGrid::new([0.0, 0.0, 1.0, 1.0], 1, 1, vec![5.0]).unwrap();
    assert_eq!(
        one.polygonize_with_limits(crate::Limits::UNLIMITED)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn registration_places_points_at_centres_edges_or_corners() {
    let bbox = [10.0, 20.0, 14.0, 24.0];
    let vals = vec![0.0; 4];
    let centers = NodeGrid::pixel_centers(bbox, 2, 2, vals.clone()).unwrap();
    assert_eq!(centers.raster.node_xy(0, 0), [11.0, 23.0]);
    assert_eq!(centers.raster.node_xy(1, 1), [13.0, 21.0]);
    let vertices = NodeGrid::vertices(bbox, 2, 2, vals.clone()).unwrap();
    assert_eq!(vertices.raster.node_xy(0, 0), [10.0, 24.0]);
    assert_eq!(vertices.raster.node_xy(1, 1), [14.0, 20.0]);
    let cells = CellGrid::new(bbox, 2, 2, vals).unwrap();
    assert_eq!(cells.raster.node_xy(0, 0), [10.0, 24.0]);
    assert_eq!(cells.raster.node_xy(2, 2), [14.0, 20.0]);
}

#[test]
fn borrowed_and_owned_values_are_equivalent() {
    let vals = vec![0.0, 1.0, 2.0, 3.0];
    let borrowed = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, &vals).unwrap();
    let sliced = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, &vals[..]).unwrap();
    let owned = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vals.clone()).unwrap();
    let from_arr_ref =
        NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, &[0.0, 1.0, 2.0, 3.0]).unwrap();
    assert_eq!(borrowed, sliced);
    assert_eq!(borrowed, owned);
    assert_eq!(borrowed, from_arr_ref);
    assert!(matches!(borrowed.raster.values, Cow::Borrowed(_)));
    assert!(matches!(from_arr_ref.raster.values, Cow::Borrowed(_)));
    assert_eq!(borrowed.finite_min_max(), Some((0.0, 3.0)));
    let nodata = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![f64::NAN; 4]).unwrap();
    assert_eq!(nodata.finite_min_max(), None);
}

#[test]
fn bbox_struct_and_grid_bbox_accessors_roundtrip() {
    let bbox = Bbox::new(-10.0, 20.0, 30.0, 50.0);
    assert_eq!(bbox.width(), 40.0);
    assert_eq!(bbox.height(), 30.0);
    assert_eq!(bbox.to_array(), [-10.0, 20.0, 30.0, 50.0]);
    assert_eq!(bbox, [-10.0, 20.0, 30.0, 50.0]);
    assert_eq!([-10.0, 20.0, 30.0, 50.0], bbox);
    assert_eq!(bbox.to_string(), "[-10, 20, 30, 50]");

    let vals = vec![1.0, f64::NAN, 5.0, -2.0];
    let pc = NodeGrid::pixel_centers(bbox, 2, 2, &vals).unwrap();
    let vx = NodeGrid::vertices(bbox, 2, 2, &vals).unwrap();
    let cg = CellGrid::new(bbox, 2, 2, &vals).unwrap();
    assert_eq!(pc.bbox(), bbox);
    assert_eq!(vx.bbox(), bbox);
    assert_eq!(cg.bbox(), bbox);
    assert_eq!(cg.finite_min_max(), Some((-2.0, 5.0)));

    let all_nan = CellGrid::new(bbox, 2, 2, &[f64::NAN; 4]).unwrap();
    assert_eq!(all_nan.finite_min_max(), None);
}

#[test]
fn f32_grids_match_f64_extraction_without_conversion_copy() {
    let f32_vals: Vec<f32> = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
    let f64_vals: Vec<f64> = f32_vals.iter().map(|&v| f64::from(v)).collect();
    let bbox = Bbox::new(0.0, 0.0, 100.0, 100.0);

    let g32 = NodeGrid::vertices(bbox, 3, 3, &f32_vals).unwrap();
    let g64 = NodeGrid::vertices(bbox, 3, 3, &f64_vals).unwrap();
    assert!(matches!(g32.raster.values, Cow::Borrowed(_)));
    assert_eq!(g32.bbox(), bbox);
    assert_eq!(g32.finite_min_max(), Some((0.0, 10.0)));
    assert_eq!(g32.contours(&[5.0]).unwrap(), g64.contours(&[5.0]).unwrap());
    assert_eq!(
        g32.isobands(&[0.0, 5.0, 15.0]).unwrap(),
        g64.isobands(&[0.0, 5.0, 15.0]).unwrap()
    );

    let pc32 = NodeGrid::pixel_centers(bbox, 3, 3, f32_vals.clone()).unwrap();
    let pc64 = NodeGrid::pixel_centers(bbox, 3, 3, f64_vals.clone()).unwrap();
    assert_eq!(
        pc32.contours(&[5.0]).unwrap(),
        pc64.contours(&[5.0]).unwrap()
    );

    let c32 = CellGrid::new(bbox, 3, 3, &f32_vals).unwrap();
    let c64 = CellGrid::new(bbox, 3, 3, &f64_vals).unwrap();
    assert!(matches!(c32.raster.values, Cow::Borrowed(_)));
    assert_eq!(c32.finite_min_max(), Some((0.0, 10.0)));
    assert_eq!(c32.polygonize().unwrap(), c64.polygonize().unwrap());
}

#[test]
fn outer_nodes_return_the_supplied_bbox_edges() {
    // `maxx - minx` rounds to 1e16, so `origin + step * 1` would reconstruct x = 0, not 1.
    let bbox = [-1e16, -1e16, 1.0, 1.0];
    let g = NodeGrid::vertices(bbox, 2, 2, vec![0.0; 4]).unwrap();
    assert_eq!(g.raster.node_xy(1, 0)[0], 1.0);
    assert_eq!(g.raster.node_xy(0, 1)[1], -1e16);
    assert_eq!(g.raster.node_xy(0, 0), [-1e16, 1.0]);
    let c = CellGrid::new(bbox, 1, 1, vec![0.0]).unwrap();
    assert_eq!(c.raster.node_xy(1, 1), [1.0, -1e16]);
}

#[test]
fn coincident_reconstructed_boundaries_are_rejected_across_all_layouts_and_axes() {
    let e = f64::EPSILON;
    // X-axis coincident boundaries (`step = 2*e/3` rounds cols 1 and 2 to `1.0 + e`).
    assert!(matches!(
        CellGrid::new([1.0, 0.0, 1.0 + 2.0 * e, 1.0], 3, 1, &[1.0, 2.0, 3.0]),
        Err(GridError::InvalidCellSize { .. })
    ));
    assert!(matches!(
        NodeGrid::vertices([1.0, 0.0, 1.0 + 2.0 * e, 1.0], 4, 2, vec![0.0; 8]),
        Err(GridError::InvalidCellSize { .. })
    ));
    assert!(matches!(
        NodeGrid::pixel_centers([1.0, 0.0, 1.0 + 2.0 * e, 1.0], 3, 2, vec![0.0; 6]),
        Err(GridError::InvalidCellSize { .. })
    ));

    // Y-axis coincident boundaries (`step = 2*e/3` rounds rows 1 and 2 to `1.0 + e`).
    assert!(matches!(
        CellGrid::new([0.0, 1.0, 1.0, 1.0 + 2.0 * e], 1, 3, &[1.0, 2.0, 3.0]),
        Err(GridError::InvalidCellSize { .. })
    ));
    assert!(matches!(
        NodeGrid::vertices([0.0, 1.0, 1.0, 1.0 + 2.0 * e], 2, 4, vec![0.0; 8]),
        Err(GridError::InvalidCellSize { .. })
    ));
    assert!(matches!(
        NodeGrid::pixel_centers([0.0, 1.0, 1.0, 1.0 + 2.0 * e], 2, 3, vec![0.0; 6]),
        Err(GridError::InvalidCellSize { .. })
    ));

    // Valid 1-ULP spacing produces strictly monotonic boundaries and must be accepted.
    let ok_cells = CellGrid::new([1.0, 0.0, 1.0 + 3.0 * e, 1.0], 3, 1, &[1.0, 2.0, 3.0]).unwrap();
    assert!(ok_cells.raster.node_xy(0, 0)[0] < ok_cells.raster.node_xy(1, 0)[0]);
    assert!(ok_cells.raster.node_xy(1, 0)[0] < ok_cells.raster.node_xy(2, 0)[0]);
    assert!(ok_cells.raster.node_xy(2, 0)[0] < ok_cells.raster.node_xy(3, 0)[0]);

    // Valid small-step grids near 0 must still be accepted.
    assert!(CellGrid::new([0.0, 0.0, 1e-200, 1e-200], 4, 4, vec![0.0; 16]).is_ok());
    assert!(NodeGrid::vertices([0.0, 0.0, 1e-200, 1e-200], 4, 4, vec![0.0; 16]).is_ok());
    assert!(NodeGrid::pixel_centers([0.0, 0.0, 1e-200, 1e-200], 4, 4, vec![0.0; 16]).is_ok());
    assert!(CellGrid::new([0.0, 0.0, f64::from_bits(1), 1.0], 1, 1, &[1.0]).is_ok());
}

#[test]
fn subnormal_steps_check_the_snapped_endpoint() {
    // Six subnormal units over four intervals rounds the step up to two,
    // so the penultimate vertex coincides with the snapped endpoint.
    let values = [0.0; 10];
    let bbox = [0.0, 0.0, f64::from_bits(6), 1.0];
    assert!(matches!(
        NodeGrid::vertices(bbox, 5, 2, &values),
        Err(GridError::InvalidCellSize { .. })
    ));
    let bbox = [0.0, 0.0, f64::from_bits(7), 1.0];
    assert!(NodeGrid::vertices(bbox, 5, 2, &values).is_ok());
}

fn node_grid(vals: Vec<f64>, w: usize, h: usize) -> NodeGrid<'static> {
    NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], w, h, vals).unwrap()
}

#[test]
fn levels_every_spans_range_with_absolute_multiples() {
    let g = node_grid(vec![-0.3, 0.0, 2.1, 4.9], 2, 2);
    assert_eq!(g.levels_every(2.0).unwrap(), vec![0.0, 2.0, 4.0]);
    let g = node_grid(vec![-4.0, -1.0, 0.0, 6.0], 2, 2);
    assert_eq!(
        g.levels_every(2.0).unwrap(),
        vec![-4.0, -2.0, 0.0, 2.0, 4.0, 6.0]
    );
    // Zero level is +0.0 even when ceil(min / interval) is -0.0.
    let g = node_grid(vec![-0.5, 0.5, 0.1, 0.2], 2, 2);
    let lv = g.levels_every(1.0).unwrap();
    assert_eq!(lv, vec![0.0]);
    assert!(lv[0].is_sign_positive());
}

#[test]
fn levels_every_excludes_products_rounded_outside_the_range() {
    // Both divisions round to integers, but 3 * 0.3 < 0.9 and 17 * 0.1 > 1.7.
    for (min, max, interval) in [
        (0.9, 1.0, 0.3),
        (1.65, 1.7, 0.1),
        (-1.0, -0.9, 0.3),
        (-1.7, -1.65, 0.1),
    ] {
        let g = node_grid(vec![min, max, min, max], 2, 2);
        assert_eq!(g.levels_every(interval).unwrap(), [], "[{min}, {max}]");
    }

    // The same rounded products lie just inside these bounds.
    let g = node_grid(vec![-0.9, -0.1, 0.1, 0.9], 2, 2);
    assert_eq!(
        g.levels_every(0.3).unwrap(),
        [-3.0 * 0.3, -0.6, -0.3, 0.0, 0.3, 0.6, 3.0 * 0.3]
    );
}

#[test]
fn levels_every_counts_only_in_range_products_toward_the_limit() {
    // The valid indices are 4 through 65_539 inclusive.
    let g = node_grid(vec![0.9, 1.0, 2.0, 19_661.7], 2, 2);
    let levels = g.levels_every(0.3).unwrap();
    assert_eq!(levels.len(), 65_536);
    assert_eq!(levels[0], 1.2);
    assert_eq!(levels[65_535], 19_661.7);
    assert!(levels.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn levels_every_keeps_decimal_upper_endpoint() {
    let g = NodeGrid::vertices([0., 0., 1., 1.], 2, 2, vec![4.2, 4.3, 4.2, 4.3]).unwrap();
    assert_eq!(g.levels_every(0.1).unwrap(), [4.2, 4.3]);
}

#[test]
fn levels_every_keeps_decimal_lower_endpoint() {
    let g = NodeGrid::vertices([0., 0., 1., 1.], 2, 2, vec![-4.3, -4.2, -4.3, -4.2]).unwrap();
    assert_eq!(g.levels_every(0.1).unwrap(), [-4.3, -4.2]);
}

#[test]
fn levels_every_deduplicates_rounded_multiples() {
    // Above 2^53 the spacing is 2, so some multiples of 1.5 round alike.
    let base = 2.0_f64.powi(53);
    let values = vec![base + 2.0, base + 4.0, base + 6.0, base + 8.0];
    let g = node_grid(values.clone(), 2, 2);
    assert_eq!(g.levels_every(1.5).unwrap(), values);
}

#[test]
fn levels_every_is_seam_exact_across_overlapping_tiles() {
    let a = node_grid(vec![0.07, 0.3, 1.1, 2.9], 2, 2);
    let b = node_grid(vec![0.9, 1.7, 2.2, 5.45], 2, 2);
    let (la, lb) = (a.levels_every(0.1).unwrap(), b.levels_every(0.1).unwrap());
    // Every level is exactly `k * interval`, independent of the tile's own range.
    for l in la.iter().chain(&lb) {
        let k = (l / 0.1).round();
        assert_eq!(l.to_bits(), (k * 0.1).to_bits());
    }
    // Overlap [0.9, 2.9] is covered by both tiles with bit-identical values.
    for k in 10..=28 {
        let want = (f64::from(k) * 0.1).to_bits();
        assert!(la.iter().any(|l| l.to_bits() == want), "a missing k={k}");
        assert!(lb.iter().any(|l| l.to_bits() == want), "b missing k={k}");
    }
}

#[test]
fn levels_every_ignores_nonfinite_and_handles_empty() {
    let g = node_grid(vec![f64::NAN, f64::INFINITY, 1.2, f64::NEG_INFINITY], 2, 2);
    assert_eq!(g.levels_every(1.0).unwrap(), Vec::<f64>::new());
    let g = node_grid(vec![f64::NAN; 4], 2, 2);
    assert!(g.levels_every(1.0).unwrap().is_empty());
    let g = node_grid(vec![1.2, 1.3, f64::NAN, 1.8], 2, 2);
    assert!(g.levels_every(10.0).unwrap().is_empty());
    assert_eq!(g.levels_every(0.5).unwrap(), vec![1.5]);
}

#[test]
fn levels_every_rejects_bad_intervals() {
    let g = node_grid(vec![0.0, 1.0, 2.0, 3.0], 2, 2);
    for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(g.levels_every(bad), Err(Error::InvalidInterval), "{bad}");
    }
    assert!(!Error::InvalidInterval.to_string().is_empty());
}

#[test]
fn levels_every_caps_level_count_without_allocating() {
    let g = node_grid(vec![0.0, 1.0, 2.0, 3.0], 2, 2);
    for tiny in [1e-300, 1e-5, 5e-324] {
        assert!(matches!(
            g.levels_every(tiny),
            Err(Error::LimitExceeded {
                resource: crate::Resource::Levels,
                ..
            })
        ));
    }
    assert_eq!(g.levels_every(3.0 / 65_000.0).unwrap().len(), 65_001);
    // Huge magnitudes beyond exact integer enumeration are refused, not duplicated.
    let g = node_grid(vec![1e300, 1e300, 1e300, 1e300], 2, 2);
    assert!(g.levels_every(1.0).is_err());
    let g = node_grid(vec![f64::MAX, -f64::MAX, 0.0, 0.0], 2, 2);
    assert!(g.levels_every(1e-10).is_err());
    assert!(g.levels_every(f64::MAX).unwrap().contains(&0.0));
    assert_eq!(
        Error::LimitExceeded {
            resource: crate::Resource::Levels,
            limit: 3
        }
        .to_string(),
        "level count exceeds cap (3)"
    );
}

#[test]
fn validity_borrows_both_buffers_and_filters_before_range_reduction() {
    let values = [-9.25f32, 1., 2., 103., f32::NAN, f32::INFINITY];
    let mask = [255, 1, 2, 0, 1, 1];
    let grid = NodeGrid::vertices([0., 0., 2., 1.], 3, 2, &values)
        .unwrap()
        .with_validity(&mask)
        .unwrap()
        .with_nodata(-9.25);
    assert!(std::ptr::eq(grid.values(), &values[..]));
    assert!(std::ptr::eq(grid.raster.validity.unwrap(), &mask[..]));
    assert_eq!(grid.finite_min_max(), Some((1., 2.)));
    assert_eq!(grid.levels_every(1.).unwrap(), [1., 2.]);
    assert_eq!(grid.with_validity(&[0; 6]).unwrap().finite_min_max(), None);
}

#[test]
fn masks_must_cover_exactly_one_byte_per_sample() {
    let bbox = [0., 0., 1., 1.];
    for len in [0, 3, 5] {
        let mask = vec![1; len];
        let err = GridError::MaskLengthMismatch { len, expected: 4 };
        assert_eq!(
            NodeGrid::vertices(bbox, 2, 2, vec![1.; 4])
                .unwrap()
                .with_validity(&mask)
                .unwrap_err(),
            err
        );
        assert_eq!(
            CellGrid::new(bbox, 2, 2, vec![1.; 4])
                .unwrap()
                .with_validity(&mask)
                .unwrap_err(),
            err
        );
    }
}

#[test]
fn default_bbox_is_zero() {
    assert_eq!(Bbox::default(), [0.0; 4]);
}

#[test]
fn constructors_infer_sample_type_from_input() {
    let bbox = [0., 0., 1., 1.];
    let samples = vec![1_f32; 4];
    macro_rules! check {
        ($values:expr, $scalar:ty) => {{
            let centers = NodeGrid::pixel_centers(bbox, 2, 2, $values).unwrap();
            let vertices = NodeGrid::vertices(bbox, 2, 2, $values).unwrap();
            let cells = CellGrid::new(bbox, 2, 2, $values).unwrap();
            for values in [centers.values(), vertices.values(), cells.values()] {
                assert_eq!(size_of_val(values), 4 * size_of::<$scalar>());
            }
        }};
    }
    check!(&samples, f32);
    check!(samples.clone(), f32);
    check!(&[1_f32; 4], f32);
    check!(samples.as_slice(), f32);
    check!(&[1_f64; 4][..], f64);
    check!(vec![1.0; 4], f64);
}
