use super::*;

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
        CellGrid::new(bbox, 0, 0, Vec::new()).unwrap_err(),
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
            CellGrid::new(bbox, usize::MAX, 1, Vec::new()).unwrap_err(),
            GridError::TooLarge {
                width: usize::MAX,
                height: 1
            }
        );
        let i32_limit = i32::MAX as usize + 1;
        assert!(matches!(
            CellGrid::new(bbox, i32_limit, 1, Vec::new()),
            Err(GridError::TooLarge { .. })
        ));
        // Node grids accept the full u32 range (this one fails on length instead).
        assert!(matches!(
            NodeGrid::vertices(bbox, i32_limit, 2, Vec::new()),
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

    let g32 = NodeGrid::vertices_f32(bbox, 3, 3, &f32_vals).unwrap();
    let g64 = NodeGrid::vertices(bbox, 3, 3, &f64_vals).unwrap();
    assert!(matches!(g32.raster.values, Cow::Borrowed(_)));
    assert_eq!(g32.bbox(), bbox);
    assert_eq!(g32.finite_min_max(), Some((0.0, 10.0)));
    assert_eq!(g32.contours(&[5.0]).unwrap(), g64.contours(&[5.0]).unwrap());
    assert_eq!(
        g32.isobands(&[0.0, 5.0, 15.0]).unwrap(),
        g64.isobands(&[0.0, 5.0, 15.0]).unwrap()
    );

    let pc32 = NodeGrid::pixel_centers_f32(bbox, 3, 3, f32_vals.clone()).unwrap();
    let pc64 = NodeGrid::pixel_centers(bbox, 3, 3, f64_vals.clone()).unwrap();
    assert_eq!(
        pc32.contours(&[5.0]).unwrap(),
        pc64.contours(&[5.0]).unwrap()
    );

    let c32 = CellGrid::from_f32(bbox, 3, 3, &f32_vals).unwrap();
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
