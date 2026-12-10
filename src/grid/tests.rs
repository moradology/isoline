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
    let classes = cells.polygonize(crate::Limits::UNLIMITED).unwrap();
    assert_eq!(classes.len(), 2);
    assert!(NodeGrid::vertices(bbox, 3, 1, [1.0, 2.0, 2.0].as_slice()).is_err());
    let one = CellGrid::new([0.0, 0.0, 1.0, 1.0], 1, 1, vec![5.0]).unwrap();
    assert_eq!(one.polygonize(crate::Limits::UNLIMITED).unwrap().len(), 1);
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
    let borrowed = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, &vals[..]).unwrap();
    let owned = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vals.clone()).unwrap();
    assert_eq!(borrowed, owned);
    assert!(matches!(borrowed.raster.values, Cow::Borrowed(_)));
    assert_eq!(borrowed.finite_min_max(), Some((0.0, 3.0)));
    let nodata = NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![f64::NAN; 4]).unwrap();
    assert_eq!(nodata.finite_min_max(), None);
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
