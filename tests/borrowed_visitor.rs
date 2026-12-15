use isoline::{CellGrid, ContourScratch, Error, GridError, Limits, NodeGrid, Resource, Scalar};

const BBOX: [f64; 4] = [-7., -3., 11., 9.];

fn compare<T: Scalar>(
    grid: &NodeGrid<'_, T>,
    reference: &NodeGrid<'_>,
    scratch: &mut ContourScratch,
) {
    let levels = [1., 0., -0.5, 0., 10., 0.5, 0.5];
    let expected = reference.contours(&levels).unwrap();
    assert_eq!(grid.contours(&levels).unwrap(), expected);
    let mut lines = Vec::new();
    scratch
        .visit(grid, &levels, Limits::default(), |level, line| {
            lines.push((level, line.to_vec()))
        })
        .unwrap();
    // Independently march each level, bypassing the multi-level range index.
    let mut single = Vec::new();
    for level in levels {
        for contour in reference.contours(&[level]).unwrap() {
            for line in contour.lines {
                single.push((level, line));
            }
        }
    }
    assert_eq!(lines, single);
    assert_eq!(
        expected.iter().map(|c| c.lines.len()).sum::<usize>(),
        lines.len()
    );
    let breaks = [-3., -0.5, 0., 1., 3.];
    let bands = reference.isobands(&breaks).unwrap();
    assert_eq!(grid.isobands(&breaks).unwrap(), bands);
    let mut polygons = Vec::new();
    grid.visit_isobands(&breaks, |a, b, p| polygons.push((a, b, p.clone())))
        .unwrap();
    assert_eq!(
        polygons,
        bands
            .into_iter()
            .flat_map(|band| band
                .polygons
                .into_iter()
                .map(move |p| (band.lower, band.upper, p)))
            .collect::<Vec<_>>()
    );
}

#[test]
fn masked_saddles_rings_voids_and_chunk_boundaries_match_owned_nan() {
    let mut scratch = ContourScratch::default();
    for (w, h, values) in [
        (2, 2, vec![1., -1., -1., 1.]),
        (2, 2, vec![2., -1., -1., 1.]),
        (3, 3, vec![-1., -1., -1., -1., 2., -1., -1., -1., -1.]),
        (3, 3, vec![-1., 0., -1., -1., 0., -1., -1., 0., -1.]),
        (5, 5, vec![1.; 25]),
        (
            34,
            8,
            (0..272)
                .map(|i| match i {
                    16 | 85 => -9999.,
                    50 => f32::NAN,
                    155 => f32::INFINITY,
                    200 => f32::NEG_INFINITY,
                    _ => ((i * 17 + i / 34) % 5) as f32 - 2.,
                })
                .collect(),
        ),
    ] {
        let mut mask = vec![255; values.len()];
        if w >= 5 {
            mask[w * h / 2] = 0;
        }
        if w > 16 {
            mask[2 * w + 16] = 0;
        }
        let normalized: Vec<_> = values
            .iter()
            .zip(&mask)
            .map(|(&v, &m)| {
                if m == 0 || v == -9999. {
                    f64::NAN
                } else {
                    f64::from(v)
                }
            })
            .collect();
        let grid = NodeGrid::pixel_centers_f32(BBOX, w, h, &values)
            .unwrap()
            .with_nodata(-9999.)
            .with_validity(&mask)
            .unwrap();
        compare(
            &grid,
            &NodeGrid::pixel_centers(BBOX, w, h, normalized.clone()).unwrap(),
            &mut scratch,
        );
        let wide: Vec<_> = values.iter().copied().map(f64::from).collect();
        let grid = NodeGrid::vertices(BBOX, w, h, &wide)
            .unwrap()
            .with_validity(&mask)
            .unwrap()
            .with_nodata(-9999.);
        compare(
            &grid,
            &NodeGrid::vertices(BBOX, w, h, normalized.clone()).unwrap(),
            &mut scratch,
        );
        let cells = CellGrid::from_f32(BBOX, w, h, &values)
            .unwrap()
            .with_nodata(-9999.)
            .with_validity(&mask)
            .unwrap();
        let reference = CellGrid::new(BBOX, w, h, normalized).unwrap();
        assert_eq!(cells.finite_min_max(), reference.finite_min_max());
        assert_eq!(cells.polygonize(), reference.polygonize());
    }
}

#[test]
fn validation_and_empty_outputs_never_emit() {
    for (w, h) in [(0, 0), (1, 4), (4, 1)] {
        assert!(matches!(
            NodeGrid::vertices(BBOX, w, h, vec![0.; w * h]),
            Err(GridError::TooSmall { .. })
        ));
    }
    let grid = NodeGrid::vertices(BBOX, 2, 2, &[0., 1., 0., 1.]).unwrap();
    grid.visit_contours(&[], |_, _| panic!()).unwrap();
    grid.visit_isobands(&[0.], |_, _, _| panic!()).unwrap();
    assert_eq!(
        grid.visit_contours(&[0.5, f64::NAN], |_, _| panic!()),
        Err(Error::NonFiniteLevel { index: 1 })
    );
    assert_eq!(
        grid.visit_isobands(&[0., 1., 1.], |_, _, _| panic!()),
        Err(Error::UnsortedBreaks { index: 2 })
    );
    for masked in [
        grid.clone().with_nodata(-0.),
        grid.clone().with_validity(&[0; 4]).unwrap(),
        grid.with_validity(&[1, 1, 1, 0]).unwrap(),
    ] {
        masked.visit_contours(&[0.5, 1.], |_, _| panic!()).unwrap();
        masked
            .visit_isobands(&[-1., 2.], |_, _, _| panic!())
            .unwrap();
    }
}

#[test]
fn limits_are_cumulative_and_scratch_recovers() {
    let grid = NodeGrid::vertices([0., 0., 1., 1.], 2, 2, &[0., 1., 0., 1.]).unwrap();
    let mut scratch = ContourScratch::default();
    for limits in [Limits::vertices(2), Limits::UNLIMITED.with_max_edges(1)] {
        let mut lines = Vec::new();
        let levels = [0.25, 0.75];
        let err = scratch
            .visit(&grid, &levels, limits, |z, line| {
                lines.push((z, line.to_vec()))
            })
            .unwrap_err();
        assert_eq!(err, grid.contours_with_limits(&levels, limits).unwrap_err());
        assert_eq!(lines, [(0.25, vec![[0.25, 0.], [0.25, 1.]])]);
    }
    scratch
        .visit(&grid, &[0.5], Limits::default(), |_, line| {
            assert_eq!(line, [[0.5, 0.], [0.5, 1.]])
        })
        .unwrap();
    assert_eq!(
        grid.visit_isobands_with_limits(&[-1., 2.], Limits::vertices(4), |_, _, _| panic!()),
        Err(Error::LimitExceeded {
            resource: Resource::Vertices,
            limit: 4
        })
    );
}
