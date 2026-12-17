use crate::geom::shoelace_2x_f64;
use crate::{CellGrid, Error, Limits, Resource};

#[test]
fn touching_hole_and_shell_are_individually_simple() {
    let grid = CellGrid::new(
        [0.0, 0.0, 3.0, 3.0],
        3,
        3,
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
    )
    .unwrap();
    let classes = grid.polygonize_with_limits(Limits::UNLIMITED).unwrap();
    let polys = &classes.iter().find(|c| c.class == 1).unwrap().polygons;
    assert_eq!(polys.len(), 1);
    assert_eq!(polys[0].holes.len(), 1);
    let rings = std::iter::once(&polys[0].exterior).chain(&polys[0].holes);
    for (ring, area) in rings.zip([8.0, 1.0]) {
        assert_eq!(ring.first(), ring.last());
        for i in 1..ring.len() - 1 {
            assert!(!ring[..i].contains(&ring[i]));
        }
        assert_eq!(shoelace_2x_f64(ring).abs(), 2.0 * area);
    }
}

#[test]
fn two_to_the_63_is_outside_the_class_range() {
    let grid = CellGrid::new([0.0, 0.0, 1.0, 1.0], 1, 1, vec![2.0_f64.powi(63)]).unwrap();
    assert!(
        grid.polygonize_with_limits(Limits::UNLIMITED)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn polygonize_nested_islands_holes_and_nodata_on_pixel_corners() {
    // 5x5 discrete class grid:
    // Class 1 outer frame with a class 2 island inside, containing a class 1 hole inside class 2,
    // plus a NaN nodata cell in the corner.
    let vals = vec![
        f64::NAN,
        1.0,
        1.0,
        1.0,
        1.0, //
        1.0,
        2.0,
        2.0,
        2.0,
        1.0, //
        1.0,
        2.0,
        1.0,
        2.0,
        1.0, //
        1.0,
        2.0,
        2.0,
        2.0,
        1.0, //
        1.0,
        1.0,
        1.0,
        1.0,
        1.0, //
    ];
    let grid = CellGrid::new([0.0, 0.0, 5.0, 5.0], 5, 5, vals).unwrap();
    let classes = grid
        .polygonize_with_limits(Limits::vertices(100_000))
        .unwrap();
    assert_eq!(classes.len(), 2);
    assert_eq!(classes[0].class, 1);
    assert_eq!(classes[1].class, 2);

    // Class 1 has 2 polygons: outer donut (with 3x3 hole) + inner 1x1 island at [2..3, 2..3].
    assert_eq!(classes[0].polygons.len(), 2);
    let c1_area: f64 = classes[0]
        .polygons
        .iter()
        .map(|p| {
            let ext = (shoelace_2x_f64(&p.exterior) * 0.5).abs();
            let holes: f64 = p
                .holes
                .iter()
                .map(|h| (shoelace_2x_f64(h) * 0.5).abs())
                .sum();
            ext - holes
        })
        .sum();
    assert!(
        (c1_area - 16.0).abs() < 1e-12,
        "class 1 area {c1_area} != 16.0"
    );

    // Class 2 has 1 donut polygon (3x3 outer minus 1x1 hole = 8.0) with exact integer pixel-corner vertices.
    assert_eq!(classes[1].polygons.len(), 1);
    let donut = &classes[1].polygons[0];
    assert_eq!(donut.holes.len(), 1);
    for ring in std::iter::once(&donut.exterior).chain(&donut.holes) {
        assert_eq!(
            ring.len(),
            5,
            "orthogonal rectangle should simplify to 4 corners + close"
        );
        for &[x, y] in ring {
            assert!((x - x.round()).abs() < 1e-12 && (y - y.round()).abs() < 1e-12);
        }
    }
    let c2_ext = (shoelace_2x_f64(&donut.exterior[..4]) * 0.5).abs();
    let c2_hole = (shoelace_2x_f64(&donut.holes[0][..4]) * 0.5).abs();
    assert!((c2_ext - c2_hole - 8.0).abs() < 1e-12);
}

#[test]
fn checkerboard_polygonize_fails_during_edge_collection() {
    let n = 512;
    let vals: Vec<f64> = (0..n * n).map(|i| ((i / n + i % n) % 2) as f64).collect();
    let grid = CellGrid::new([0.0, 0.0, n as f64, n as f64], n, n, vals).unwrap();
    // A checkerboard yields 4 directed edges per pixel (~1M here); the budget must trip first.
    assert_eq!(
        grid.polygonize_with_limits(Limits::UNLIMITED.with_max_edges(1_000)),
        Err(Error::LimitExceeded {
            resource: Resource::Edges,
            limit: 1_000
        })
    );
    // `Limits::vertices` derives the edge budget from the vertex cap.
    assert_eq!(
        grid.polygonize_with_limits(Limits::vertices(1_000)),
        Err(Error::LimitExceeded {
            resource: Resource::Edges,
            limit: 8_000
        })
    );
}

#[test]
fn polygonize_edge_budget_does_not_reject_simple_large_regions() {
    // A single 300x300 class has 1200 boundary edges but only 5 output vertices.
    let n = 300;
    let grid = CellGrid::new([0.0, 0.0, n as f64, n as f64], n, n, vec![7.0; n * n]).unwrap();
    let classes = grid
        .polygonize_with_limits(Limits::vertices(1_000))
        .unwrap();
    assert_eq!(classes.len(), 1);
    assert_eq!(classes[0].polygons[0].exterior.len(), 5);
}

#[test]
fn pixel_corners_land_exactly_on_the_bbox() {
    let grid = CellGrid::new([100.0, 200.0, 103.0, 202.0], 3, 2, vec![4.0; 6]).unwrap();
    let classes = grid.polygonize_with_limits(Limits::UNLIMITED).unwrap();
    let mut ext = classes[0].polygons[0].exterior.clone();
    ext.pop();
    ext.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(
        ext,
        [
            [100.0, 200.0],
            [100.0, 202.0],
            [103.0, 200.0],
            [103.0, 202.0]
        ]
    );
}

#[test]
fn many_disconnected_donuts_nest_correctly_and_fast() {
    // `n x n` disjoint 5x5 donuts (class-1 frame, class-0 core) separated by nodata, so
    // `nest_rings` sees `n^2` class-1 exteriors and `n^2` class-1 holes. A quadratic hole scan
    // would perform `n^4` (~2e8) bbox tests here.
    let n = 120usize;
    let side = n * 6;
    let mut vals = vec![f64::NAN; side * side];
    for r in 0..side {
        for c in 0..side {
            let (lr, lc) = (r % 6, c % 6);
            if lr < 5 && lc < 5 {
                vals[r * side + c] = if (1..4).contains(&lr) && (1..4).contains(&lc) {
                    0.0
                } else {
                    1.0
                };
            }
        }
    }
    let grid = CellGrid::new([0.0, 0.0, side as f64, side as f64], side, side, vals).unwrap();
    let start = std::time::Instant::now();
    let classes = grid.polygonize_with_limits(Limits::UNLIMITED).unwrap();
    let elapsed = start.elapsed();
    assert!(elapsed.as_secs_f64() < 10.0, "nesting took {elapsed:?}");

    let ones = &classes.iter().find(|c| c.class == 1).unwrap().polygons;
    let zeros = &classes.iter().find(|c| c.class == 0).unwrap().polygons;
    assert_eq!(ones.len(), n * n);
    assert_eq!(zeros.len(), n * n);
    for poly in ones {
        assert_eq!(poly.holes.len(), 1);
        assert_eq!(shoelace_2x_f64(&poly.exterior), 50.0);
        assert_eq!(shoelace_2x_f64(&poly.holes[0]), -18.0);
        // The hole must sit inside its own donut's exterior bbox.
        let (min_x, max_x) = poly
            .exterior
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| {
                (a.min(p[0]), b.max(p[0]))
            });
        assert!(poly.holes[0].iter().all(|p| p[0] > min_x && p[0] < max_x));
    }
    assert!(zeros.iter().all(|p| p.holes.is_empty()));
}

#[test]
fn edge_budget_aborts_huge_grid_and_classification_matches_reference() {
    // Pixel classification happens inline: results must match an explicit reference classifier,
    // including nodata, rounding, and out-of-range values.
    let vals = vec![
        0.4,
        0.6,
        f64::NAN,
        -0.5,
        2.0_f64.powi(63),
        1.49,
        f64::INFINITY,
        1.0,
        0.0,
    ];
    let grid = CellGrid::new([0.0, 0.0, 3.0, 3.0], 3, 3, vals.clone()).unwrap();
    let classes = grid.polygonize_with_limits(Limits::UNLIMITED).unwrap();
    let mut expected = std::collections::BTreeMap::<i64, f64>::new();
    for v in vals {
        if v.is_finite() && v < 2.0_f64.powi(63) {
            *expected.entry(v.round() as i64).or_default() += 2.0;
        }
    }
    let got: std::collections::BTreeMap<i64, f64> = classes
        .iter()
        .map(|c| {
            let area = c
                .polygons
                .iter()
                .map(|p| {
                    shoelace_2x_f64(&p.exterior)
                        + p.holes.iter().map(|h| shoelace_2x_f64(h)).sum::<f64>()
                })
                .sum();
            (c.class, area)
        })
        .collect();
    assert_eq!(got, expected);

    // A 4096x4096 borrowed checkerboard (would need a 256 MiB class table up front) must fail
    // fast on the edge budget after touching only the first few pixels.
    let side = 4096usize;
    let board: Vec<f32> = (0..side * side)
        .map(|i| ((i / side + i % side) % 2) as f32)
        .collect();
    let big = CellGrid::from_f32([0.0, 0.0, 1.0, 1.0], side, side, &board[..]).unwrap();
    let err = big
        .polygonize_with_limits(Limits::UNLIMITED.with_max_edges(64))
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::LimitExceeded {
                resource: Resource::Edges,
                ..
            }
        ),
        "{err:?}"
    );
}

/// A large shared background class followed by many tiny classes must stay correct (and, with
/// the capacity-aware `out_adj` reset, fast: no O(capacity) clear per tiny class).
#[test]
fn large_background_with_many_small_classes() {
    let (w, h) = (400usize, 400usize);
    let mut vals = vec![0.0; w * h];
    let n_classes = 200usize;
    for k in 0..n_classes {
        // Isolated 1-pixel islands on a stride so none touch.
        let r = 2 * (k / 100) * 3 + 1;
        let c = 2 * (k % 100) * 2 + 1;
        vals[r * w + c] = (k + 1) as f64;
    }
    let grid = CellGrid::new([0.0, 0.0, w as f64, h as f64], w, h, vals).unwrap();
    let classes = grid.polygonize_with_limits(Limits::UNLIMITED).unwrap();
    assert_eq!(classes.len(), n_classes + 1);
    for cp in &classes {
        if cp.class == 0 {
            assert_eq!(cp.polygons.len(), 1);
            assert_eq!(cp.polygons[0].holes.len(), n_classes);
        } else {
            assert_eq!(cp.polygons.len(), 1);
            assert!(cp.polygons[0].holes.is_empty());
            assert_eq!(shoelace_2x_f64(&cp.polygons[0].exterior).abs(), 2.0);
        }
    }
}

#[test]
fn pixel_corner_rejects_a_third_edge_without_losing_either_candidate() {
    let mut slots = super::EdgeSlots::default();
    slots.push(0).unwrap();
    assert_eq!(slots.as_slice(), &[0]);
    slots.push(8).unwrap();
    assert_eq!(slots.as_slice(), &[0, 8]);
    assert!(matches!(slots.push(9), Err(Error::Topology(_))));
    assert_eq!(slots.as_slice(), &[0, 8]);
}
