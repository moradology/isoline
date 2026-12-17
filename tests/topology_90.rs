//! Regression cases for #90. All samples are exactly representable as f32.
use isoline::{
    Limits, NodeGrid,
    rows::{Features, Operation, Rows},
};

fn stream(w: usize, h: usize, v: &[f64], op: Operation) -> Features {
    let mut rows = Rows::new(
        [0., 0., w as f64, h as f64].into(),
        w,
        h,
        op,
        Limits::default(),
    )
    .unwrap();
    for row in v.chunks_exact(w) {
        rows.push(&row.iter().map(|&x| x as f32).collect::<Vec<_>>())
            .unwrap();
    }
    rows.finish().unwrap()
}

fn orientations(w: usize, h: usize, data: &[f64], mut check: impl FnMut(usize, usize, Vec<f64>)) {
    for mode in 0..4 {
        let mut v = data.to_vec();
        for y in 0..h {
            for x in 0..w {
                v[match mode {
                    0 => y * w + x,
                    1 => y * w + w - 1 - x,
                    2 => (h - 1 - y) * w + x,
                    _ => x * h + y,
                }] = data[y * w + x];
            }
        }
        if mode == 3 {
            check(h, w, v)
        } else {
            check(w, h, v)
        }
    }
}
type Point = [f64; 2];

// Dyadic offsets in these fixtures make the determinants exact, even
// for the one-ULP-wide notch. A tolerance would erase the notch.
fn orient(a: Point, b: Point, c: Point) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn check_ring(ring: &[Point], area: f64) {
    assert_eq!(ring.first(), ring.last());
    let n = ring.len() - 1;
    assert!(n >= 3);
    for (i, edge) in ring.windows(2).enumerate() {
        let (a, b) = (edge[0], edge[1]);
        assert_ne!(a, b);
        for (j, &p) in ring[..n].iter().enumerate() {
            if j != i && j != (i + 1) % n && orient(a, b, p) == 0. {
                assert!(
                    (0..2).any(|k| p[k] < a[k].min(b[k]) || p[k] > a[k].max(b[k])),
                    "vertex on edge or partial retrace: {ring:?}"
                );
            }
        }
        for other in ring.windows(2).skip(i + 1) {
            let (c, d) = (other[0], other[1]);
            assert!(
                orient(a, b, c) * orient(a, b, d) >= 0. || orient(c, d, a) * orient(c, d, b) >= 0.,
                "crossing: {ring:?}"
            );
        }
    }
    let twice: f64 = ring.windows(2).map(|e| orient(ring[0], e[0], e[1])).sum();
    assert_eq!(twice, 2. * area);
}

fn check_band(values: &[f64], breaks: [f64; 2], area: f64) {
    orientations(3, values.len() / 3, values, |w, h, v| {
        let g = NodeGrid::pixel_centers([0., 0., w as f64, h as f64], w, h, &v[..]).unwrap();
        let bands = g.isobands(&breaks).unwrap();
        let Features::Isobands(streamed) = stream(w, h, &v, Operation::Isobands(breaks.to_vec()))
        else {
            panic!()
        };
        assert_eq!(bands, streamed);
        assert_eq!(bands.len(), 1);
        assert_eq!(bands[0].polygons.len(), 1);
        let poly = &bands[0].polygons[0];
        // The collapsed side opens the inner boundary to the outside.
        assert!(poly.holes.is_empty());
        check_ring(&poly.exterior, area);
    });
}

#[test]
fn partially_retraced_side() {
    check_band(
        &[0., 0., -1., 0., 2f64.powi(-54), -1.],
        [0., 2f64.powi(-55)],
        0.875,
    );
}

#[test]
fn collapsed_hole_becomes_a_notch() {
    // Outer triangle has width two ULPs and height two. The notch
    // removes a triangle of width one ULP and height one.
    check_band(
        &[0., 0., 0., 2f64.powi(51), -1., 2f64.powi(53), 0., 0., 0.],
        [-0.5, 0.],
        1.5 * f64::EPSILON,
    );
}

#[test]
fn nodata_pinch() {
    orientations(
        4,
        4,
        &[
            0.,
            1.,
            0.,
            f64::NAN,
            0.,
            -1.,
            0.,
            -1.,
            0.,
            0.,
            0.,
            0.,
            0.,
            -1.,
            0.,
            0.,
        ],
        |w, h, v| {
            let g = NodeGrid::pixel_centers([0., 0., w as f64, h as f64], w, h, &v[..]).unwrap();
            let contours = g.contours(&[0.]).unwrap();
            let Features::Contours(streamed) = stream(w, h, &v, Operation::Contours(vec![0.]))
            else {
                panic!()
            };
            assert_eq!(contours, streamed);
            assert_eq!(contours.len(), 1);
            let lines = &contours[0].lines;
            let closed = lines
                .iter()
                .filter(|line| line.first() == line.last())
                .count();
            let segments: usize = lines.iter().map(|line| line.len() - 1).sum();
            assert_eq!(
                (closed, lines.len() - closed, segments),
                (1, 2, 7),
                "{lines:?}"
            );
        },
    );
}
