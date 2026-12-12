//! Generate an MVT for independent decoding in oracle/mvt.py.
use isoline::{
    CellGrid, Polygon,
    mvt::{Layer, Value, encode_tile},
};

fn main() {
    let bbox = [0., 0., 7., 7.];
    let mut cells = vec![1.; 49];
    for row in 2..5 {
        for col in 2..5 {
            cells[row * 7 + col] = f64::NAN;
        }
    }
    cells[24] = 2.;
    cells[0] = 3.;
    let grid = CellGrid::new(bbox, 7, 7, &cells).unwrap();
    let mut classes = Layer::with_extent("classes", 70, 0).unwrap();
    for group in grid.polygonize().unwrap() {
        assert!(classes.push_polygons_in_bbox(
            Some(group.class as u64),
            &group.polygons,
            bbox,
            [("class", Value::from(group.class))]
        ));
    }
    let mut clip = Layer::with_extent("clip", 8, 0).unwrap();
    let u = Polygon {
        exterior: vec![
            [1., -2.],
            [7., -2.],
            [7., 6.],
            [5., 6.],
            [5., -1.],
            [3., -1.],
            [3., 6.],
            [1., 6.],
            [1., -2.],
        ],
        holes: vec![],
    };
    assert!(clip.push_polygons(Some(7), &[u], []));
    assert!(clip.push_lines(
        Some(8),
        &[vec![[-2., 3.], [10., 3.]]],
        [("name", Value::from("crossing"))]
    ));
    let tile = encode_tile(&[classes, clip]).unwrap();
    std::fs::write(std::env::args_os().nth(1).unwrap(), tile).unwrap();
}
