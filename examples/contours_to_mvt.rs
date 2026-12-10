//! End-to-end example: extract contours, isobands, and polygonized classes from a synthetic
//! elevation grid and encode them directly into a Mapbox Vector Tile (MVT 2.1) payload.
//!
//! Run with:
//! ```text
//! cargo run --example contours_to_mvt
//! ```

use isoline::mvt::{Layer, Value, encode_tile_into};
use isoline::{Bbox, CellGrid, NodeGrid};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Build a 33x33 synthetic Gaussian hill (f32 raster, zero f64 copy required).
    let n = 33usize;
    let bbox = Bbox::new(500_000.0, 4_500_000.0, 501_000.0, 4_501_000.0);
    let mut elevation = Vec::with_capacity(n * n);
    let mut land_class = Vec::with_capacity(n * n);
    for r in 0..n {
        let ny = 1.0 - 2.0 * (r as f32) / ((n - 1) as f32);
        for c in 0..n {
            let nx = -1.0 + 2.0 * (c as f32) / ((n - 1) as f32);
            let z = 100.0 * (-2.5 * (nx * nx + ny * ny)).exp();
            elevation.push(z);
            land_class.push((z / 25.0).floor());
        }
    }

    // 2. Construct validated grids (vertex-aligned for contours/isobands, cells for polygonize).
    let dem = NodeGrid::vertices_f32(bbox, n, n, &elevation)?;
    let (min_z, max_z) = dem.finite_min_max().expect("synthetic DEM is finite");
    println!(
        "DEM range: {min_z:.2} .. {max_z:.2} over bbox {}",
        dem.bbox()
    );

    let levels = [20.0, 40.0, 60.0, 80.0];
    let contours = dem.contours(&levels)?;
    let bands = dem.isobands(&[0.0, 20.0, 40.0, 60.0, 80.0, 120.0])?;
    let classes = CellGrid::from_f32(bbox, n, n, &land_class)?.polygonize()?;

    println!(
        "Extracted {} contour levels, {} isobands, {} polygonized classes",
        contours.len(),
        bands.len(),
        classes.len(),
    );

    // 3. Encode all three layers directly from world coordinates with zero intermediate copies.
    let mut contour_layer = Layer::new("contours")?;
    for (idx, contour) in contours.iter().enumerate() {
        contour_layer.push_lines_in_bbox(
            Some(idx as u64 + 1),
            &contour.lines,
            dem.bbox(),
            [("elevation", Value::from(contour.level))],
        );
    }

    let mut band_layer = Layer::new("isobands")?;
    for (idx, band) in bands.iter().enumerate() {
        band_layer.push_polygons_in_bbox(
            Some(idx as u64 + 1),
            &band.polygons,
            dem.bbox(),
            [
                ("lower", Value::from(band.lower)),
                ("upper", Value::from(band.upper)),
            ],
        );
    }

    let mut class_layer = Layer::new("classes")?;
    for cls in &classes {
        class_layer.push_polygons_in_bbox(
            None,
            &cls.polygons,
            dem.bbox(),
            [("class", Value::from(cls.class))],
        );
    }

    let mut tile = Vec::new();
    encode_tile_into(&[contour_layer, band_layer, class_layer], &mut tile)?;
    println!("Encoded MVT 2.1 tile: {} bytes", tile.len());
    Ok(())
}
