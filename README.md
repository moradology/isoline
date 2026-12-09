# `isoline`

**Contours, isobands, polygonization, and Mapbox Vector Tile encoding from raster grids, in pure Rust with zero dependencies.** Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io; public APIs (including error types) may change before a first release.

## What it does

- **Contours (`march_contours`)**: marching-squares isolines with consistent edge keying so neighboring tiles sharing boundary vertices line up without gaps.
- **Isobands (`march_isobands`)**: filled `[lo, hi)` polygons with exterior rings and nested holes.
- **Polygonize (`polygonize_grid`)**: GDAL-style polygonization of categorical rasters along pixel edges (non-finite values are treated as nodata).
- **MVT encoding (`MvtLayer`, `encode_mvt_tile`)**: clips, quantizes, orients, and writes Mapbox Vector Tile 2.1 protobuf bytes directly with no protobuf dependency.

`#![forbid(unsafe_code)]`, zero dependencies, compiles to `wasm32-unknown-unknown`.

## Example

```rust
use isoline::{
    ContourGrid, DEFAULT_MAX_CONTOUR_VERTICES, DEFAULT_MVT_BUFFER, DEFAULT_MVT_EXTENT,
    MvtLayer, MvtValue, encode_mvt_tile, march_contours,
};

let values = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
let bbox = [0.0, 0.0, f64::from(DEFAULT_MVT_EXTENT), f64::from(DEFAULT_MVT_EXTENT)];
let grid = ContourGrid::from_vertex_corners(bbox, 3, 3, values).unwrap();

let levels = march_contours(&grid, &[5.0], DEFAULT_MAX_CONTOUR_VERTICES).unwrap();
assert_eq!(levels.len(), 1);
assert!(!levels[0].lines.is_empty());

let mut layer = MvtLayer::new("contours", DEFAULT_MVT_EXTENT);
layer.add_lines_clipped(
    None,
    &levels[0].lines,
    DEFAULT_MVT_BUFFER,
    &[("elevation", MvtValue::Double(levels[0].elevation))],
);
let tile: Vec<u8> = encode_mvt_tile(&[layer]);
assert!(!tile.is_empty());
```

`march_isobands` and `polygonize_grid` take the same `ContourGrid`. Use `ContourGrid::from_pixel_centers` or `from_pixel_classes` for pixel-is-area rasters, and pass `max_vertices = 0` to disable the vertex cap.

## What this is not

No GeoTIFF I/O, no CRS reprojection, and no MVT decoder. Errors are currently `String` (left as-is from `cogzilla` for now; expect a typed error enum before 0.1 on crates.io). If you only need standalone marching squares into GeoJSON, `contour` is simpler; if you only need general MVT encoding without raster extraction, use an MVT crate directly.

## License

[MIT](LICENSE)
