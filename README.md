# isoline

Raster-to-vector extraction for gridded data, in pure Rust with no dependencies.

- **Contours** – watertight marching-squares isolines; neighbouring tiles that share boundary vertices produce no topological gaps.
- **Isobands** – filled `[lo, hi)` bands with exterior rings and nested holes grouped into polygons.
- **Polygonize** – GDAL-style polygonization of categorical rasters along exact pixel edges (nodata = non-finite).
- **MVT encoding** – quantize, clip, sanitize and orient geometry straight into Mapbox Vector Tile 2.1 protobuf, with no protobuf dependency.
- `#![forbid(unsafe_code)]`, zero dependencies, builds for `wasm32-unknown-unknown`.

## Quickstart

```rust
use isoline::{
    ContourGrid, DEFAULT_MAX_CONTOUR_VERTICES, DEFAULT_MVT_BUFFER, DEFAULT_MVT_EXTENT,
    MvtLayer, MvtValue, encode_mvt_tile, march_contours,
};

// A 3x3 lattice of vertex samples (a single peak) spanning a 4096-unit tile.
let values = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
let bbox = [0.0, 0.0, f64::from(DEFAULT_MVT_EXTENT), f64::from(DEFAULT_MVT_EXTENT)];
let grid = ContourGrid::from_vertex_corners(bbox, 3, 3, values).unwrap();

// Trace the 5.0 contour.
let levels = march_contours(&grid, &[5.0], DEFAULT_MAX_CONTOUR_VERTICES).unwrap();
assert_eq!(levels.len(), 1);
assert!(!levels[0].lines.is_empty());

// Encode it as an MVT tile.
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

`march_isobands` and `polygonize_grid` take the same `ContourGrid`; use
`ContourGrid::from_pixel_centers` / `from_pixel_classes` for pixel-is-area rasters.
Pass `max_vertices = 0` to disable the vertex cap.

## WASM

The crate has no dependencies and no platform-specific code, and is checked in CI
against `wasm32-unknown-unknown`.

## License

MIT
