# `isoline`

**Contours, isobands, polygonization, and Mapbox Vector Tile encoding from raster grids, in pure Rust with zero dependencies.** Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io; public APIs (including error types) may change before a first release.

## What it does

- **Contours (`march_contours`)**: marching-squares isolines with consistent edge keying so neighboring tiles sharing boundary vertices line up without gaps.
- **Isobands (`march_isobands`)**: filled `[lo, hi)` polygons with exterior rings and nested holes.
- **Polygonize (`polygonize_grid`)**: GDAL-style polygonization of categorical rasters along pixel edges (non-finite values are treated as nodata).
- **MVT encoding (`MvtLayer`, `encode_mvt_tile`)**: clips, quantizes, orients, and writes Mapbox Vector Tile 2.1 protobuf bytes directly with no protobuf dependency.

`#![forbid(unsafe_code)]`, zero dependencies by default, compiles to `wasm32-unknown-unknown`. MSRV is Rust 1.88.

## Cargo features

- `mvt` (default): the MVT encoder (`isoline::mvt`, `MvtLayer`, `encode_mvt_tile`, ...). Disable with `default-features = false` if you only need extraction.
- `geo-types` (off): `From` conversions from `ContourLevel` into `geo_types::MultiLineString` and from `IsobandLevel` / `PolygonizedClass` into `geo_types::MultiPolygon`.

## Example

```rust
use isoline::{ContourGrid, DEFAULT_MAX_CONTOUR_VERTICES, march_contours};

let values = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
let extent = 4096.0;
let bbox = [0.0, 0.0, extent, extent];
let grid = ContourGrid::from_vertex_corners(bbox, 3, 3, values).unwrap();

let levels = march_contours(&grid, &[5.0], DEFAULT_MAX_CONTOUR_VERTICES).unwrap();
assert_eq!(levels.len(), 1);
assert!(!levels[0].lines.is_empty());

# #[cfg(feature = "mvt")]
# {
use isoline::{DEFAULT_MVT_BUFFER, DEFAULT_MVT_EXTENT, MvtLayer, MvtValue, encode_mvt_tile};
let mut layer = MvtLayer::new("contours", DEFAULT_MVT_EXTENT);
layer.add_lines_clipped(
    None,
    &levels[0].lines,
    DEFAULT_MVT_BUFFER,
    &[("elevation", MvtValue::Double(levels[0].elevation))],
);
let tile: Vec<u8> = encode_mvt_tile(&[layer]);
assert!(!tile.is_empty());
# }
```

`march_isobands` and `polygonize_grid` take the same `ContourGrid`. Use `ContourGrid::from_pixel_centers` or `from_pixel_classes` for pixel-is-area rasters, and pass `max_vertices = 0` to disable the vertex cap.

## Resource limits

Every extractor enforces a vertex cap and an intermediate edge budget, both charged while geometry is being collected, so hostile inputs such as checkerboards fail early with bounded memory. The `max_vertices` argument derives the edge budget as `max_vertices * DEFAULT_EDGES_PER_VERTEX`; the `*_with_limits` variants take an explicit `ExtractLimits { max_vertices, max_edges }` (`0` means unlimited). Grid constructors reject non-finite, empty, or inverted bboxes and unresolvable cell sizes; the `ContourGrid::try_*` variants return a typed `GridError`.

## What this is not

No GeoTIFF I/O, no CRS reprojection, and no MVT decoder. Errors are currently `String` (left as-is from `cogzilla` for now; expect a typed error enum before 0.1 on crates.io). If you only need standalone marching squares into GeoJSON, `contour` is simpler; if you only need general MVT encoding without raster extraction, use an MVT crate directly.

## License

[MIT](https://github.com/moradology/isoline/blob/main/LICENSE)
