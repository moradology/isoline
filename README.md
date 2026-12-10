# `isoline`

**Contours, isobands, polygonization, and Mapbox Vector Tile encoding from raster grids, in pure Rust with zero dependencies.** Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## What it does

- **Contours (`NodeGrid::contours`)**: marching-squares isolines with consistent edge keying so neighboring tiles sharing boundary vertices line up without gaps.
- **Isobands (`NodeGrid::isobands`)**: filled `[lower, upper)` polygons with exterior rings and nested holes.
- **Polygonize (`CellGrid::polygonize`)**: GDAL-style polygonization (4-connectivity) of categorical rasters along pixel edges. Non-finite values are treated as nodata.
- **MVT encoding (`mvt::Layer`, `mvt::encode_tile`)**: clips, quantizes, orients, and writes Mapbox Vector Tile 2.1 protobuf bytes directly, with no protobuf dependency.

`#![forbid(unsafe_code)]`, zero dependencies by default, compiles to `wasm32-unknown-unknown`. MSRV is Rust 1.88.

## Grids

The grid type decides how values relate to the bbox, so a raster can't be passed to the wrong algorithm with the wrong registration:

- `NodeGrid::pixel_centers(bbox, w, h, values)`: values sampled at pixel centres (GDAL's convention). Used for contours and isobands.
- `NodeGrid::vertices(bbox, w, h, values)`: values sampled on a lattice whose outer nodes lie exactly on the bbox edges. Adjacent tiles evaluate identical seam vertices, so their contours join with no gap.
- `CellGrid::new(bbox, w, h, values)`: each value covers a pixel area. Used for polygonize; a single row or column is fine.

`values` is row-major and north-up, either borrowed (`&[f64]`) or owned (`Vec<f64>`). All validation runs once, at construction, and returns a typed `GridError`. Bboxes that are non-finite, empty, or inverted are rejected, and so are cell sizes too small to resolve.

## Cargo features

- `mvt` (default): the MVT encoder (`isoline::mvt`). Disable with `default-features = false` if you only need extraction.
- `geo-types` (off): `From` conversions from `Contour` into `geo_types::MultiLineString`, from `Isoband` / `ClassPolygons` into `geo_types::MultiPolygon`, and from `Polygon` into `geo_types::Polygon`.

## Example

```rust
use isoline::{CellGrid, Limits, NodeGrid};

let values = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
let extent = 4096.0;
let bbox = [0.0, 0.0, extent, extent];
let grid = NodeGrid::vertices(bbox, 3, 3, &values[..])?;

let contours = grid.contours(&[5.0], Limits::default())?;
assert_eq!(contours.len(), 1);
assert!(!contours[0].lines.is_empty());

let bands = grid.isobands(&[5.0, 20.0], Limits::default())?;
assert_eq!(bands[0].polygons.len(), 1);
assert!(bands[0].polygons[0].holes.is_empty());

let classes = CellGrid::new(bbox, 3, 3, &values[..])?.polygonize(Limits::default())?;
assert_eq!(classes.iter().map(|c| c.class).collect::<Vec<_>>(), [0, 10]);

# #[cfg(feature = "mvt")]
# {
use isoline::mvt::{Layer, Value, encode_tile};

// The vertex grid spans the bbox [0, 4096]^2, so flip Y into tile space (Y-down).
let tile_lines: Vec<Vec<[f64; 2]>> = contours[0]
    .lines
    .iter()
    .map(|line| line.iter().map(|&[x, y]| [x, extent - y]).collect())
    .collect();
let mut layer = Layer::new("contours");
let written = layer.push_lines(None, &tile_lines, [("elevation", Value::from(contours[0].level))]);
assert!(written);
let tile: Vec<u8> = encode_tile(&[layer])?;
assert!(!tile.is_empty());
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Resource limits

Every extractor takes a `Limits` that caps output vertices and intermediate edges. Both caps are charged while geometry is collected, so hostile inputs such as checkerboards fail early with bounded memory. `Limits::vertices(n)` caps vertices at `n` and edges at `8 * n`, `.with_max_edges(m)` overrides the edge cap, and `Limits::UNLIMITED` disables both. The default is 500 000 vertices.

## Errors

Extraction returns `isoline::Error`, a `#[non_exhaustive]` enum:

- `NonFiniteLevel { index }`: a level or break is `NaN` or infinite.
- `UnsortedBreaks { index }`: isoband breaks are not strictly increasing.
- `LimitExceeded { resource, limit }`: a vertex or edge cap was hit.
- `Topology(_)`: an internal invariant failed. This is a bug; please report it.

MVT returns `mvt::MvtError`, for an invalid extent or buffer, or for an empty or duplicate layer name. `push_lines` and `push_polygons` return `false` when nothing survives clipping, since clipping is lossy by design.

## What this is not

No GeoTIFF I/O, no CRS reprojection, and no MVT decoder. If you only need standalone marching squares into GeoJSON, `contour` is simpler. If you only need general MVT encoding without raster extraction, use an MVT crate directly.

## License

[MIT](https://github.com/moradology/isoline/blob/main/LICENSE)
