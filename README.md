# `isoline`

**Contours, isobands, polygonization, and Mapbox Vector Tile encoding from raster grids, in pure Rust with zero dependencies.** Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## What it does

- **Contours (`NodeGrid::contours`)**: marching-squares isolines with consistent edge keying so neighboring tiles sharing boundary vertices line up without gaps.
- **Isobands (`NodeGrid::isobands`)**: filled `[lower, upper)` polygons with exterior rings and nested holes.
- **Polygonize (`CellGrid::polygonize`)**: GDAL-style polygonization (4-connectivity) of categorical rasters along pixel edges. Non-finite values and finite values outside `[i64::MIN as f64, 2^63)` are treated as nodata.
- **MVT encoding (`mvt::Layer`, `mvt::encode_tile`, `mvt::encode_tile_into`)**: transforms world coordinates on the fly (`push_lines_in_bbox`, `push_polygons_in_bbox`), clips, quantizes, orients, and writes Mapbox Vector Tile 2.1 protobuf bytes directly, with no protobuf dependency.

`#![forbid(unsafe_code)]`, zero dependencies by default, compiles to `wasm32-unknown-unknown`. MSRV is Rust 1.88.

## Grids

The grid type decides how values relate to the bbox, so a raster can't be passed to the wrong algorithm with the wrong registration:

- `NodeGrid::pixel_centers(bbox, w, h, values)` / `pixel_centers_f32`: values sampled at pixel centres (GDAL's convention). Used for contours and isobands.
- `NodeGrid::vertices(bbox, w, h, values)` / `vertices_f32`: values sampled on a lattice whose outer nodes lie exactly on the bbox edges. Adjacent tiles evaluate identical seam vertices, so their contours join with no gap.
- `CellGrid::new(bbox, w, h, values)` / `from_f32`: each value covers a pixel area. Used for polygonize; a single row or column is fine.

`bbox` accepts either a named `Bbox::new(min_x, min_y, max_x, max_y)` or a positional `[min_x, min_y, max_x, max_y]` array. `values` is row-major and north-up, borrowed (`&[T]`, `&Vec<T>`, `&[T; N]`) or owned (`Vec<T>`, `Box<[T]>`, `Cow<[T]>`) with `f64` or zero-copy `f32` backing. All validation runs once, at construction, and returns a typed `GridError`. Both grid types expose `.bbox()` and `.finite_min_max()`.

## Winding order

All polygons produced by `isobands` and `polygonize` are closed (`first == last`) and follow the **RFC 7946 right-hand rule** in north-up (Y-up) world coordinates: counter-clockwise exteriors and clockwise holes. `geo-types` conversions preserve this winding directly; `Polygon::orient_ccw()` / `into_ccw()` enforces it on externally constructed polygons. The MVT encoder reorients rings into MVT 2.1 Y-down winding automatically.

## Cargo features

- `mvt` (default): the MVT encoder (`isoline::mvt`). Disable with `default-features = false` if you only need extraction.
- `geo-types` (off): `From` conversions from `Contour` into `geo_types::MultiLineString`, from `Isoband` / `ClassPolygons` into `geo_types::MultiPolygon`, and from `Polygon` into `geo_types::Polygon`.

## Example

```rust
use isoline::{Bbox, CellGrid, NodeGrid};

let values = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
let extent = 4096.0;
let bbox = Bbox::new(0.0, 0.0, extent, extent);
let grid = NodeGrid::vertices(bbox, 3, 3, &values)?;

let contours = grid.contours(&[5.0])?;
assert_eq!(contours.len(), 1);
assert!(!contours[0].lines.is_empty());

let bands = grid.isobands(&[5.0, 20.0])?;
assert_eq!(bands[0].polygons.len(), 1);
assert!(bands[0].polygons[0].holes.is_empty());

let classes = CellGrid::new(bbox, 3, 3, &values)?.polygonize()?;
assert_eq!(classes.iter().map(|c| c.class).collect::<Vec<_>>(), [0, 10]);

# #[cfg(feature = "mvt")]
# {
use isoline::mvt::{Layer, Value, encode_tile};

let mut layer = Layer::new("contours")?;
let written = layer.push_lines_in_bbox(
    None,
    &contours[0].lines,
    grid.bbox(),
    [("elevation", Value::from(contours[0].level))],
);
assert!(written);
let tile: Vec<u8> = encode_tile(&[layer])?;
assert!(!tile.is_empty());
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

See also [`examples/contours_to_mvt.rs`](examples/contours_to_mvt.rs) for a complete runnable `f32` DEM + land-class to multi-layer MVT pipeline.

## Resource limits

`contours`, `isobands`, and `polygonize` enforce `Limits::default()` (500 000 vertices and 4 000 000 intermediate edges); use `contours_with_limits`, `isobands_with_limits`, or `polygonize_with_limits` to pass a custom `Limits`. Both caps are charged while geometry is collected, so hostile inputs such as checkerboards fail early with bounded memory. `Limits::vertices(n)` caps vertices at `n` and edges at `8 * n`, `.with_max_edges(m)` overrides the edge cap, and `Limits::UNLIMITED` disables both.

## Errors

Extraction returns `isoline::Error`, a `#[non_exhaustive]` enum:

- `NonFiniteLevel { index }`: a level or break is `NaN` or infinite.
- `UnsortedBreaks { index }`: isoband breaks are not strictly increasing.
- `LimitExceeded { resource, limit }`: a vertex or edge cap was hit.
- `Topology(_)`: an internal invariant failed. This is a bug; please report it.

MVT returns `mvt::MvtError`: `Layer::new` and `Layer::with_extent` validate non-empty names and extent/buffer bounds eagerly, and `encode_tile` / `encode_tile_into` reject duplicate layer names. `push_lines*` and `push_polygons*` return `false` when nothing survives clipping (or when given a degenerate bbox), since clipping is lossy by design.

## What this is not

No GeoTIFF I/O, no CRS reprojection, and no MVT decoder. If you only need standalone marching squares into GeoJSON, `contour` is simpler. If you only need general MVT encoding without raster extraction, use an MVT crate directly.

## License

[MIT](https://github.com/moradology/isoline/blob/main/LICENSE)

## Release verification

Run the [oracle workflow](https://github.com/moradology/isoline/actions/workflows/oracle.yml)
manually on the candidate revision before tagging. Require a successful
**Verify release candidate** job on that same commit and its `v*` tag before
publishing. The job requires the independent comparison to pass and runs
`cargo publish --dry-run`. It does not publish.

Keep reference versions pinned and inputs reproducible. When updating a
reference, review fixture differences and document any tolerance or intentional
deviation alongside the comparison.

Run `uv run --no-project --python 3.12 oracle/mvt.py` to decode Rust vector tiles with mapbox-vector-tile. Check metadata and properties exactly, then compare clipped lines, holes and islands with Shapely in integer tile coordinates, independent of ring start and order.
