# `isoline`

Contours, isobands, polygonization, and Mapbox Vector Tile (MVT) encoding from raster grids, in pure Rust with no required dependencies.

Extracted from [cogzilla](https://github.com/moradology/cogzilla).

```toml
[dependencies]
isoline = { git = "https://github.com/moradology/isoline" }
```

## Example

A 5×5 DEM (borrowed `&[f32]`) covering a real Web Mercator bbox becomes a two-layer vector tile. Levels are absolute multiples of the interval, so neighbouring tiles agree bit-for-bit and their contours meet exactly on the seam.

```rust
use isoline::NodeGrid;
# #[cfg(feature = "mvt")]
use isoline::mvt::{Layer, Value, encode_tile};

// Elevation (m) sampled on a lattice whose outer nodes lie on the bbox edges.
let dem: [f32; 25] = [
     0.0,  10.0,  20.0,  10.0,   0.0,
    10.0,  40.0,  70.0,  40.0,  10.0,
    20.0,  70.0, 100.0,  70.0,  20.0,
    10.0,  40.0,  70.0,  40.0,  10.0,
     0.0,  10.0,  20.0,  10.0,   0.0,
];
// World coordinates (EPSG:3857 metres): [min_x, min_y, max_x, max_y].
let bbox = [-8_238_310.0, 4_970_241.0, -8_237_699.0, 4_970_852.0];
let grid = NodeGrid::vertices_f32(bbox, 5, 5, &dem[..])?;

// Seam-exact levels: multiples of 20 m inside this grid's value range.
let levels = grid.levels_every(20.0)?;
let lines = grid.contours(&levels)?;
let bands = grid.isobands(&levels)?;
assert!(!lines.is_empty() && !bands.is_empty());

# #[cfg(feature = "mvt")]
# {
let mut line_layer = Layer::new("contours")?;
let mut world = line_layer.in_world(grid.bbox())?;
for c in &lines {
    world.push(None, c, [("elevation", Value::from(c.level))]);
}

let mut band_layer = Layer::new("bands")?;
let mut world = band_layer.in_world(grid.bbox())?;
for b in &bands {
    world.push(None, b, [("lower", Value::from(b.lower)), ("upper", Value::from(b.upper))]);
}

let tile: Vec<u8> = encode_tile(&[line_layer, band_layer])?;
assert!(!tile.is_empty());
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

For polygonizing categorical rasters (`CellGrid`), see [`examples/contours_to_mvt.rs`](https://github.com/moradology/isoline/blob/main/examples/contours_to_mvt.rs), a complete `f32` DEM + land-class to multi-layer MVT pipeline.

## What it does

- **Contours (`NodeGrid::contours`)**: marching-squares isolines with consistent edge keying so neighboring tiles sharing boundary vertices line up without gaps.
- **Isobands (`NodeGrid::isobands`)**: filled `[lower, upper)` polygons with exterior rings and nested holes.
- **Polygonize (`CellGrid::polygonize`)**: GDAL-style polygonization (4-connectivity) of categorical rasters along pixel edges. Non-finite values and finite values outside `[i64::MIN as f64, 2^63)` are treated as nodata.
- **MVT encoding (`mvt::Layer`, `mvt::encode_tile`, `mvt::encode_tile_into`)**: transforms world coordinates on the fly (`push_lines_in_bbox`, `push_polygons_in_bbox`), clips, quantizes, orients, and writes Mapbox Vector Tile 2.1 protobuf bytes directly, with no protobuf dependency.

## Safety and targets

- `#![forbid(unsafe_code)]`.
- No dependencies with default features; `geo-types` is the only optional dependency.
- Builds for `wasm32-unknown-unknown`; CI tests on Linux x86_64 and aarch64.
- MSRV: Rust 1.88.

## Grids

The grid type decides how values relate to the bbox, so a raster can't be passed to the wrong algorithm with the wrong registration:

- `NodeGrid::pixel_centers(bbox, w, h, values)` / `pixel_centers_f32`: values sampled at pixel centres (GDAL's convention). Used for contours and isobands.
- `NodeGrid::vertices(bbox, w, h, values)` / `vertices_f32`: values sampled on a lattice whose outer nodes lie exactly on the bbox edges. Adjacent tiles evaluate identical seam vertices, so their contours join with no gap.
- `CellGrid::new(bbox, w, h, values)` / `from_f32`: each value covers a pixel area. Used for polygonize; a single row or column is fine.

`bbox` accepts either a named `Bbox::new(min_x, min_y, max_x, max_y)` or a positional `[min_x, min_y, max_x, max_y]` array. `values` is row-major and north-up, borrowed (`&[T]`, `&Vec<T>`, `&[T; N]`) or owned (`Vec<T>`, `Box<[T]>`, `Cow<[T]>`) with `f64` or zero-copy `f32` backing. All validation runs once, at construction, and returns a typed `GridError`. Both grid types expose `.bbox()` and `.finite_min_max()`.

## Borrowed nodata and streaming output

`NodeGrid` and `CellGrid` accept an exact sample-type sentinel and a borrowed byte mask.
A zero byte, a sentinel match, or any non-finite value excludes the sample from
`finite_min_max` and extraction. A missing node excludes every touching quad.
A missing pixel excludes just that pixel from polygonization. `values()` returns the original buffer.

```rust
use isoline::NodeGrid;

let dem = [0_f32, 2., -9999., 0., 2., 3.];
let mask = [255, 255, 255, 255, 255, 0];
let grid = NodeGrid::pixel_centers_f32([0., 0., 3., 2.], 3, 2, &dem)?
    .with_nodata(-9999.)
    .with_validity(&mask)?;
let mut segments = 0;
grid.visit_contours(&[1.], |level, points| {
    for edge in points.windows(2) {
        assert_eq!((level, edge[0], edge[1]), (1., [1., 0.5], [1., 1.5]));
        segments += 1;
    }
})?;
assert_eq!(segments, 1);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`visit_contours` emits one complete line or closed ring at a time in extraction order.
It retains one level's segment graph and a chunk range index for multi-level requests.
Reuse `ContourScratch::default()` with `scratch.visit(&grid, &levels, limits, emit)` across tiles.
`visit_isobands` emits `(lower, upper, &Polygon)` after nesting one band at a time.
The visitors validate thresholds up front. A later resource or topology error can leave
the sink with a prefix of the output.

Run `cargo bench --bench borrowed` for paired median throughput and peak live heap
above the source raster, including scratch creation. The owned case copies the raster,
replaces the sentinel with NaN, and collects contours. Both cases count output vertices.
For Criterion statistics run `cargo bench --manifest-path benches/criterion/Cargo.toml --target-dir target --bench borrowed`.

## Winding order

All polygons produced by `isobands` and `polygonize` are closed (`first == last`) and follow the **RFC 7946 right-hand rule** in north-up (Y-up) world coordinates: counter-clockwise exteriors and clockwise holes. `geo-types` conversions preserve this winding directly; `Polygon::orient_ccw()` / `into_ccw()` enforces it on externally constructed polygons. The MVT encoder reorients rings into MVT 2.1 Y-down winding automatically.

## Cargo features

- `mvt` (default): the MVT encoder (`isoline::mvt`). Disable with `default-features = false` if you only need extraction.
- `geo-types` (off): `From` conversions from `Contour` into `geo_types::MultiLineString`, from `Isoband` / `ClassPolygons` into `geo_types::MultiPolygon`, and from `Polygon` into `geo_types::Polygon`.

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

## Verification

Unit tests exhaustively check the Rust marching-squares and isoband topology directly:

- **Contour cell & pair topology** (`contours::tests::exhaustive_level_segments_topology`): across all 16 corner masks and both saddle polarities, every emitted segment joins distinct edges, each edge is used once iff its corners straddle the threshold, and across all 256 horizontal and 256 vertical adjacent-cell pairs shared interior crossings match in opposite directions.
- **Isoband cell & pair topology** (`isobands::tests::exhaustive_isoband_cell_and_pair_topology`): across all 81 single-cell band patterns and all 729 horizontal + 729 vertical adjacent-cell pairs through `NodeGrid::isobands`, every emitted polygon closes cleanly with CCW exteriors and CW holes.
- **Rounded crossings and nodata pinches** (`rows::tests`): reflected grids check that coincident crossings share a vertex, opposite edges cancel, and a loop returning to an open endpoint splits off. The tests compare complete ordered results from streaming `f32` rows and in-memory `f32` and `f64` grids.

## Testing

`cargo test` runs unit, integration, and README doctests. Maintainer-only oracle and release checks live in [RELEASING.md](https://github.com/moradology/isoline/blob/main/RELEASING.md).

## License

MIT. See [LICENSE](https://github.com/moradology/isoline/blob/main/LICENSE) and [NOTICE](https://github.com/moradology/isoline/blob/main/NOTICE).
