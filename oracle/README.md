# GDAL differential oracle

`tests/gdal_oracle.rs` compares isoline against GDAL for:

| isoline | GDAL reference |
|---|---|
| `CellGrid::polygonize` | `gdal_polygonize` with 4-connectivity (`GDALPolygonize` via `rasterio.features.shapes(connectivity=4)`) |
| `NodeGrid::contours` | `gdal_contour -fl` (`GDALContourGenerateEx`, `FIXED_LEVELS`) |
| `NodeGrid::isobands` | `gdal_contour -p -fl` (`POLYGONIZE=YES`) |

**Pinned reference:** GDAL 3.12.2, as bundled in the `rasterio==1.5.2` manylinux wheel
(`numpy==2.5.5`, `affine==3.0.1`). No system GDAL is needed; the contour generator is called through
`ctypes` on the wheel's own `libgdal`.

Case matrix (66 grids): checkerboards, nested holes/islands, pinch points, exact ties on levels,
NaN/nodata (hole, edge, splitting a class), single-pixel/row/column grids, flat grids, empty
levels, negative levels/classes, non-square pixels with offset origins, south-up (positive-Y
geotransform) rasters, and seeded random smooth/categorical fields.

## Workflow

The fixture `tests/fixtures/gdal_oracle.txt` (inputs + GDAL's raw output) is checked in, so
`cargo test` runs the oracle offline. To regenerate:

```sh
oracle/run.sh                # rewrite tests/fixtures/gdal_oracle.txt
git diff --exit-code tests/fixtures
```

`.github/workflows/oracle.yml` does exactly that on push, PRs and weekly, then runs the Rust test.

## Canonicalization

Lines are compared as unordered segments (tolerance 1e-5 pixel). Rings drop closing and collinear
vertices, are wound CCW and rotated to their smallest vertex; polygon/hole order is ignored.
Isobands are compared by per-band area and point membership (see below).

## Intentional differences

* **Half-pixel border.** GDAL pads the raster and extends lines/bands half a pixel past the outer
  nodes. isoline covers the node lattice only, so GDAL output is clipped to it.
* **Vertex nudging.** GDAL offsets contour vertices by ~1e-7 pixel; compared with a tolerance.
* **Saddle cells.** GDAL always joins the same diagonal; isoline chooses by the bilinear centre
  value. Saddle cells are compared only by their set of edge crossings (and excluded from band
  area/membership checks).
* **Nodata.** GDAL contours cells with a nodata corner as a triangle; isoline breaks the line.
  Such cells are excluded (polygonize treats nodata identically and is compared exactly).
* **Exact ties.** A node exactly on a level produces a ~1e-7-pixel loop in GDAL and nothing in
  isoline (zero measure); isoline treats `v >= level` as above.
* **Single row/column.** `NodeGrid` needs at least 2x2; GDAL emits only border padding there.
* **Rotated geotransforms** have no isoline equivalent (axis-aligned bbox only) and are not tested.
