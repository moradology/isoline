# /// script
# dependencies = ["mapbox-vector-tile==2.3.0", "shapely==2.1.2"]
# ///
"""Check decoded MVT geometry, holes, orientation and attribute associations."""

import subprocess
import tempfile
from pathlib import Path

import mapbox_vector_tile
from shapely.geometry import LineString, Point, box, shape

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "oracle.mvt"
    subprocess.run(
        ["cargo", "run", "--example", "mvt_oracle", "--", str(path)], check=True
    )
    tile = mapbox_vector_tile.decode(
        path.read_bytes(), default_options={"y_coord_down": True}
    )

assert set(tile) == {"classes", "clip"}
layer = tile["classes"]
assert layer["version"] == 2 and layer["extent"] == 70
features = layer["features"]
assert len(features) == 3
classes = {}
for f in features:
    value = f["properties"]["class"]
    assert f["id"] == value
    classes[value] = shape(f["geometry"])
    assert classes[value].is_valid
assert set(classes) == {1, 2, 3}
assert classes[1].equals(
    box(0, 0, 70, 70).difference(box(20, 20, 50, 50)).difference(box(0, 0, 10, 10))
)
assert classes[2].equals(box(30, 30, 40, 40))
assert classes[3].equals(box(0, 0, 10, 10))
for y in range(7):
    for x in range(7):
        hits = [
            k for k, g in classes.items() if g.contains(Point(10 * x + 5, 10 * y + 5))
        ]
        expected = [
            "3111111",
            "1111111",
            "1100011",
            "1102011",
            "1100011",
            "1111111",
            "1111111",
        ]
        value = int(expected[y][x])
        assert hits == ([value] if value else []), (x, y, hits)
clip = tile["clip"]
assert clip["extent"] == 8 and len(clip["features"]) == 2
poly, line = clip["features"]
assert (
    poly["id"] == 7 and line["id"] == 8 and line["properties"] == {"name": "crossing"}
)
parts = shape(poly["geometry"])
assert parts.is_valid and parts.equals(box(1, 0, 3, 6).union(box(5, 0, 7, 6)))
assert shape(line["geometry"]).equals(LineString([(0, 3), (8, 3)]))
print("MVT verified: 2 layers, 5 features, 49 cell centers")
