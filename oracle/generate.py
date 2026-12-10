#!/usr/bin/env python3
"""Regenerate tests/fixtures/gdal_oracle.txt from the pinned GDAL reference.

    uv run --no-project --python 3.12 --with rasterio==1.5.2 --with numpy \
        python oracle/generate.py [OUT]

The fixture is checked in; `tests/gdal_oracle.rs` compares isoline against it offline.
CI (`.github/workflows/oracle.yml`) regenerates it and fails on any diff.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gdal_ref as g  # noqa: E402

NODATA = -9999.0
NAN = float("nan")


def fmt(x):
    return "nan" if x != x else repr(float(x))


def coords(pts):
    return " ".join(f"{fmt(p[0])} {fmt(p[1])}" for p in pts)


class Case:
    """One grid. `v` is north-up row-major (isoline order); `south_up` feeds GDAL the same
    raster stored bottom-up with a positive-Y geotransform."""

    def __init__(self, name, v, x0=0.0, y0=0.0, pw=1.0, ph=1.0, south_up=False):
        self.name, self.v = name, np.asarray(v, float)
        self.x0, self.y0, self.pw, self.ph, self.south_up = x0, y0, pw, ph, south_up
        self.h, self.w = self.v.shape

    @property
    def bbox(self):
        return (self.x0, self.y0, self.x0 + self.w * self.pw, self.y0 + self.h * self.ph)

    def gdal_input(self):
        v = np.where(np.isnan(self.v), NODATA, self.v)
        if self.south_up:
            return v[::-1], (self.x0, self.pw, 0.0, self.y0, 0.0, self.ph)
        return v, (self.x0, self.pw, 0.0, self.y0 + self.h * self.ph, 0.0, -self.ph)

    def header(self, kind, levels=()):
        out = [f"case {self.name}", f"kind {kind}", f"size {self.w} {self.h}",
               "bbox " + " ".join(fmt(b) for b in self.bbox)]
        if levels:
            out.append("levels " + " ".join(fmt(l) for l in levels))
        out.append("values " + " ".join(fmt(x) for x in self.v.ravel()))
        out.append("expect")
        return out


def emit_contour(c, levels):
    v, gt = c.gdal_input()
    res = g.contour_lines(v, gt, levels, NODATA if np.isnan(c.v).any() else None)
    out = c.header("contour", levels)
    for lvl in levels:
        for ln in res[float(lvl)]:
            out.append(f"line {fmt(lvl)} {coords(ln)}")
    out.append("end")
    return out


def emit_isoband(c, levels):
    v, gt = c.gdal_input()
    res = g.contour_bands(v, gt, levels, NODATA if np.isnan(c.v).any() else None)
    out = c.header("isoband", levels)
    for (lo, hi), polys in sorted(res.items()):
        for poly in polys:
            out.append(f"poly {fmt(lo)} {fmt(hi)}")
            out.extend(f"ring {coords(r)}" for r in poly)
    out.append("end")
    return out


def emit_polygonize(c):
    v, gt = c.gdal_input()
    res = g.polygonize(v, gt, NODATA if np.isnan(c.v).any() else None)
    out = c.header("polygonize")
    for cls, rings in res:
        out.append(f"poly {cls}")
        out.extend(f"ring {coords(r)}" for r in rings)
    out.append("end")
    return out


def rng_field(seed, h, w, smooth=True, lo=0, hi=10, integer=False):
    r = np.random.default_rng(seed)
    a = r.uniform(lo, hi, (h, w))
    if smooth:  # cheap box blur so contours are long, nested curves
        for _ in range(2):
            p = np.pad(a, 1, mode="edge")
            a = sum(p[i:i + h, j:j + w] for i in range(3) for j in range(3)) / 9.0
    return np.round(a) if integer else a


def contour_cases():
    cs = []
    cs.append((Case("single_peak", [[0, 0, 0], [0, 10, 0], [0, 0, 0]]), [5.0]))
    cs.append((Case("ramp_h", [[0, 1, 2, 3]] * 3), [0.5, 1.5, 2.5]))
    cs.append((Case("ramp_diag", [[i + j for j in range(5)] for i in range(5)]), [2.5, 4.5, 6.5]))
    cs.append((Case("single_row", [[0, 10, 0, 10]]), [5.0]))
    cs.append((Case("single_pixel", [[3.0]]), [1.0, 3.0, 5.0]))
    cs.append((Case("flat_below", np.full((4, 4), 1.0)), [5.0]))
    cs.append((Case("flat_above", np.full((4, 4), 9.0)), [5.0]))
    cs.append((Case("no_levels_hit", [[0, 1], [1, 2]]), [-3.0, 10.0]))
    cs.append((Case("ties_axis", [[0, 5, 10], [0, 5, 10], [0, 5, 10]]), [5.0]))
    cs.append((Case("ties_point", [[0, 0, 0], [0, 5, 0], [0, 0, 0]]), [5.0]))
    cs.append((Case("ties_corner_ramp", [[0, 5, 10], [5, 10, 15], [10, 15, 20]]), [5.0, 10.0]))
    cs.append((Case("saddle_checker", [[0, 10], [10, 0]]), [5.0]))
    cs.append((Case("saddle_checker_hi", [[10, 0], [0, 10]]), [5.0]))
    cs.append((Case("checkerboard_6x6",
                    [[10.0 * ((i + j) % 2) for j in range(6)] for i in range(6)]), [3.0, 7.0]))
    cs.append((Case("nested_rings",
                    [[min(abs(i - 4.5), abs(j - 4.5)) * -1 + 5 for j in range(10)] for i in range(10)]),
                [1.0, 2.0, 3.0, 4.0]))
    cs.append((Case("nan_hole", [[0, 1, 2, 3], [1, NAN, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]), [2.5, 3.5]))
    cs.append((Case("nan_edge", [[NAN, 1, 2], [NAN, 3, 4], [NAN, 5, 6]]), [2.5, 3.5]))
    cs.append((Case("offset_nonsquare", rng_field(1, 7, 9), x0=-120.5, y0=33.25, pw=0.01, ph=0.02), [3.0, 4.5, 6.0]))
    cs.append((Case("south_up", rng_field(2, 8, 6), x0=100.0, y0=-50.0, pw=2.0, ph=3.0, south_up=True), [3.0, 5.0]))
    cs.append((Case("negative_levels", rng_field(3, 8, 8, lo=-10, hi=10), x0=-8, y0=-8), [-5.0, 0.0, 5.0]))
    for s in range(4, 10):
        cs.append((Case(f"random_smooth_{s}", rng_field(s, 24, 31), pw=10.0, ph=10.0), [2.0, 3.5, 5.0, 6.5, 8.0]))
    return cs


def band_cases():
    cs = []
    cs.append((Case("single_peak", [[0, 0, 0], [0, 10, 0], [0, 0, 0]]), [5.0, 20.0]))
    cs.append((Case("peak_two_bands", [[0, 0, 0, 0, 0], [0, 4, 6, 4, 0], [0, 6, 10, 6, 0],
                                         [0, 4, 6, 4, 0], [0, 0, 0, 0, 0]]), [2.0, 5.0, 8.0, 20.0]))
    cs.append((Case("ramp_h", [[0, 1, 2, 3]] * 3), [0.5, 1.5, 2.5]))
    cs.append((Case("single_row", [[0, 10, 0, 10]]), [5.0, 20.0]))
    cs.append((Case("flat_inside", np.full((4, 4), 7.0)), [5.0, 9.0]))
    cs.append((Case("flat_outside", np.full((4, 4), 1.0)), [5.0, 9.0]))
    cs.append((Case("saddle_checker", [[0, 10], [10, 0]]), [5.0, 20.0]))
    cs.append((Case("saddle_off_center", [[0, 10], [10, 0]]), [3.0, 20.0]))
    cs.append((Case("checkerboard_6x6", [[10.0 * ((i + j) % 2) for j in range(6)] for i in range(6)]), [3.0, 7.0]))
    cs.append((Case("ties_on_lower", [[0, 5, 10], [0, 5, 10], [0, 5, 10]]), [5.0, 20.0]))
    cs.append((Case("ties_on_upper", [[0, 5, 10], [0, 5, 10], [0, 5, 10]]), [-5.0, 5.0]))
    cs.append((Case("hole_ring", [[5, 5, 5, 5, 5], [5, 0, 0, 0, 5], [5, 0, 0, 0, 5], [5, 0, 0, 0, 5],
                                  [5, 5, 5, 5, 5]]), [3.0, 20.0]))
    cs.append((Case("nan_hole", [[0, 1, 2, 3], [1, NAN, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]), [1.5, 4.5]))
    cs.append((Case("offset_nonsquare", rng_field(11, 7, 9), x0=-120.5, y0=33.25, pw=0.01, ph=0.02), [3.0, 5.0, 7.0]))
    cs.append((Case("south_up", rng_field(12, 8, 6), x0=100.0, y0=-50.0, pw=2.0, ph=3.0, south_up=True), [3.0, 5.0, 7.0]))
    for s in range(13, 17):
        cs.append((Case(f"random_smooth_{s}", rng_field(s, 20, 25), pw=10.0, ph=10.0), [2.0, 4.0, 6.0, 8.0]))
    return cs


def poly_cases():
    cs = []
    cs.append(Case("single_pixel", [[7]]))
    cs.append(Case("single_row", [[1, 1, 2, 2, 1]]))
    cs.append(Case("single_col", [[1], [1], [2], [1]]))
    cs.append(Case("flat", np.full((4, 5), 3)))
    cs.append(Case("checker_4conn", [[(i + j) % 2 for j in range(6)] for i in range(6)]))
    cs.append(Case("diagonal_touch", [[1, 0], [0, 1]]))
    cs.append(Case("nested_holes", [[1] * 7, [1, 2, 2, 2, 2, 2, 1], [1, 2, 3, 3, 3, 2, 1], [1, 2, 3, 1, 3, 2, 1],
                                    [1, 2, 3, 3, 3, 2, 1], [1, 2, 2, 2, 2, 2, 1], [1] * 7]))
    cs.append(Case("ring_with_island", [[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0], [0, 1, 1, 1, 0],
                                        [0, 0, 0, 0, 0]]))
    cs.append(Case("pinch_point", [[1, 1, 0], [1, 0, 1], [0, 1, 1]]))
    cs.append(Case("nodata_hole", [[1, 1, 1], [1, NAN, 1], [1, 1, 1]]))
    cs.append(Case("nodata_split", [[1, NAN, 1], [1, NAN, 1], [1, NAN, 1]]))
    cs.append(Case("nodata_border", [[NAN, NAN, NAN], [NAN, 4, NAN], [NAN, NAN, NAN]]))
    cs.append(Case("negative_classes", [[-1, -1, 0], [-1, 5, 0], [2, 2, 0]]))
    cs.append(Case("offset_nonsquare", np.round(rng_field(21, 6, 8, lo=0, hi=3)), x0=500.0, y0=-20.5, pw=0.5, ph=2.0))
    cs.append(Case("south_up", np.round(rng_field(22, 6, 7, lo=0, hi=3)), x0=-3.0, y0=40.0, pw=3.0, ph=1.5, south_up=True))
    for s in range(23, 29):
        cs.append(Case(f"random_classes_{s}", np.round(rng_field(s, 16, 19, smooth=(s % 2 == 0), lo=0, hi=3.4)),
                       pw=30.0, ph=30.0))
    return cs


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, "tests", "fixtures", "gdal_oracle.txt")
    lines = [f"# GDAL {g.GDAL_VERSION} oracle fixtures; generated by oracle/generate.py. Do not edit."]
    for c, lv in contour_cases():
        c.name = "contour/" + c.name
        lines += emit_contour(c, lv)
    for c, lv in band_cases():
        c.name = "isoband/" + c.name
        lines += emit_isoband(c, lv)
    for c in poly_cases():
        c.name = "polygonize/" + c.name
        lines += emit_polygonize(c)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out_path} (GDAL {g.GDAL_VERSION})")


if __name__ == "__main__":
    main()
