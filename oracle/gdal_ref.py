"""Thin GDAL reference driver (pinned via rasterio's bundled libgdal).

Provides `contour_lines`, `contour_bands` (GDALContourGenerateEx, i.e. what
`gdal_contour -fl` / `-p` call) and `polygonize` (rasterio.features.shapes ->
GDALPolygonize, 4-connectivity).  Everything works from in-memory arrays so no GDAL
command-line tools or system packages are required.
"""
import ctypes as C
import glob
import json
import math
import os
import tempfile

import numpy as np
import rasterio
import rasterio.features
from affine import Affine

GDAL_VERSION = rasterio.__gdal_version__


def _lib():
    d = os.path.join(os.path.dirname(rasterio.__file__), os.pardir, "rasterio.libs")
    path = glob.glob(os.path.join(d, "libgdal*.so*"))[0]
    lib = C.CDLL(path)
    p = C.c_void_p
    lib.GDALAllRegister.restype = None
    lib.GDALGetDriverByName.restype = p
    lib.GDALGetDriverByName.argtypes = [C.c_char_p]
    lib.GDALCreate.restype = p
    lib.GDALCreate.argtypes = [p, C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_int, p]
    lib.GDALGetRasterBand.restype = p
    lib.GDALGetRasterBand.argtypes = [p, C.c_int]
    lib.GDALSetGeoTransform.argtypes = [p, C.POINTER(C.c_double)]
    lib.GDALRasterIO.argtypes = [p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
                                 p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
    lib.GDALSetRasterNoDataValue.argtypes = [p, C.c_double]
    lib.GDALDatasetCreateLayer.restype = p
    lib.GDALDatasetCreateLayer.argtypes = [p, C.c_char_p, p, C.c_int, p]
    lib.OGR_Fld_Create.restype = p
    lib.OGR_Fld_Create.argtypes = [C.c_char_p, C.c_int]
    lib.OGR_L_CreateField.argtypes = [p, p, C.c_int]
    lib.GDALContourGenerateEx.argtypes = [p, p, p, p, p]
    lib.GDALClose.argtypes = [p]
    lib.CSLAddString.restype = p
    lib.CSLAddString.argtypes = [p, C.c_char_p]
    lib.GDALAllRegister()
    return lib


_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        _LIB = _lib()
    return _LIB


def _contour(values, gt, levels, polygon, nodata):
    """values: (h, w) float64 array in raster (top-down) order; gt: GDAL geotransform."""
    L = lib()
    h, w = values.shape
    mem = L.GDALCreate(L.GDALGetDriverByName(b"MEM"), b"", w, h, 1, 7, None)  # GDT_Float64
    arr = np.ascontiguousarray(values, dtype=np.float64)
    gtc = (C.c_double * 6)(*gt)
    L.GDALSetGeoTransform(mem, gtc)
    band = L.GDALGetRasterBand(mem, 1)
    assert L.GDALRasterIO(band, 1, 0, 0, w, h, arr.ctypes.data_as(C.c_void_p), w, h, 7, 0, 0) == 0
    if nodata is not None:
        L.GDALSetRasterNoDataValue(band, nodata)
    out = tempfile.mktemp(suffix=".geojson")
    ds = L.GDALCreate(L.GDALGetDriverByName(b"GeoJSON"), out.encode(), 0, 0, 0, 0, None)
    # OGRwkbGeometryType: wkbLineString25D=0x80000002, wkbMultiPolygon=6
    layer = L.GDALDatasetCreateLayer(ds, b"c", None, 6 if polygon else (2 | 0x80000000), None)
    L.OGR_L_CreateField(layer, L.OGR_Fld_Create(b"ID", 0), 1)
    L.OGR_L_CreateField(layer, L.OGR_Fld_Create(b"ELEV_MIN" if polygon else b"ELEV", 2), 1)
    if polygon:
        L.OGR_L_CreateField(layer, L.OGR_Fld_Create(b"ELEV_MAX", 2), 1)
    opts = None
    nodata_opt = [] if nodata is None else ["NODATA=" + repr(float(nodata))]
    # Fixed levels: GDAL's own `-fl` is spelled FIXED_LEVELS in the C options.
    for o in (
        ["FIXED_LEVELS=" + ",".join(repr(float(v)) for v in levels), "ID_FIELD=0"] + nodata_opt
        + (["ELEV_FIELD_MIN=1", "ELEV_FIELD_MAX=2", "POLYGONIZE=YES"] if polygon else ["ELEV_FIELD=1"])
    ):
        opts = L.CSLAddString(opts, o.encode())
    rc = L.GDALContourGenerateEx(band, layer, opts, None, None)
    assert rc == 0, rc
    L.GDALClose(ds)
    L.GDALClose(mem)
    with open(out) as f:
        data = json.load(f)
    os.unlink(out)
    return data["features"]


def contour_lines(values, gt, levels, nodata=None):
    """Return {level: [polyline [[x, y], ...], ...]} from GDAL fixed-level contouring."""
    res = {float(l): [] for l in levels}
    for f in _contour(values, gt, levels, False, nodata):
        g = f["geometry"]
        lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        res[float(f["properties"]["ELEV"])].extend([[c[0], c[1]] for c in ln] for ln in lines)
    return res


def contour_bands(values, gt, levels, nodata=None):
    """Return {(lo, hi): [polygon [ring, ...], ...]} for the bands between consecutive levels."""
    res = {}
    for f in _contour(values, gt, levels, True, nodata):
        p = f["properties"]
        lo, hi = p["ELEV_MIN"], p["ELEV_MAX"]
        if lo is None or hi is None:
            continue  # open-ended (-inf, l0) / [ln, inf) bands
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        res.setdefault((lo, hi), []).extend(polys)
    return res


def polygonize(values, gt, nodata=None):
    """4-connected GDAL polygonize of an integer-valued raster -> [(class, [ring, ...]), ...]."""
    arr = np.ascontiguousarray(values, dtype=np.float32)
    mask = None if nodata is None else (arr != np.float32(nodata)) & ~np.isnan(arr)
    if mask is None:
        mask = ~np.isnan(arr)
    out = []
    for geom, v in rasterio.features.shapes(arr, mask=mask, transform=Affine.from_gdal(*gt), connectivity=4):
        out.append((int(v), geom["coordinates"]))
    return out
