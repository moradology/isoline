#!/usr/bin/env bash
# Regenerate the GDAL oracle fixture with pinned tools (needs only `uv`; no system GDAL).
#   oracle/run.sh [OUT]     default OUT: tests/fixtures/gdal_oracle.txt
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --no-project --python 3.12 \
  --with rasterio==1.5.2 --with numpy==2.5.5 --with affine==3.0.1 \
  python oracle/generate.py "$@"
