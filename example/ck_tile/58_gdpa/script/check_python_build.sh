#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Build the GDPA Python extension with one kernel, then import it.
# This catches C++ API changes that break the bindings; no GPU is required.
# Objects and tools go to the package's build/ directory.
# Usage: check_python_build.sh [tools_dir]   (GPU_ARCHS defaults to gfx1250)

set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_DIR="$SCRIPT_DIR/../python"
CHECK_DIR=$(realpath -m "${1:-$PYTHON_DIR/build/check-tools}")
PYTHON=${PYTHON:-python3}

# Install build tools into a private user site; the image keeps providing PyTorch.
export PYTHONUSERBASE="$CHECK_DIR/python"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PIP_CACHE_DIR="$CHECK_DIR/pip-cache"
export PIP_BREAK_SYSTEM_PACKAGES=1
"$PYTHON" -m pip install --user --quiet 'cmake>=3.21' ninja 'setuptools>=64' wheel

export GPU_ARCHS=${GPU_ARCHS:-gfx1250}
export MAX_JOBS=${MAX_JOBS:-$(nproc)}
# One kernel instance; a filter that selects none would leave the bindings unchecked.
FILTER="gdpa_fwd_d128_bf16_group_*_rotating_*"
BLOBS=$(mktemp)
"$PYTHON" "$SCRIPT_DIR/../generate.py" --targets "${GPU_ARCHS//;/,}" --list_blobs "$BLOBS" --filter "$FILTER"
if ! grep -q 'gdpa_fwd_d128_' "$BLOBS"; then
    echo "check_python_build.sh: the instance filter '$FILTER' selects no kernel" >&2
    rm -f "$BLOBS"
    exit 1
fi
rm -f "$BLOBS"
export CK_TILE_GDPA_CMAKE_ARGS="-DGDPA_FWD_INSTANCE_FILTER=$FILTER"
"$PYTHON" -m pip install --user --no-build-isolation --no-deps -v "$PYTHON_DIR"

# Python loads extensions with RTLD_NOW, so this also reports unresolved symbols.
cd "$CHECK_DIR"
"$PYTHON" -c "import ck_tile_gdpa, ck_tile_gdpa._C as C; print('Loaded', C.__file__)"
