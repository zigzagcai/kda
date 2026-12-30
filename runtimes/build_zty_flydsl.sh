#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run in a build venv with the same Python ABI and glibc as the worker.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "usage: MLIR_PATH=/path/to/llvm-build $0 ZTY_CHECKOUT NEW_WHEEL_DIR" >&2
    exit 2
fi
command -v patchelf >/dev/null || { echo "Install patchelf in the build environment" >&2; exit 1; }
source_dir=$(realpath "$1")
dest=$(realpath -m "$2")
revision=c9e477e59005a72915c7d3b779761ee6c25bb489
llvm=7f77ca0dbda4abbf9af06537b2c475f20ccd6007
jobs=${JOBS:-8}
cd "$source_dir"
test "$(git rev-parse HEAD)" = "$revision" || {
    echo "Expected zigzagcai/zty_FlyDSL at $revision" >&2
    exit 1
}
test "$(tr -d '[:space:]' < thirdparty/llvm-hash.txt)" = "$llvm"
test -f "${MLIR_PATH:?Set MLIR_PATH to the pinned LLVM build}/lib/cmake/mlir/MLIRConfig.cmake"
test -z "$(git status --porcelain --untracked-files=no --ignore-submodules=untracked)" || {
    echo "Build a clean checkout, including the pinned submodules" >&2
    exit 1
}
for sub in thirdparty/dlpack thirdparty/tvm-ffi; do
    test "$(git -C "$sub" rev-parse HEAD)" = "$(git rev-parse "HEAD:$sub")" || {
        echo "Initialize $sub at its pinned revision" >&2
        exit 1
    }
done
mkdir "$dest"
export FLYDSL_PACKAGE_VERSION_OVERRIDE=0.2.2+zty.c9e477e FLY_REBUILD=0
export HIP_PLATFORM=amd
bash scripts/build.sh "-j$jobs"
# LLVM 23's C runner links an extra versioned library missing from the
# branch's wheel manifest. Bundle the exact SONAME with the other MLIR libs.
libs=build-fly/python_packages/flydsl/_mlir/_mlir_libs
apfloat=$(patchelf --print-needed "$libs/libmlir_c_runner_utils.so" | grep '^libmlir_apfloat_wrappers\.so')
cp -L "$MLIR_PATH/lib/$apfloat" "$libs/$apfloat"
for lib in "$libs"/*.so "$libs"/*.so.*; do
    patchelf --set-rpath '$ORIGIN:/opt/rocm/lib' "$lib"
done
python3 setup.py bdist_wheel --dist-dir "$dest"
cd "$dest"
python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile

wheel, = Path.cwd().glob("flydsl-0.2.2+zty.c9e477e-*.whl")
with ZipFile(wheel) as archive:
    if not any(name.startswith("flydsl/_mlir/_mlir_libs/libFlyPythonCAPI.so") for name in archive.namelist()):
        raise SystemExit("Missing FlyDSL MLIR runtime")
    if not any("/libmlir_apfloat_wrappers.so." in name for name in archive.namelist()):
        raise SystemExit("Missing MLIR APFloat wrappers")
PY
sha256sum flydsl-*.whl > SHA256SUMS
cat SHA256SUMS
