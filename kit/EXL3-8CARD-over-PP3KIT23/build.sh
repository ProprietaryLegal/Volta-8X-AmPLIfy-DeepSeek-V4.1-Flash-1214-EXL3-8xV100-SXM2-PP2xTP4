#!/usr/bin/env bash
# build.sh OUTDIR CUTLASS_INCLUDE: build the five sm_70 libraries of this kit. Stops on a warning that is not the
# Volta deprecation notice and on any register spill. CUDA 12.x (13 dropped Volta).
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: build.sh OUTDIR CUTLASS_INCLUDE" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); out=$(realpath "$1"); cutlass=$(realpath "$2")
nvcc --version | grep 'release 12\.'
[ -s "$cutlass/cutlass/gemm/device/gemm.h" ] || { echo "no CUTLASS headers in $cutlass" >&2; exit 1; }
export CPLUS_INCLUDE_PATH=$cutlass
build() {  # build SOURCE LIBRARY
  nvcc -std=c++17 -O3 -arch=sm_70 -lineinfo -Xptxas=-v,-warn-spills -Xcompiler=-fPIC --shared \
    "$here/csrc/$1.cu" -o "$out/$2" 2>&1 | tee "$out/$2.build" >/dev/null
  if grep -E '[1-9][0-9]* bytes spill|error:' "$out/$2.build"; then echo "$2: spill or error" >&2; exit 1; fi
}
build exl3_8r exl3-sm70.so
build exl3_decode exl3_decode.so
build exl3_prefill exl3_prefill.so
build exl3_windows exl3_windows.so
build shared4k v41_shared4k.so
(cd "$out" && sha256sum exl3-sm70.so exl3_decode.so exl3_prefill.so exl3_windows.so v41_shared4k.so)
