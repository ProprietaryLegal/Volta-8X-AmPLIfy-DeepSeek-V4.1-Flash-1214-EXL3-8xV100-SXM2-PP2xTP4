#!/usr/bin/env bash
# build.sh: the Python environment, the engine from engine/src and every kernel library from kernels/, into BUILD_DIR. No card is used.
# One to three hours with JOBS=4. A finished part is built again only if its source has changed since; to start over delete in BUILD_DIR: venv, or engine and wheel, or kernels.
source "$(dirname "$0")/common.sh"
need_commands python3.12 git gcc-14 g++-14 gcc-13 g++-13 patch objdump
[ -x "$CUDA_128/bin/nvcc" ] && [ -x "$CUDA_126/bin/nvcc" ] && [ -x "$CUDA_124/bin/nvcc" ] || die "the compiler is not there yet; run scripts/toolchain.sh first"
logs=$BUILD_DIR/logs; mkdir -p "$logs"

# Each finished part keeps the sha256 of the source it was made from.
digest() { (cd "$ROOT" && find "$@" -type f ! -name '*.pyc' ! -name '*.md' ! -path '*/.pytest_cache/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64); }
made() { [ "$(cat "$1" 2> /dev/null)" = "$2" ]; }
no_server() { if pid=$(server); then die "there is something to build, and the server (process $pid) runs from what would be replaced; end it first: scripts/stop.sh"; fi; }
packages=$(digest config/requirements.txt) engine=$(digest config/requirements.txt engine/src) kernels=$(digest config/requirements.txt engine/src kernels)
if ! made "$VENV/.packages" "$packages" || ! made "$BUILD_DIR/wheel/source" "$engine" || ! made "$VENV/.engine" "$engine" || ! made "$BUILD_DIR/kernels/source" "$kernels"; then
  free=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$free" -ge $((JOBS * 4 + 4)) ] || die "$JOBS compilers at once need $((JOBS * 4 + 4)) GiB of free memory, there are $free; lower JOBS in config/settings.env"
  have=$(holds "$BUILD_DIR"); need_space "$BUILD_DIR" $((have < 30 ? 30 - have : 0)) "the rest of the build"
  no_server
fi

if ! made "$VENV/.packages" "$packages"; then
  say "Python packages (about 6 GB), log $logs/packages.log"
  rm -rf "$VENV"; python3.12 -m venv "$VENV"
  "$PY" -m pip install --disable-pip-version-check --no-cache-dir --require-hashes --no-deps -r "$ROOT/config/requirements.txt" > "$logs/packages.log" 2>&1 \
    || die "the packages could not be installed; the end of the log: $(tail -3 "$logs/packages.log")"
  echo "$packages" > "$VENV/.packages"
fi

if ! made "$BUILD_DIR/wheel/source" "$engine"; then
  say "the engine, log $logs/engine.log"
  # Built in a copy: the clone stays as it is. A compile that was stopped goes on where it was. The copy holds what the compile made and exactly the
  # files of the source: one that has changed is copied again, one that is gone is taken out. build/lib* is where the wheel is put together.
  copy=$BUILD_DIR/engine; rm -rf "$BUILD_DIR/wheel" "$BUILD_DIR/wheel.part"
  [ -f "$copy/.copied" ] || { rm -rf "$copy"; mkdir "$copy"; touch "$copy/.copied"; }
  (cd "$ROOT/engine/src" && find . -type f ! -name '*.pyc' ! -path '*/.pytest_cache/*' -print0 | xargs -0 sha256sum | LC_ALL=C sort) > "$copy/.source"
  LC_ALL=C comm -23 "$copy/.copied" "$copy/.source" | cut -c67- | (cd "$copy" && xargs -rd '\n' rm -f)
  LC_ALL=C comm -13 "$copy/.copied" "$copy/.source" | cut -c67- | (cd "$ROOT/engine/src" && xargs -rd '\n' cp --parents -t "$copy")
  mv "$copy/.source" "$copy/.copied"; rm -rf "$copy"/build/lib*
  (cd "$copy" && env CUDA_HOME="$CUDA_128" PATH="$VENV/bin:$CUDA_128/bin:$PATH" CC=gcc-14 CXX=g++-14 CUDA_VISIBLE_DEVICES= \
    TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70 VLLM_TARGET_DEVICE=cuda MAX_JOBS="$JOBS" NVCC_THREADS=1 \
    VLLM_VERSION_OVERRIDE=1.5.2.dev1277+volta8x "$PY" -m build --wheel --no-isolation --outdir "$BUILD_DIR/wheel.part" .) > "$logs/engine.log" 2>&1 \
    || die "the engine did not compile; the end of the log: $(tail -15 "$logs/engine.log")"
  # Two sources that this build fetches from GitHub are named by a tag there. These are the commits the published engine was made from.
  for one in cutlass=da5e086dab31d63815acafdac9a9c5893b1c69e2 triton_kernels=0add68262ab0a2e33b84524346cb27cbb2787356; do
    [ "$(git -C "$copy/.deps/${one%%=*}-src" rev-parse HEAD)" = "${one#*=}" ] || die "GitHub gave another ${one%%=*} than commit ${one#*=}, which this engine is made with; see $copy/.deps"
  done
  echo "$engine" > "$BUILD_DIR/wheel.part/source"; mv "$BUILD_DIR/wheel.part" "$BUILD_DIR/wheel"; rm -f "$VENV/.engine"
fi
if ! made "$VENV/.engine" "$engine"; then
  no_server  # one may have been started while the engine compiled
  "$PY" -m pip install --disable-pip-version-check --no-deps --force-reinstall "$BUILD_DIR"/wheel/*.whl > "$logs/install.log" 2>&1 || die "the engine could not be installed, see $logs/install.log"
  rm -rf "$BUILD_DIR/kernels"; echo "$engine" > "$VENV/.engine"
fi

if ! made "$BUILD_DIR/kernels/source" "$kernels"; then
  say "the kernel libraries, reports in $BUILD_DIR/kernels"
  rm -rf "$BUILD_DIR/kernels" "$BUILD_DIR/bench"
  "$PY" -I "$ROOT/kernels/build.py" --engine "$ROOT/engine/src" --cuda-12.8 "$CUDA_128" --cuda-12.6 "$CUDA_126" --cuda-12.4 "$CUDA_124" --out "$BUILD_DIR/kernels" \
    --site "$SITE" --bench "$BUILD_DIR/bench" --jobs "$JOBS"
  echo "$kernels" > "$BUILD_DIR/kernels/source"
fi

# The driver brings libcuda.so.1; without it nothing here can be loaded, whether it is built right or not.
"$PY" -I -c 'import ctypes; ctypes.CDLL("libcuda.so.1")' 2> /dev/null || die "everything is built, but NOT CHECKED: this machine has no NVIDIA driver (libcuda.so.1). Install it and run scripts/build.sh again; only the check is left"
say "does what was built load?"
bash "$ROOT/scripts/engine_env.sh" "$PY" -I "$ROOT/scripts/check_engine.py" "$ROOT/kernels/libraries.toml" "$SITE" "$BUILD_DIR/bench" \
  || die "the built engine does not load, see above"
say "built. Next: scripts/weights.sh"
