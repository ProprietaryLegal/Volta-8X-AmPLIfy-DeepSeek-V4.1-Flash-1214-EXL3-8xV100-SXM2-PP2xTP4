#!/usr/bin/env bash
# convert.sh: turn the downloaded weights into the files the server reads, 317 GB in MODEL_DIR. No card is used, no bit of the experts is changed.
# A finished part is not made again. Afterwards CHECKPOINT_DIR can be deleted.
source "$(dirname "$0")/common.sh"
need_commands git gcc-14 g++-14 nproc flock
[ -x "$PY" ] || die "the Python environment is not there yet; run scripts/build.sh first"
if ! [ -f "$MODEL_DIR/complete" ]; then
  while read -r _ _ _ name _; do [ -e "$CHECKPOINT_DIR/$name.ok" ] || die "$name is missing or was not checked in $CHECKPOINT_DIR; run scripts/weights.sh first"; done < <(grep -v '^#' "$ROOT/config/weights.txt"; awk '!/^#/ {print "-", "-", "-", $1}' "$ROOT/config/weight-ranges.txt" | uniq)
  mkdir -p "$MODEL_DIR/base" "$BUILD_DIR/logs"
  exec 9> "$MODEL_DIR/.lock"; flock -n 9 || die "another conversion is at work in $MODEL_DIR"
  have=$(holds "$MODEL_DIR")
  need_space "$MODEL_DIR" $((have < 320 ? 320 - have : 0)) "the converted model"
  cores=$(nproc)  # before the next line: with OMP_NUM_THREADS=1 nproc answers 1
  export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  convert() { local program=$1; shift; "$PY" "$ROOT/convert/$program" "$@"; }

  cp "$CHECKPOINT_DIR/deepseek-config.json" "$MODEL_DIR/base/config.json"
  cp "$CHECKPOINT_DIR"/{tokenizer.json,tokenizer_config.json,model.safetensors.index.json} "$MODEL_DIR/base/"
  convert drafter.py "$CHECKPOINT_DIR" "$MODEL_DIR/drafter"

  if ! [ -f "$MODEL_DIR/dense.gguf" ]; then
    say "the dense weights, about 5 minutes"
    ggml=$BUILD_DIR/ggml commit=1acee6bf8939948f9bcbf4b14034e4b475f06069
    if ! [ -e "$ggml/bin/libggml-base.so" ]; then
      rm -rf "$BUILD_DIR/llama.cpp"; git init -q "$BUILD_DIR/llama.cpp"
      git -C "$BUILD_DIR/llama.cpp" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$commit" || die "llama.cpp, whose quantizer is used, could not be fetched from GitHub"
      git -C "$BUILD_DIR/llama.cpp" checkout -q FETCH_HEAD
      env PATH="$VENV/bin:$PATH" CC=gcc-14 CXX=g++-14 bash -c '
        cmake -G Ninja -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
          -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF &&
        cmake --build "$2" --target ggml-base' _ "$BUILD_DIR/llama.cpp" "$ggml" > "$BUILD_DIR/logs/ggml.log" 2>&1 || die "ggml did not compile, see $BUILD_DIR/logs/ggml.log"
    fi
    convert template.py "$BUILD_DIR/template"
    convert dense.py "$CHECKPOINT_DIR" "$MODEL_DIR/dense.gguf" --template "$BUILD_DIR"/template/*.gguf --ggml "$ggml/bin/libggml-base.so" --threads "$cores"
  fi

  if ! [ -f "$MODEL_DIR/experts/index.json" ]; then
    # A process needs up to 3 GB of memory and one core, and reads and writes 10 GB for a layer.
    workers=$(awk -v cores="$cores" '/MemAvailable/ {m = int($2 / 4194304); w = m < cores ? m : cores; print (w < 1 ? 1 : w > 8 ? 8 : w)}' /proc/meminfo)
    say "the routed experts, 40 layers, $workers at a time"
    convert experts.py "$CHECKPOINT_DIR" "$MODEL_DIR/experts" --pack "$ROOT/engine/src/vllm/model_executor/layers/fused_moe/experts/exl3_8r/pack.py" --workers "$workers"
  fi

  if ! [ -f "$MODEL_DIR/engram.json" ]; then
    say "the Engram tables, about 10 minutes"
    convert engram.py "$CHECKPOINT_DIR" "$MODEL_DIR/engram.json"
  fi

  touch "$MODEL_DIR/complete"
fi
say "the model is ready: $MODEL_DIR. Next: scripts/start.sh"
