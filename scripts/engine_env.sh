#!/usr/bin/env bash
# engine_env.sh COMMAND...: run a command with the engine's switches (config/engine.env) and the paths of the built libraries.
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || die "which command?"
# The engine brings its own CUDA libraries; a system CUDA in this variable would be loaded before them.
unset LD_LIBRARY_PATH
for name in ${!VLLM_*}; do unset "$name"; done
set -a
source "$ROOT/config/engine.env"
VLLM_PP_LAYER_PARTITION=20,20
VLLM_V41_CARD_LIMIT_MIB=$CARD_LIMIT_MIB
VLLM_V41_EXL3_NATIVE=$MODEL_DIR/official-experts.json
VLLM_V41_EXL3_SPLIT_BANKS=$MODEL_DIR/parts
VLLM_V41_GUESS6=$MODEL_DIR/coarse-head/guess6.pt
VLLM_V41K_LIB=$BUILD_DIR/bench/v41k/build/v41k.so
VLLM_V41_INDEX_TILED_LIB=$BUILD_DIR/bench/v41idx/build/v41idx.so
VLLM_V41_INDEX_FUSE_LIB=$BUILD_DIR/bench/v41pidx/build/v41pidx.so
VLLM_V41_INDEX_TC_LIB=$BUILD_DIR/bench/v41idx3/build/v41idx3.so
VLLM_V41_DRAFT_GEMV_LIB=$BUILD_DIR/bench/v41draft/build/v41draft.so
VLLM_V41_PREFILL_FUSED_SO=$SITE/vllm/models/deepseek_v41/ds41_sparse_prefill.so
set +a
exec "$@"
