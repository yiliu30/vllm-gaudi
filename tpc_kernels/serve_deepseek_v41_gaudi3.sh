#!/usr/bin/env bash
# One-step DeepSeek V4.1 Flash (1214 by default) serving on 8x Gaudi 3 (vllm-gaudi).
#
# Reproduces the tuned configuration: TPC decode kernels (Sinkhorn, attention,
# N256 experts, mHC), compiled decode prep/Engram, fp32 all-gather collective and
# the batch 1-8 Codex bucket file.
#   -> ~16.8 ms/token decode (59.7 tok/s) at 8-10K ctx, GSM8K full 1230/1319.
#
# Usage (inside the Habana container, from the vllm-gaudi checkout):
#   tpc_kernels/serve_deepseek_v41_gaudi3.sh [--build] [--512k] [extra vllm serve args...]
#
#   --build   build the TPC kernel DB + PT2 op libraries first (build_tpc.sh)
#   --512k    enable the 512K context configuration (MAX_MODEL_LEN=524288,
#             GPU_MEMORY_UTILIZATION=0.7); requires the FP8 SWA KV cache
#             (VLLM_HPU_DSV41_SWA_FP8, default on)
#
# Environment overrides: MODEL (default: DeepSeek-V4.1-Flash-1214, or /ckpt when the
#   checkpoint is bind-mounted there), SERVED_NAME, HOST, PORT,
#   MAX_MODEL_LEN (131072), MAX_NUM_SEQS (8), MAX_NUM_BATCHED_TOKENS (8192),
#   GPU_MEMORY_UTILIZATION (0.5), DSV41_TPC_BUILD_DIR (/work/build_tpc),
#   VLLM_BUCKETING_FROM_FILE (tpc_kernels/dsv41_codex_buckets.txt).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"

if [[ "${1:-}" == "--build" ]]; then
    shift
    bash "$HERE/build_tpc.sh"
fi

if [[ "${1:-}" == "--512k" ]]; then
    shift
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.7}"
fi

# Default to the 1214 checkpoint. Inside the Habana container the weights are normally
# bind-mounted at /ckpt (e.g. -v /home/yiliu7/DeepSeek-V4.1-Flash-1214:/ckpt:ro); when the
# Weka path is directly visible it is picked up automatically.
if [[ -z "${MODEL:-}" ]]; then
    for candidate in \
        /models/DeepSeek-V4.1-Flash-1214 \
        /home/yiliu7/DeepSeek-V4.1-Flash-1214 \
        /ckpt-1214 \
        /ckpt; do
        if [[ -d "$candidate" && -f "$candidate/config.json" ]]; then
            MODEL="$candidate"
            break
        fi
    done
    MODEL="${MODEL:-/ckpt}"
fi
SERVED_NAME="${SERVED_NAME:-deepseek-v4.1-flash-thinking}"
BUILD_DIR="${DSV41_TPC_BUILD_DIR:-/work/build_tpc}"
BUCKET_FILE="${VLLM_BUCKETING_FROM_FILE:-$HERE/dsv41_codex_buckets.txt}"

# --- TPC kernel DB + PT2 op libraries ---------------------------------------
export GC_KERNEL_PATH="$BUILD_DIR/libdeepseek_v4_gaudi2_kernels.so:/usr/lib/habanalabs/libtpc_kernels.so"
export VLLM_HPU_DSV4_TPC_OP_LIBRARY="$BUILD_DIR/hpu_dsv4_sinkhorn_pt2.so"
export VLLM_HPU_DSV41_TPC_ATTN_LIBRARY="$BUILD_DIR/hpu_dsv41_attn_pt2.so"
export VLLM_HPU_DSV41_TPC_MOE_LIBRARY="$BUILD_DIR/hpu_dsv41_moe_pt2.so"
export VLLM_HPU_DSV41_TPC_MHC_LIBRARIES="$BUILD_DIR/hpu_dsv41_mhc_pt2.so:$BUILD_DIR/hpu_dsv41_control_pt2.so"

# --- serving configuration ---------------------------------------------------
export PT_HPU_LAZY_MODE=0
export VLLM_SKIP_WARMUP="${VLLM_SKIP_WARMUP:-0}"
export VLLM_T_COMPILE_DYNAMIC_SHAPES=0
export VLLM_HPU_DSV41_DENSE_FP8=0
export VLLM_FULL_WARMUP=false   # do NOT enable: skip_guard_eval_unsafe miscompiles multi-shape frames
export VLLM_HPU_DSV4_TPC_SINKHORN=1
export VLLM_HPU_DSV41_TPC_ATTN=1
export VLLM_BUCKETING_FROM_FILE="$BUCKET_FILE"

# --- locate vllm (PATH install, or the /work/vllm_runtime_site target install) --
if command -v vllm >/dev/null 2>&1; then
    VLLM_BIN="${VLLM_BIN:-$(command -v vllm)}"
elif [[ -x /work/vllm_runtime_site/bin/vllm ]]; then
    export PYTHONPATH="/work/vllm_runtime_site:/work/port/vllm-gaudi${PYTHONPATH:+:${PYTHONPATH}}"
    VLLM_BIN="${VLLM_BIN:-/work/vllm_runtime_site/bin/vllm}"
else
    VLLM_BIN="${VLLM_BIN:-vllm}"
fi

echo "== DeepSeek V4.1 Flash (Gaudi 3) serve"
echo "   repo:      $REPO_ROOT"
echo "   model:     $MODEL"
echo "   tpc build: $BUILD_DIR"
echo "   buckets:   $BUCKET_FILE"
echo "   vllm:      $VLLM_BIN"

exec "$VLLM_BIN" serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --tokenizer "$MODEL" --tokenizer-mode deepseek_v41 --trust-remote-code \
    --dtype bfloat16 --tensor-parallel-size 8 --enable-expert-parallel \
    --max-model-len "${MAX_MODEL_LEN:-131072}" \
    --max-num-seqs "${MAX_NUM_SEQS:-8}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.5}" \
    --enable-prefix-caching \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
    --disable-log-stats \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
    "$@"
