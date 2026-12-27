#!/usr/bin/env bash
set -euo pipefail
export GC_KERNEL_PATH=/work/build_tpc/libdeepseek_v4_gaudi2_kernels.so:/usr/lib/habanalabs/libtpc_kernels.so
export PYTHONPATH=/work/vllm_runtime_site:/work/port/vllm-gaudi
export PT_HPU_LAZY_MODE=0
export VLLM_T_COMPILE_DYNAMIC_SHAPES=0
export VLLM_HPU_DSV41_DENSE_FP8=0
export VLLM_FULL_WARMUP=false
export VLLM_HPU_DSV4_TPC_SINKHORN=1
export VLLM_HPU_DSV41_TPC_ATTN=1
export VLLM_BUCKETING_FROM_FILE=/work/dsv41_codex_buckets.txt
export PYTHONUNBUFFERED=1

SERVE_CMD="/work/vllm_runtime_site/bin/vllm serve /ckpt --served-model-name deepseek-v4.1-flash-thinking --tokenizer /ckpt --tokenizer-mode deepseek_v41 --trust-remote-code --dtype bfloat16 --tensor-parallel-size 8 --enable-expert-parallel --max-model-len 524288 --max-num-seqs 8 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.7 --enable-prefix-caching --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice --disable-log-stats --host 127.0.0.1 --port 8000"
BENCH_CMD="/work/vllm_runtime_site/bin/vllm bench serve --backend openai-chat --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions --model /ckpt --served-model-name deepseek-v4.1-flash-thinking --tokenizer /ckpt --tokenizer-mode deepseek_v41 --trust-remote-code --dataset-name random --ignore-eos --disable-tqdm --metric-percentiles 50,90,99"

mkdir -p /work/diag/sweep_results
cd /work/diag/sweep
exec /work/vllm_runtime_site/bin/vllm bench sweep serve \
  --serve-cmd "$SERVE_CMD" \
  --bench-cmd "$BENCH_CMD" \
  --bench-params bench_params_ms8.json \
  --num-runs 1 \
  --server-ready-timeout 1200 \
  -o /work/diag/sweep_results \
  -e ms8_sweep
