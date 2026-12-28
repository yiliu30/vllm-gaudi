# TPC kernels for DeepSeek V4.1 on Gaudi 3

Default checkpoint for serving: **DeepSeek-V4.1-Flash-1214** (identical config and tensor
names to 1017; see `deepseek_v41_gaudi3_opt/SERVE_RECIPE.md` for the accuracy comparison:
AIME 2026 27/30 = 90.0% vs 24/30 = 80.0%).

Vendored TPC kernel sources, host glue and PT2 op bindings used by
`vllm_gaudi/models/deepseek_v41/*` when the TPC feature switches are enabled
(`VLLM_HPU_DSV4_TPC_SINKHORN`, `VLLM_HPU_DSV41_TPC_ATTN`, `VLLM_HPU_DSV41_MOE_N256`,
`VLLM_HPU_DSV41_TPC_MHC`; all default on when the compiled artifacts are present).

## Provenance / license

- Source: [1CatAI/1Cat-vLLM-Gaudi](https://github.com/1CatAI/1Cat-vLLM-Gaudi), Apache-2.0
  (see `LICENSE`, `deepseek_v4/NOTICE`), commit `e2266e0`, directories
  `csrc/deepseek_v4/` and `csrc/flashinfer_gaudi/`.
- Local patch: `patches_gaudi3.patch` — `deepseek_v4/host/entry_points.cpp`
  (`GetKernelGuids`) now also returns the custom GUID table for `DEVICE_ID_GAUDI3`
  (upstream gates it to `DEVICE_ID_GAUDI2` only). Required for any TPC node to resolve
  on Gaudi 3.

## Contents

| Path | Contents |
| --- | --- |
| `deepseek_v4/kernels/` | 250 TPC kernels (`.c`), compiled with `tpc-clang -march=gaudi3` |
| `deepseek_v4/host/` | host glue (`GetKernelName` / `GetGcDefinitions`), GUID registry (`entry_points.cpp`) |
| `deepseek_v4/pytorch/` | PT2 op bindings (`custom_op` library) |
| `deepseek_v4/include/`, `tests/`, `CMakeLists.txt`, `NOTICE` | headers, tests, build files |
| `flashinfer_gaudi/` | shared norm/attention math headers |
| `tools/` | `build_db.py` (kernel DB), `build_pt2.py` (PT2 op libs), `compile_tpc.py` |
| `build_tpc.sh` | one-shot build of the kernel DB + all five PT2 op libraries |
| `serve_deepseek_v41_gaudi3.sh` | one-step server launcher with the tuned config (`--build` to build first) |
| `dsv41_codex_buckets.txt` | prompt / decode bucket file used by the launcher |

## Ops used by the model (decode)

| Op | Used for |
| --- | --- |
| `custom_deepseek_v4_sinkhorn4_gaudi2` | mHC Sinkhorn (hc==4) |
| `custom_deepseek_v41_attention_norm_bf16_gaudi2` | Q-LoRA norm |
| `custom_deepseek_v41_kv_norm_rope_bf16_gaudi2` | KV norm + RoPE |
| `custom_deepseek_v41_quant_roundtrip_bf16_gaudi2` | KV FP8 roundtrip |
| `custom_deepseek_v41_rope_bf16_gaudi2` / `..._rope_inverse_bf16_gaudi2` | Q / output RoPE |
| `custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2` | indexer FP4 roundtrip |
| `custom_deepseek_v41_expert_n256_moe_prequant_direct_finalize_prefetch_w2_fp8_gaudi2` | MoE N256 decode (m=1) |
| `custom_deepseek_v41_expert_n256_moe_token_wide_sat_fp8_gaudi2` | MoE N256 decode (m<=6) |
| `custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2` | mHC control GEMV + RRMS |
| `custom_deepseek_v41_mhc_gates_f32_gaudi2` | mHC gates (softmax + Sinkhorn) |
| `custom_deepseek_v41_mhc_gates_post_gaudi2` | mHC hc_post + next hc_pre (collapsed decode) |

## One-step reproducer

Inside the Habana container, from the vllm-gaudi checkout:

```bash
# build the TPC kernel DB + the five PT2 op libraries into $DSV41_TPC_BUILD_DIR
tpc_kernels/build_tpc.sh                       # default /work/build_tpc

# start the server with the tuned configuration (builds first if --build is given)
tpc_kernels/serve_deepseek_v41_gaudi3.sh       # default model 1214 (/ckpt or Weka path), port 8000
tpc_kernels/serve_deepseek_v41_gaudi3.sh --build   # build + serve in one step
tpc_kernels/serve_deepseek_v41_gaudi3.sh --512k    # 512K ctx: MAX_MODEL_LEN=524288, GPU_MEMORY_UTILIZATION=0.7
# extra arguments are passed through to `vllm serve`, e.g. --port 8001

# container bind for the 1214 checkpoint (if /ckpt is not already 1214):
#   docker run ... -v /home/yiliu7/DeepSeek-V4.1-Flash-1214:/ckpt:ro ...
```

`serve_deepseek_v41_gaudi3.sh` exports the full configuration
(`GC_KERNEL_PATH`, `VLLM_HPU_DSV4_TPC_SINKHORN`, `VLLM_HPU_DSV41_TPC_ATTN`,
`VLLM_HPU_DSV41_DENSE_FP8=0`, `VLLM_T_COMPILE_DYNAMIC_SHAPES=0`,
`VLLM_FULL_WARMUP=false`, `VLLM_BUCKETING_FROM_FILE=tpc_kernels/dsv41_codex_buckets.txt`)
and runs `vllm serve` with the validated flags (`--max-num-seqs 8`,
`--max-model-len 131072`, `--gpu-memory-utilization 0.5`, `--enable-prefix-caching`,
`--reasoning-parser deepseek_v41`, `--tool-call-parser deepseek_v41`).

Expected: ~2 min model load + ~180 s warmup (24 prompt + 5 decode buckets) and
**~16.8 ms/token (59.7 tok/s)** decode at 8-10K context.

`--512k` enables the 512K context configuration (524288 tokens, FP8 SWA KV cache:
3.125 MiB per 128-token block, 4856 blocks at util 0.7 = 621K tokens; warmup
~215-225 s). Verified: 485K-token prompt answered correctly, decode at 8-10K
unchanged (17.34/17.42 ms/token), GSM8K full 1233/1319 (93.48%).

## Build

`build_tpc.sh` runs the steps below; the individual commands are:

### 1. Kernel DB (250 kernels, `tpc-clang -march=gaudi3`)

```bash
python3 tpc_kernels/tools/build_db.py \
  --src tpc_kernels/deepseek_v4 --db "$BUILD_DIR/db" \
  --out "$BUILD_DIR/libdeepseek_v4_gaudi2_kernels.so" --jobs 32
```

### 2. PT2 op libraries

Each `*.cpp` self-registers its ops through `TORCH_LIBRARY_FRAGMENT` +
`habana::KernelRegistry`; build only the files needed for each library:

```bash
B="python3 tpc_kernels/tools/build_pt2.py --src-dir tpc_kernels/deepseek_v4/pytorch --out"
# mHC Sinkhorn
$B "$BUILD_DIR/hpu_dsv4_sinkhorn_pt2.so" \
   hpu_dsv4_sinkhorn_pt2.cpp
# attention / indexer / compressor ops
$B "$BUILD_DIR/hpu_dsv41_attn_pt2.so" \
   hpu_dsv41_attention_norm_quant_pt2.cpp hpu_dsv41_candidate_coordinates_pt2.cpp \
   hpu_dsv41_candidate_gather_pt2.cpp hpu_dsv41_compressor_batch_gather_pt2.cpp \
   hpu_dsv41_compressor_batch_pt2.cpp hpu_dsv41_compressor_pair_pt2.cpp \
   hpu_dsv41_csa2_prep_pt2.cpp hpu_dsv41_decoded_kv_pt2.cpp hpu_dsv41_index_pt2.cpp \
   hpu_dsv41_kv_norm_rope_pt2.cpp hpu_dsv41_kv_pack_pt2.cpp \
   hpu_dsv41_quant_roundtrip_pt2.cpp hpu_dsv41_rope_pt2.cpp \
   hpu_dsv41_swa_pack_pt2.cpp hpu_dsv4_sparse_attn_pt2.cpp
# MoE N256 expert ops / router
$B "$BUILD_DIR/hpu_dsv41_moe_pt2.so" \
   hpu_dsv41_bf16_linear_f32_pt2.cpp hpu_dsv41_expert_n256_pt2.cpp \
   hpu_dsv41_feature_silu_pt2.cpp hpu_dsv41_router_logits_top6_pt2.cpp \
   hpu_dsv41_router_top6_pt2.cpp
# mHC gates / post-collapse
$B "$BUILD_DIR/hpu_dsv41_mhc_pt2.so" \
   hpu_dsv41_mhc_gates_post_pt2.cpp hpu_dsv41_mhc_gates_pt2.cpp \
   hpu_dsv41_mhc_post_collapse_f32_pt2.cpp hpu_dsv41_mhc_post_collapse_pt2.cpp \
   hpu_dsv41_prefill_mhc_pt2.cpp
# mHC control GEMV + RRMS
$B "$BUILD_DIR/hpu_dsv41_control_pt2.so" \
   hpu_dsv41_control_gemv_pt2.cpp
```

`build_pt2.py` links `-lhabana_pytorch2_plugin -lhabana_pytorch_backend` (the non-`.upstream`
bridge libraries; the `.upstream` variants cause duplicate operator registration).

## Runtime wiring

```
GC_KERNEL_PATH=/work/build_tpc/libdeepseek_v4_gaudi2_kernels.so:/usr/lib/habanalabs/libtpc_kernels.so
```

- The stock DB must stay as the second entry (setting `GC_KERNEL_PATH` replaces the default).
- Export it *inside* `bash -lc` (the login profile resets it to the stock DB).
- The PT2 libraries are loaded by the model code at import time
  (`VLLM_HPU_DSV4_TPC_OP_LIBRARY`, `VLLM_HPU_DSV41_TPC_ATTN_LIBRARY`,
  `VLLM_HPU_DSV41_TPC_MOE_LIBRARY`, `VLLM_HPU_DSV41_TPC_MHC_LIBRARIES`).
  If a library or the kernel DB is missing, the code falls back to torch.
