# TPC kernels for DeepSeek V4.1 on Gaudi 3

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

## Build

Kernel DB (all kernels compiled for Gaudi 3; host glue embedded via `objcopy`):

```bash
python3 tpc_kernels/tools/build_db.py \
  --src tpc_kernels/deepseek_v4 \
  --db  /work/build_tpc/db \
  --out /work/build_tpc/libdeepseek_v4_gaudi2_kernels.so \
  --jobs 32
```

PT2 op libraries (each `*.cpp` self-registers its ops through `TORCH_LIBRARY_FRAGMENT`
and `habana::KernelRegistry`; build only the files you need):

```bash
B="python3 tpc_kernels/tools/build_pt2.py --src-dir tpc_kernels/deepseek_v4/pytorch --out"
# mHC sinkhorn
$B /work/build_tpc/hpu_dsv4_sinkhorn_pt2.so hpu_dsv4_sinkhorn_pt2.cpp
# mHC gates / post-collapse
$B /work/build_tpc/hpu_dsv41_mhc_pt2.so \
   hpu_dsv41_mhc_gates_pt2.cpp hpu_dsv41_mhc_gates_post_pt2.cpp \
   hpu_dsv41_mhc_post_collapse_pt2.cpp hpu_dsv41_mhc_post_collapse_f32_pt2.cpp \
   hpu_dsv41_prefill_mhc_pt2.cpp
# mHC control GEMV / RRMS
$B /work/build_tpc/hpu_dsv41_control_pt2.so hpu_dsv41_control_gemv_pt2.cpp
# attention / indexer TPC ops
$B /work/build_tpc/hpu_dsv41_attn_pt2.so \
   hpu_dsv41_csa2_prep_pt2.cpp hpu_dsv41_kv_norm_rope_pt2.cpp \
   hpu_dsv41_quant_roundtrip_pt2.cpp hpu_dsv41_rope_pt2.cpp hpu_dsv41_kv_pack_pt2.cpp \
   ... (add the remaining cpp files that define the ops listed above)
# MoE N256 expert ops
$B /work/build_tpc/hpu_dsv41_moe_pt2.so hpu_dsv41_expert_n256_pt2.cpp \
   hpu_dsv41_grouped_n256_pt2.cpp hpu_dsv41_feature_silu_pt2.cpp ...
```

`build_pt2.py` links `-lhabana_pytorch2_plugin -lhabana_pytorch_backend` (the non-`.upstream`
bridge libraries; `.upstream` variants cause duplicate operator registration).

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
