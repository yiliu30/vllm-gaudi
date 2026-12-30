# DeepSeek V4.1 Flash on 8x Gaudi3 — decode optimization results (2026-12-26)

## Numbers (super20, full codex buckets, TPC+N256, max_num_seqs=1)
| stage | 8K ms/tok | 10K ms/tok | tok/s (10K) | ratio vs 31.4 |
|---|---:|---:|---:|---:|
| TPC-off baseline | 31.40 | 31.39 | 31.9 | 1.00x |
| TPC-on (start of session) | 21.48 | 21.56 | 46.4 | 1.46x |
| + compiled decode prep & engram | 20.89 | 20.76 | 48.2 | 1.51x |
| + VLLM_FULL_WARMUP=true (skip_guard_eval_unsafe) | 18.54 | 18.71 | 53.4 | 1.68x |
| + TP collective fast path (fp32 allgather + no-copy allreduce) | 16.80 | 16.81 | 59.5 | 1.87x |
| + 1Cat mHC gemv_rrms + gates_f32 kernels | 16.09 | 16.12 | 62.0 | 1.95x |
| + 1Cat mhc_gates_post + collapsed decode (final) | 15.28 | 15.28 | 65.4 | 2.05x |

Final = 2.05x vs TPC-off baseline (31.4), 2.21x vs the original 33.8 ms/token.
(Confirmed over 3 consecutive runs: 15.27/15.33, 15.28/15.28.)

## Code changes (vllm_gaudi/models/deepseek_v41/, synced to shared NFS /work)
- model.py:
  * `_decode_prep_impl` + `_compiled_decode_prep()` — compiled per-token decode state
    prep (slot/window mapping, rope cos/sin gather) via torch.compile(hpu_backend, static).
    Env `VLLM_HPU_DSV41_COMPILE_PREP` (default 1). Bit-exact vs eager.
  * Decoder layer + model forward: collapsed decode path when `collapsed_decode_available`
    (decode N=1): `hc_mixes_gates` -> attention -> `hc_post_collapse` (fused hc_post +
    next hc_pre) -> ffn -> `hc_post_collapse`; model-level pre_mix becomes the collapsed
    [1,5120] vector (layer 0: hidden; final norm consumes it). Falls back to the legacy
    hc_mixes/hc_pre/hc_post path otherwise (prefill, non-HPU, missing ops).
- mhc.py:
  * `_load_mhc_tpc_ops()` loads `/work/build_tpc/hpu_dsv41_mhc_pt2.so` +
    `/work/build_tpc/hpu_dsv41_control_pt2.so` (env `VLLM_HPU_DSV41_TPC_MHC_LIBRARIES`,
    switch `VLLM_HPU_DSV41_TPC_MHC`, default 1).
  * `hc_mixes` fast path (N=1): 1Cat `control_gemv_rrms_bf16` + `mhc_gates_f32`.
  * `hc_mixes_gates`, `hc_post_collapse`, `collapsed_decode_available` for the collapsed path.
  * Keeps existing TPC sinkhorn path and Python fallback.
- engram.py: `_apply_tensors` / `_tensor_forward` — compiled engram tensor math
  (wkv linear + gate + apply) for n_tokens<=64. Env `VLLM_HPU_DSV41_COMPILE_ENGRAM` (default 1).
- ops.py: `tp_all_reduce_fast(x, world)` — fp32 decode tensors (MoE) use
  all_gather_into_tensor + fp32 sum (env `VLLM_HPU_DSV41_TP_ALLGATHER`, default 1);
  bf16 decode tensors use `_c10d_functional.all_reduce` + wait_tensor directly
  (same HCCL reduction as the communicator, avoids in-place copy_).
- attention.py / moe.py: call tp_all_reduce_fast.
- indexer.py: `_FP32_INDEXER_MAX_WIDTH` env-tunable (`VLLM_HPU_DSV41_INDEXER_FP32_WIDTH`, default 8192).

## Built artifacts on shared NFS (/home/yiliu7/dsv41-g3/build_tpc, = /work/build_tpc)
- libdeepseek_v4_gaudi2_kernels.so (250 TPC kernels, Gaudi3-compiled, GUID patched for Gaudi3)
- hpu_dsv4_sinkhorn_pt2.so, hpu_dsv41_attn_pt2.so, hpu_dsv41_moe_pt2.so
- hpu_dsv41_mhc_pt2.so (gates/post/collapse kernels)
- hpu_dsv41_control_pt2.so (NEW: control_gemv_rrms_bf16 etc.; built from
  /work/1cat_csrc/deepseek_v4/pytorch/hpu_dsv41_control_gemv_pt2.cpp)

## Required runtime env for the fast config
- GC_KERNEL_PATH=/work/build_tpc/libdeepseek_v4_gaudi2_kernels.so:/usr/lib/habanalabs/libtpc_kernels.so
  (export inside bash -lc; /etc/profile.d/habanalabs.sh resets it)
- VLLM_HPU_DSV4_TPC_SINKHORN=1, VLLM_HPU_DSV41_TPC_ATTN=1, VLLM_HPU_DSV41_DENSE_FP8=0
- Do NOT set VLLM_FULL_WARMUP=true: skip_guard_eval_unsafe silently picks wrong compiled
  graphs when a frame has multiple shapes (prefill/decode) -> garbled outputs. Validated
  safe config: VLLM_FULL_WARMUP=false (16.75 ms/token on prod, 59.7 tok/s).
- PT_HPU_LAZY_MODE=0, VLLM_T_COMPILE_DYNAMIC_SHAPES=0, VLLM_BUCKETING_FROM_FILE=/work/dsv41_codex_buckets.txt

## GSM8K (offline_gsm8k_eval.py --limit 256 --max-num-seqs 8, greedy)
- Pre-opt 243/256; bf16-dense 241/256; TPC-on 242/256.
- After changes: 236-243 across runs (opt7 236, opt8 239, ...).
- The batched eval itself is noisy: two near-identical configs differed on 7/256 questions
  (only 65/256 token sequences identical) -> ±4 samples run-to-run.
- FULL-SET validation (final config): /work/diag/offline_gsm8k_final_full.json -> 1230/1319 = 93.25%
  vs pre-opt baseline 1228/1319 = 93.10% -> no regression.

## Remaining opportunities (if further speedup desired)
- attention `_attend_fast` (~1.5 ms), indexer compaction (~0.9 ms, blocked on Synapse compile),
  sampler (~0.9 ms), host region-call overhead (~5.6 ms/step over 40 compiled layers).


## Production rollout (sc09dell02, vgdev container) — 2026-12-26 evening
- serve_vllm.sh updated: GC_KERNEL_PATH (exported inside bash -lc), VLLM_HPU_DSV4_TPC_SINKHORN=1,
  VLLM_HPU_DSV41_TPC_ATTN=1, VLLM_FULL_WARMUP=false, MAX_NUM_SEQS=1 (matches batch-1 bucket file).
- Restarted; warmup 179s; 0 compile errors; 5 decode buckets captured.
- Prod decode measured 16.75 ms/token (59.7 tok/s) vs old pre-TPC prod ~30-33 ms/token.
- codex-gaudi end-to-end verified (correct answers for 2+2, list primes, write factorial).
