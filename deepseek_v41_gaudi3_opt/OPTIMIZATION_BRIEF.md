# DeepSeek V4.1 Flash on Gaudi 3 — decode latency optimization brief

## Goal
Production serves DeepSeek V4.1 Flash **1214** via vllm-gaudi on 8x Gaudi 3 (sc09dell02-g3, container vgdev,
switched from 1017 on 2026-12-27; see `vis/aime2026/README.md`),
127.0.0.1:8000) as a Codex provider with `model_reasoning_effort = "max"`.
Max-effort requests generate ~500-2000 hidden reasoning tokens, so latency is dominated by decode
throughput. Current decode: ~33.8 ms/token (~29.6 tok/s) at 8K context, ~33.1 ms/token at 10K context,
with prefix cache hit (TTFT ~0.1s). Goal: raise decode throughput without regressing GSM8K
(baseline fullset offline: 1228/1319 = 93.1%; patched first 256: 243/256 = 94.9%).

## Production config (do not disturb sc09dell02)
- Model: /ckpt = DeepSeek-V4.1-Flash-1214 (formerly 1017; `/tmp/dsv41-1017` kept for rollback), FP8 weights / FP4 experts, 40 layers, H=5120, 384 routed
  experts top-6, EP=8 (48 local experts/rank), TP=8, 8 Indexer layers, 4 compressor layers, 2 Engram layers.
- Decode runs eager `PT_HPU_LAZY_MODE=0` with regional torch.compile (each decoder layer is one compiled region),
  static shapes (`VLLM_T_COMPILE_DYNAMIC_SHAPES=0`), bucket file `/work/dsv41_codex_buckets.txt`:
  prompt (1, [128,512,2048,8192], [0,8,62,244,576,1024]), decode (1, 1, [8,64,256,576,1024]).
- 40 layers, each with 2 mHC calls (attn+ffn), 2 hc_pre, 2 hc_post, 2 all-reduces (80 all-reduces/token).

## Test nodes & containers (shared NFS /home/yiliu7/dsv41-g3 mounted at /work)
- sc09super20-g3: container dsv41-perf; /dev/shm/dsv41-1017 has checkpoint; /ckpt -> /dev/shm/dsv41-1017 (ro)
- sc09dell04-g3: container dsv41-perf; /ckpt -> NFS checkpoint (ro); /dev/shm copy may be ready later
- sc09insp21-hls3: container dsv41-perf; /ckpt -> NFS checkpoint (ro)
- Run commands in a container:
  ssh yiliu7@<node> 'docker exec -e PYTHONPATH=/work/vllm_runtime_site:/work/port/vllm-gaudi dsv41-perf bash -lc "cd /work && python3 /work/<script>.py"'
- Source of truth (local): /home/yiliu4/dsv41-g3/port/vllm-gaudi
  Remote shared copy (mounted as /work/port/vllm-gaudi): /home/yiliu7/dsv41-g3/port/vllm-gaudi
  Sync a file you edited: `scp <local> yiliu7@<node>:/home/yiliu7/dsv41-g3/port/vllm-gaudi/<relpath>`
  (all nodes share the NFS dir via /home/yiliu7/dsv41-g3).
- Existing microbench scripts in /home/yiliu4/dsv41-g3 (copy to /home/yiliu7/dsv41-g3 to run):
  bench_components_idle.py, bench_mhc_detail_idle.py, bench_mhc_variants_idle.py, bench_mhc_opts_idle.py,
  bench_moe_idle.py, bench_dsv41_ffn_idle.py, bench_dsv41_attn_idle.py, bench_allreduce_idle.py,
  bench_decode_small_idle.py, bench_linear_idle.py, offline_gsm8k_eval.py, bench_decode_profile.py.
- Do not run two HPU jobs on the same node concurrently. Never use `smi` (lsgpu/xpu-smi only, if present).
- Do not modify sc09dell02 production or ~/.codex configs. Only edit your assigned source files.

## Current known measurements
- Decode ~33.8ms/token (29.6 tok/s); P8192_1 prefix-hit prefill ~0.12s.
- mHC: mhc_mixes ~0.146ms/call after batch-1 torch.mv fix (called 80x/token => ~11.7ms/token).
  hc_pre ~0.025ms, hc_post ~0.025ms per call (80 calls each => ~4ms/token total). mHC total ~15ms/token.
- MoE routed microbench (48 local experts, compiled): m2 0.302ms/layer (~12ms/40L).
- Attention/attn_indexer/compressor/engram/allreduce costs still being measured.

## Deliverable per subagent
1. Concrete measured bottleneck breakdown for your area (ms/call, estimated ms/token).
2. Any code change (in assigned files only) with before/after timings and numerical parity evidence.
3. A concise report (<= 25 lines): findings, exact numbers, files changed, remaining risks/next steps.
