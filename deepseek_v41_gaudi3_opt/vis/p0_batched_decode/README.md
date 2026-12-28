# Batched-decode P0 results (2026-12-28, 1214)

- `bench_mhc/`: `vllm bench serve` 8K/1K after the mHC P0 only (TPC mHC for decode N≤64,
  collapsed gates_post N≤6) — bs1/2/4/8.
- `bench_p0/`: after mHC + MoE P0 (EP-global routing, total_experts=384, chunk_size=128) —
  bs1/2/4/8.
- `bench_p0_recheck/`: repeat run of bs2/bs8 with the same seeds (prefix cache hit; TPOT).
- `p0_gsm8k_256.json`: GSM8K first-256, max_num_seqs 8 (243/256 = 94.9%).
- `p0_gsm8k_full.json`: GSM8K full 1319, max_num_seqs 8 (1253/1319 = 95.0%).

See `deepseek_v41_gaudi3_opt/PERF_STATUS.md` ("Batched-decode P0 optimizations") for the
comparison table and details.
