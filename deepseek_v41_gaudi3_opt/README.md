# DeepSeek V4.1 Flash on 8× Gaudi 3 — optimization docs & results

Everything about the HPU (Gaudi 3) port of `DeepSeek-V4.1-Flash-1017`: design, serving recipe,
TPC kernel notes, performance/accuracy status and the benchmark visualisations.

| file | contents |
| --- | --- |
| `deepseek_v41_hpu.md` | HPU partition design: model math, KV-cache / prefix-caching, prefill & decode paths, TPC decode optimisation, serving, differences vs the native DeepSeek reference |
| `deepseek_v41_perf_status.md` | Performance & accuracy status: supported model length (512K), decode perf, concurrency (max_num_seqs 1–32), `vllm bench sweep`, Gaudi 3 vs H200 reference, accuracy (GSM8K full), caveats |
| `SERVE_RECIPE.md` | Step-by-step serving recipe: env vars, bucket file, 512K config, health checks, Codex tunnel |
| `TPC_RECIPE.md` | Build recipe for the 1Cat TPC kernels (kernel DB + PT2 op libs) |
| `OPTIMIZATION_BRIEF.md` | Optimization brief / goals |
| `PERF_RESULTS_1226.md` | Earlier per-optimisation results log (2026-12-26) |
| `vis/` | Benchmarks & charts: `vllm bench serve` JSONs + TTFT/TPOT chart, `vllm bench sweep` results (Gaudi 3, concurrency 1–32), H200 reference comparison + chart, Codex pressure-test scripts |

Related code: `tpc_kernels/` (serve script, buckets, TPC kernel sources) and
`vllm_gaudi/models/deepseek_v41/`.
