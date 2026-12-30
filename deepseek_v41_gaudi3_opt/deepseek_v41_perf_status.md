# DeepSeek V4.1 Flash on Gaudi 3 — performance status

Standalone status sheet for the HPU `DeepseekV41ForCausalLM` partition on 8x Gaudi 3.
Last updated: 2026-12-27 (production deployment).

## Deployment summary

| item | value |
| --- | --- |
| Hardware | 8x Intel Gaudi 3, single node, TP=8 + EP=8 |
| Server | `sc09dell02-g3`, container `vgdev`, `vllm serve` (vLLM v1 + vllm-gaudi) |
| Model | **DeepSeek-V4.1-Flash-1214** (prod since 2026-12-27, `/tmp/dsv41-1214`; identical config/tensor names to 1017; rollback `/tmp/dsv41-1017`) |
| Branch | `yiliu30/vllm-gaudi` → `deepseek-v41-gaudi3-tpc-opt` |
| Launch | `tpc_kernels/serve_deepseek_v41_gaudi3.sh` (see `tpc_kernels/README.md`) |
| Execution | `PT_HPU_LAZY_MODE=0`, static-shape torch.compile regions (`VLLM_T_COMPILE_DYNAMIC_SHAPES=0`) |
| Weights | dense attention/MLP BF16 (`VLLM_HPU_DSV41_DENSE_FP8=0`), routed experts MXFP4 via N256 TPC ops |
| Speculative decoding | none (no MTP / DSpark) |
| TPC kernels | 250 kernels (1Cat-vLLM-Gaudi, `tpc-clang -march=gaudi3`) + 5 PT2 op libs |
| Collectives | TP=8 all-reduce; fp32 (MoE) via all-gather + fp32 sum; bf16 via functional all-reduce |

## Supported model length

| item | value |
| --- | --- |
| `--max-model-len` (production server, sc09dell02) | **524288** (512K tokens; `serve_vllm.sh` defaults `MAX_MODEL_LEN=524288`, `GPU_MEMORY_UTILIZATION=0.7`) |
| `--max-model-len` (repo script default, 128K config) | **131072** (128K tokens; `serve_deepseek_v41_gaudi3.sh`, `--512k` enables 524288) |
| prompt chunking | `--max-num-batched-tokens 8192` (chunked prefill, 8K chunks) |
| prompt bucket file | `(1, [128, 512, 2048, 8192], [0, 8, 62, 244, 576, 1024, 2048, 4096])` blocks |
| decode bucket file | bs 1/2/4/8: `(1, 1, [8, 64, 256, 576, 1024, 2048, 4096])`, `(2|4|8, 1, [64, 256, 576, 1024, 2048, 4096])` blocks (sum of block refs across the batch) |
| KV per block (SWA FP8) | **3.125 MiB** (was 5.625 MiB with BF16 SWA) |
| KV capacity at `--gpu-memory-utilization 0.7` | 4856 blocks x 128 = **621,568 tokens** |
| KV capacity at `--gpu-memory-utilization 0.5` | ~3390 blocks x 128 = ~434,000 tokens |
| model positional limit | `max_position_embeddings = 1,048,576` (YaRN x16, original 65,536) |
| concurrency | `--max-num-seqs 8` (decode buckets bs 1/2/4/8; KV shared across sequences) |

**512K support (enabled by the FP8 SWA KV cache)**: the SWA KV cache (40 layers, 89% of KV
bytes) is stored in `float8_e4m3fn` (`VLLM_HPU_DSV41_SWA_FP8`, default on; the values are
already FP8-round-tripped, 99.7% bit-exact through the e4m3 cast). KV per block drops from
5.625 to 3.125 MiB, so `--max-model-len 524288` (4096 blocks = 12.5 GiB) fits:
`tpc_kernels/serve_deepseek_v41_gaudi3.sh --512k` sets `MAX_MODEL_LEN=524288`,
`GPU_MEMORY_UTILIZATION=0.7`. Verified 2026-12-27: a 485,006-token prompt answered
correctly (`17*23 -> 391`); prefix-cache hit on the same prompt re-served in 1.8 s;
cold 485K prefill TTFT ~171 s; decode at 485K ~50 ms/token.
Re-verified on the production server (sc09dell02, 512K defaults): 480,044-token prompt
answered `391`, cold prefill 118.7 s, prefix-cache hit 1.5 s, KV pool 620,928 tokens
(1.18x concurrency at 524,288), warmup 248 s, decode 17.20 ms/token at ~150 ctx.

### Context ceiling notes (measured 2026-12-27, before the FP8 SWA change)

With a BF16 SWA KV cache, `--max-model-len 524288` failed at KV allocation
(22.5 GiB KV needed vs 10.51 GiB available at util 0.5; estimated max 244,864 tokens;
even util 1.0 left no warmup headroom). Storing the SWA cache in FP8 halves the KV
footprint and makes 512K fit (see above: 4856 blocks at util 0.7 = 621K tokens).

## Decode performance (single request, greedy, final configuration)

| context (tokens) | ms/token | tok/s | source |
| ---: | ---: | ---: | --- |
| 8192 | 17.31 | 57.8 | `bench_decode_full.py` (super20) |
| 10240 | 17.28 | 57.9 | `bench_decode_full.py` (super20) |
| 8047 | 16.84 | 59.4 | prod server, HTTP streaming |
| 32047 | 17.18 | 58.2 | prod server, HTTP streaming |
| 64047 | 17.23 | 58.0 | prod server, HTTP streaming |
| 120047 | 19.46 | 51.4 | prod server, HTTP streaming |

- Speed-up vs the TPC-off baseline **31.40 ms/token**: **1.82x** (bench) / **1.87x** (prod 16.8 ms).
- Speed-up vs the pre-optimization 33.8 ms/token: ~1.96x.
- FP8 SWA KV (current default, 512K-capable): **17.34 / 17.42** ms/token at 8K / 10K
  (`bench_decode_full.py`, full 128K buckets) vs 17.31 / 17.28 with BF16 SWA — within noise.
  The decode gather must stay `torch.index_select` (fp8 advanced indexing is ~2x slower: 35 ms/token).

## Prefill (reference, single request)

| workload | latency | note |
| --- | ---: | --- |
| prefix-cache hit (8K / 10K prompt) | 0.10 s | bench `P8192_1` 0.107 s, `P10240_1` 0.098 s |
| fresh 8K prompt | ~11 s | prod HTTP, includes scheduling (single-sequence server) |
| fresh 16K / 32K / 128K prompt | 2.34 s / 2.26 s / 12.10 s | design-doc prefill set (8K chunks) |

## vllm bench serve (production server, 512K config, random dataset)

`vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --dataset-name random
--max-concurrency 1 --ignore-eos --num-prompts 4` (results: `deepseek_v41_gaudi3_opt/vis/bench_{8k_1k,16k_2k,64k_4k,128k_16k}.json`;
chart: `deepseek_v41_gaudi3_opt/vis/vllm_bench_ttft_tpot.svg`; prompt tokens include the chat template):

| in / out | prompt tokens | TTFT mean (ms) | TTFT P50 | TTFT P90 | TPOT mean (ms) | TPOT P90 | output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K / 1K | 8224 | 2088 | 2039 | 2254 | 17.57 | 17.62 | 51.0 |
| 16K / 2K | 16414 | 2983 | 2939 | 3448 | 17.53 | 17.54 | 52.7 |
| 64K / 4K | 65568 | 11072 | 10898 | 12271 | 18.10 | 18.10 | 48.1 |
| 128K / 16K | 131110 | 21731 | 21699 | 21900 | 19.83 | 19.83 | 47.3 |

## Concurrency (`--max-num-seqs 8`)

`vllm bench serve` on super20 (random dataset, `--ignore-eos`, prod 512K config, 8-seq bucket
file). Prefills stay single-request (`VLLM_PROMPT_BS_BUCKET_MAX=1`), decodes batch up to 8.

| workload | concurrency | TTFT mean (ms) | TPOT mean (ms) | aggregate output tok/s |
| --- | ---: | ---: | ---: | ---: |
| 8K in / 1K out | 1 | 1202 | 17.56 | 53.4 |
| 8K in / 1K out | 8 | 6119 | 44.86 | **157.2** |
| 32K in / 128 out (cold) | 8 | 23229 | 163.67 | 23.0 (peak 189.0) |
| 32K in / 128 out (prefix-cache hit) | 8 | 1387 | 44.05 | **139.0** |

- Concurrency 8 raises aggregate decode throughput ~3x at 8K context and ~2.6x at 32K
  (prefix-cache hit isolate); single-request TPOT is unchanged (17.56 vs 17.57 ms).
- Cold 32K x 8 is prefill-bound: 8 prefills serialize at 8K chunks (~23 s mean TTFT), and decode
  steps interleave with prefill chunks (ITL spikes ~1 s during those steps).
- KV is shared: `4851 blocks = 619,392 tokens` across concurrent sequences (e.g. 8 x ~77K, 4 x
  ~155K, 2 x ~310K, or 1 x 512K). No 8 x 512K — 8 x 4096 blocks would need 6.7x the pool.
- Prod re-verification after the `max_num_seqs=8` deploy (sc09dell02): bs=1 8K/1K 17.55 ms TPOT
  (fresh seed), bs=8 8K/1K 157.4 tok/s / 44.8 ms TPOT; `codex-gaudi` smoke test OK.
- c16/c32 (test server `max_num_seqs=32`, runtime fallback decode buckets for bs 12/18/24/30/32):
  **243 / 347 tok/s** aggregate, TPOT 55.1 / 70.8 ms, TTFT 10.9 / 21.4 s. The H200 reference
  (`sc09super21-h200`, alias `DeepSeek-V4.1-Flash-1017` = **1214** weights, same bench/seeds) reaches 630 / 875 / 1245 tok/s
  at c8/c16/c32 vs Gaudi 156 / 243 / 347 (3.6-4.7x gap); single-stream 100 vs 52 tok/s.
- Decode graphs use the **longest per-row block count** quantised to the decode bucket ladder
  (`_v41_decode_row_block_ladder`) for the block-table and indexer widths; the bucket's block
  dimension itself is the batch sum under non-contiguous paged attention, and using it directly
  would inflate the compiled indexer width by the batch size at bs > 1.

### Batched-decode P0 optimizations (2026-12-28, 1214 weights)

- **mHC TPC path extended to decode batches**: `hc_mixes` (TPC `control_gemv_rrms_bf16` +
  `mhc_gates_f32`) now runs for `1 <= N <= 64` (was `N == 1`), and the collapsed
  `gates_post` path (`hc_mixes_gates` / `hc_post_collapse`) for `1 <= N <= 6` (was `1`).
  Op parity vs torch: `pre/post/comb` ≤ 1.2e-4 for N=1–64; `gates_post` ≤ 2.4e-4 for N=1–6.
- **MoE on the vllm-gaudi EP convention**: the native fused FP8 MoE call now passes the global
  routing table with `experts_min=ep_start`, `experts_max=ep_start+47`, `total_experts=384`
  and `chunk_size=128` (`VLLM_HPU_DSV41_MOE_CHUNK`, default 128; was local-id routing,
  `total_experts=0`, `chunk_size=0`). Bit-identical output (relL2 0.0) in microbenchmarks.
- Result (`vllm bench serve`, 8K/1K, same seeds as the sweep, 1214, 128K config on super20):

| workload | baseline TPOT (ms) | after P0 (ms) | baseline tok/s | after P0 tok/s |
| --- | ---: | ---: | ---: | ---: |
| bs1 8K/1K | 17.82 | **17.53** | 52.3 | **53.2** |
| bs2 8K/1K | 30.38 | **22.3–25.1** | 61.6 | **73.7–88.9** |
| bs4 8K/1K | 35.92 | **26.92** | 102.0 | **132.1** |
| bs8 8K/1K | 45.00 | **29.1–32.3** | 155.8 | **208.3–268.6** |

- Accuracy: single-stream logprobs unchanged (`The capital of France is` → ` Paris -0.3098`);
  GSM8K first-256 on 1214 (patched) **243/256 = 94.9%** (historical range 236–243/256);
  prefill also improves (MoE microbench m=512/2048/8192: 1.97→1.09, 2.17→1.14, 2.80→1.75 ms/layer).

## Accuracy

| eval | result | note |
| --- | ---: | --- |
| GSM8K full 1319 (5-shot, greedy, flexible-extract, BF16 SWA KV) | **1230/1319 = 93.25%** | offline harness, final code |
| GSM8K full 1319 (FP8 SWA KV, current default) | **1233/1319 = 93.48%** | 22 lost / 25 gained vs BF16 SWA (batch noise); no regression |
| GSM8K full 1319 (max_num_seqs=8 + 8-seq bucket file + 512K config) | **1228/1319 = 93.10%** | 24 lost / 19 gained vs 1233 run (batch noise); no regression |
| AIME 2026, **1017** (`/ckpt`, 30, greedy, effort 100, 32K cap) | **24/30 = 80.0%** | Retry of the 7 hit-32k problems with `repetition_penalty=1.1`: Gaudi 5/7 → **28/30 = 93.3%**. All misses are 32K-token truncations (repetition loops). |
| AIME 2026, **1214** (same harness, Gaudi super20) | **27/30 = 90.0%** | **Root cause found**: H200 `sc09super21-h200` serves `/home/yiliu7/DeepSeek-V4.1-Flash-1214` under both `…-1214` and `…-1017` aliases (`scripts/serve_deepseek_1214_d4567.sh`), so the earlier H200 27/30 was 1214 weights, not 1017. Gaudi-1214 matches H200-1214 (27/30, 26/30 per-problem agreement; `aime2026_09`/`11` token counts 6,188/6,224 and 18,476/18,701). No Gaudi accuracy regression; residual ±0.05–0.35 nat logprob deltas are H200-batch-jitter/numeric noise. Details: `vis/aime2026/README.md`. |
| pre-optimization baseline (same harness) | 1228/1319 = 93.10% | no regression |
| GSM8K first-256 subsets | 236–243 / 256 | batched eval is noisy: ±4 run-to-run |
| GSM8K first-256 (1214, P0 patches, max_num_seqs 8) | **243/256 = 94.9%** | same sample file; top of historical range, no regression |
| GSM8K full 1319 (1214, P0 patches, max_num_seqs 8, 128K cfg) | **1253/1319 = 95.00%** | `offline_gsm8k_eval.py`, same sample file (`/work/diag/p0_gsm8k_full.json`); above 1017 baselines (1228–1233/1319 = 93.1–93.5%), no regression |

## Optimization history (super20, full bucket file, 8K / 10K context)

| stage | 8K ms | 10K ms | tok/s | note |
| --- | ---: | ---: | ---: | --- |
| TPC-off baseline (torch path) | 31.40 | 31.39 | 31.9 | |
| + TPC Sinkhorn / attention ops / N256 experts | 21.48 | 21.56 | 46.4 | |
| + compiled decode prep + Engram | 20.89 | 20.76 | 48.2 | |
| + TP collective fast path (fp32 all-gather) * | 17.02 | 17.09 | 58.5 | |
| + TPC mHC kernels (gemv_rrms + gates) * | 16.09 | 16.12 | 62.0 | |
| + `mhc_gates_post` collapsed decode * | 15.28 | 15.28 | 65.4 | |
| **final, guard-skip removed (safe)** | **17.31** | **17.28** | **57.8** | production config |

\* measured with `VLLM_FULL_WARMUP=true` (`skip_guard_eval_unsafe`), which is **not safe**
(see caveats) — the ~2 ms difference to the final row is the guard-skip effect.

## Caveats

- **Do not set `VLLM_FULL_WARMUP=true`.** It enables `torch.compiler.set_stance(skip_guard_eval_unsafe=True)`;
  a compiled frame is shared between prefill and decode shapes, so skipping guard evaluation
  can select the wrong compiled graph and silently corrupt the output (observed as garbled /
  empty replies). Keep `VLLM_FULL_WARMUP=false`.
- `--max-num-seqs 8`: decodes batch up to 8 (bs 1/2/4/8 buckets) but prefills are still
  single-request (`VLLM_PROMPT_BS_BUCKET_MAX=1`), so concurrent prefills serialize and decode
  steps interleave with prefill chunks. KV blocks are shared across sequences (619,392 tokens).
- `GC_KERNEL_PATH` must be exported inside `bash -lc` and keep the stock
  `/usr/lib/habanalabs/libtpc_kernels.so` as the second entry.
- TPC kernels require the compiled kernel DB + PT2 libraries; when missing, the code falls
  back to the torch path (and performance returns to the TPC-off numbers).
- Numbers above are single-request decode except the concurrency table.

## Reproduce

```bash
# inside the Habana container, from the vllm-gaudi checkout
tpc_kernels/serve_deepseek_v41_gaudi3.sh --build     # build TPC artifacts + serve
# or, once the TPC artifacts exist in $DSV41_TPC_BUILD_DIR:
tpc_kernels/serve_deepseek_v41_gaudi3.sh
```

Benchmark: `bench_decode_full.py` (super20: `python3 /work/bench_decode_full.py`).
Design background: `deepseek_v41_gaudi3_opt/deepseek_v41_hpu.md`; kernel details: `tpc_kernels/README.md`.
