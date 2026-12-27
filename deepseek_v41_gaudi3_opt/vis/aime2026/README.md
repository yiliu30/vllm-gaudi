# AIME 2026 — DeepSeek V4.1 Flash: Gaudi 3 vs H200

## Root cause of the 1017-vs-H200 gap: the H200 endpoint serves 1214 weights

`sc09super21-h200:8000` exposes both `deepseek-ai/DeepSeek-V4.1-Flash-1214` and
`deepseek-ai/DeepSeek-V4.1-Flash-1017`, but it loads one model directory,
`/home/yiliu7/DeepSeek-V4.1-Flash-1214` (see `scripts/serve_deepseek_1214_d4567.sh`):
the `1017` name is only a legacy alias, so both names serve **1214** weights. The Gaudi
server serves `/ckpt` = **DeepSeek-V4.1-Flash-1017** (same `config.json` hash and tensor
names, different weights; every sampled tensor hash differs; 1214 is a later release with
substantially stronger math/agentic benchmarks, e.g. THU-ResearchMath 65.7 vs 42.7).

Re-running the same AIME 2026 harness with **1214 weights on Gaudi 3** (`sc09super20`,
128K config, same flags/buckets, `VLLM_HPU_DSV41_DENSE_FP8=0`, TPC on) gives
**27/30 = 90.0%**, exactly matching H200-1214's 27/30 = 90.0%:

| server (actual weights) | correct | acc | mean completion tok | wall |
| --- | ---: | ---: | ---: | ---: |
| H200 (`sc09super21-h200`, **1214** via alias) | 27/30 | 90.0% | 9,350 | 766 s |
| Gaudi 3 (`sc09super20`, **1214**, BF16 dense) | **27/30** | **90.0%** | 8,501 | 1,814 s |
| Gaudi 3 (`sc09dell02` prod, **1017**) | 24/30 | 80.0% | 11,973 | 2,287 s |

- Per-problem agreement Gaudi-1214 vs H200-1214: 26/30. On the long shared solves the
  trajectories align closely (`aime2026_09`: 6,188 vs 6,224 tokens; `aime2026_11`: 18,476
  vs 18,701 tokens). All four disagreements (08, 26, 29, 30) are 32K-cap truncations.
- First-token logprob probes agree in distribution shape for the same weights: on
  `"The capital of France is"` the 1017 weights rank `"The"` second
  (`' Paris' -1.015`, `'The' -2.327`), while 1214 ranks `' ____'` second on both
  (`Gaudi-1214: ' Paris' -0.310, ' ____' -3.435`; `H200-1214: ' Paris' ~-0.11`).
- Residual Gaudi-1214 vs H200-1214 logprob deltas are ±0.05–0.35 nat on trivial prompts,
  within the H200 endpoint's own batch-dependent jitter (up to 0.28 std across repeats).
  An env-gated block-32 MXFP8 dense-activation path (`VLLM_HPU_DSV41_DENSE_MXFP8=1`,
  matching official MXFP8 activations) did not reduce the deltas further, so this is
  numeric-sensitivity noise rather than an accuracy bug.

**Conclusion:** the 1017-vs-H200 AIME gap is a checkpoint-version difference (1017 vs 1214),
not a Gaudi 3 implementation regression. Gaudi 3 loads 1214 unchanged (identical config and
tensor names); mount/copy `/home/yiliu7/DeepSeek-V4.1-Flash-1214` as `/ckpt` in the container
to match the H200 reference. Files: `gaudi_1214_greedy_n1.json`.

## 1017 run (Gaudi 3 vs H200-1214 reference)

Dataset: `MathArena/aime_2026` (HF, sha `d61f486805306e6e6b5913504c07763a99e1b112`, 30 problems).
Prompt / extraction / scoring mirror Gaudi-deepinfer `eval/aime/bench.py`:
`"{question}\nPlease reason step by step, and put your final answer within \boxed{}."`,
last `\boxed{...}` (else last 0-999 int in the tail), exact integer match.

Protocol: greedy (temperature 0.0, top_p 1.0), `chat_template_kwargs.reasoning_effort=100`,
`max_tokens=32768`, concurrency 8, OpenAI chat-completions endpoint.

| server | correct | acc | hit 32K cap | acc on non-truncated | mean completion tok | wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H200 (`sc09super21-h200`, alias `…-1017`, actually **1214** weights) | **27/30** | **90.0%** | 4 | 26/26 = 100% | 9,350 | 766 s |
| Gaudi 3 (`sc09dell02`, `max_num_seqs 8`, 512K cfg) | **24/30** | **80.0%** | 6 | 24/24 = 100% | 11,973 | 2,287 s |

Retry of the truncated problems (repetition_penalty=1.1)
- All 32K-truncated outputs were degenerate repetition loops (`3+? 3+? ...`, `36*36 = 1296? ...`),
  so a larger `max_tokens` alone cannot help. Retried the 7 union-affected problems
  (07,08,09,11,15,17,30) with greedy + `repetition_penalty=1.1` (effort 100, 32K cap, c=7):

| server | retry correct | newly fixed | combined score |
| --- | ---: | --- | ---: |
| H200 | 6/7 | 08, 15, 30 | **30/30 = 100%** |
| Gaudi 3 | 5/7 | 07, 09, 17, 30 | **28/30 = 93.3%** |

- Still failing after retry: `aime2026_11` (both servers, 32K cap again) and `aime2026_15` (Gaudi 3).
- Files: `h200_retry_rp11_n1.json`, `gaudi_retry_rp11_n1.json`.

Ablation on the two lingering problems (11, 15) — Gaudi 3
- `VLLM_HPU_DSV41_SWA_FP8=0` (BF16 SWA KV; 128K cfg, c=2): both 11 and 15 still hit the 32K cap.
- `VLLM_HPU_DSV41_DENSE_FP8=1` (FP8 dense; 128K cfg, c=2): both still hit the 32K cap.
- So neither the FP8 SWA KV cache nor the dense-FP8 path explains the trajectory difference;
  remaining candidates: MXFP4→per-row-FP8 expert path (no toggle), attention/indexer/reduction
  numerics, and batching nondeterminism (ablations ran at 128K cfg / bs=2 vs original 512K / bs≈6-8).
- Files: `gaudi_ablation_swa_fp8_off_11_15.json`, `gaudi_ablation_dense_fp8_on_11_15.json`.

Notes
- Every incorrect result is a `max_tokens=32768` truncation (`finish_reason=length`); no
  wrong final answers were produced. At `reasoning_effort=100` several problems think past
  32K tokens (DeepInfer's default cap is 144K), so the scores mostly reflect the cap.
- One H200 truncated sample (`aime2026_07`) still contained `\boxed{396}` and scored correct.
- Also attempted an n=8 / temperature=1.0 run first; stopped — temp-1.0 samples run to the
  32K cap and on Gaudi would take hours.
- Files: `h200_greedy_n1.json`, `gaudi_greedy_n1.json` (per-problem records: pred, gold,
  usage, wall_s), `aime_eval_http.py` (harness).

Ablation for the two lingering problems (aime2026_11, aime2026_15)
- `VLLM_HPU_DSV41_SWA_FP8=0` (BF16 SWA KV, 128K cfg): 11 and 15 both hit the 32K cap → same as default.
- `VLLM_HPU_DSV41_DENSE_FP8=1` (per-row FP8 dense, 128K cfg): 11 and 15 both hit the 32K cap → same.
- So neither the FP8 SWA KV cache nor the BF16 dense weights explain the Gaudi-vs-H200 trajectory
  difference; remaining candidates are the routed-expert MXFP4→FP8 conversion and the other
  kernel-level numerics (attention/softmax, TPC ops). Note aime2026_15 also truncates on H200
  in the original greedy run (only solved with the repetition penalty).
- Files: `gaudi_swa0_11_15.json`, `gaudi_densefp8_11_15.json`.
