# AIME 2026 — DeepSeek V4.1 Flash 1017: Gaudi 3 vs H200

Dataset: `MathArena/aime_2026` (HF, sha `d61f486805306e6e6b5913504c07763a99e1b112`, 30 problems).
Prompt / extraction / scoring mirror Gaudi-deepinfer `eval/aime/bench.py`:
`"{question}\nPlease reason step by step, and put your final answer within \boxed{}."`,
last `\boxed{...}` (else last 0-999 int in the tail), exact integer match.

Protocol: greedy (temperature 0.0, top_p 1.0), `chat_template_kwargs.reasoning_effort=100`,
`max_tokens=32768`, concurrency 8, OpenAI chat-completions endpoint.

| server | correct | acc | hit 32K cap | acc on non-truncated | mean completion tok | wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H200 (`sc09super21-h200`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`) | **27/30** | **90.0%** | 4 | 26/26 = 100% | 9,350 | 766 s |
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
