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

Notes
- Every incorrect result is a `max_tokens=32768` truncation (`finish_reason=length`); no
  wrong final answers were produced. At `reasoning_effort=100` several problems think past
  32K tokens (DeepInfer's default cap is 144K), so the scores mostly reflect the cap.
- One H200 truncated sample (`aime2026_07`) still contained `\boxed{396}` and scored correct.
- Also attempted an n=8 / temperature=1.0 run first; stopped — temp-1.0 samples run to the
  32K cap and on Gaudi would take hours.
- Files: `h200_greedy_n1.json`, `gaudi_greedy_n1.json` (per-problem records: pred, gold,
  usage, wall_s), `aime_eval_http.py` (harness).
