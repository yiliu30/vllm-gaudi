# DeepSeek V4.1 Flash on 8x Gaudi 3 — serve recipe

Validated 2026-12-26 on sc09dell02-g3 (8x Gaudi 3), vLLM v1 + vllm-gaudi deepseek_v41 port.
**Default model: DeepSeek-V4.1-Flash-1214** (switched from 1017 on 2026-12-27; AIME 2026
27/30 = 90.0% vs 24/30 = 80.0%, see "Accuracy").
Result: **~16.8 ms/token decode (~59.7 tok/s)** at 8–10K ctx, single sequence,
GSM8K full set 1230/1319 (93.25%, baseline 1228/1319). 512K context enabled 2026-12-27
with the FP8 SWA KV cache: GSM8K full 1233/1319 (93.48%, no regression) and
**`MAX_MODEL_LEN=524288` is the production default** (see "512K context configuration").
Concurrency 8 (`--max-num-seqs 8`) enabled the same day: 157 tok/s aggregate at 8K/1K
(2.9x single-stream) with GSM8K full 1228/1319 (93.10%, batch noise).

## Node / container / paths
- Host: `yiliu7@sc09dell02-g3.sc.intel.com`, container `vgdev`, 8x Gaudi 3.
- Model: `/ckpt` in container = **DeepSeek-V4.1-Flash-1214** (host `/tmp/dsv41-1214`, ~2 min load;
  1017 rollback at `/tmp/dsv41-1017`).
- Shared NFS: host `/home/yiliu7/dsv41-g3` mounted as `/work` in the container.
- Code: `/work/port/vllm-gaudi` (vllm_gaudi deepseek_v41 model port),
  runtime vLLM at `/work/vllm_runtime_site`, vllm CLI from site-packages.
- TPC artifacts in `/work/build_tpc`:

| file | purpose |
|---|---|
| `libdeepseek_v4_gaudi2_kernels.so` | 250 TPC kernels (1Cat-vLLM-Gaudi), compiled `tpc-clang -march=gaudi3`, GUID table patched for `DEVICE_ID_GAUDI3` |
| `hpu_dsv4_sinkhorn_pt2.so` | Sinkhorn TPC op (mHC) |
| `hpu_dsv41_attn_pt2.so` | attention norm / kv-norm-rope / rope / rope-inverse / fp4 roundtrip |
| `hpu_dsv41_moe_pt2.so` | N256 expert ops / router |
| `hpu_dsv41_mhc_pt2.so` | `mhc_gates_f32`, `mhc_gates_post` (post+collapse), collapse kernels |
| `hpu_dsv41_control_pt2.so` | `control_gemv_rrms_bf16`, control GEMV ops |

- Bucket file: `/work/dsv41_codex_buckets.txt`
  (prompt `(1, [128,512,2048,8192], [0,8,62,244,576,1024,2048,4096])`, decode
  `(1, 1, [8,64,256,576,1024,2048,4096])` and `(2|4|8, 1, [64,256,576,1024,2048,4096])`;
  buckets beyond `max_model_len` are filtered out, so the same file serves 128K and 512K).
- Serve script: `/work/serve_vllm.sh` (backup of pre-optimization script: `serve_vllm.sh.bak_preopt`).

## Model versions (1017 vs 1214)
- **1214 (default)**: `/home/yiliu7/DeepSeek-V4.1-Flash-1214` (same Weka `/home`; identical
  `config.json` and tensor names, different weights). Verified on sc09super20 and production:
  AIME 2026 **27/30 (90.0%)**, matching the H200 reference endpoint — note
  `sc09super21-h200:8000` actually serves 1214 under both `…-1214` and `…-1017` aliases
  (`scripts/serve_deepseek_1214_d4567.sh`).
- **1017**: `/ckpt` on sc09dell02 (host `/tmp/dsv41-1017`) — stage-1 model, AIME 2026 24/30 (80.0%).
- To serve 1214 on Gaudi: mount/copy it as `/ckpt` (e.g.
  `-v /home/yiliu7/DeepSeek-V4.1-Flash-1214:/ckpt:ro`) and use the same command; no code changes needed.
  The one-step launcher `tpc_kernels/serve_deepseek_v41_gaudi3.sh` defaults to 1214 (picks
  `/models/DeepSeek-V4.1-Flash-1214` or `/home/yiliu7/DeepSeek-V4.1-Flash-1214` if visible,
  else `/ckpt`).
- **Production (2026-12-27)**: sc09dell02 `vgdev` now serves **1214** (`/ckpt` →
  host `/tmp/dsv41-1214`); `/tmp/dsv41-1017` is kept for rollback. `serve_vllm.sh` falls back
  to `/work/vllm_runtime_site/bin/vllm` + `PYTHONPATH=/work/vllm_runtime_site:/work/port/vllm-gaudi`
  when vllm is not installed in the container image.

## Accuracy (AIME 2026)

Harness: `deepseek_v41_gaudi3_opt/vis/aime2026/aime_eval_http.py` (greedy, effort 100,
32K cap, concurrency 8, `MathArena/aime_2026`, exact-integer match).

| weights / server | correct | acc | hit 32K cap | mean completion tok |
| --- | ---: | ---: | ---: | ---: |
| 1017 — Gaudi 3 (`sc09dell02` prod, 512K) | 24/30 | 80.0% | 6 | 11,973 |
| 1214 — Gaudi 3 (`sc09super20`, 128K) | **27/30** | **90.0%** | 3 | 8,501 |
| 1214 — H200 (`sc09super21-h200`, alias `…-1017`) | **27/30** | **90.0%** | 3 | 9,350 |

All misses are 32K-token truncations (repetition loops). Retrying the 7 1017-affected
problems with `repetition_penalty=1.1`: Gaudi-1017 5/7 (combined 28/30 = 93.3%), H200 6/7
(30/30 = 100%). Full details: `vis/aime2026/README.md`; per-problem records:
`vis/aime2026/gaudi_1214_greedy_n1.json` (1214), `gaudi_greedy_n1.json` (1017),
`h200_greedy_n1.json` (H200 1214).

## Start / restart
```bash
cd /home/yiliu7/dsv41-g3
RESTART=1 CONTAINER=vgdev bash serve_vllm.sh     # stops old server, starts, waits for /v1/models
# LAN access (prod, 2026-12-28): bind 0.0.0.0 instead of loopback
RESTART=1 CONTAINER=vgdev BIND_HOST=0.0.0.0 bash serve_vllm.sh
```
`serve_vllm.sh` defaults (512K production): `MAX_MODEL_LEN=524288 MAX_NUM_SEQS=8
MAX_NUM_BATCHED_TOKENS=8192 GPU_MEMORY_UTILIZATION=0.7 LOG_PATH=/work/diag/vllm_serve.log
READY_TIMEOUT=1800 BIND_HOST=0.0.0.0` (production; override `BIND_HOST=127.0.0.1` for
loopback only). With the default `http://sc09dell02-g3.sc.intel.com:8000/v1` is reachable
from other hosts. For the 128K config override `MAX_MODEL_LEN=131072
GPU_MEMORY_UTILIZATION=0.5`.

## Required environment (all set by serve_vllm.sh)
```
GC_KERNEL_PATH=/work/build_tpc/libdeepseek_v4_gaudi2_kernels.so:/usr/lib/habanalabs/libtpc_kernels.so
PT_HPU_LAZY_MODE=0
VLLM_SKIP_WARMUP=0
VLLM_T_COMPILE_DYNAMIC_SHAPES=0
VLLM_HPU_DSV41_DENSE_FP8=0
VLLM_HPU_DSV4_TPC_SINKHORN=1
VLLM_HPU_DSV41_TPC_ATTN=1
VLLM_BUCKETING_FROM_FILE=/work/dsv41_codex_buckets.txt
VLLM_FULL_WARMUP=false
VLLM_HPU_DSV41_SWA_FP8=1        # default on; FP8 SWA KV (3.125 MiB / 128-token block)
VLLM_HPU_DSV41_MOE_CHUNK=128    # default 128; chunk size for the fused EP MoE op
```

Batched-decode P0 (2026-12-28): TPC mHC now runs for decode batches N≤64 (collapsed path
N≤6) and the native MoE uses the EP-global convention + `chunk_size=128` — see the
"Batched-decode P0 optimizations" section of `PERF_STATUS.md` (bs8 45.0→29–32 ms TPOT,
156→208–269 tok/s; GSM8K-256 243/256).
- `GC_KERNEL_PATH` MUST be exported **inside `bash -lc`** (the login profile
  `/etc/profile.d/habanalabs.sh` resets it to the stock DB) and MUST keep the stock
  `/usr/lib/habanalabs/libtpc_kernels.so` as the second entry.
- Do **NOT** set `VLLM_FULL_WARMUP=true`: it enables `torch.compiler.set_stance(skip_guard_eval_unsafe=True)`,
  which silently picks the wrong compiled graph when one frame has multiple shapes
  (prefill vs decode) and produces garbled/empty replies. (It was −2.3 ms, but unsafe.)
- Optional feature switches (default on when kernels are present): `VLLM_HPU_DSV41_MOE_N256`,
  `VLLM_HPU_DSV41_TPC_MHC`, `VLLM_HPU_DSV41_TP_ALLGATHER` (fp32 MoE all-gather+sum),
  `VLLM_HPU_DSV41_COMPILE_PREP`, `VLLM_HPU_DSV41_COMPILE_ENGRAM` (all default 1).

## vLLM command line (as launched by serve_vllm.sh)
```bash
docker exec -d vgdev bash -lc "cd /work && export GC_KERNEL_PATH='/work/build_tpc/libdeepseek_v4_gaudi2_kernels.so:/usr/lib/habanalabs/libtpc_kernels.so'; \
  PT_HPU_LAZY_MODE=0 VLLM_SKIP_WARMUP=0 VLLM_T_COMPILE_DYNAMIC_SHAPES=0 \
  VLLM_HPU_DSV41_DENSE_FP8=0 VLLM_FULL_WARMUP=false \
  VLLM_HPU_DSV4_TPC_SINKHORN=1 VLLM_HPU_DSV41_TPC_ATTN=1 \
  VLLM_BUCKETING_FROM_FILE=/work/dsv41_codex_buckets.txt \
  vllm serve /ckpt --served-model-name deepseek-v4.1-flash-thinking \
    --tokenizer /ckpt --tokenizer-mode deepseek_v41 --trust-remote-code \
    --dtype bfloat16 --tensor-parallel-size 8 --enable-expert-parallel \
    --max-model-len 524288 --max-num-seqs 1 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.7 --enable-prefix-caching \
    --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
    --disable-log-stats --host 127.0.0.1 --port 8000 > /work/diag/vllm_serve.log 2>&1"
```
- `--max-num-seqs 8` matches the bs 1/2/4/8 decode buckets. Prefills stay single-request
  (`VLLM_PROMPT_BS_BUCKET_MAX=1`), decodes batch up to 8; KV is shared across sequences
  (8 x ~77K, 4 x ~155K, 2 x ~310K, or 1 x 512K).
- Memory: N256 dual-resident experts ~102.5 GB/rank, leaving ~23.9 GiB free per AIP after
  weights. `gpu_memory_utilization` multiplies that free memory: 0.7 -> 16.7 GiB usable ->
  **4856 KV blocks (621K tokens)**, enough for 512K (4096 blocks = 12.5 GiB); 0.5 -> 3520 blocks.

## Expected startup & health
- Load ~2 min, warmup ~180 s at 128K (24 prompt + 5 decode buckets), ~250 s at 512K with
  batch-1 buckets, ~460–495 s with the 8-seq bucket file (32 prompt + 25 decode buckets).
- Check log for compile failures: `grep -c -E "synStatus|Graph compile failed" /work/diag/vllm_serve.log` -> 0.
- `curl --noproxy '*' http://127.0.0.1:8000/v1/models` -> `deepseek-v4.1-flash-thinking`.

## 512K context configuration
Production default on sc09dell02 since 2026-12-27 (`serve_vllm.sh` already uses these values).
Repo one-step script:
```bash
tpc_kernels/serve_deepseek_v41_gaudi3.sh --512k   # MAX_MODEL_LEN=524288, GPU_MEMORY_UTILIZATION=0.7
```
Requires the FP8 SWA KV cache (`VLLM_HPU_DSV41_SWA_FP8`, default on; 3.125 MiB per 128-token block).
At util 0.7: 4856 KV blocks (621K tokens), warmup ~215–225 s. Verified: a 485,006-token prompt
answered correctly (17*23 -> 391); cold 485K prefill TTFT ~171 s; prefix-cache hit re-served
in 1.8 s; decode at 485K ~50.6 ms/token. Decode at 8–10K unchanged (17.34/17.42 ms/token) and
GSM8K full 1233/1319 (93.48%).
Prod re-verification (sc09dell02, 512K defaults): 480,044-token prompt -> `391`, cold prefill
118.7 s, prefix-cache hit 1.5 s; KV pool 620,928 tokens (1.18x); warmup 248 s; decode 17.20 ms/token.

## Decode speed check (through the Codex tunnel)
```bash
python3 - <<'PY'
import json, time, urllib.request
body={"model":"deepseek-v4.1-flash-thinking","messages":[{"role":"user","content":"Explain relativity in detail. "*20}],
      "max_tokens":96,"temperature":0.0,"stream":True}
req=urllib.request.Request("http://127.0.0.1:18000/v1/chat/completions",data=json.dumps(body).encode(),
                           headers={"Content-Type":"application/json"})
ts=[]
with urllib.request.urlopen(req) as r:
    for line in r:
        if line.startswith(b"data: ") and b"[DONE]" not in line:
            d=json.loads(line[6:]); ch=d.get("choices") or []
            if ch and ((ch[0].get("delta") or {}).get("content") or (ch[0].get("delta") or {}).get("reasoning")):
                ts.append(time.time())
print(f"{(ts[-1]-ts[0])/(len(ts)-1)*1000:.2f} ms/token")
PY
```
Expected ~16.8 ms/token (59.7 tok/s); prefix-cache-hit prefill ~0.08–0.2 s.

## Codex provider (local workstation)
- Wrapper: `~/.local/bin/codex-gaudi` — opens ssh tunnel `127.0.0.1:18000 -> sc09dell02-g3:8000`
  and execs `codex -p deepseek-gaudi`.
- Profile: `~/.codex/deepseek-gaudi.config.toml` (`wire_api = "responses"`,
  `model = deepseek-v4.1-flash-thinking`, `model_reasoning_effort = "max"`,
  `model_context_window = 524288`,
  catalog `~/.codex/model-catalogs/deepseek-v4.1-gaudi.json`). Base `~/.codex/config.toml`
  and other providers untouched.
- Smoke test: `~/.local/bin/codex-gaudi exec --skip-git-repo-check --ephemeral 'What is 2+2?'`

## Test nodes & caveats
- sc09super20-g3 / sc09dell04-g3 / sc09insp21-hls3: container `dsv41-perf`, /work = same NFS.
  super20 has /dev/shm checkpoint (fast); dell04 /ckpt is NFS; insp21 HCCL hangs (single-process only).
- Only one HPU job per node.
- Rebuild kernels: `python3 /work/1cat_tools_build_db.py --src /work/1cat_csrc/deepseek_v4 --db <dir> --out <dir>/libdeepseek_v4_gaudi2_kernels.so`; PT2 libs: `python3 /work/1cat_tools_build_pt2.py --out <so> <src.cpp>` (see TPC_RECIPE.md).
