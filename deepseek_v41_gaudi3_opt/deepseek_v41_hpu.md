# DeepSeek-V4.1-Flash on Gaudi 3 — HPU partition design

## Scope

- Model: **DeepSeek-V4.1-Flash** text-only (`DeepseekV41ForCausalLM`).
- Hardware: Intel® Gaudi® 3, single node, 8 cards, TP=8 + EP=8.
- Engine: vLLM with the `vllm-gaudi` plugin; no vLLM core fork.
- Out of scope: DSpark / MTP speculative decoding, vision tower, multi-node serving.

## Goals

1. **Correctness**: lm-eval `gsm8k` (full 1319, 5-shot, greedy) flexible-extract at or above
   92.27 %, matching the DeepInfer Gaudi-3 baseline.
2. **Prefix caching** so Codex-style append-only sessions do not re-prefill the full context.
3. **Serving performance** suitable for an OpenAI / Responses API provider, including batched
   decode, streaming, reasoning separation, and tool-call parsing.

## Code map

| Path | Contents |
| --- | --- |
| `vllm_gaudi/platform.py` | Adds `deepseek_v4_fp8` to `HpuPlatform.supported_quantization`. |
| `vllm_gaudi/models/__init__.py` | Registers `DeepseekV41ForCausalLM` with the HPU implementation. |
| `vllm_gaudi/models/deepseek_v41/model.py` | `HpuDeepseekV41ForCausalLM`, decoder layers, mHC wiring, Engram tables, weight loading, KV-cache alias resolution. |
| `vllm_gaudi/models/deepseek_v41/attention.py` | SWA + compressed sparse MLA attention, sink handling, compressed/SWA/index caches, prefill/decode dispatch. |
| `vllm_gaudi/models/deepseek_v41/compressor.py` | Ratio-1 and ratio-2 compressed-KV pooling and persistent per-request compressor state. |
| `vllm_gaudi/models/deepseek_v41/indexer.py` | Sparse indexer, candidate-block selection, top-k mapping to physical cache slots. |
| `vllm_gaudi/models/deepseek_v41/kvmap.py` | Logical position/group -> physical cache-slot helpers and `V41ForwardState`. |
| `vllm_gaudi/models/deepseek_v41/mhc.py` | Hyper-connection mixing and Sinkhorn normalization. |
| `vllm_gaudi/models/deepseek_v41/moe.py` | Routed/shared MoE: native fused HPU path, eager grouped FP8 path, and reference path. |
| `vllm_gaudi/models/deepseek_v41/engram.py` | Host-mapped Engram tables, n-gram hashing, and gated residual update. |
| `vllm_gaudi/models/deepseek_v41/linear.py` | Dense FP8 / BF16 linear layers, grouped projection, RMSNorm. |
| `vllm_gaudi/models/deepseek_v41/ops.py` | FP8/FP4 conversion, GEMM wrappers, norms, SwiGLU, RoPE helpers. |
| `vllm_gaudi/models/deepseek_v41/weight_filter.py` | Loader filter for EP expert sharding and MTP/vision/Engram skipping. |
| `vllm_gaudi/v1/attention/backends/hpu_attn.py` | `HPUAttentionMetadataV1` carries V4.1 block tables, lengths, request slots, and n-gram IDs. |
| `vllm_gaudi/v1/worker/hpu_model_runner.py` | Builds V4.1 prefill/decode metadata, assigns compressor request slots, and wires KV-cache aliases. |

## Model and weight layout

- Attention is reimplemented for HPU rather than routed through the generic paged-attention
  backend. Decoder layers reuse HPU-native norms, RoPE, FP8 GEMMs, and fused MoE ops where
  available.
- Dense and attention weights are block-32 FP8 (`ue8m0`). At load time they are converted to
  per-row FP8 for HPU GEMM, with optional BF16 dequantization for reference runs.
- Routed experts are stored MXFP4 in the checkpoint. The loader converts each expert matrix to
  per-row FP8 and shards experts across the EP=8 group. The loader also drops MTP, vision, and
  Engram embedding tensors from HBM; Engram tables stay host-resident and are read with
  `mmap` only for requested rows.
- The loader installs a model-specific tensor iterator filter so other EP ranks do not load
  expert weights they do not own.

## Differences from the native DeepSeek reference

The checkpoint ships DeepSeek's minimal reference implementation (`/ckpt/inference/model.py`,
`kernel.py`, `engram.py`, `generate.py` — "a readable reference implementation rather than a
production serving engine"). Our HPU partition implements the same model math on the same
weights and config fields, but re-implements the execution machinery for vLLM on Gaudi 3.
Intentional differences:

| Area | Native reference (`/ckpt/inference`) | Gaudi 3 HPU partition |
| --- | --- | --- |
| Execution / serving | Plain loop: one prefill forward over `min_prompt_len` tokens, then one token per step (right-padded batch, static `max_batch_size`); no scheduler, paging, streaming or API | vLLM v1 engine: continuous batching, chunked prefill (8K), scheduler, OpenAI / Responses API, reasoning + tool-call parsers; production runs batch-1 buckets (`--max-num-seqs 1`) |
| KV cache layout | Static per-layer buffers (`window_kv_cache[bs,128,d]`, `compress_kv_cache[bs, max_seq/ratio, d]`, `k_cache[bs, max_seq/ratio, 128]`) indexed by absolute `start_pos`; sources write, consumers read via `shared_attn` globals | Paged caches (128-token blocks) in one shared block-table group; source layers aliased by `resolve_kv_cache_aliases`; block manager + eviction; SWA cache in FP8 e4m3 (native window KV is also FP8 via `act_quant`) |
| Prefix caching | None (absolute-position addressing) | `--enable-prefix-caching` over vLLM's block manager; block-aligned, so ratio-2 compressor groups never split and no pending tail is saved or restored |
| Compressor tail state | `kv_state` / `score_state` `[max_batch_size, ratio, head_dim]` indexed by batch row | Per-live-request slot in `max_num_seqs` device buffers (`v41_req_slots` metadata), since requests enter and leave dynamically |
| Attention compute | One TileLang `sparse_attn` over concatenated window (128) + compressed top-k (512) indices (`-1` = empty slot); per-head `attn_sink` handled inside the kernel | `torch.ops.hpu.sdpa_recomp_fwd` with FP32 softmax over 512-query tiles (compressed layers) / 1024-query tiles (SWA-only); sink applied explicitly via `lse` and `alpha = sigmoid(lse - sink)`; manual FP32 `_attend_fast` fallback and decode path; TPC decode kernels for norm / RoPE / quant |
| Indexer (two-level top-k) | TileLang FP4 index keys/queries (block 32, e8m0); candidate source layer 20 keeps 2048 blocks x 8 by block max; other index sources mask to candidates; top `index_topk=512`; `all_reduce` across TP | Same algorithm; QK matmul in FP32 when compressed width <= 8192 (short-context accuracy) and BF16 MME above; ReLU / head reduction / slot selection FP32; prefill query tiles sharded over TP with float32 MAX all-reduce of the slot table; candidate gather before top-k; top-k written as physical cache slots; vectorized decode top-k (`tile_q=16`, 16K-key chunks) |
| Quantisation of activations / KV | Dense weights FP8 e4m3 (block 32, ue8m0) consumed by TileLang `fp8_gemm`; compressed KV latent FP4 block 16 with e4m3 scales; indexer keys/queries FP4 block 32 e8m0; attention output quantised to FP8 before `wo_a`; TileLang FP4 GEMMs for experts | Same checkpoint quantisation re-done at load as per-row FP8 for HPU GEMM (`VLLM_HPU_DSV41_DENSE_FP8=0` falls back to BF16); compressed KV latent and indexer k/q use the same FP4/FP8 round-trip as fake quant in BF16 (`fake_fp4`, `quant_roundtrip`); no FP4 GEMM on Gaudi |
| Routed experts | `torch.float4_e2m1fn_x2` weights with TileLang `fp4_gemm` (FP8 act x FP4 weight); per-expert Python loop; SwiGLU clamps in FP32 | MXFP4 checkpoint converted at load to per-row FP8; expert-parallel sharded (EP=8 = TP=8) with a loader filter; native fused HPU MoE while compiling, grouped FP8 GEMMs (fixed capacity + overflow pass) in eager; N256 TPC decode ops |
| Parallelism | Torchrun TP: column/row parallel linears, `ParallelEmbedding`, `ParallelHead` (all-gather logits), experts sharded per rank, `dist.all_reduce` in the indexer and in Engram | TP=8 + EP=8 (`--enable-expert-parallel`): vocab-parallel embedding/head (vLLM `VocabParallelEmbedding` / `ParallelLMHead`), attention and heads TP-sharded, experts EP-sharded; fp32 MoE all-reduce by all-gather + fp32 sum; BF16 `_c10d_functional.all_reduce`; Engram lookup + `wkv` token-sharded over TP |
| Engram | FP8 embedding sharded over rows per rank; `F.embedding` + dequant + `all_reduce` on device | Tables kept host-resident and `mmap`ed (only requested rows faulted in); embedding tensors dropped from HBM; lookups + `wkv` token-sharded over TP; token-chunked to bound temporary HBM |
| mHC | `hc_mixes` (rsqrt-normalised projection) -> TileLang `hc_split_sinkhorn` (20 iters); `hc_pre` / `hc_post` in FP32; coefficients flow to the next sub-layer via `pre_mix` | Same math; explicit 4-term sums for `hc == 4` Sinkhorn; TPC `control_gemv_rrms`, `mhc_gates_f32`, `mhc_gates_post` (collapsed decode) on decode |
| RoPE | Precomputed `freqs_cis` per layer: SWA-only layers use `rope_theta=10000`; compressed layers use YaRN (`compress_rope_theta=160000`, `original_seq_len=65536`, factor 16) | Same tables (plain + compressed/YaRN) extended to `max_position=1,048,576`; TPC `rope` / `rope_inverse` on decode |
| Prefill decoder replay (YOCO) | Not present — layers 20-39 run on all prompt tokens | Optional (`VLLM_DSV41_DECODER_REPLAY=auto`): layers 0-19 run the full prompt, layer 20 populates compressed/indexer caches, layers 20-39 run only on the trailing `keep` tokens (default 256); disabled while prefix caching is on |
| DSpark / MTP | Forward path implemented (`forward_spec`, `DSparkBlock`, Markov/confidence heads; 3 MTP layers, block 5), no draft loop | Not implemented; MTP tensors skipped at load; no speculative decoding |
| Vision | ViT + aligner + image spans (`vision.py`, `image_processor.py`) | Text-only; vision tensors skipped at load |
| Sampling | `sample()` in `generate.py` | vLLM sampler and OpenAI-compatible API, `--reasoning-parser deepseek_v41`, `--tool-call-parser deepseek_v41` |

Where the partition must match the reference (verified by the GSM8K full-set regression):

- Weight names and quantisation layout: block-32 FP8 with ue8m0 scales for dense and attention
  weights, MXFP4 for routed experts, FP8 Engram tables.
- Attention semantics: window 128, `kv_source_layers` 2/8/14/20, `index_source_layers`
  2/8/14/20/24/28/32/36, candidate source layer 20 with `candidate_topk_blocks=2048` and
  `candidate_block_size=8`, `index_topk=512`, per-head `attn_sink`, and the YaRN table for
  compressed KV (`compress_rope_theta=160000`).
- Compression maths: ratio-1 projection, ratio-2 softmax-pooled gate with a pending tail, and
  the pre-RoPE latent handed to the indexer.
- mHC (4 copies, 20 Sinkhorn iterations, `hc_eps=1e-6`), MoE routing (sqrtsoftplus, top-6,
  `route_scale=1.5`, SwiGLU clamps at 10.0) and Engram (compressed-vocab n-gram hashing and
  sqrt-sigmoid gate).

## KV-cache and prefix-caching design

All V4.1 caches use `MLAAttentionSpec` with a 128-token block size and `FullAttentionManager`.
Because the specs share a manager and block size, vLLM places them in one block-table group.
This gives every layer a common physical block ID space even though caches have different
head sizes and element counts.

- **SWA cache**: one per layer, window 128, stores the full token history at its block-table
  positions. Query windows are assembled in `kvmap.build_window_slots`.
- **Compressed cache**: one logical compressed cache per KV-source layer
  (`kv_source_layer_ids`, e.g. 2/8/14/20). Downstream layers alias the source layer's cache.
- **Indexer key cache**: one per KV-source layer that also hosts an indexer (e.g.
  2/8/14/20, following DeepInfer's `index_k_source_layer_ids`, which falls back to
  `kv_source_layer_ids`). Indexer modules on later `index_source_layer_ids` reuse the latest
  KV-source layer's indexer key cache.
- **Compressor tail state**: ratio-2 compression can leave one pending state between chunks.
  The runner assigns each live request an exclusive slot in `max_num_seqs` device buffers and
  passes `v41_req_slots` in the metadata. The buffer is updated by the compressor and read on
  the next chunk/decode step.
- **Physical-slot top-k**: the indexer writes physical compressed-cache slots
  (`block_id * 128 + offset`) into `V41ForwardState.topk`. Attention gathers compressed keys
  directly with those slots; no per-layer logical-to-physical remapping is needed. Short
  contexts are filled by `_fill_short_topk` using the same mapping.

Prefix caching is therefore provided by vLLM's block manager directly. Complete 128-token
pages retain the SWA, compressed, and indexer caches together. Prefix-cache hits are block
aligned, so ratio-2 compressor context lengths are even and no pending compressor tail needs
to be saved or restored. The custom heartbeat/checkpoint manager used in early DeepInfer-based
prototypes is not needed on the vLLM path.

### Cache binding invariant

`HpuV41Attention` registers one `AttentionLayerBase` object per layer and one per SWA/index
cache. `HPUModelRunner` calls `bind_kv_cache(...)` and then
`resolve_kv_cache_aliases()`. This sets every non-source attention layer's `kv_cache`
reference to the source layer's tensor. Keeping the alias always non-`None` is required:
otherwise Dynamo guards on `kv_cache is None` and compiled prefill fails with a weak-reference
error on `NoneType`.

## Execution paths

### Prefill

- The indexer caches per-request indexer keys once per layer, flattens the head dimension,
  and tiles queries by 256 tokens with 4096-key chunks. For narrow compressed widths
  (`<= 8192`, covering GSM8K-scale prompts) the QK matmuls stay in FP32 to preserve short-
  context accuracy. Wider contexts use BF16 MME inputs (queries and cached keys are already
  fake-FP4 quantized to BF16); ReLU, weighted-head reduction, and slot selection remain
  FP32 in both paths.
- Prefill indexer query tiles are sharded round-robin over the TP group. Each rank computes
  top-k only for its assigned tiles and writes physical cache slots; a float32 `MAX`
  all-reduce merges the full slot table so every rank has identical indices. Candidate
  blocks are read by the same rank on later index layers and therefore need no extra
  collective.
- After the candidate-source layer, scores are gathered into candidate-block order before
  top-k. This keeps the top-k width bounded by `candidate_topk_blocks * candidate_block_size`
  instead of the full compressed context width, which matters at 32K+ contexts.
- Engram prefill token-shards host-table lookups and the `wkv` projection over the TP group.
  Each rank computes its local gate and value slice, all-gathers exact BF16 values plus
  FP32 gates, and applies the gate to the full hyper-connection stream. This avoids every TP
  rank redundantly faulting and decoding the same host-resident rows. Gate and post-gate
  updates are chunked over tokens to bound temporary HBM on long prefill sequences.
- Attention processes compressed layers in 512-query tiles and SWA-only layers in 1024-query
  tiles.
- On HPU, prefill attention uses `torch.ops.hpu.sdpa_recomp_fwd` in FP32 softmax mode.
  The fused GQA path does not apply the per-head attention sink, so the output is corrected
  explicitly using the returned row maximum and reciprocal softmax sum:
  `lse = row_max - log(inv_sum)` and `alpha = sigmoid(lse - sink)`. The sink term is thus
  included once in the softmax denominator.
- A manual FP32 `_attend_fast` path remains as a fallback when fused SDPA is unavailable.

### YOCO decoder replay

The checkpoint's first `compress_ratio == 1` layer (layer 20) is also the last entry in
`kv_source_layer_ids`. Layers 0-19 build the producer caches; layers 20-39 are consumer
layers that share layer 20's compressed KV. For prefill, the model can exploit this
boundary to avoid running the consumer half over the full prompt:

- Layers 0-19 always run on all scheduled tokens.
- At layer 20, `prepare_yoco_boundary()` computes the layer-20 attention input from the
  full hidden state and populates the full-length compressed-KV and indexer-K caches.
  Layer 20 then skips its own compressor (`skip_compressor=True`) and, together with
  layers 21-39, runs only on each request's trailing `keep` tokens.
- SWA visibility inside the compacted rows is clamped at the first kept token, matching
  the bounded-window replay semantics used by DeepInfer and upstream vLLM.
- Compact tail outputs are scattered back into the original padded
  `[rows, seq_len, hidden]` tensor, preserving vLLM's `logits_indices` contract.

`VLLM_DSV41_DECODER_REPLAY=auto` enables replay when prefix caching is disabled. With
`--enable-prefix-caching`, replay auto-disables because all V4.1 caches currently share
one `FullAttentionManager` block table, which requires consumer SWA entries to be valid
for every cached page. `VLLM_DSV41_DECODER_REPLAY=1` forces replay for benchmarking.
`VLLM_DSV41_DECODER_REPLAY_KEEP` controls the trailing window (default `256`, clamped to
at least the SWA window). `VLLM_DSV41_DECODER_REPLAY_MIN_TOKENS` (default `2048`) keeps
short prompts on the exact full-consumer path; replay activates only when a prefill row
exceeds both the keep window and this threshold.

### Prefill performance

Warm single-request prefill, `realistic`/GSM8K text, `max_tokens=1`, prefix caching
disabled, decoder replay enabled:

| Workload | Gaudi 3 vLLM (TP8 + EP8) | Gaudi 2 DeepInfer reference |
| --- | ---: | ---: |
| 16K prefill | **2.34 s** (7,017 tok/s) | n/a (not single-request) |
| 32K prefill | **2.26 s** (14,533 tok/s) | 3.290 s (9,960 tok/s) |
| 128K prefill (8K chunks) | **12.10 s** (10,833 tok/s) | 13.621 s (9,623 tok/s) |

The Gaudi 2 reference numbers are the single-request prefill rows reported by
Gaudi-deepinfer; no speculative decoding is involved in prefill. The 32K figure is the
steady-state hot round; the first warm run after cold compilation is 3.33 s (9,835 tok/s).

Full 1319-example GSM8K (5-shot, greedy, lm-eval `flexible-extract`) validation:

- Prefix-cache baseline: **0.9295** (`strict-match` is low by design because of the
  reasoning format).
- Full HTTP lm-eval with replay forced on: **0.9280** at `keep=256`, **0.9272** at
  `keep=128`.
- Full offline harness: **0.9310** both without replay and with `keep=256` replay.
- With the default `min_tokens=2048`, GSM8K-scale prompts use the exact full-consumer
  path, while 16K/32K/128K prefills still take the replay path.

All configurations remain above the DeepInfer Gaudi-3 baseline of **0.9227**.

### Decode

- **The dispatch key is `state.seq_len == 1`, not `n_tokens == 1`.** A batched decode step has
  `n_tokens == batch_size`; dispatching it to the per-row prefill loop serializes one fused
  SDPA call per request and destroys batching. With the `seq_len` check, a batch of one-token
  decode rows uses the vectorized `_attend_fast` attention path and the vectorized
  `_compute_topk_impl` indexer path (`tile_q=16`, 16384-key chunks).
- Ratio-2 compressor pooling is vectorized across rows and updates each request's persistent
  state once per decode step.
- Compiled serving uses the HPU fused MoE package. Eager runs use fixed-capacity grouped FP8
  GEMMs for batches at or above 16, with a separate overflow pass per expert when routes exceed
  the fixed capacity. Small eager batches and forced reference runs use a per-expert loop.
- Decode graph shapes are derived from the **longest per-row block count**, quantised to the
  decode bucket ladder (`_v41_decode_row_block_ladder`), not from the bucket's block count: under
  non-contiguous paged attention that bucket dimension is the sum of block references over the
  batch, which would inflate the compiled block-table and indexer widths by the batch size at
  `max_num_seqs > 1`. At `bs == 1` the ladder value equals the decode bucket value, so
  single-request graphs are unchanged; at `bs > 1` each row compiles at its own context width.

### Gaudi 3 TPC decode optimization

Optional TPC kernels (built from the Apache-2.0 `1Cat-vLLM-Gaudi` sources with
`tpc-clang -march=gaudi3`, plus small PT2 op bindings; see the kernel DB note below) replace the
hottest decode ops; all of them fall back to the torch path when the kernel DB or op library is
missing (`GC_KERNEL_PATH` must include `<tpc_db>:/usr/lib/habanalabs/libtpc_kernels.so`).

- Attention: `attention_norm`, `kv_norm_rope`, `quant_roundtrip`, `rope` / `rope_inverse` and the
  indexer `fp4_roundtrip` run as TPC ops.
- mHC (decode, `hc == 4`): one `control_gemv_rrms_bf16` kernel computes the control projection and
  RRMS, one `mhc_gates_f32` kernel computes pre/post/comb (softmax + 20 Sinkhorn iterations), and
  one `mhc_gates_post` kernel fuses `hc_post` with the next `hc_pre` ("collapsed decode"). The
  decode pre-mix becomes the collapsed `[1, hidden]` vector (initial value: the embedding; the
  final norm consumes it).
- MoE: the routed experts use the MXFP4 N256 decode ops; the shared-expert gate/up reuses the
  activation quantisation.
- Collectives: fp32 (MoE) decode all-reduce uses `all_gather_into_tensor` + fp32 sum; bf16
  decode all-reduce calls `_c10d_functional.all_reduce` + `wait_tensor` without an extra copy.
- SWA KV cache in FP8: the 40 per-layer SWA caches (89% of KV bytes) are stored in
  `float8_e4m3fn` (`VLLM_HPU_DSV41_SWA_FP8`, default on) because the values are already
  FP8-round-tripped after `quant_roundtrip`; this halves SWA KV (5.625 -> 3.125 MiB per
  128-token block) and enables `--max-model-len 524288` (512K). The decode window gather
  uses `torch.index_select` on the fp8 cache (advanced indexing is ~5x slower for fp8).
- Compiled glue: the per-token decode state preparation (slot/window mapping, rope gather) and
  the Engram tensor path are compiled with `torch.compile(backend="hpu_backend")`.

Measured on 8x Gaudi 3 (single request, 8-10K context, full codex bucket file, TP8 + EP8):

| configuration | decode ms/token |
| --- | ---: |
| TPC-off baseline (torch path) | 31.4 |
| + TPC Sinkhorn / attention ops / N256 experts | 21.5 |
| + compiled decode prep & Engram | 20.9 |
| + fp32 all-gather collective fast path, TPC mHC kernels, collapsed decode | 16.8 |

Full 1319-example GSM8K stays at 1230/1319 (flexible-extract) with the optimized path.

!!! warning
    Do not enable `VLLM_FULL_WARMUP=true` (the global `skip_guard_eval_unsafe` stance) with the
    V4.1 partition: a compiled frame is shared by prefill and decode shapes, so skipping guard
    evaluation can select the wrong compiled graph and silently corrupt the output.

### mHC

- `hc_mixes` computes pre/post/combination gates and normalizes the combination matrix with
  Sinkhorn iterations.
- For `hc == 4`, row and column sums are written as explicit four-term additions instead of
  reductions. This is numerically equivalent to the generic path and avoids reduction overhead
  in the 20-iteration loop. The generic reduction path remains for other values of `hc`.

## Serving

Example single-node launch:

```bash
PT_HPU_LAZY_MODE=0 vllm serve /path/to/deepseek-v41-flash \
  --served-model-name deepseek-v4.1-flash-thinking \
  --tokenizer /path/to/deepseek-v41-flash --tokenizer-mode deepseek_v41 \
  --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 16384 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 --enable-prefix-caching \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --host 127.0.0.1 --port 8000
```

Notes:

- `--reasoning-parser deepseek_v41` separates chain-of-thought from final content. Chat
  completions expose it in the message's `reasoning` field and Responses API exposes
  `reasoning` output items. `reasoning_effort` can be `none`, `low`, `high`, `xhigh`, or
  `max`; the tokenizer/template default is `high` when thinking is enabled.
- `--tool-call-parser deepseek_v41` parses the V4.1 spaced DSML tool-call format.
- Prefix caching is opt-in via `--enable-prefix-caching` and is useful for append-only
  multi-turn sessions.
- `VLLM_SKIP_WARMUP=1` avoids a long eager warmup pass, but each new bucketed shape compiles
  on first use. Warm the production sequence length before capacity testing.

For long-context Codex service (up to 128K tokens), use chunked prefill and leave activation
headroom by lowering the KV-cache fraction:

```bash
PT_HPU_LAZY_MODE=0 VLLM_SKIP_WARMUP=1 vllm serve /path/to/deepseek-v41-flash \
  --served-model-name deepseek-v4.1-flash-thinking \
  --tokenizer /path/to/deepseek-v41-flash --tokenizer-mode deepseek_v41 \
  --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 131072 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.5 --enable-prefix-caching \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --host 127.0.0.1 --port 8000
```

Keep `--max-num-batched-tokens` at 8192 for 128K serving. A single forward over all 131K
tokens needs more transient HBM than the 0.5 KV-cache profile leaves available; chunked
prefill uses the compiled 8K prompt graph and keeps memory bounded.

### V4.1-specific environment variables

| Variable | Values | Meaning |
| --- | --- | --- |
| `VLLM_HPU_DSV41_MOE_NATIVE` | `auto` (default), `1`/`true`, `0`/`false` | `auto` uses native fused MoE while compiling and grouped/reference paths in eager mode; `1` forces native fused MoE; `0` forces the per-expert reference path. |
| `VLLM_HPU_DSV41_DENSE_FP8` | `1` (default), `0` | `1` keeps dense weights in per-row FP8 for HPU GEMM; `0` dequantizes them to BF16 for reference runs. |
| `VLLM_DSV41_DECODER_REPLAY` | `auto` (default), `1`/`true`, `0`/`false` | `auto` enables YOCO decoder replay only when prefix caching is disabled; `1` forces it (benchmarking); `0` disables it. |
| `VLLM_DSV41_DECODER_REPLAY_KEEP` | integer (default `256`) | Number of trailing tokens each consumer layer processes during replay; values below the SWA window are clamped to 128. |
| `VLLM_DSV41_DECODER_REPLAY_MIN_TOKENS` | integer (default `2048`) | Minimum per-row prefill length required before replay activates; short prompts stay on the exact full-consumer path. |

## Known limitations and follow-up work

- No DSpark / MTP speculative decoding; decode throughput is therefore not directly
  comparable to DeepInfer configurations with `nextn > 0`.
- Prefix caching and YOCO decoder replay are mutually exclusive in the current
  single-block-table layout; prefix caching keeps the exact full-consumer prefill path.
- Prefill still relies on HPU-native SDPA/GEMM plus torch composition; the TPC kernels target decode.
  They require the external TPC kernel DB + PT2 op libraries and fall back to torch when absent.
- The text-only path is implemented; the vision tower is intentionally skipped.
- Long-context (up to 128K) serving and eviction/prefix-cache stress tests are separate from
  the 16K GSM8K validation configuration.
