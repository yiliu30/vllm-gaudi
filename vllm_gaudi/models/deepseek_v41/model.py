# SPDX-License-Identifier: Apache-2.0
"""HPU DeepSeek-V4.1-Flash text-only model partition."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import extract_layer_index, maybe_prefix
from vllm.sequence import IntermediateTensors

from .attention import HpuDeepseekV41Attention
from .engram import (
    CompressedVocabulary,
    HostEngramTable,
    HostNgramHasher,
    HpuV41Engram,
    _find_tokenizer_path,
)
from .kvmap import (
    BLOCK_SIZE,
    SWA_WINDOW,
    V41ForwardState,
    build_window_slots,
    is_decode_step,
    map_positions_to_slots,
)
from .linear import HpuV41RMSNorm
from .mhc import (
    collapsed_decode_available,
    expand_to_mhc,
    hc_mixes,
    hc_mixes_gates,
    hc_post,
    hc_post_collapse,
    hc_pre,
)
from .moe import HpuV41MoE
from .ops import fp4_to_fp8
from .rope import HpuV41Rope
from .weight_filter import install_weight_filter, make_v41_skip_filter

logger = init_logger(__name__)

_DEFAULT_DECODER_REPLAY_KEEP = 2 * SWA_WINDOW
_DEFAULT_DECODER_REPLAY_MIN_TOKENS = 2048

_COMPILED_DECODE_PREP = None
_COMPILE_PREP_ENV = "VLLM_HPU_DSV41_COMPILE_PREP"


def _compile_prep_enabled() -> bool:
    return os.environ.get(_COMPILE_PREP_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _decode_prep_impl(
    positions: torch.Tensor,
    block_table: torch.Tensor,
    cos_plain_table: torch.Tensor,
    sin_plain_table: torch.Tensor,
    cos_comp_table: torch.Tensor,
    sin_comp_table: torch.Tensor,
    index_topk: int,
    rows: int,
    seq_len: int,
    n_tokens: int,
):
    device = positions.device
    positions_flat = positions.reshape(-1).to(torch.int64)
    valid = positions_flat >= 0
    token_req = (
        torch.arange(rows, device=device, dtype=torch.int32)
        .unsqueeze(1)
        .expand(rows, seq_len)
        .reshape(-1)
    )
    swa_slots = map_positions_to_slots(block_table, token_req, positions_flat, valid)
    win_slots = build_window_slots(block_table, token_req, positions_flat, valid, window=SWA_WINDOW)
    topk = torch.full((n_tokens, index_topk), -1, dtype=torch.int32, device=device)
    safe_pos = positions_flat.clamp_min(0)
    pos_plain = safe_pos.clamp(0, cos_plain_table.shape[0] - 1).long()
    pos_comp = safe_pos.clamp(0, cos_comp_table.shape[0] - 1).long()
    cos_plain = cos_plain_table.index_select(0, pos_plain)
    sin_plain = sin_plain_table.index_select(0, pos_plain)
    cos_comp = cos_comp_table.index_select(0, pos_comp)
    sin_comp = sin_comp_table.index_select(0, pos_comp)
    return (
        positions_flat,
        valid,
        token_req,
        swa_slots,
        win_slots,
        topk,
        cos_plain,
        sin_plain,
        cos_comp,
        sin_comp,
    )


def _compiled_decode_prep():
    global _COMPILED_DECODE_PREP
    if _COMPILED_DECODE_PREP is None:
        _COMPILED_DECODE_PREP = torch.compile(
            _decode_prep_impl,
            backend="hpu_backend",
            dynamic=False,
            fullgraph=True,
        )
    return _COMPILED_DECODE_PREP


def _norm_hf_name(name: str) -> str:
    if name.startswith("model."):
        rest = name[len("model.") :]
        if rest.startswith(("embed.", "layers.", "head.", "norm.", "mtp.", "vision.", "aligner.")):
            return rest
    return name


def _e8m0_u8(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.uint8:
        return t
    if t.dtype == torch.float8_e8m0fnu:
        if t.device.type == "hpu":
            device = t.device
            return t.detach().to("cpu").contiguous().view(torch.uint8).to(device)
        return t.contiguous().view(torch.uint8)
    raise TypeError(f"expected an E8M0 scale, got {t.dtype}")


def _copy_fp8(dst: torch.Tensor, src: torch.Tensor) -> None:
    if src.dtype == dst.dtype:
        dst.data.copy_(src.to(dst.device))
        return
    host = src.detach().to("cpu").contiguous().view(torch.uint8)
    dst.data.view(torch.uint8).copy_(host.to(dst.device))


def _copy_param(dst: torch.Tensor, src: torch.Tensor) -> None:
    dst.data.copy_(src.to(dst.device))


def _is_lazy_hpu_device(device: torch.device) -> bool:
    if device.type != "hpu":
        return False
    try:
        from habana_frameworks.torch.utils.internal import is_lazy
    except Exception:
        return False
    return bool(is_lazy())


def _lazy_hpu_flush() -> None:
    from habana_frameworks.torch.core import mark_step

    mark_step()
    torch.hpu.synchronize()


def _swizzle_mhc_fn(fn: torch.Tensor) -> torch.Tensor:
    """Reorder ``[mix_rows, 20480]`` mHC weights to the TPC swizzled ``[160, mix_rows, 128]`` layout."""
    rows, width = fn.shape
    return fn.reshape(rows, width // 128, 128).permute(1, 0, 2).contiguous()


class HpuDeepseekV41DecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str, rope: HpuV41Rope) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.layer_id = int(extract_layer_index(prefix))
        self.hidden_size = int(config.hidden_size)
        self.hc_mult = int(config.hc_mult)
        self.hc_eps = float(config.hc_eps)
        self.hc_sinkhorn_iters = int(config.hc_sinkhorn_iters)
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.prefix = prefix
        self._pending_fused_scales: dict[str, torch.Tensor] = {}
        self._pending_shared_scales: dict[str, torch.Tensor] = {}

        hc_dim = self.hc_mult * self.hidden_size
        mix_rows = (2 + self.hc_mult) * self.hc_mult
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_rows, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)
        self.hc_attn_base = nn.Parameter(torch.empty(mix_rows, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_rows, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_rows, dtype=torch.float32), requires_grad=False)
        self.hc_attn_fn_swizzled = None
        self.hc_ffn_fn_swizzled = None

        self.attn_norm = HpuV41RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = HpuV41RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.attn = HpuDeepseekV41Attention(vllm_config, f"{prefix}.attn", rope)
        self.ffn = HpuV41MoE(vllm_config, prefix=f"{prefix}.ffn")

        engram_layers = [int(i) for i in getattr(config, "engram_layer_ids", []) or []]
        self.engram_slot = engram_layers.index(self.layer_id) if self.layer_id in engram_layers else -1
        self.engram = HpuV41Engram(config, self.layer_id) if self.engram_slot >= 0 else None

    def finalize(self) -> None:
        self.attn_norm.process_weights_after_loading()
        self.ffn_norm.process_weights_after_loading()
        if self.hc_attn_fn.device.type == "hpu":
            self.hc_attn_fn_swizzled = _swizzle_mhc_fn(self.hc_attn_fn)
            self.hc_ffn_fn_swizzled = _swizzle_mhc_fn(self.hc_ffn_fn)
        self.attn.finalize()
        self.ffn.finalize()
        if self.engram is not None:
            self.engram.finalize()

    def forward(
        self,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        state: V41ForwardState,
        cos_plain: torch.Tensor,
        sin_plain: torch.Tensor,
        cos_comp: torch.Tensor,
        sin_comp: torch.Tensor,
        *,
        skip_compressor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            pre_mix.dim() == 2
            and h.dim() == 3
            and 1 <= h.shape[0] <= 8
            and pre_mix.shape[0] == h.shape[0]
        ):
            gates_a = hc_mixes_gates(
                h,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_eps=self.rms_norm_eps,
                sinkhorn_iters=self.hc_sinkhorn_iters,
                eps=self.hc_eps,
                fn_swizzled=self.hc_attn_fn_swizzled,
            )
            if gates_a is not None:
                x = self.attn_norm(pre_mix)
                attn_out = self.attn(
                    x,
                    state,
                    cos_plain,
                    sin_plain,
                    cos_comp,
                    sin_comp,
                    skip_compressor=skip_compressor,
                )
                h, collapsed = hc_post_collapse(attn_out, h, gates_a)
                gates_f = hc_mixes_gates(
                    h,
                    self.hc_ffn_fn,
                    self.hc_ffn_scale,
                    self.hc_ffn_base,
                    norm_eps=self.rms_norm_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    eps=self.hc_eps,
                    fn_swizzled=self.hc_ffn_fn_swizzled,
                )
                if gates_f is not None:
                    x = self.ffn_norm(collapsed)
                    ffn_out = self.ffn(x)
                    h, collapsed_next = hc_post_collapse(ffn_out, h, gates_f)
                    return h, collapsed_next
                ffn_pre, ffn_post, ffn_comb = hc_mixes(
                    h,
                    self.hc_ffn_fn,
                    self.hc_ffn_scale,
                    self.hc_ffn_base,
                    norm_eps=self.rms_norm_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    eps=self.hc_eps,
                )
                x = self.ffn_norm(collapsed)
                ffn_out = self.ffn(x)
                h = hc_post(ffn_out, h, ffn_post, ffn_comb)
                return h, hc_pre(h, ffn_pre)
        attn_pre, attn_post, attn_comb = hc_mixes(
            h,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            norm_eps=self.rms_norm_eps,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            eps=self.hc_eps,
        )
        x = self.attn_norm(hc_pre(h, pre_mix))
        attn_out = self.attn(
            x,
            state,
            cos_plain,
            sin_plain,
            cos_comp,
            sin_comp,
            skip_compressor=skip_compressor,
        )
        h = hc_post(attn_out, h, attn_post, attn_comb)

        ffn_pre, ffn_post, ffn_comb = hc_mixes(
            h,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm_eps=self.rms_norm_eps,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            eps=self.hc_eps,
        )
        x = self.ffn_norm(hc_pre(h, attn_pre))
        ffn_out = self.ffn(x)
        h = hc_post(ffn_out, h, ffn_post, ffn_comb)
        return h, ffn_pre


class HpuDeepseekV41Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise NotImplementedError("HpuDeepseekV41 currently supports pipeline_parallel_size=1 only")
        self.vllm_config = vllm_config
        self.config = config
        self.hidden_size = int(config.hidden_size)
        self.hc_mult = int(config.hc_mult)
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.engram_layer_ids = [int(i) for i in getattr(config, "engram_layer_ids", []) or []]
        self._swa_pad_slot: Optional[int] = None

        self.embed_tokens = VocabParallelEmbedding(
            int(config.vocab_size),
            self.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.rope = HpuV41Rope(
            config, max_position=int(vllm_config.model_config.max_model_len)
        )
        self.layers = nn.ModuleList(
            [
                HpuDeepseekV41DecoderLayer(
                    vllm_config, maybe_prefix(prefix, f"layers.{i}"), self.rope
                )
                for i in range(int(config.num_hidden_layers))
            ]
        )
        self.norm = HpuV41RMSNorm(self.hidden_size, self.rms_norm_eps)

        kv_sources = [int(i) for i in getattr(config, "kv_source_layer_ids", []) or []]
        boundary = max(kv_sources) if kv_sources else -1
        compress_ratios = list(getattr(config, "compress_ratios", []) or [])
        index_sources = {
            int(i) for i in getattr(config, "index_source_layer_ids", []) or []
        }
        candidate_source = int(getattr(config, "candidate_source_layer_id", -1))
        self.yoco_boundary_layer_id = (
            boundary
            if (
                0 < boundary < len(self.layers) - 1
                and boundary < len(compress_ratios)
                and int(compress_ratios[boundary]) <= 1
                and boundary in index_sources
                and all(
                    int(ratio) <= 1
                    for ratio in compress_ratios[boundary : len(self.layers)]
                )
                and (candidate_source < 0 or candidate_source >= boundary)
                and not any(layer_id >= boundary for layer_id in self.engram_layer_ids)
            )
            else -1
        )
        replay_keep = int(
            os.environ.get(
                "VLLM_DSV41_DECODER_REPLAY_KEEP",
                str(_DEFAULT_DECODER_REPLAY_KEEP),
            )
        )
        if 0 < replay_keep < SWA_WINDOW:
            logger.warning_once(
                "VLLM_DSV41_DECODER_REPLAY_KEEP=%d is smaller than the SWA window; using %d",
                replay_keep,
                SWA_WINDOW,
            )
            replay_keep = SWA_WINDOW
        self._decoder_replay_keep = replay_keep
        self._decoder_replay_min_tokens = int(
            os.environ.get(
                "VLLM_DSV41_DECODER_REPLAY_MIN_TOKENS",
                str(_DEFAULT_DECODER_REPLAY_MIN_TOKENS),
            )
        )
        replay_mode = os.environ.get("VLLM_DSV41_DECODER_REPLAY", "auto").strip().lower()
        if (
            replay_mode in ("0", "false", "no")
            or self.yoco_boundary_layer_id < 0
            or self._decoder_replay_keep <= 0
        ):
            self._decoder_replay_enabled = False
        elif replay_mode in ("1", "true", "yes", "always"):
            self._decoder_replay_enabled = True
        else:
            prefix_caching = vllm_config.cache_config.enable_prefix_caching
            if prefix_caching is None:
                prefix_caching = True
            self._decoder_replay_enabled = not bool(prefix_caching)

        self._engram_hasher: Optional[HostNgramHasher] = None
        self._engram_lookup_np: Optional[np.ndarray] = None
        self._engram_pad_id = 2
        self._engram_image_id = int(getattr(config, "image_token_id", -1))
        self._engram_tables: dict[int, HostEngramTable] = {}
        if self.engram_layer_ids:
            self._init_engram_host(config)

    def _init_engram_host(self, config) -> None:
        model_path = Path(str(self.vllm_config.model_config.model))
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Engram requires a local checkpoint directory; got model={model_path}"
            )
        index_path = model_path / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"missing {index_path}")
        index = json.loads(index_path.read_text())["weight_map"]
        tokenizer_path = _find_tokenizer_path(model_path)
        vocabulary = CompressedVocabulary(tokenizer_path)
        expected = int(getattr(config, "engram_compressed_vocab_size", len(vocabulary)))
        if len(vocabulary) != expected:
            logger.warning(
                "Engram compressed vocab is %d, config expects %d", len(vocabulary), expected
            )
        self._engram_lookup_np = vocabulary.lookup_table
        pad_token = int(getattr(config, "engram_pad_token_id", 2))
        self._engram_pad_id = int(vocabulary.lookup_table[pad_token])
        self._engram_hasher = HostNgramHasher(config, len(vocabulary))
        for layer_id in self.engram_layer_ids:
            w_name = f"layers.{layer_id}.engram.embed.weight"
            s_name = f"layers.{layer_id}.engram.embed.scale"
            self._engram_tables[layer_id] = HostEngramTable(model_path, index, w_name, s_name)

    def finalize(self) -> None:
        self.norm.process_weights_after_loading()
        lazy_hpu = bool(self.layers) and _is_lazy_hpu_device(self.layers[0].hc_attn_fn.device)
        for layer in self.layers:
            has_block_scales = lazy_hpu and any(
                getattr(module, "block_scale", None) is not None for module in layer.modules()
            )
            layer.finalize()
            if has_block_scales:
                _lazy_hpu_flush()
        if lazy_hpu:
            _lazy_hpu_flush()

    def resolve_kv_cache_aliases(self) -> None:
        for layer in self.layers:
            layer.attn.resolve_kv_cache_aliases()
        if self.layers:
            layer0 = getattr(self.layers[0], "_orig_mod", self.layers[0])
            cache = getattr(layer0.attn.swa_cache_layer, "kv_cache", None)
            if cache is not None:
                self._swa_pad_slot = int(cache.shape[0]) - BLOCK_SIZE

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @torch.compiler.disable
    def _engram_hashes(self, ngram_raw: torch.Tensor) -> Optional[list]:
        if self._engram_hasher is None:
            return None
        raw = ngram_raw.detach().to("cpu").numpy()
        raw = raw.reshape(-1, raw.shape[-1])
        vocab_size = self._engram_lookup_np.shape[0]
        valid = (raw >= 0) & (raw < vocab_size)
        safe = np.clip(raw, 0, vocab_size - 1)
        mapped = np.where(valid, self._engram_lookup_np[safe], self._engram_pad_id)
        if self._engram_image_id >= 0:
            image = raw == self._engram_image_id
            hit = np.cumsum(image, axis=-1) > 0
            mapped = np.where(hit, self._engram_pad_id, mapped)
        return self._engram_hasher(mapped)

    def make_empty_intermediate_tensors(self, batch_size: int, dtype: torch.dtype, device: torch.device):
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    batch_size, self.hidden_size, dtype=dtype, device=device
                ),
                "pre_mix": torch.zeros(
                    batch_size, self.hc_mult, 1, dtype=torch.float32, device=device
                ),
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None or getattr(attn_metadata, "v41_block_table", None) is None:
            if inputs_embeds is not None:
                return inputs_embeds
            ids = input_ids.clamp_min(0)
            hidden = self.embed_input_ids(ids)
            return hidden

        if positions.dim() == 1:
            rows = int(attn_metadata.v41_req_slots.shape[0])
            seq_len = positions.numel() // max(rows, 1)
            positions = positions.view(rows, seq_len)
            if input_ids is not None:
                input_ids = input_ids.view(rows, seq_len)
        else:
            rows, seq_len = positions.shape
        n_tokens = rows * seq_len

        device = positions.device
        if self.rope.cos_plain.device != device:
            self.rope.to(device)
        block_table = attn_metadata.v41_block_table
        context_lens = attn_metadata.v41_context_lens
        query_lens = attn_metadata.v41_query_lens
        req_slots = attn_metadata.v41_req_slots
        query_lens_cpu = getattr(attn_metadata, "v41_query_lens_cpu", None)
        context_lens_cpu = getattr(attn_metadata, "v41_context_lens_cpu", None)
        if query_lens_cpu is None:
            query_lens_cpu = query_lens.detach().cpu().tolist()
        if context_lens_cpu is None:
            context_lens_cpu = context_lens.detach().cpu().tolist()
        max_context_cpu = max((int(v) for v in context_lens_cpu), default=0)
        index_topk = int(getattr(self.config, "index_topk", 0))
        max_visible = max(0, max_context_cpu + int(seq_len))
        index_width_r1_cpu = 0
        if max_visible > index_topk:
            index_width_r1_cpu = ((max_visible + 1023) // 1024) * 1024
        max_visible_2 = max_visible // 2
        index_width_r2_cpu = 0
        if max_visible_2 > index_topk:
            index_width_r2_cpu = ((max_visible_2 + 1023) // 1024) * 1024
        candidate_blocks = None
        candidate_width = 0
        candidate_source = int(getattr(self.config, "candidate_source_layer_id", -1))
        candidate_ratios = list(getattr(self.config, "compress_ratios", []) or [])
        candidate_blocks_limit = int(getattr(self.config, "candidate_topk_blocks", 0))
        candidate_block_size = int(getattr(self.config, "candidate_block_size", 0))
        if (
            candidate_source >= 0
            and candidate_source < len(candidate_ratios)
            and candidate_blocks_limit > 0
            and candidate_block_size > 0
        ):
            candidate_ratio = int(candidate_ratios[candidate_source])
            candidate_visible_width = (
                index_width_r2_cpu if candidate_ratio == 2 else index_width_r1_cpu
            )
            if candidate_visible_width > candidate_blocks_limit * candidate_block_size:
                candidate_width = min(
                    candidate_blocks_limit,
                    (candidate_visible_width + candidate_block_size - 1) // candidate_block_size,
                )
                candidate_blocks = torch.full(
                    (n_tokens, candidate_width), -1, dtype=torch.int32, device=device
                )
        if (
            seq_len == 1
            and device.type == "hpu"
            and _compile_prep_enabled()
        ):
            (
                positions_flat,
                valid,
                token_req,
                swa_slots,
                win_slots,
                topk,
                cos_plain,
                sin_plain,
                cos_comp,
                sin_comp,
            ) = _compiled_decode_prep()(
                positions,
                block_table,
                self.rope.cos_plain,
                self.rope.sin_plain,
                self.rope.cos_comp,
                self.rope.sin_comp,
                index_topk,
                rows,
                seq_len,
                n_tokens,
            )
        else:
            positions_flat = positions.reshape(-1).to(torch.int64)
            valid = positions_flat >= 0
            token_req = (
                torch.arange(rows, device=device, dtype=torch.int32)
                .unsqueeze(1)
                .expand(rows, seq_len)
                .reshape(-1)
            )
            swa_slots = map_positions_to_slots(block_table, token_req, positions_flat, valid)
            win_slots = build_window_slots(block_table, token_req, positions_flat, valid, window=SWA_WINDOW)
            topk = torch.full((n_tokens, index_topk), -1, dtype=torch.int32, device=device)
            safe_pos = positions_flat.clamp_min(0)
            cos_plain, sin_plain = self.rope.cos_sin(safe_pos, compressed=False)
            cos_comp, sin_comp = self.rope.cos_sin(safe_pos, compressed=True)
        pos_i32 = win_valid = win_idx = write_valid = write_idx = None
        if seq_len == 1:
            phase_len = int(getattr(self.rope, "max_position", 0))
            if phase_len > 0:
                pos_i32 = (
                    positions_flat.clamp(0, phase_len - 1).to(torch.int32).contiguous()
                )
            win_valid = win_slots >= 0
            win_idx = win_slots.clamp_min(0)
            write_valid = valid & (swa_slots >= 0)
            if self._swa_pad_slot is not None:
                write_idx = torch.where(
                    write_valid,
                    swa_slots,
                    torch.full_like(swa_slots, self._swa_pad_slot),
                )
        state = V41ForwardState(
            block_table=block_table,
            context_lens=context_lens,
            query_lens=query_lens,
            req_slots=req_slots,
            token_req=token_req,
            positions=positions_flat,
            valid=valid,
            swa_slots=swa_slots,
            win_slots=win_slots,
            topk=topk,
            seq_len=seq_len,
            num_rows=rows,
            index_width_r1_cpu=index_width_r1_cpu,
            index_width_r2_cpu=index_width_r2_cpu,
            candidate_blocks=candidate_blocks,
            candidate_width=candidate_width,
            query_lens_cpu=query_lens_cpu,
            comp_keys_buf=(
                torch.empty(
                    n_tokens * index_topk,
                    int(getattr(self.config, "head_dim", 0)),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if seq_len == 1 and index_topk > 0 and int(getattr(self.config, "head_dim", 0)) > 0
                else None
            ),
            vmask_buf=(
                torch.empty(n_tokens, SWA_WINDOW + index_topk, dtype=torch.bool, device=device)
                if seq_len == 1 and index_topk > 0
                else None
            ),
            sdpa_mask_buf=(
                torch.empty(
                    n_tokens,
                    1,
                    1,
                    1,
                    SWA_WINDOW + index_topk,
                    dtype=torch.bfloat16,
                    device=device,
                )
                if seq_len == 1 and index_topk > 0
                else None
            ),
            pos_i32=pos_i32,
            win_valid=win_valid,
            win_idx=win_idx,
            write_valid=write_valid,
            write_idx=write_idx,
        )

        engram_rows = self._engram_hashes(attn_metadata.v41_ngram_ids)

        if inputs_embeds is not None:
            hidden = inputs_embeds.reshape(n_tokens, self.hidden_size)
        else:
            ids = input_ids.clamp_min(0) if input_ids is not None else None
            hidden = self.embed_input_ids(ids).reshape(n_tokens, self.hidden_size)
        h = expand_to_mhc(hidden, self.hc_mult)
        if collapsed_decode_available(hidden, self.hc_mult):
            pre_mix = hidden
        else:
            pre_mix = torch.zeros(n_tokens, self.hc_mult, 1, dtype=torch.float32, device=device)
            pre_mix[:, 0, :] = 1.0

        # YOCO decoder replay: once the last compressed-KV source layer has
        # written full-length compressed and index-K caches, it and the layers
        # after it only need each request's trailing window for the last-token
        # output and for future SWA cache entries.
        replay = None
        allow_replay = getattr(attn_metadata, "v41_allow_replay", True)
        replay_threshold = max(
            self._decoder_replay_keep, self._decoder_replay_min_tokens
        )
        if (
            self._decoder_replay_enabled
            and allow_replay is not False
            and not is_decode_step(state)
            and query_lens_cpu is not None
            and max(query_lens_cpu[:rows], default=0) > replay_threshold
        ):
            keep = self._decoder_replay_keep
            keep_lens = [min(max(int(q), 0), keep) for q in query_lens_cpu[:rows]]
            compact_seq = max(keep_lens, default=0)
            if compact_seq > 0:
                row_ids = torch.arange(rows, device=device, dtype=torch.long).unsqueeze(1)
                cols = torch.arange(compact_seq, device=device, dtype=torch.long).unsqueeze(0)
                qlen_t = torch.tensor(query_lens_cpu[:rows], device=device, dtype=torch.long).unsqueeze(1)
                keep_t = torch.tensor(keep_lens, device=device, dtype=torch.long).unsqueeze(1)
                valid_cols = cols < keep_t
                src_cols = (qlen_t - keep_t + cols).clamp(0, seq_len - 1)
                src_idx = (row_ids * seq_len + src_cols).reshape(-1)
                compact_pos = (
                    positions.to(torch.int64)
                    .reshape(-1)
                    .index_select(0, src_idx)
                    .reshape(rows, compact_seq)
                )
                compact_valid = (
                    valid_cols
                    & state.valid.index_select(0, src_idx).reshape(rows, compact_seq)
                    & (compact_pos >= 0)
                )
                compact_pos = torch.where(
                    compact_valid,
                    compact_pos,
                    torch.full_like(compact_pos, -1),
                )
                compact_pos_flat = compact_pos.reshape(-1)
                compact_valid_flat = compact_valid.reshape(-1)
                compact_token_req = (
                    torch.arange(rows, device=device, dtype=torch.int32)
                    .unsqueeze(1)
                    .expand(rows, compact_seq)
                    .reshape(-1)
                )
                compact_swa_slots = map_positions_to_slots(
                    state.block_table,
                    compact_token_req,
                    compact_pos_flat,
                    compact_valid_flat,
                )
                row_floors = torch.where(
                    keep_t.squeeze(1) > 0,
                    compact_pos[:, 0].clamp_min(0),
                    torch.zeros(rows, device=device, dtype=torch.long),
                )
                trimmed = qlen_t.squeeze(1) > keep_t.squeeze(1)
                row_floors = torch.where(
                    trimmed, row_floors, torch.zeros_like(row_floors)
                )
                min_positions = (
                    row_floors.unsqueeze(1).expand(rows, compact_seq).reshape(-1)
                )
                compact_win_slots = build_window_slots(
                    state.block_table,
                    compact_token_req,
                    compact_pos_flat,
                    compact_valid_flat,
                    window=SWA_WINDOW,
                    min_positions=min_positions,
                )
                compact_topk = torch.full(
                    (rows * compact_seq, index_topk),
                    -1,
                    dtype=torch.int32,
                    device=device,
                )
                compact_candidates = (
                    torch.full(
                        (rows * compact_seq, state.candidate_width),
                        -1,
                        dtype=torch.int32,
                        device=device,
                    )
                    if state.candidate_blocks is not None
                    else None
                )
                compact_state = V41ForwardState(
                    block_table=state.block_table,
                    context_lens=state.context_lens,
                    query_lens=torch.tensor(
                        keep_lens, device=device, dtype=state.query_lens.dtype
                    ),
                    req_slots=state.req_slots,
                    token_req=compact_token_req,
                    positions=compact_pos_flat,
                    valid=compact_valid_flat,
                    swa_slots=compact_swa_slots,
                    win_slots=compact_win_slots,
                    topk=compact_topk,
                    seq_len=compact_seq,
                    num_rows=rows,
                    index_width_r1_cpu=state.index_width_r1_cpu,
                    index_width_r2_cpu=state.index_width_r2_cpu,
                    candidate_blocks=compact_candidates,
                    candidate_width=state.candidate_width,
                    query_lens_cpu=keep_lens,
                )
                replay = {
                    "src_idx": src_idx,
                    "valid_mask": compact_valid_flat,
                    "state": compact_state,
                    "keep_lens": keep_lens,
                    "compact_seq": compact_seq,
                }

        for layer in self.layers:
            if layer.engram is not None:
                assert engram_rows is not None
                table = self._engram_tables.get(layer.layer_id)
                h = layer.engram(h, engram_rows[layer.engram_slot], table)
            skip_compressor = False
            if replay is not None and layer.layer_id == self.yoco_boundary_layer_id:
                # Populate all compressed/index K slots from the full hidden
                # state, then compact this and later layers to the trailing rows.
                x_full = layer.attn_norm(pre_mix if pre_mix.dim() == 2 else hc_pre(h, pre_mix))
                layer.attn.prepare_yoco_boundary(x_full, state)
                src_idx = replay["src_idx"]
                h = h.index_select(0, src_idx)
                pre_mix = pre_mix.index_select(0, src_idx)
                valid_mask = replay["valid_mask"]
                h = h * valid_mask.to(h.dtype).view(-1, 1, 1)
                pre_mix = pre_mix * valid_mask.float().view(-1, 1, 1)
                state = replay["state"]
                cos_plain = cos_plain.index_select(0, src_idx)
                sin_plain = sin_plain.index_select(0, src_idx)
                cos_comp = cos_comp.index_select(0, src_idx)
                sin_comp = sin_comp.index_select(0, src_idx)
                skip_compressor = True
            h, pre_mix = layer(
                h,
                pre_mix,
                state,
                cos_plain,
                sin_plain,
                cos_comp,
                sin_comp,
                skip_compressor=skip_compressor,
            )

        out = self.norm(pre_mix if pre_mix.dim() == 2 else hc_pre(h, pre_mix))
        if replay is not None:
            # vLLM's logits_positions index into the original padded token
            # layout, so scatter compacted tail outputs back into that layout.
            compact_seq = replay["compact_seq"]
            out_full = torch.zeros(
                rows,
                seq_len,
                self.hidden_size,
                dtype=out.dtype,
                device=device,
            )
            for row, kept in enumerate(replay["keep_lens"]):
                if kept <= 0:
                    continue
                start = int(query_lens_cpu[row]) - kept
                src_start = row * compact_seq
                out_full[row, start : start + kept].copy_(
                    out[src_start : src_start + kept]
                )
            return out_full
        return out.reshape(rows, seq_len, self.hidden_size)



def _n256_moe_enabled() -> bool:
    mode = os.environ.get("VLLM_HPU_DSV41_MOE_N256", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    try:
        return hasattr(
            torch.ops.custom_op,
            "custom_deepseek_v41_expert_n256_moe_prequant_direct_finalize_prefetch_w2_fp8_gaudi2",
        )
    except Exception:
        return False

class HpuDeepseekV41ForCausalLM(nn.Module, SupportsPP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.model = HpuDeepseekV41Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            int(self.config.vocab_size),
            int(self.config.hidden_size),
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(int(self.config.vocab_size))
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self._pending_expert_weights: dict[tuple[int, int, str], dict[str, torch.Tensor]] = {}
        self._loaded_names: set[str] = set()
        ep = get_ep_group()
        install_weight_filter(
            make_v41_skip_filter(
                int(ep.rank_in_group) * (int(self.config.n_routed_experts) // int(ep.world_size)),
                (int(ep.rank_in_group) + 1)
                * (int(self.config.n_routed_experts) // int(ep.world_size)),
            )
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def process_weights_after_loading(self) -> None:
        # Idempotent: vllm-gaudi's loader override may skip this hook, so
        # load_weights() also finalizes after the last checkpoint tensor.
        self.model.finalize()
        self._pending_expert_weights.clear()

    def resolve_kv_cache_aliases(self) -> None:
        self.model.resolve_kv_cache_aliases()

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return []

    def _maybe_finish_fused_scale(self, layer: HpuDeepseekV41DecoderLayer) -> None:
        pending = layer._pending_fused_scales
        if "wq_a" in pending and "wkv" in pending:
            scale = torch.cat([pending["wq_a"], pending["wkv"]], dim=0)
            layer.attn.wqa_wkv.set_block_scale(scale.to(layer.attn.wqa_wkv.weight.device))
            pending.clear()

    def _maybe_finish_shared_scale(self, layer: HpuDeepseekV41DecoderLayer) -> None:
        pending = layer._pending_shared_scales
        if "w1" in pending and "w3" in pending:
            scale = torch.cat([pending["w1"], pending["w3"]], dim=0)
            layer.ffn.shared_gate_up.set_block_scale(
                scale.to(layer.ffn.shared_gate_up.weight.device)
            )
            pending.clear()

    def _maybe_convert_expert(
        self, layer: HpuDeepseekV41DecoderLayer, expert_id: int, which: str
    ) -> None:
        key = (layer.layer_id, expert_id, which)
        pending = self._pending_expert_weights.get(key)
        if not pending or "weight" not in pending or "scale" not in pending:
            return
        device = layer.ffn.w13_weight.device
        packed_cpu = pending["weight"].view(torch.uint8)
        scale_cpu = pending["scale"].view(torch.uint8)
        packed = packed_cpu.to(device)
        scale = scale_cpu.to(device)
        w_fp8, row_scale = fp4_to_fp8(packed, scale)
        layer.ffn.load_expert_weight(expert_id, which, w_fp8, row_scale)
        if _n256_moe_enabled() and hasattr(layer.ffn, "load_expert_weight_mxfp4"):
            layer.ffn.load_expert_weight_mxfp4(expert_id, which, packed_cpu, scale_cpu)
        del self._pending_expert_weights[key]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        embed = self.model.embed_tokens
        head = self.lm_head
        layer_re = re.compile(r"^layers\.(\d+)\.(.+)$")
        expert_re = re.compile(r"^ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
        lazy_hpu = bool(self.model.layers) and _is_lazy_hpu_device(self.model.layers[0].hc_attn_fn.device)
        last_layer_id = None

        for raw_name, tensor in weights:
            name = _norm_hf_name(raw_name)
            if name.startswith(("vision.", "aligner.", "image_", "mtp.")):
                continue
            if "engram.embed." in name:
                continue

            if name == "embed.weight":
                embed.weight_loader(embed.weight, tensor)
                loaded.add(name)
                continue
            if name == "head.weight":
                head.weight_loader(head.weight, tensor)
                loaded.add(name)
                continue
            if name == "norm.weight":
                _copy_param(self.model.norm.weight, tensor)
                loaded.add(name)
                continue

            match = layer_re.match(name)
            if match is None:
                logger.warning_once("HpuDeepseekV41 skipping unknown weight %s", raw_name)
                continue
            layer_id = int(match.group(1))
            if layer_id >= len(self.model.layers):
                continue
            if lazy_hpu and last_layer_id is not None and layer_id != last_layer_id:
                _lazy_hpu_flush()
            last_layer_id = layer_id
            layer = self.model.layers[layer_id]
            suffix = match.group(2)

            expert_match = expert_re.match(suffix)
            if expert_match is not None:
                expert_id = int(expert_match.group(1))
                which = expert_match.group(2)
                kind = expert_match.group(3)
                if expert_id < layer.ffn.ep_start or expert_id >= layer.ffn.ep_start + layer.ffn.n_local_experts:
                    continue
                key = (layer_id, expert_id, which)
                self._pending_expert_weights.setdefault(key, {})[kind] = tensor
                self._maybe_convert_expert(layer, expert_id, which)
                loaded.add(name)
                continue

            if suffix == "attn_norm.weight":
                _copy_param(layer.attn_norm.weight, tensor)
            elif suffix == "ffn_norm.weight":
                _copy_param(layer.ffn_norm.weight, tensor)
            elif suffix == "attn.q_norm.weight":
                _copy_param(layer.attn.q_norm.weight, tensor)
            elif suffix == "attn.kv_norm.weight":
                _copy_param(layer.attn.kv_norm.weight, tensor)
            elif suffix == "attn.attn_sink":
                n_local = layer.attn.n_local_heads
                start = self.tp_rank * n_local
                _copy_param(layer.attn.attn_sink, tensor[start : start + n_local].float())
            elif suffix in ("attn.wq_a.weight", "attn.wkv.weight"):
                rows = layer.attn.q_lora_rank if suffix.endswith("wq_a.weight") else layer.attn.head_dim
                start = 0 if suffix.endswith("wq_a.weight") else layer.attn.q_lora_rank
                _copy_fp8(layer.attn.wqa_wkv.weight[start : start + rows], tensor)
            elif suffix in ("attn.wq_a.scale", "attn.wkv.scale"):
                key = "wq_a" if suffix.endswith("wq_a.scale") else "wkv"
                layer._pending_fused_scales[key] = _e8m0_u8(tensor).to(
                    layer.attn.wqa_wkv.weight.device
                )
                self._maybe_finish_fused_scale(layer)
            elif suffix in ("attn.wq_b.weight", "attn.wq_b.scale"):
                linear = layer.attn.wq_b
                local_rows = linear.out_features
                if suffix.endswith(".weight"):
                    start = self.tp_rank * local_rows
                    _copy_fp8(linear.weight, tensor[start : start + local_rows])
                else:
                    local_blocks = local_rows // 32
                    start_b = self.tp_rank * local_blocks
                    scale = _e8m0_u8(tensor)[start_b : start_b + local_blocks]
                    linear.set_block_scale(scale.to(linear.weight.device))
            elif suffix in ("attn.wo_a.weight", "attn.wo_a.scale"):
                linear = layer.attn.wo_a
                local_rows = linear.out_features
                if suffix.endswith(".weight"):
                    start = self.tp_rank * local_rows
                    _copy_fp8(linear.weight, tensor[start : start + local_rows])
                else:
                    local_blocks = local_rows // 32
                    start_b = self.tp_rank * local_blocks
                    scale = _e8m0_u8(tensor)[start_b : start_b + local_blocks]
                    linear.set_block_scale(scale.to(linear.weight.device))
            elif suffix in ("attn.wo_b.weight", "attn.wo_b.scale"):
                linear = layer.attn.wo_b
                local_cols = linear.in_features
                if suffix.endswith(".weight"):
                    start = self.tp_rank * local_cols
                    _copy_fp8(linear.weight, tensor[:, start : start + local_cols])
                else:
                    local_blocks = local_cols // 32
                    start_b = self.tp_rank * local_blocks
                    scale = _e8m0_u8(tensor)[:, start_b : start_b + local_blocks]
                    linear.set_block_scale(scale.to(linear.weight.device))
            elif suffix == "attn.compressor.wkv.weight":
                assert layer.attn.compressor is not None
                _copy_param(layer.attn.compressor.wkv.weight, tensor)
            elif suffix == "attn.compressor.wgate.weight":
                assert layer.attn.compressor is not None and layer.attn.compressor.wgate is not None
                _copy_param(layer.attn.compressor.wgate.weight, tensor)
            elif suffix == "attn.compressor.norm.weight":
                assert layer.attn.compressor is not None
                _copy_param(layer.attn.compressor.norm.weight, tensor)
            elif suffix in ("attn.indexer.wq_b.weight", "attn.indexer.wq_b.scale"):
                assert layer.attn.indexer is not None
                linear = layer.attn.indexer.wq_b
                if suffix.endswith(".weight"):
                    _copy_fp8(linear.weight, tensor)
                else:
                    linear.set_block_scale(_e8m0_u8(tensor).to(linear.weight.device))
            elif suffix == "attn.indexer.weights_proj.weight":
                assert layer.attn.indexer is not None
                _copy_param(layer.attn.indexer.weights_proj.weight, tensor)
            elif suffix == "attn.indexer.wk.weight":
                assert layer.attn.indexer is not None and layer.attn.indexer.wk is not None
                _copy_param(layer.attn.indexer.wk.weight, tensor)
            elif suffix == "attn.indexer.k_norm.weight":
                assert layer.attn.indexer is not None and layer.attn.indexer.k_norm is not None
                _copy_param(layer.attn.indexer.k_norm.weight, tensor)
            elif suffix == "ffn.gate.weight":
                _copy_param(layer.ffn.gate_weight, tensor)
            elif suffix == "ffn.gate.bias":
                _copy_param(layer.ffn.gate_bias, tensor)
            elif suffix == "ffn.gate.bias_vl":
                _copy_param(layer.ffn.gate_bias_vl, tensor)
            elif suffix in (
                "ffn.shared_experts.w1.weight",
                "ffn.shared_experts.w3.weight",
                "ffn.shared_experts.w1.scale",
                "ffn.shared_experts.w3.scale",
            ):
                linear = layer.ffn.shared_gate_up
                local_i = layer.ffn.shared_i
                is_w1 = ".w1." in suffix
                is_weight = suffix.endswith(".weight")
                offset = 0 if is_w1 else local_i
                if is_weight:
                    start = self.tp_rank * local_i
                    _copy_fp8(linear.weight[offset : offset + local_i], tensor[start : start + local_i])
                else:
                    local_blocks = local_i // 32
                    start_b = self.tp_rank * local_blocks
                    scale = _e8m0_u8(tensor)[start_b : start_b + local_blocks]
                    layer._pending_shared_scales["w1" if is_w1 else "w3"] = scale.to(
                        linear.weight.device
                    )
                    self._maybe_finish_shared_scale(layer)
            elif suffix in ("ffn.shared_experts.w2.weight", "ffn.shared_experts.w2.scale"):
                linear = layer.ffn.shared_down
                local_i = layer.ffn.shared_i
                if suffix.endswith(".weight"):
                    start = self.tp_rank * local_i
                    _copy_fp8(linear.weight, tensor[:, start : start + local_i])
                else:
                    local_blocks = local_i // 32
                    start_b = self.tp_rank * local_blocks
                    scale = _e8m0_u8(tensor)[:, start_b : start_b + local_blocks]
                    linear.set_block_scale(scale.to(linear.weight.device))
            elif suffix in (
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_attn_base",
                "hc_ffn_fn",
                "hc_ffn_scale",
                "hc_ffn_base",
            ):
                _copy_param(getattr(layer, suffix), tensor)
            elif suffix in ("engram.q_weight", "engram.k_weight"):
                assert layer.engram is not None
                attr = "q_weight" if suffix.endswith("q_weight") else "k_weight"
                _copy_param(getattr(layer.engram, attr), tensor)
            elif suffix in ("engram.wkv.weight", "engram.wkv.scale"):
                assert layer.engram is not None
                linear = layer.engram.wkv
                if suffix.endswith(".weight"):
                    _copy_fp8(linear.weight, tensor)
                else:
                    linear.set_block_scale(_e8m0_u8(tensor).to(linear.weight.device))
            else:
                logger.warning_once("HpuDeepseekV41 skipping unknown layer weight %s", raw_name)
                continue
            loaded.add(name)

        self._loaded_names = loaded
        if lazy_hpu:
            _lazy_hpu_flush()
        self.model.finalize()
        self._pending_expert_weights.clear()
        return loaded
