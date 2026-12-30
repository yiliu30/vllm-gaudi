# SPDX-License-Identifier: Apache-2.0
"""HPU DeepSeek-V4.1 attention: SWA, compressed sparse MLA, indexer and candidate filter."""

from __future__ import annotations

import math
import os
import re
from typing import Optional

import torch
import torch.nn as nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backend import AttentionBackend, AttentionImplBase, AttentionMetadataBuilder
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from .compressor import HpuV41Compressor
from .indexer import HpuV41Indexer, _TPC_OPS
from .kvmap import (
    BLOCK_SIZE,
    V41ForwardState,
    is_decode_step,
    map_group_positions_to_slots,
)
from .linear import HpuV41Linear, HpuV41RMSNorm
from .ops import apply_rope_tail, fake_fp4, fake_fp8, tp_all_reduce_fast

SWA_WINDOW = 128

_SWA_FP8_ENV = "VLLM_HPU_DSV41_SWA_FP8"


def _swa_fp8_enabled() -> bool:
    """Store the SWA KV cache in float8_e4m3fn (halves SWA KV memory)."""
    return os.environ.get(_SWA_FP8_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


_TPC_ROPE_MAX_TOKENS = 64
_TPC_PHASE_ATTRS = {True: "_dsv41_tpc_phase_comp", False: "_dsv41_tpc_phase_plain"}


def _ensure_rope_phases(rope) -> None:
    """Register shared [cos32, sin32] phase tables for the TPC RoPE kernels."""
    if _TPC_OPS is None or not isinstance(rope, torch.nn.Module):
        return
    for compressed, attr in _TPC_PHASE_ATTRS.items():
        if getattr(rope, attr, None) is not None:
            continue
        cos = rope.cos_comp if compressed else rope.cos_plain
        sin = rope.sin_comp if compressed else rope.sin_plain
        if cos is None or sin is None:
            continue
        rope.register_buffer(attr, torch.cat((cos, sin), dim=-1).contiguous(), persistent=False)

try:
    from habana_frameworks.torch.hpex.kernels import FusedSDPA as _HpuFusedSDPA
except Exception:  # pragma: no cover - CPU-only environments
    _HpuFusedSDPA = None


def replace_layer_index(prefix: str, layer_id: int) -> str:
    new_prefix, n = re.subn(r"\.layers\.\d+\.", f".layers.{int(layer_id)}.", prefix)
    if n != 1:
        raise ValueError(f"cannot locate layer index in {prefix!r}")
    return new_prefix


class HpuV41MetadataBuilder(AttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, *args, **kwargs):
        raise RuntimeError("HpuV41MetadataBuilder is not used by the HPU runner")


class HpuV41DummyImpl(AttentionImplBase):
    def __init__(self, *args, **kwargs):
        pass


class HpuV41KVBackend(AttentionBackend):
    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "HPU_DSV41_KV"

    @staticmethod
    def get_impl_cls():
        return HpuV41DummyImpl

    @staticmethod
    def get_builder_cls():
        return HpuV41MetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [BLOCK_SIZE]


class HpuV41AttentionCache(nn.Module, AttentionLayerBase):
    def __init__(
        self,
        head_dim: int,
        prefix: str,
        vllm_config,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.kv_cache: Optional[torch.Tensor] = None
        ctx = vllm_config.compilation_config.static_forward_context
        if prefix in ctx:
            raise ValueError(f"Duplicate layer name: {prefix}")
        ctx[prefix] = self

    def bind_kv_cache(self, kv_cache) -> None:
        if isinstance(kv_cache, (tuple, list)):
            self.kv_cache = kv_cache[0]
        else:
            self.kv_cache = kv_cache

    def get_attn_backend(self):
        return HpuV41KVBackend

    def get_kv_cache_config(self, vllm_config):
        spec = MLAAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=self.dtype,
            tokens_per_state=1,
        )
        return FullAttentionManager.layer_config(spec)

    def forward(self):
        return None


def _attend_fast(
    query: torch.Tensor,
    keys: torch.Tensor,
    valid: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Softmax over gathered keys plus a per-head sink logit."""
    scores = torch.matmul(query.float(), keys.float().transpose(1, 2)) * scale
    scores = scores.masked_fill(~valid.unsqueeze(1), -math.inf)
    sink_col = sink.float().view(1, -1, 1).expand(scores.size(0), scores.size(1), 1)
    all_scores = torch.cat((scores, sink_col), dim=-1)
    max_score = all_scores.amax(dim=-1, keepdim=True).clamp_min(-1e30)
    exp_scores = torch.exp(all_scores - max_score)
    denom = exp_scores.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    probs = exp_scores[..., :-1] / denom
    return torch.matmul(probs, keys.float()).to(keys.dtype)


def _attend_fsdpa(
    query: torch.Tensor,
    keys: torch.Tensor,
    valid: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused HPU SDPA for per-query gathered MQA keys, with an explicit sink correction."""
    batch, heads, head_dim = query.shape
    kv_len = keys.size(1)
    if mask is None:
        mask = torch.zeros(
            (batch, 1, 1, 1, kv_len),
            dtype=query.dtype,
            device=query.device,
        )
        mask = mask.masked_fill(
            ~valid.reshape(batch, 1, 1, 1, kv_len), torch.finfo(query.dtype).min
        )
    q5 = query.reshape(batch, 1, heads, 1, head_dim)
    k5 = keys.reshape(batch, 1, 1, kv_len, head_dim)
    out, row_max, inv_sum, _ = torch.ops.hpu.sdpa_recomp_fwd(
        q5,
        k5,
        k5,
        mask,
        0.0,
        scale,
        False,
        True,
        "fp32",
        None,
        "right",
        (-1, -1),
        None,
    )
    lse = row_max.float() - torch.log(inv_sum.float())
    alpha = torch.sigmoid(lse - sink.float().view(1, 1, heads, 1, 1)).to(out.dtype)
    return (out * alpha).reshape(batch, heads, head_dim)


@torch.compiler.disable
def _attend_prefill(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    comp_cache: Optional[torch.Tensor],
    state: V41ForwardState,
    compressed: bool,
    sink: torch.Tensor,
    scale: float,
    use_fsdpa: bool,
    tile_q: int,
) -> torch.Tensor:
    out = torch.zeros_like(q)
    seq_len = state.seq_len
    rows = state.num_rows

    for row in range(rows):
        if state.query_lens_cpu is not None:
            row_tokens = min(int(state.query_lens_cpu[row]), seq_len)
        else:
            row_tokens = seq_len
        if row_tokens <= 0:
            continue
        row_base = row * seq_len
        for start in range(0, row_tokens, tile_q):
            stop = min(start + tile_q, seq_len)
            gstart = row_base + start
            gstop = row_base + stop
            q_t = q[gstart:gstop]
            swa_slots_t = state.win_slots[gstart:gstop]
            swa_valid = swa_slots_t >= 0
            swa_idx = swa_slots_t.clamp_min(0)
            swa_keys = torch.index_select(swa_cache, 0, swa_idx.reshape(-1)).reshape(
                *swa_idx.shape, swa_cache.shape[-1]
            )
            if swa_keys.dtype != torch.bfloat16:
                swa_keys = swa_keys.to(torch.bfloat16)
            if compressed:
                cslot = state.topk[gstart:gstop]
                cvalid = cslot >= 0
                comp_keys = comp_cache[cslot.clamp_min(0).long()]
                keys = torch.cat((swa_keys, comp_keys), dim=1)
                vmask = torch.cat((swa_valid, cvalid), dim=1)
            else:
                keys = swa_keys
                vmask = swa_valid
            if use_fsdpa:
                out[gstart:gstop] = _attend_fsdpa(q_t, keys, vmask, sink, scale)
            else:
                out[gstart:gstop] = _attend_fast(q_t, keys, vmask, sink, scale)
    return out


class HpuDeepseekV41Attention(nn.Module, AttentionLayerBase):
    def __init__(
        self,
        vllm_config,
        prefix: str,
        rope,
        *,
        aux_state_dim: Optional[dict] = None,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.vllm_config = vllm_config
        self.config = config
        self.prefix = prefix
        self.layer_id = int(extract_layer_index(prefix))
        self.rope = rope
        _ensure_rope_phases(self.rope)

        tp_size = get_tensor_model_parallel_world_size()
        self.tp_size = tp_size
        self.tp_rank = get_tensor_model_parallel_rank()
        self.hidden_size = int(config.hidden_size)
        self.n_heads = int(config.num_attention_heads)
        if self.n_heads % tp_size != 0:
            raise ValueError(f"num_attention_heads={self.n_heads} not divisible by TP={tp_size}")
        self.n_local_heads = self.n_heads // tp_size
        self.head_dim = int(config.head_dim)
        self.q_lora_rank = int(config.q_lora_rank)
        self.o_lora_rank = int(config.o_lora_rank)
        self.n_groups = int(config.o_groups)
        if self.n_groups % tp_size != 0:
            raise ValueError(f"o_groups={self.n_groups} not divisible by TP={tp_size}")
        self.n_local_groups = self.n_groups // tp_size
        self.heads_per_group = self.n_heads // self.n_groups
        self.group_dim = self.heads_per_group * self.head_dim
        self.window_size = int(config.sliding_window)
        self.eps = float(config.rms_norm_eps)
        self.scale = self.head_dim**-0.5

        ratios = list(getattr(config, "compress_ratios", []) or [])
        self.compress_ratio = int(ratios[self.layer_id]) if self.layer_id < len(ratios) else 0
        if self.compress_ratio not in (0, 1, 2):
            raise ValueError(f"layer {self.layer_id}: unsupported compress_ratio={self.compress_ratio}")
        self.kv_source_layers = tuple(int(i) for i in getattr(config, "kv_source_layer_ids", []) or ())
        self.index_source_layers = tuple(int(i) for i in getattr(config, "index_source_layer_ids", []) or ())
        self.is_kv_source = self.layer_id in self.kv_source_layers
        self.is_index_source = self.layer_id in self.index_source_layers
        self.candidate_source = int(getattr(config, "candidate_source_layer_id", -1))
        self.kv_source_layer_id = (
            max(s for s in self.kv_source_layers if s <= self.layer_id) if self.compress_ratio > 0 else None
        )
        self.index_source_layer_id = (
            max(s for s in self.index_source_layers if s <= self.layer_id) if self.compress_ratio > 0 else None
        )

        self.wqa_wkv = HpuV41Linear(
            self.hidden_size, self.q_lora_rank + self.head_dim, quantized=True
        )
        self.q_norm = HpuV41RMSNorm(self.q_lora_rank, self.eps)
        self.kv_norm = HpuV41RMSNorm(self.head_dim, self.eps)
        self.wq_b = HpuV41Linear(
            self.q_lora_rank, self.n_local_heads * self.head_dim, quantized=True
        )
        self.wo_a = HpuV41Linear(self.group_dim, self.n_local_groups * self.o_lora_rank, quantized=True)
        self.wo_b = HpuV41Linear(
            self.n_local_groups * self.o_lora_rank, self.hidden_size, quantized=True
        )
        self.attn_sink = nn.Parameter(
            torch.full((self.n_local_heads,), -float("inf"), dtype=torch.float32),
            requires_grad=False,
        )
        object.__setattr__(
            self,
            "_fsdpa",
            _HpuFusedSDPA is not None,
        )

        ctx = vllm_config.compilation_config.static_forward_context
        if prefix in ctx:
            raise ValueError(f"Duplicate layer name: {prefix}")
        ctx[prefix] = self
        self._static_forward_context = ctx
        self.kv_cache: Optional[torch.Tensor] = None

        swa_cache_dtype = torch.float8_e4m3fn if _swa_fp8_enabled() else torch.bfloat16
        self.swa_cache_layer = HpuV41AttentionCache(
            self.head_dim, f"{prefix}.swa_cache", vllm_config, dtype=swa_cache_dtype
        )

        self.compressor = None
        if self.is_kv_source:
            if self.compress_ratio == 0:
                raise ValueError(f"layer {self.layer_id}: compress_ratio 0 cannot be a KV source")
            self.compressor = HpuV41Compressor(
                vllm_config,
                compress_ratio=self.compress_ratio,
                hidden_size=self.hidden_size,
                head_dim=self.head_dim,
            )

        if self.compress_ratio > 0:
            assert self.kv_source_layer_id is not None
            self.compressed_cache_prefix = replace_layer_index(prefix, self.kv_source_layer_id)
            if not self.is_kv_source and self.compressed_cache_prefix not in ctx:
                raise NotImplementedError(
                    f"compressed cache source {self.compressed_cache_prefix} missing on this rank"
                )
            if self.is_kv_source:
                self._compressed_source_module = None
            else:
                object.__setattr__(
                    self, "_compressed_source_module", ctx[self.compressed_cache_prefix]
                )
        else:
            self.compressed_cache_prefix = None
            self._compressed_source_module = None

        self.indexer = None
        self.indexer_k_cache = None
        if self.is_index_source:
            if self.is_kv_source:
                self.indexer_k_cache = HpuV41AttentionCache(
                    int(config.index_head_dim), f"{prefix}.indexer.k_cache", vllm_config
                )
                owns_k = True
            else:
                assert self.kv_source_layer_id is not None
                k_cache_prefix = f"{replace_layer_index(prefix, self.kv_source_layer_id)}.indexer.k_cache"
                self.indexer_k_cache = ctx.get(k_cache_prefix)
                if self.indexer_k_cache is None:
                    raise NotImplementedError(f"index K cache source {k_cache_prefix} missing on this rank")
                owns_k = False
            self.indexer = HpuV41Indexer(
                config,
                compress_ratio=self.compress_ratio,
                hidden_size=self.hidden_size,
                q_lora_rank=self.q_lora_rank,
                owns_k=owns_k,
                candidate_source=self.candidate_source,
                layer_id=self.layer_id,
            )

    def bind_kv_cache(self, kv_cache) -> None:
        if self.is_kv_source:
            self.kv_cache = kv_cache[0] if isinstance(kv_cache, (tuple, list)) else kv_cache
        else:
            self.kv_cache = None

    def resolve_kv_cache_aliases(self) -> None:
        if self.compress_ratio > 0:
            if self.kv_cache is None:
                source = self._compressed_source_module
                assert source is not None and source.kv_cache is not None
                self.kv_cache = source.kv_cache
        elif self.swa_cache_layer.kv_cache is not None:
            self.kv_cache = self.swa_cache_layer.kv_cache

    def get_attn_backend(self):
        return HpuV41KVBackend

    def get_kv_cache_config(self, vllm_config):
        if not self.is_kv_source:
            return None
        spec = MLAAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=torch.bfloat16,
            tokens_per_state=1,
        )
        return FullAttentionManager.layer_config(spec)

    def finalize(self) -> None:
        self.wqa_wkv.finalize()
        self.q_norm.process_weights_after_loading()
        self.kv_norm.process_weights_after_loading()
        self.wq_b.finalize()
        self.wo_a.finalize()
        self.wo_b.finalize()
        if self.compressor is not None:
            self.compressor.finalize()
        if self.indexer is not None:
            self.indexer.finalize()

    def _source_compressed_cache(self) -> torch.Tensor:
        assert self.kv_cache is not None
        return self.kv_cache

    def _populate_compressed_cache(self, x: torch.Tensor, state: V41ForwardState) -> None:
        if self.compressor is None:
            return
        latent, group_idx, group_req, group_valid = self.compressor.pool(x, state)
        if latent.numel() == 0:
            return
        rope_pos = group_idx * self.compress_ratio
        gcos, gsin = self.rope.cos_sin(rope_pos, compressed=True)
        states_per_block = BLOCK_SIZE // self.compress_ratio
        comp_slots = map_group_positions_to_slots(
            state.block_table,
            group_req,
            group_idx,
            states_per_block=states_per_block,
            valid=group_valid,
        )
        write_valid = group_valid & (comp_slots >= 0)
        latent_rope = apply_rope_tail(latent, gcos, gsin)
        latent_q = fake_fp4(latent_rope, 16, e4m3_scale=True)
        comp_pad_slot = self.kv_cache.shape[0] - BLOCK_SIZE
        safe_comp_slots = torch.where(
            write_valid, comp_slots, torch.full_like(comp_slots, comp_pad_slot)
        )
        self.kv_cache.index_copy_(0, safe_comp_slots, latent_q)
        if self.indexer is not None and self.indexer.owns_k and self.indexer_k_cache is not None:
            self.indexer.produce_k(
                latent,
                group_idx,
                comp_slots,
                write_valid,
                gcos,
                gsin,
                self.indexer_k_cache.kv_cache,
            )

    def prepare_yoco_boundary(self, x: torch.Tensor, state: V41ForwardState) -> None:
        """Populate full-length compressed and index-K caches at the YOCO boundary."""
        self._populate_compressed_cache(x, state)

    def forward(
        self,
        x: torch.Tensor,
        state: V41ForwardState,
        cos_plain: torch.Tensor,
        sin_plain: torch.Tensor,
        cos_comp: torch.Tensor,
        sin_comp: torch.Tensor,
        *,
        skip_compressor: bool = False,
    ) -> torch.Tensor:
        n_tokens = x.shape[0]
        compressed = self.compress_ratio > 0
        layer_cos = cos_comp if compressed else cos_plain
        layer_sin = sin_comp if compressed else sin_plain

        qkv_a = self.wqa_wkv(x)
        qr_raw, kv_raw = qkv_a.split([self.q_lora_rank, self.head_dim], dim=-1)
        tpc_phase = None
        if (
            _TPC_OPS is not None
            and x.device.type == "hpu"
            and x.dtype == torch.bfloat16
            and 0 < n_tokens <= _TPC_ROPE_MAX_TOKENS
            and self.q_lora_rank == 1280
            and self.head_dim == 512
            and self.q_norm.weight.dtype == torch.bfloat16
            and self.kv_norm.weight.dtype == torch.bfloat16
        ):
            phase = getattr(self.rope, _TPC_PHASE_ATTRS[compressed], None)
            if phase is not None and phase.dtype == torch.float32 and phase.shape[-1] == 64:
                tpc_phase = phase
        if tpc_phase is not None:
            pos_i32 = state.pos_i32
            if pos_i32 is None:
                pos_i32 = (
                    state.positions.clamp(0, tpc_phase.shape[0] - 1).to(torch.int32).contiguous()
                )
            qr = _TPC_OPS["custom_deepseek_v41_attention_norm_bf16_gaudi2"](
                qr_raw.contiguous(), self.q_norm.weight, self.eps
            )
            kv_swa = _TPC_OPS["custom_deepseek_v41_kv_norm_rope_bf16_gaudi2"](
                kv_raw.contiguous(), self.kv_norm.weight, pos_i32, tpc_phase, self.eps
            )
            kv_swa = _TPC_OPS["custom_deepseek_v41_quant_roundtrip_bf16_gaudi2"](
                kv_swa.contiguous()
            )
        else:
            qr = self.q_norm(qr_raw)
            kv = self.kv_norm(kv_raw)
            kv_swa = apply_rope_tail(kv, layer_cos, layer_sin)
            kv_swa = fake_fp8(kv_swa)

        q = self.wq_b(qr).view(n_tokens, self.n_local_heads, self.head_dim)
        if tpc_phase is not None:
            q = _TPC_OPS["custom_deepseek_v41_rope_bf16_gaudi2"](
                q.contiguous(), pos_i32, tpc_phase
            )
        else:
            q = apply_rope_tail(q, layer_cos, layer_sin)
        swa_cache = self.swa_cache_layer.kv_cache
        assert swa_cache is not None
        write_valid = state.write_valid
        write_idx = state.write_idx
        if write_valid is None:
            write_valid = state.valid & (state.swa_slots >= 0)
        if write_idx is None:
            pad_slot = swa_cache.shape[0] - BLOCK_SIZE
            write_idx = torch.where(
                write_valid, state.swa_slots, torch.full_like(state.swa_slots, pad_slot)
            )
        if swa_cache.dtype != kv_swa.dtype:
            kv_swa = kv_swa.to(swa_cache.dtype)
        swa_cache.index_copy_(0, write_idx, kv_swa)

        if self.compressor is not None and not skip_compressor:
            self._populate_compressed_cache(x, state)

        if compressed:
            if self.indexer is not None:
                assert self.indexer_k_cache is not None
                visible = ((state.positions + 1) // self.compress_ratio).clamp_min(0)
                self.indexer.compute_topk(
                    x,
                    qr,
                    state.positions,
                    layer_cos,
                    layer_sin,
                    visible,
                    state,
                    self.indexer_k_cache.kv_cache,
                )

        comp_cache = self._source_compressed_cache() if compressed else None
        if is_decode_step(state):
            q_t = q
            swa_valid = state.win_valid
            swa_idx = state.win_idx
            if swa_valid is None or swa_idx is None:
                swa_slots_t = state.win_slots
                swa_valid = swa_slots_t >= 0
                swa_idx = swa_slots_t.clamp_min(0)
            swa_keys = torch.index_select(swa_cache, 0, swa_idx.reshape(-1)).reshape(
                *swa_idx.shape, swa_cache.shape[-1]
            )
            if swa_keys.dtype != torch.bfloat16:
                swa_keys = swa_keys.to(torch.bfloat16)
            if compressed:
                cslot = state.topk
                comp_keys = None
                buf = state.comp_keys_buf
                vmask_buf = state.vmask_buf
                mask_buf = state.sdpa_mask_buf
                sdpa_mask = None
                vmask = None
                cvalid = None
                if (
                    buf is not None
                    and buf.dtype == torch.bfloat16
                    and comp_cache.dtype == torch.bfloat16
                ):
                    # Layers between two indexer layers share the compressed KV
                    # source and the same top-k slots, so the gathered keys are
                    # identical: gather once at the indexer layer, reuse after.
                    if self.indexer is not None:
                        buf.copy_(
                            torch.index_select(
                                comp_cache,
                                0,
                                cslot.clamp_min(0).long().reshape(-1),
                            )
                        )
                    comp_keys = buf.view(cslot.shape[0], cslot.shape[1], comp_cache.shape[-1])
                if comp_keys is None:
                    comp_keys = comp_cache[cslot.clamp_min(0).long()]
                keys = torch.cat((swa_keys, comp_keys), dim=1)
                if vmask_buf is not None and mask_buf is not None:
                    # The validity mask (and its bf16 SDPA form) is shared by all
                    # compressed layers of a block; rebuild it at the indexer layer.
                    if self.indexer is not None:
                        cvalid = cslot >= 0
                        vmask_buf[:, :SWA_WINDOW].copy_(swa_valid)
                        vmask_buf[:, SWA_WINDOW:].copy_(cvalid)
                        mask_buf.copy_(
                            torch.zeros(
                                (n_tokens, 1, 1, 1, vmask_buf.shape[1]),
                                dtype=q_t.dtype,
                                device=q_t.device,
                            ).masked_fill(
                                ~vmask_buf.view(n_tokens, 1, 1, 1, vmask_buf.shape[1]),
                                torch.finfo(q_t.dtype).min,
                            )
                        )
                    vmask = vmask_buf
                    sdpa_mask = mask_buf
                if vmask is None:
                    vmask = torch.cat((swa_valid, cslot >= 0), dim=1)
            else:
                keys = swa_keys
                vmask = swa_valid
                sdpa_mask = None
            if self._fsdpa:
                o = _attend_fsdpa(q_t, keys, vmask, self.attn_sink, self.scale, sdpa_mask)
            else:
                o = _attend_fast(q_t, keys, vmask, self.attn_sink, self.scale)
        else:
            tile_q = 1024 if not compressed else 512
            o = _attend_prefill(
                q,
                swa_cache,
                comp_cache,
                state,
                compressed,
                self.attn_sink,
                self.scale,
                self._fsdpa,
                tile_q,
            )
        if tpc_phase is not None:
            o = _TPC_OPS["custom_deepseek_v41_rope_inverse_bf16_gaudi2"](
                o.contiguous(), pos_i32, tpc_phase
            )
        else:
            o = apply_rope_tail(o, layer_cos, layer_sin, inverse=True)
        if self.n_local_groups == 1:
            z = self.wo_a(o.reshape(n_tokens, self.group_dim))
        else:
            o_g = o.reshape(n_tokens, self.n_local_groups, self.group_dim)
            z = self.wo_a.forward_grouped(o_g)
        out = self.wo_b(z)
        if self.tp_size > 1:
            out = tp_all_reduce_fast(out, self.tp_size)
        return out
