# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 sparse indexer for HPU (torch reference path)."""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)

from .kvmap import V41ForwardState, is_decode_step
from .linear import HpuV41Linear, HpuV41RMSNorm
from .ops import apply_rope_tail, fake_fp4

_FP32_INDEXER_MAX_WIDTH = int(os.environ.get("VLLM_HPU_DSV41_INDEXER_FP32_WIDTH", "8192"))
_INDEXER_FUSED = os.environ.get("VLLM_HPU_DSV41_INDEXER_FUSED", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_INDEXER_FUSED2 = os.environ.get("VLLM_HPU_DSV41_INDEXER_FUSED2", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_INDEXER_REDUCE2 = os.environ.get("VLLM_HPU_DSV41_INDEXER_REDUCE2", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

_TPC_OP_LIBRARY_ENV = "VLLM_HPU_DSV41_TPC_ATTN_LIBRARY"
_TPC_ENABLE_ENV = "VLLM_HPU_DSV41_TPC_ATTN"
_DEFAULT_TPC_OP_LIBRARY = "/work/build_tpc/hpu_dsv41_attn_pt2.so"
_TPC_KERNEL_DB_NAME = "libdeepseek_v4_gaudi2_kernels.so"
_TPC_DECODE_TOPK_THRESHOLD_OP = "custom_deepseek_v41_decode_topk_threshold_gaudi2"
_TPC_DECODE_TOPK_EMIT_OP = "custom_deepseek_v41_decode_topk_emit_gaudi2"
_TPC_DECODE_TOPK_THRESHOLD2_OP = "custom_deepseek_v41_decode_topk_threshold2_gaudi2"
_TPC_DECODE_TOPK_EMIT2_OP = "custom_deepseek_v41_decode_topk_emit2_gaudi2"
_TPC_DECODE_INDEX_GATHER_F32_OP = "custom_deepseek_v41_decode_index_gather_f32_gaudi2"
_TPC_DECODE_INDEX_GATHER_BF16_OP = "custom_deepseek_v41_decode_index_gather_bf16_gaudi2"
_TPC_DECODE_INDEX_REDUCE_F32_OP = "custom_deepseek_v41_decode_index_reduce_f32_gaudi2"
_TPC_DECODE_INDEX_REDUCE_BF16_OP = "custom_deepseek_v41_decode_index_reduce_bf16_gaudi2"
_TPC_REQUIRED_OPS = (
    "custom_deepseek_v41_attention_norm_bf16_gaudi2",
    "custom_deepseek_v41_kv_norm_rope_bf16_gaudi2",
    "custom_deepseek_v41_quant_roundtrip_bf16_gaudi2",
    "custom_deepseek_v41_rope_bf16_gaudi2",
    "custom_deepseek_v41_rope_inverse_bf16_gaudi2",
    "custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2",
)


def _load_tpc_ops() -> Optional[dict]:
    """Load the compiled DeepSeek-V4.1 attention/indexer TPC ops when available."""
    if os.environ.get(_TPC_ENABLE_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    library = os.environ.get(_TPC_OP_LIBRARY_ENV, _DEFAULT_TPC_OP_LIBRARY)
    if not library or not os.path.isfile(library):
        return None
    # GC_KERNEL_PATH replaces Habana's default kernel DB; without our DB the
    # TPC nodes cannot be instantiated, so keep the torch fallback instead.
    if _TPC_KERNEL_DB_NAME not in os.environ.get("GC_KERNEL_PATH", ""):
        return None
    try:
        import habana_frameworks.torch  # noqa: F401  (registers the HPU backend)
        if not torch.hpu.is_available():
            return None
        torch.ops.load_library(library)
        namespace = torch.ops.custom_op
    except Exception:
        return None
    resolved = {}
    for name in _TPC_REQUIRED_OPS:
        operation = getattr(namespace, name, None)
        if not callable(operation):
            return None
        resolved[name] = operation
    for name in (
        _TPC_DECODE_TOPK_THRESHOLD_OP,
        _TPC_DECODE_TOPK_EMIT_OP,
        _TPC_DECODE_TOPK_THRESHOLD2_OP,
        _TPC_DECODE_TOPK_EMIT2_OP,
        _TPC_DECODE_INDEX_GATHER_F32_OP,
        _TPC_DECODE_INDEX_GATHER_BF16_OP,
        _TPC_DECODE_INDEX_REDUCE_F32_OP,
        _TPC_DECODE_INDEX_REDUCE_BF16_OP,
    ):
        operation = getattr(namespace, name, None)
        if callable(operation):
            resolved[name] = operation
    return resolved


_TPC_OPS = _load_tpc_ops()


def _tpc_fp4_roundtrip_g32(x: torch.Tensor) -> Optional[torch.Tensor]:
    """Bit-exact FP4 group-32 roundtrip through the fused TPC kernel."""
    if _TPC_OPS is None or x.device.type != "hpu" or x.dtype != torch.bfloat16:
        return None
    if x.ndim < 2 or x.shape[-1] % 32 != 0:
        return None
    flat = x.reshape(-1, x.shape[-1])
    if flat.shape[0] < 1 or flat.shape[0] > 16384 or flat.shape[1] > 16384:
        return None
    op = _TPC_OPS["custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2"]
    return op(flat.contiguous()).reshape(x.shape)


def _assign_tp_tiles(
    row_tiles: list[tuple[int, int, list[int]]], tp_rank: int, tp_size: int
) -> list[tuple[int, int, list[int]]]:
    """Round-robin prefill query tiles over TP ranks, preserving tile order."""
    if tp_size <= 1:
        return row_tiles
    assigned_tiles: list[tuple[int, int, list[int]]] = []
    tile_offset = 0
    for row, row_tokens, starts in row_tiles:
        assigned = [
            start
            for idx, start in enumerate(starts)
            if (tile_offset + idx) % tp_size == tp_rank
        ]
        tile_offset += len(starts)
        if assigned:
            assigned_tiles.append((row, row_tokens, assigned))
    return assigned_tiles


class HpuV41Indexer(nn.Module):
    def __init__(
        self,
        config,
        *,
        compress_ratio: int,
        hidden_size: int,
        q_lora_rank: int,
        owns_k: bool,
        candidate_source: int,
        layer_id: int,
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.compress_ratio = int(compress_ratio)
        self.n_head = int(config.index_n_heads)
        self.head_dim = int(config.index_head_dim)
        self.rope_dim = int(config.qk_rope_head_dim)
        self.topk_tokens = int(config.index_topk)
        self.eps = float(config.rms_norm_eps)
        self.owns_k = bool(owns_k)
        self.is_candidate_source = self.layer_id == int(candidate_source)
        self.uses_candidates = int(candidate_source) >= 0 and self.layer_id > int(candidate_source)
        self.candidate_topk_blocks = int(getattr(config, "candidate_topk_blocks", 0))
        self.candidate_block_size = int(getattr(config, "candidate_block_size", 0))
        self.states_per_block = 128 // self.compress_ratio
        self.weights_scale = self.head_dim**-0.5 * self.n_head**-0.5

        self.wq_b = HpuV41Linear(q_lora_rank, self.n_head * self.head_dim, quantized=True)
        self.weights_proj = HpuV41Linear(hidden_size, self.n_head, quantized=False)
        if self.owns_k:
            self.wk = HpuV41Linear(int(config.head_dim), self.head_dim, quantized=False)
            self.k_norm = HpuV41RMSNorm(self.head_dim, self.eps)
        else:
            self.wk = None
            self.k_norm = None

    def finalize(self) -> None:
        self.wq_b.finalize()
        self.weights_proj.finalize()
        if self.wk is not None:
            self.wk.finalize()
            self.k_norm.process_weights_after_loading()

    def produce_k(
        self,
        latent: torch.Tensor,
        group_indices: torch.Tensor,
        comp_slots: torch.Tensor,
        valid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
    ) -> None:
        if not self.owns_k or latent.numel() == 0:
            return
        k = self.wk(latent)
        k = self.k_norm(k)
        k = apply_rope_tail(k, cos, sin)
        k_fp4 = _tpc_fp4_roundtrip_g32(k)
        k = fake_fp4(k, 32, e4m3_scale=False) if k_fp4 is None else k_fp4
        write_valid = valid & (comp_slots >= 0)
        pad_slot = k_cache.shape[0] - 128
        safe_slots = torch.where(
            write_valid, comp_slots, torch.full_like(comp_slots, pad_slot)
        )
        k_cache.index_copy_(0, safe_slots, k)

    def _fill_short_topk(self, state: V41ForwardState, visible: torch.Tensor) -> None:
        device = visible.device
        cols = torch.arange(self.topk_tokens, device=device, dtype=torch.int32)
        fill = torch.where(cols.unsqueeze(0) < visible.unsqueeze(1), cols.unsqueeze(0), -1)
        n_positions = self.topk_tokens
        pos = torch.arange(n_positions, device=device, dtype=torch.int64)
        blk_idx = pos // self.states_per_block
        local = pos % self.states_per_block
        max_blocks = state.block_table.shape[1]
        seq_len = state.seq_len
        for row in range(state.num_rows):
            block_row = state.block_table[row]
            blk = block_row[blk_idx.clamp_max(max_blocks - 1)]
            valid_pos = (blk > 0) & (blk_idx < max_blocks)
            slot_table = torch.where(
                valid_pos,
                blk.long() * 128 + local,
                torch.full_like(local, -1),
            ).to(torch.int32)
            row_base = row * seq_len
            row_stop = min(row_base + seq_len, fill.size(0))
            if row_base >= row_stop:
                continue
            row_fill = fill[row_base:row_stop]
            safe_fill = row_fill.clamp(0, n_positions - 1).long()
            slots = slot_table.index_select(0, safe_fill.reshape(-1)).reshape_as(row_fill)
            slots = torch.where(row_fill >= 0, slots, torch.full_like(slots, -1))
            state.topk[row_base:row_stop].copy_(slots)

    def _best_logical_indices(
        self,
        scores: torch.Tensor,
        vis: torch.Tensor,
        candidate_blocks: Optional[torch.Tensor],
        candidate_block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return ``(logical_indices, selected_scores, top)`` ordered by index."""
        width = scores.size(1)
        if candidate_blocks is None or candidate_blocks.size(1) == 0 or candidate_block_size <= 0:
            top = min(self.topk_tokens, width)
            _, idx = scores.topk(top, dim=-1)
            idx = idx.sort(dim=-1).values
            return idx, scores.gather(1, idx), top

        block_size = int(candidate_block_size)
        offsets = torch.arange(block_size, device=scores.device, dtype=candidate_blocks.dtype)
        logical = (candidate_blocks.unsqueeze(-1) * block_size + offsets).flatten(1)
        block_valid = (candidate_blocks >= 0).unsqueeze(-1).expand(-1, -1, block_size).flatten(1)
        safe_i32 = logical.clamp(0, width - 1).to(torch.int32)
        safe = safe_i32.long()
        compact_scores = scores.gather(1, safe)
        compact_valid = block_valid & (logical < width) & (safe_i32 < vis.unsqueeze(1))
        compact_scores = compact_scores.masked_fill(~compact_valid, -math.inf)

        top = min(self.topk_tokens, compact_scores.size(1))
        _, compact_idx = compact_scores.topk(top, dim=-1)
        compact_idx = compact_idx.sort(dim=-1).values
        selected_scores = compact_scores.gather(1, compact_idx)
        logical_idx = safe_i32.gather(1, compact_idx)
        order = logical_idx.to(torch.int64).argsort(dim=-1)
        return logical_idx.gather(1, order).long(), selected_scores.gather(1, order), top

    def compute_topk(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        visible: torch.Tensor,
        state: V41ForwardState,
        k_cache: torch.Tensor,
    ) -> None:
        n_tokens = x.shape[0]
        if n_tokens == 0:
            return
        if self.compress_ratio == 2:
            width = state.index_width_r2_cpu
        else:
            width = state.index_width_r1_cpu
        if width == 0:
            self._fill_short_topk(state, visible)
            return
        if is_decode_step(state):
            self._compute_topk_impl(
                x,
                qr,
                positions,
                cos,
                sin,
                visible,
                state,
                k_cache,
                width,
                tile_q=16,
                key_chunk=16384,
            )
            return
        self._compute_topk_tiled(
            x,
            qr,
            positions,
            cos,
            sin,
            visible,
            state,
            k_cache,
            width,
            tile_q=256,
            key_chunk=4096,
        )

    @torch.compiler.disable
    def _compute_topk_tiled(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        visible: torch.Tensor,
        state: V41ForwardState,
        k_cache: torch.Tensor,
        width: int,
        *,
        tile_q: int,
        key_chunk: int,
    ) -> None:
        n_tokens = x.shape[0]
        q = self.wq_b(qr).view(n_tokens, self.n_head, self.head_dim)
        q = apply_rope_tail(q, cos, sin)
        q_fp4 = _tpc_fp4_roundtrip_g32(q)
        q = fake_fp4(q, 32, e4m3_scale=False) if q_fp4 is None else q_fp4
        weights = self.weights_proj(x).float() * self.weights_scale

        device = x.device
        block_table = state.block_table
        max_blocks = block_table.shape[1]
        bypass_candidates = width <= self.candidate_topk_blocks * self.candidate_block_size
        use_fp32 = width <= _FP32_INDEXER_MAX_WIDTH
        j_all = torch.arange(width, device=device, dtype=torch.int64)
        blk_idx = j_all // self.states_per_block
        local = j_all % self.states_per_block
        rows = state.num_rows
        seq_len = state.seq_len
        tp_size = get_tensor_model_parallel_world_size() if x.device.type == "hpu" else 1
        tp_rank = get_tensor_model_parallel_rank() if tp_size > 1 else 0
        use_sp = tp_size > 1

        row_tiles: list[tuple[int, int, list[int]]] = []
        for row in range(rows):
            if state.query_lens_cpu is not None:
                row_tokens = min(int(state.query_lens_cpu[row]), seq_len)
            else:
                row_tokens = min(int(state.query_lens[row]), seq_len)
            if row_tokens <= 0:
                continue
            starts = list(range(0, row_tokens, tile_q))
            row_tiles.append((row, row_tokens, starts))
        if use_sp:
            row_tiles = _assign_tp_tiles(row_tiles, tp_rank, tp_size)

        for row, row_tokens, starts in row_tiles:
            blk = block_table[row, blk_idx.clamp_max(max_blocks - 1)]
            valid_k = (blk > 0) & (blk_idx < max_blocks)
            slot_row = torch.where(
                valid_k,
                blk.long() * 128 + local,
                torch.full_like(local, -1),
            ).to(torch.int32)
            k_row = k_cache[slot_row.clamp_min(0).long()]
            if use_fp32:
                k_row = k_row.float()
            row_base = row * seq_len

            for tstart in starts:
                tstop = min(tstart + tile_q, seq_len)
                global_start = row_base + tstart
                global_stop = row_base + tstop
                t = tstop - tstart
                vis = visible[global_start:global_stop]
                scores = torch.full((t, width), -math.inf, dtype=torch.float32, device=device)
                q_tile = q[global_start:global_stop]
                q_flat = (q_tile.float() if use_fp32 else q_tile).reshape(
                    t * self.n_head, self.head_dim
                )
                w_tile = weights[global_start:global_stop].unsqueeze(-1)

                for k0 in range(0, width, key_chunk):
                    k1 = min(k0 + key_chunk, width)
                    kf = k_row[k0:k1].transpose(0, 1)
                    part = torch.matmul(q_flat, kf).view(t, self.n_head, k1 - k0)
                    part = torch.relu(part).float()
                    part.mul_(w_tile)
                    part = part.sum(dim=1)
                    valid_col = (
                        (j_all[k0:k1].unsqueeze(0) < vis.unsqueeze(1))
                        & valid_k[k0:k1].unsqueeze(0)
                    )
                    scores[:, k0:k1] = part.masked_fill(~valid_col, -math.inf)

                if self.is_candidate_source and not bypass_candidates and self.candidate_block_size > 0:
                    cbs = self.candidate_block_size
                    padded = F.pad(scores, (0, (-width) % cbs), value=-math.inf)
                    best = padded.unflatten(-1, (-1, cbs)).amax(-1)
                    count = best.size(-1)
                    last = torch.div(vis - 1, cbs, rounding_mode="floor").unsqueeze(-1)
                    best = best.masked_fill(
                        torch.arange(count, device=device).unsqueeze(0) == last, math.inf
                    )
                    top_n = state.candidate_width
                    top = best.topk(top_n, dim=-1)
                    cand = torch.where(top.values > -math.inf, top.indices, -1).to(torch.int32)
                    state.candidate_blocks[global_start:global_stop, :top_n].copy_(cand)

                cand_blocks = None
                if (
                    self.uses_candidates
                    and state.candidate_blocks is not None
                    and not bypass_candidates
                    and state.candidate_width > 0
                    and self.candidate_block_size > 0
                ):
                    cand_blocks = state.candidate_blocks[global_start:global_stop, : state.candidate_width]

                idx, selected_scores, top = self._best_logical_indices(
                    scores,
                    vis,
                    cand_blocks,
                    self.candidate_block_size,
                )
                valid_top = (idx < vis.unsqueeze(1)) & (selected_scores > -math.inf)
                safe_idx = idx.clamp(0, width - 1).long()
                idx_slots = slot_row.index_select(0, safe_idx.reshape(-1)).reshape_as(idx)
                idx_slots = torch.where(
                    valid_top & (idx_slots >= 0), idx_slots, torch.full_like(idx_slots, -1)
                )
                state.topk[global_start:global_stop, :top].copy_(idx_slots)
                if top < self.topk_tokens:
                    state.topk[global_start:global_stop, top:].fill_(-1)

        if use_sp:
            # Each token tile is computed by exactly one TP rank; MAX over the
            # full slot table (with -1 for unassigned rows) broadcasts all slots.
            slots_f = state.topk.float()
            dist.all_reduce(
                slots_f,
                op=dist.ReduceOp.MAX,
                group=get_tp_group().device_group,
            )
            state.topk.copy_(slots_f.to(torch.int32))

    def _compute_topk_impl(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        visible: torch.Tensor,
        state: V41ForwardState,
        k_cache: torch.Tensor,
        width: int,
        *,
        tile_q: int,
        key_chunk: int,
    ) -> None:
        n_tokens = x.shape[0]
        q = self.wq_b(qr).view(n_tokens, self.n_head, self.head_dim)
        q = apply_rope_tail(q, cos, sin)
        q_fp4 = _tpc_fp4_roundtrip_g32(q)
        q = fake_fp4(q, 32, e4m3_scale=False) if q_fp4 is None else q_fp4
        weights = self.weights_proj(x).float() * self.weights_scale

        device = x.device
        block_table = state.block_table
        max_blocks = block_table.shape[1]
        bypass_candidates = width <= self.candidate_topk_blocks * self.candidate_block_size
        use_fp32 = width <= _FP32_INDEXER_MAX_WIDTH
        fused2_topk = (
            _INDEXER_FUSED2
            and _TPC_OPS is not None
            and _TPC_DECODE_TOPK_THRESHOLD2_OP in _TPC_OPS
            and _TPC_DECODE_TOPK_EMIT2_OP in _TPC_OPS
            and x.device.type == "hpu"
            and bypass_candidates
            and 512 <= width <= 9216
            and width % 128 == 0
            and self.topk_tokens <= 512
            and self.states_per_block in (64, 128)
            and block_table.dtype == torch.int32
            and state.token_req.dtype == torch.int32
            and visible.dtype == torch.int32
        )
        p8_fused_topk = (
            _INDEXER_FUSED
            and _TPC_OPS is not None
            and _TPC_DECODE_TOPK_THRESHOLD_OP in _TPC_OPS
            and _TPC_DECODE_TOPK_EMIT_OP in _TPC_OPS
            and x.device.type == "hpu"
            and bypass_candidates
            and 512 <= width <= 8192
            and width % 128 == 0
            and self.topk_tokens <= 512
            and self.states_per_block in (64, 128)
            and block_table.dtype == torch.int32
            and state.token_req.dtype == torch.int32
            and visible.dtype == torch.int32
        )
        fused_topk = fused2_topk or p8_fused_topk
        fused_threshold_op = (
            _TPC_OPS[_TPC_DECODE_TOPK_THRESHOLD2_OP]
            if fused2_topk
            else _TPC_OPS[_TPC_DECODE_TOPK_THRESHOLD_OP]
            if p8_fused_topk
            else None
        )
        fused_emit_op = (
            _TPC_OPS[_TPC_DECODE_TOPK_EMIT2_OP]
            if fused2_topk
            else _TPC_OPS[_TPC_DECODE_TOPK_EMIT_OP]
            if p8_fused_topk
            else None
        )

        states_per_block = self.states_per_block
        aligned = width % states_per_block == 0
        fused_gather_op = None
        fused_reduce_op = None
        if (
            fused2_topk
            and aligned
            and width <= 9216
        ):
            gather_key = (
                _TPC_DECODE_INDEX_GATHER_F32_OP
                if use_fp32
                else _TPC_DECODE_INDEX_GATHER_BF16_OP
            )
            reduce_key = (
                _TPC_DECODE_INDEX_REDUCE_F32_OP
                if use_fp32
                else _TPC_DECODE_INDEX_REDUCE_BF16_OP
            )
            if gather_key in _TPC_OPS:
                fused_gather_op = _TPC_OPS[gather_key]
                if _INDEXER_REDUCE2 and reduce_key in _TPC_OPS:
                    fused_reduce_op = _TPC_OPS[reduce_key]
        j_all = None if aligned else torch.arange(width, device=device, dtype=torch.int64)
        for start in range(0, n_tokens, tile_q):
            stop = min(start + tile_q, n_tokens)
            t = stop - start
            vis = visible[start:stop]
            treq = state.token_req[start:stop].long()
            q_tile = q[start:stop]
            if use_fp32:
                q_tile = q_tile.float()
            w_tile = weights[start:stop].unsqueeze(-1)

            cand_blocks = None
            if (
                self.uses_candidates
                and state.candidate_blocks is not None
                and not bypass_candidates
                and state.candidate_width > 0
                and self.candidate_block_size > 0
            ):
                cand_blocks = state.candidate_blocks[start:stop, : state.candidate_width]

            scores = None
            slot_tile = None
            blk_tile = None
            valid_tile = None
            if fused_gather_op is not None and t <= 64:
                req_tile = state.token_req[start:stop]
                if use_fp32:
                    keys = fused_gather_op(
                        k_cache, block_table, req_tile, width, states_per_block
                    )
                else:
                    keys = fused_gather_op(
                        k_cache.view(torch.int32),
                        block_table,
                        req_tile,
                        width,
                        states_per_block,
                    )
                    keys = keys.view(torch.bfloat16)
                part = torch.matmul(q_tile, keys.transpose(1, 2))
                if fused_reduce_op is not None:
                    scores = fused_reduce_op(
                        part,
                        weights[start:stop],
                        block_table,
                        req_tile,
                        vis,
                        width,
                        states_per_block,
                    )
                else:
                    part = torch.relu(part).float()
                    part.mul_(w_tile)
                    scores = part.sum(dim=1)
            else:
                if aligned:
                    n_blocks = width // states_per_block
                    block_ids = torch.arange(n_blocks, device=device, dtype=torch.long)
                    blk_tile = block_table[treq.unsqueeze(1), block_ids.unsqueeze(0)]
                    local_offsets = torch.arange(
                        states_per_block, device=device, dtype=torch.int32
                    )
                    slot_tile = (
                        blk_tile.unsqueeze(-1) * 128
                        + local_offsets.view(1, 1, states_per_block)
                    ).reshape(t, width)
                    safe_slot_tile = slot_tile.clamp_min(0)
                    logical_visible = (
                        torch.arange(width, device=device, dtype=torch.int32).unsqueeze(0)
                        < vis.unsqueeze(1)
                    )
                    valid_tile = logical_visible & (
                        blk_tile.unsqueeze(-1) > 0
                    ).expand(t, n_blocks, states_per_block).reshape(t, width)

                for k0 in range(0, width, key_chunk):
                    k1 = min(k0 + key_chunk, width)
                    if aligned:
                        keys = k_cache[safe_slot_tile[:, k0:k1]]
                        valid_col = valid_tile[:, k0:k1]
                    else:
                        jj = j_all[k0:k1]
                        blk_idx = jj // states_per_block
                        local = jj % states_per_block
                        blk = block_table[
                            treq.unsqueeze(1),
                            blk_idx.clamp_max(max_blocks - 1).unsqueeze(0),
                        ]
                        slot = blk * 128 + local.unsqueeze(0)
                        keys = k_cache[slot.clamp_min(0)]
                        valid_col = (jj.unsqueeze(0) < vis.unsqueeze(1)) & (blk > 0)
                    if use_fp32:
                        keys = keys.float()
                    part = torch.matmul(q_tile, keys.transpose(1, 2))
                    part = torch.relu(part).float()
                    part.mul_(w_tile)
                    part = part.sum(dim=1)
                    part = part.masked_fill(~valid_col, -math.inf)
                    if k0 == 0 and k1 == width:
                        scores = part
                    else:
                        if scores is None:
                            scores = torch.empty(
                                (t, width), dtype=torch.float32, device=device
                            )
                        scores[:, k0:k1] = part

            if self.is_candidate_source and not bypass_candidates and self.candidate_block_size > 0:
                cbs = self.candidate_block_size
                padded = F.pad(scores, (0, (-width) % cbs), value=-math.inf)
                best = padded.unflatten(-1, (-1, cbs)).amax(-1)
                count = best.size(-1)
                last = torch.div(vis - 1, cbs, rounding_mode="floor").unsqueeze(-1)
                best = best.masked_fill(
                    torch.arange(count, device=device).unsqueeze(0) == last, math.inf
                )
                top_n = state.candidate_width
                top = best.topk(top_n, dim=-1)
                cand = torch.where(top.values > -math.inf, top.indices, -1).to(torch.int32)
                state.candidate_blocks[start:stop, :top_n].copy_(cand)

            if (
                fused_topk
                and aligned
                and t <= 64
                and scores is not None
                and scores.is_contiguous()
            ):
                top = min(self.topk_tokens, width)
                if fused2_topk:
                    metadata = fused_threshold_op(
                        scores,
                        block_table,
                        state.token_req[start:stop],
                        vis,
                        top,
                        self.states_per_block,
                    )
                else:
                    metadata = fused_threshold_op(scores, top)
                slots_out = fused_emit_op(
                    metadata,
                    block_table,
                    state.token_req[start:stop],
                    vis,
                    top,
                    self.states_per_block,
                )
                state.topk[start:stop, :top].copy_(slots_out)
                continue

            idx, selected_scores, top = self._best_logical_indices(
                scores, vis, None, self.candidate_block_size
            )
            valid = (idx < vis.unsqueeze(1)) & (selected_scores > -math.inf)
            safe_idx = idx.clamp(0, width - 1).long()
            if aligned:
                n_blocks = width // states_per_block
                slot_blk_idx = safe_idx // states_per_block
                slot_blk = blk_tile.gather(1, slot_blk_idx.clamp_max(n_blocks - 1))
                valid_slot = valid & (slot_blk > 0) & (slot_blk_idx < n_blocks)
                slots = slot_tile.gather(1, safe_idx)
            else:
                slot_blk_idx = safe_idx // states_per_block
                slot_local = safe_idx % states_per_block
                mb = block_table.shape[1]
                slot_blk = block_table[
                    treq.unsqueeze(1), slot_blk_idx.clamp_max(mb - 1)
                ]
                valid_slot = valid & (slot_blk > 0) & (slot_blk_idx < mb)
                slots = slot_blk * 128 + slot_local
            slots = torch.where(valid_slot, slots, torch.full_like(slots, -1))
            state.topk[start:stop, :top].copy_(slots.to(torch.int32))
            if top < self.topk_tokens:
                state.topk[start:stop, top:].fill_(-1)
