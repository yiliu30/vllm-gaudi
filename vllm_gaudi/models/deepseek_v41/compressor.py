# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 compressed-KV compressor for HPU."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .linear import HpuV41Linear, HpuV41RMSNorm
from .kvmap import V41ForwardState
from .ops import to_bf16


class HpuV41Compressor(nn.Module):
    def __init__(self, vllm_config, *, compress_ratio: int, hidden_size: int, head_dim: int) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.compress_ratio = int(compress_ratio)
        self.hidden_size = int(hidden_size)
        self.head_dim = int(head_dim)
        self.eps = float(getattr(config, "rms_norm_eps", 1e-20))
        self.wkv = HpuV41Linear(hidden_size, head_dim, quantized=False)
        self.wgate = HpuV41Linear(hidden_size, head_dim, quantized=False) if self.compress_ratio > 1 else None
        self.norm = HpuV41RMSNorm(head_dim, self.eps)
        max_reqs = max(1, int(vllm_config.scheduler_config.max_num_seqs))
        if self.compress_ratio > 1:
            self.register_buffer(
                "_state_kv", torch.zeros(max_reqs + 1, head_dim, dtype=torch.float32), persistent=False
            )
            self.register_buffer(
                "_state_score", torch.zeros(max_reqs + 1, head_dim, dtype=torch.float32), persistent=False
            )
            self.register_buffer(
                "_state_valid", torch.zeros(max_reqs + 1, dtype=torch.int8), persistent=False
            )
        else:
            self._state_kv = None
            self._state_score = None
            self._state_valid = None

    def finalize(self) -> None:
        self.wkv.finalize()
        if self.wgate is not None:
            self.wgate.finalize()
        self.norm.process_weights_after_loading()

    def project(self, x: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.compress_ratio == 1:
            return self.wkv(x), None
        return self.wkv(x), self.wgate(x)

    def pool(
        self, x: torch.Tensor, state: V41ForwardState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return newly completed compressed latents (post norm) and their state indices."""
        device = x.device
        kv_all, score_all = self.project(x)
        if self.compress_ratio == 1:
            latent = self.norm(kv_all)
            return latent, state.positions.to(torch.int64), state.token_req, state.valid

        rows = state.num_rows
        seq_len = state.seq_len
        head_dim = self.head_dim
        if seq_len == 1 and rows > 0:
            kv = kv_all.float().reshape(rows, head_dim)
            score = score_all.float().reshape(rows, head_dim)
            valid = state.valid.reshape(rows)
            offset = (state.context_lens & 1).to(torch.int32)
            active_req = (state.req_slots >= 0) & (state.query_lens > 0)
            pending = (offset == 1) & active_req
            max_state_idx = self._state_kv.shape[0] - 1
            req_slots = state.req_slots.to(torch.int64)
            safe_slots = torch.where(
                active_req, req_slots, torch.full_like(req_slots, max_state_idx)
            )
            prev_kv = self._state_kv.index_select(0, safe_slots)
            prev_score = self._state_score.index_select(0, safe_slots)
            zero = torch.zeros_like(kv)
            valid_f = valid.unsqueeze(-1)
            cur_kv = torch.where(valid_f, kv, zero)
            cur_score = torch.where(valid_f, score, zero)
            off0 = (offset == 0).unsqueeze(-1)
            off1 = ~off0
            pending_f = pending.unsqueeze(-1)
            pair0_kv = torch.where(pending_f, prev_kv, torch.where(off0, cur_kv, zero))
            pair0_score = torch.where(
                pending_f, prev_score, torch.where(off0, cur_score, zero)
            )
            pair1_kv = torch.where(off1, cur_kv, zero)
            pair1_score = torch.where(off1, cur_score, zero)
            pair_score = torch.stack((pair0_score, pair1_score), dim=1)
            share = pair_score.softmax(dim=1)
            pooled = to_bf16(pair0_kv * share[:, 0] + pair1_kv * share[:, 1])
            latent = self.norm(pooled)
            self._state_kv.index_copy_(0, safe_slots, cur_kv)
            self._state_score.index_copy_(0, safe_slots, cur_score)
            total = state.query_lens.to(torch.int32) + offset
            leftover = (state.query_lens > 0) & ((total & 1) == 1)
            self._state_valid.index_copy_(0, safe_slots, leftover.to(torch.int8))
            group_positions = (state.context_lens // 2).to(torch.int64)
            row_req = torch.arange(rows, dtype=torch.int32, device=device)
            return latent.reshape(-1, head_dim), group_positions, row_req, pending & valid

        buf_len = seq_len + 1
        max_pairs = buf_len // 2

        kv_all = kv_all.float().reshape(rows, seq_len, head_dim)
        score_all = score_all.float().reshape(rows, seq_len, head_dim)
        valid = state.valid.reshape(rows, seq_len)

        offset = (state.context_lens & 1).to(torch.int32)
        dest = (
            torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0)
            + offset.unsqueeze(1)
        ).clamp_max(buf_len - 1).long()
        dest_expanded = dest.unsqueeze(-1).expand(rows, seq_len, head_dim)

        kv_buf = torch.zeros(rows, buf_len, head_dim, dtype=torch.float32, device=device)
        score_buf = torch.zeros_like(kv_buf)
        fill = torch.zeros(rows, buf_len, dtype=torch.bool, device=device)
        zero = torch.zeros_like(kv_all)
        valid_f = valid.unsqueeze(-1)
        kv_buf.scatter_(1, dest_expanded, torch.where(valid_f, kv_all, zero))
        score_buf.scatter_(1, dest_expanded, torch.where(valid_f, score_all, zero))
        fill.scatter_(1, dest, valid)

        max_state_idx = self._state_kv.shape[0] - 1
        req_slots = state.req_slots.to(torch.int64)
        active_req = (req_slots >= 0) & (state.query_lens > 0)
        safe_slots = torch.where(
            active_req, req_slots, torch.full_like(req_slots, max_state_idx)
        )
        pending = (offset == 1) & active_req
        pending_kv = self._state_kv.index_select(0, safe_slots)
        pending_score = self._state_score.index_select(0, safe_slots)
        pending_f = pending.unsqueeze(1)
        kv_buf[:, 0] = torch.where(pending_f, pending_kv, kv_buf[:, 0])
        score_buf[:, 0] = torch.where(pending_f, pending_score, score_buf[:, 0])
        fill[:, 0] = fill[:, 0] | pending

        pair_len = 2 * max_pairs
        kv_pairs = kv_buf[:, :pair_len].reshape(rows, max_pairs, 2, head_dim)
        score_pairs = score_buf[:, :pair_len].reshape(rows, max_pairs, 2, head_dim)
        pair_fill = fill[:, :pair_len].reshape(rows, max_pairs, 2)
        pair_valid = pair_fill.all(dim=-1)
        share = score_pairs.softmax(dim=2)
        pooled = to_bf16((kv_pairs * share).sum(dim=2))
        latent = self.norm(pooled)

        group_start = (state.context_lens // 2).to(torch.int64)
        groups = torch.arange(max_pairs, device=device, dtype=torch.int64).unsqueeze(0)
        group_positions = (group_start.unsqueeze(1) + groups).reshape(-1)
        row_req = (
            torch.arange(rows, device=device, dtype=torch.int32)
            .unsqueeze(1)
            .expand(rows, max_pairs)
            .reshape(-1)
        )
        group_valid = (
            pair_valid
            & (state.query_lens.unsqueeze(1) > 0)
            & (state.req_slots.unsqueeze(1) >= 0)
        ).reshape(-1)

        total = state.query_lens.to(torch.int32) + offset
        leftover = (state.query_lens > 0) & ((total & 1) == 1)
        last_idx = (total - 1).clamp(min=0, max=buf_len - 1).long()
        row_ids = torch.arange(rows, device=device, dtype=torch.long)
        self._state_kv.index_copy_(0, safe_slots, kv_buf[row_ids, last_idx])
        self._state_score.index_copy_(0, safe_slots, score_buf[row_ids, last_idx])
        self._state_valid.index_copy_(0, safe_slots, leftover.to(torch.int8))

        return latent.reshape(-1, head_dim), group_positions, row_req, group_valid
