# SPDX-License-Identifier: Apache-2.0
"""Logical-position -> physical-slot helpers for the single V4.1 KV group."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

BLOCK_SIZE = 128
SWA_WINDOW = 128


def map_positions_to_slots(
    block_table: torch.Tensor,
    token_req: torch.Tensor,
    positions: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map token positions to physical slots in a flat ``[num_slots, head]`` cache."""
    max_blocks = block_table.shape[1]
    pos = positions.clamp_min(0)
    blk_idx = pos // BLOCK_SIZE
    in_range = blk_idx < max_blocks
    blk = block_table[token_req.long(), blk_idx.clamp_max(max_blocks - 1).long()]
    slot = blk * BLOCK_SIZE + (pos % BLOCK_SIZE)
    ok = (blk > 0) & in_range
    if valid is not None:
        ok = ok & valid
    return torch.where(ok, slot, torch.full_like(slot, -1))


def map_group_positions_to_slots(
    block_table: torch.Tensor,
    token_req: torch.Tensor,
    group_positions: torch.Tensor,
    *,
    states_per_block: int,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map compressed-state indices to slots in the shared physical block table.

    The group position is stored in the first ``states_per_block`` slots of its
    128-token page: ratio 1 uses all 128 slots, ratio 2 uses slots 0..63.
    """
    max_blocks = block_table.shape[1]
    pos = group_positions.clamp_min(0)
    blk_idx = pos // states_per_block
    in_range = blk_idx < max_blocks
    blk = block_table[token_req.long(), blk_idx.clamp_max(max_blocks - 1).long()]
    slot = blk * BLOCK_SIZE + (pos % states_per_block)
    ok = (blk > 0) & in_range
    if valid is not None:
        ok = ok & valid
    return torch.where(ok, slot, torch.full_like(slot, -1))


def build_window_slots(
    block_table: torch.Tensor,
    token_req: torch.Tensor,
    positions: torch.Tensor,
    valid: torch.Tensor,
    window: int = SWA_WINDOW,
    min_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return ``[N, window]`` physical slots for each query's causal SWA window."""
    max_blocks = block_table.shape[1]
    offsets = torch.arange(window, device=positions.device) - (window - 1)
    win_pos = positions.unsqueeze(1) + offsets.unsqueeze(0)
    ok = (win_pos >= 0) & valid.unsqueeze(1)
    if min_positions is not None:
        ok = ok & (win_pos >= min_positions.unsqueeze(1))
    safe_pos = win_pos.clamp_min(0)
    blk_idx = safe_pos // BLOCK_SIZE
    ok = ok & (blk_idx < max_blocks)
    blk = block_table[token_req.unsqueeze(1).long(), blk_idx.clamp_max(max_blocks - 1).long()]
    slot = blk * BLOCK_SIZE + (safe_pos % BLOCK_SIZE)
    ok = ok & (blk > 0)
    return torch.where(ok, slot, torch.full_like(slot, -1))


@dataclass
class V41ForwardState:
    block_table: torch.Tensor
    context_lens: torch.Tensor
    query_lens: torch.Tensor
    req_slots: torch.Tensor
    token_req: torch.Tensor
    positions: torch.Tensor
    valid: torch.Tensor
    swa_slots: torch.Tensor
    win_slots: torch.Tensor
    topk: torch.Tensor
    seq_len: int
    num_rows: int
    index_width_r1_cpu: int = 0
    index_width_r2_cpu: int = 0
    candidate_blocks: Optional[torch.Tensor] = None
    candidate_width: int = 0
    query_lens_cpu: Optional[list[int]] = None
    engram_rows: Optional[list] = field(default=None)
    comp_keys_buf: Optional[torch.Tensor] = None
    vmask_buf: Optional[torch.Tensor] = None
    sdpa_mask_buf: Optional[torch.Tensor] = None
    pos_i32: Optional[torch.Tensor] = None
    win_valid: Optional[torch.Tensor] = None
    win_idx: Optional[torch.Tensor] = None
    write_valid: Optional[torch.Tensor] = None
    write_idx: Optional[torch.Tensor] = None


def is_decode_step(state: V41ForwardState) -> bool:
    """Return whether ``state`` holds one decode token per row.

    Batched decode has ``seq_len == 1`` but ``num_rows`` (and therefore the
    total token count) greater than one. Dispatch must use the per-row sequence
    length rather than the total token count.
    """
    return state.seq_len == 1
