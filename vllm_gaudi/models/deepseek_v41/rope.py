# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 rotary tables (plain SWA and compressed/YaRN)."""

from __future__ import annotations

import torch

from .ops import cos_sin_rope, make_inv_freq


class HpuV41Rope(torch.nn.Module):
    def __init__(self, config, *, max_position: int) -> None:
        super().__init__()
        rope_parameters = getattr(config, "rope_parameters", None) or getattr(
            config, "rope_scaling", None
        ) or {}
        self.rotary_dim = int(getattr(config, "qk_rope_head_dim", 64))
        beta_fast = int(rope_parameters.get("beta_fast", 32))
        beta_slow = int(rope_parameters.get("beta_slow", 1))
        factor = float(rope_parameters.get("factor", 16.0))
        original_max = int(
            rope_parameters.get("original_max_position_embeddings", 65536)
        )
        max_pos = int(getattr(config, "max_position_embeddings", 1048576))
        self.max_position = max(1, min(int(max_position), max_pos))
        positions = torch.arange(self.max_position, dtype=torch.float32, device="cpu")
        inv_plain = make_inv_freq(
            self.rotary_dim,
            float(getattr(config, "rope_theta", 10000.0)),
            1.0,
            max_pos,
            beta_fast,
            beta_slow,
        )
        inv_comp = make_inv_freq(
            self.rotary_dim,
            float(getattr(config, "compress_rope_theta", 160000.0)),
            factor,
            original_max,
            beta_fast,
            beta_slow,
        )
        cos_plain, sin_plain = cos_sin_rope(inv_plain, positions)
        cos_comp, sin_comp = cos_sin_rope(inv_comp, positions)
        self.register_buffer("cos_plain", cos_plain, persistent=False)
        self.register_buffer("sin_plain", sin_plain, persistent=False)
        self.register_buffer("cos_comp", cos_comp, persistent=False)
        self.register_buffer("sin_comp", sin_comp, persistent=False)

    def cos_sin(
        self, positions: torch.Tensor, *, compressed: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_table = self.cos_comp if compressed else self.cos_plain
        sin_table = self.sin_comp if compressed else self.sin_plain
        pos = positions.clamp(0, self.max_position - 1).long()
        return cos_table.index_select(0, pos), sin_table.index_select(0, pos)
