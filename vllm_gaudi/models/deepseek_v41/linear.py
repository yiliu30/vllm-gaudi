# SPDX-License-Identifier: Apache-2.0
"""Linear and RMSNorm layers for the HPU DeepSeek-V4.1 partition."""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import block_fp8_to_row_fp8, fast_per_row_fp8_cast, fp8_gemm, rms_norm, to_bf16


class HpuV41RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.variance_epsilon)

    def process_weights_after_loading(self) -> None:
        if self.weight.dtype != torch.bfloat16:
            self.weight.data = to_bf16(self.weight.data)


class HpuV41Linear(nn.Module):
    """Dense linear backed by Gaudi per-row FP8 weights when the checkpoint is
    block-FP8, or plain BF16 for unquantized weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        quantized: bool,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quantized = quantized
        self.use_dense_fp8 = (
            quantized
            and os.environ.get("VLLM_HPU_DSV41_DENSE_FP8", "1").strip().lower()
            not in ("0", "false", "no")
        )
        if quantized:
            self.weight = nn.Parameter(
                torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.block_scale: Optional[torch.Tensor] = None
        else:
            self.weight = nn.Parameter(
                torch.empty(out_features, in_features, dtype=torch.bfloat16),
                requires_grad=False,
            )
        self.weight_scale: Optional[torch.Tensor] = None
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def set_block_scale(self, scale: torch.Tensor) -> None:
        self.block_scale = scale

    def copy_block_weight(self, weight: torch.Tensor) -> None:
        self.weight.data.copy_(weight)

    def finalize(self) -> None:
        if not self.quantized:
            if self.weight.dtype != torch.bfloat16:
                self.weight.data = to_bf16(self.weight.data)
            return
        if self.block_scale is None:
            return
        if self.use_dense_fp8:
            w_fp8, row_scale = block_fp8_to_row_fp8(self.weight.data, self.block_scale, 32)
            self.weight.data = w_fp8
            self.weight_scale = row_scale
        else:
            rows, cols = self.weight.shape
            from .ops import decode_e4m3, e8m0_to_fp32

            dense = (
                decode_e4m3(self.weight.data)
                * e8m0_to_fp32(self.block_scale)
                .repeat_interleave(32, 0)[:rows]
                .repeat_interleave(32, 1)[:, :cols]
            )
            self.weight.data = to_bf16(dense)
        self.block_scale = None

    def forward_bf16(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if weight.dtype == torch.float8_e4m3fn and self.weight_scale is not None:
            x2 = x.reshape(-1, x.shape[-1])
            x_fp8, x_scale = fast_per_row_fp8_cast(x2)
            y = fp8_gemm(x_fp8, x_scale, weight, self.weight_scale)
            if self.bias is not None:
                y = y + self.bias
            return y.reshape(*x.shape[:-1], self.out_features)
        return F.linear(x, weight, self.bias)

    def forward_grouped(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``[N, G, group_dim]``; apply one weight block per group."""
        n_tokens, n_groups, group_dim = x.shape
        rank_out = self.out_features // n_groups
        weight = self.weight
        if weight.dtype == torch.float8_e4m3fn and self.weight_scale is not None:
            x2 = x.reshape(-1, group_dim)
            x_fp8, x_scale = fast_per_row_fp8_cast(x2)
            a = x_fp8.reshape(n_tokens, n_groups, group_dim).transpose(0, 1).contiguous()
            a_scale = x_scale.reshape(n_tokens, n_groups, 1).transpose(0, 1).contiguous()
            b = weight.reshape(n_groups, rank_out, group_dim)
            b_scale = self.weight_scale.reshape(n_groups, rank_out).unsqueeze(1)
            z = fp8_gemm(a, a_scale, b, b_scale)
            return z.transpose(0, 1).reshape(n_tokens, n_groups * rank_out)
        b = weight.reshape(n_groups, rank_out, group_dim)
        z = torch.bmm(x.transpose(0, 1), b.transpose(1, 2))
        return z.transpose(0, 1).reshape(n_tokens, n_groups * rank_out)
