# SPDX-License-Identifier: Apache-2.0
"""HPU primitives for DeepSeek-V4.1.

All helpers are plain torch and execute on HPU (and CPU for unit tests).  The
narrowing helpers mirror DeepInfer's Gaudi implementation so that BF16 rounding
stays explicit under the Gaudi graph compiler.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

try:
    from habana_frameworks.torch.hpex.kernels import (
        RotaryPosEmbeddingMode as _HpuRotaryMode,
        apply_rotary_pos_emb as _hpu_apply_rotary_pos_emb,
    )
except Exception:
    _HpuRotaryMode = None
    _hpu_apply_rotary_pos_emb = None

FP8_BLOCK = 32
FP8_MAX = 240.0
_MAX_E4M3 = 448.0

_TP_ALLGATHER_ENV = "VLLM_HPU_DSV41_TP_ALLGATHER"
_TP_AR_MODE_ENV = "VLLM_HPU_DSV41_TP_AR_MODE"
_TP_GROUP_NAME: str | None = None


def _tp_group_name() -> str | None:
    """Resolve the TP HCCL group name once (str for the functional collective)."""
    global _TP_GROUP_NAME
    if _TP_GROUP_NAME is None:
        try:
            from vllm.distributed import get_tp_group

            communicator = get_tp_group().device_communicator
            name = getattr(communicator, "device_group_name", None)
            if not isinstance(name, str) or not name:
                return None
            _TP_GROUP_NAME = name
        except Exception:
            return None
    return _TP_GROUP_NAME


def tp_all_reduce_fast(x: torch.Tensor, world: int) -> torch.Tensor:
    """TP sum via all-gather + local sum.

    Avoids the in-place ``wait_tensor`` + ``copy_`` sequence of the default
    communicator path and returns a fresh tensor the caller can consume.
    Falls back to the standard communicator when unavailable.
    """
    from vllm.distributed import tensor_model_parallel_all_reduce

    mode = os.environ.get(_TP_AR_MODE_ENV, "auto").strip().lower()
    if mode == "none":
        return x
    allgather_enabled = os.environ.get(_TP_ALLGATHER_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )
    if x.device.type != "hpu" or x.dim() < 1 or world < 2:
        return tensor_model_parallel_all_reduce(x)
    group_name = _tp_group_name()
    if group_name is None:
        return tensor_model_parallel_all_reduce(x)
    if allgather_enabled and x.dtype == torch.float32 and x.shape[0] == 1:
        flat = x.reshape(1, -1).contiguous()
        gathered = torch.ops._c10d_functional.all_gather_into_tensor(flat, world, group_name)
        gathered = torch.ops._c10d_functional.wait_tensor(gathered)
        summed = gathered.reshape(world, flat.shape[1]).sum(
            0, keepdim=True, dtype=torch.float32
        )
        return summed.reshape(x.shape).to(x.dtype)
    reduced = torch.ops._c10d_functional.all_reduce(x, "sum", group_name)
    return torch.ops._c10d_functional.wait_tensor(reduced)


def to_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 to BF16 (nearest, ties to even) with integer ops."""
    if x.dtype == torch.bfloat16:
        return x
    if x.device.type == "hpu":
        return x.to(torch.bfloat16)
    bits = x.float().contiguous().view(torch.int32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.view(torch.float32).to(torch.bfloat16)


def _pow2(exponent: torch.Tensor) -> torch.Tensor:
    return ((exponent + 127) << 23).view(torch.float32)


def _exponent(value: torch.Tensor) -> torch.Tensor:
    return ((value.view(torch.int32) >> 23) & 0xFF) - 127


def _pow2_ceil_scale(amax: torch.Tensor, representable_max: float) -> torch.Tensor:
    bits = (amax * (1.0 / representable_max)).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return _pow2(exponent)


def round_e4m3(v: torch.Tensor) -> torch.Tensor:
    """Round FP32 values with ``|v| <= 448`` to E4M3, ties to even, staying FP32."""
    exponent = ((v.view(torch.int32) >> 23) & 0xFF) - 127
    step = _pow2(exponent.clamp_min(-6) - 3)
    return (v / step).round() * step


def snap(v: torch.Tensor) -> torch.Tensor:
    """Drop the lowest four FP32 mantissa bits (Gaudi FP32 division guard)."""
    return ((v.contiguous().view(torch.int32) + 8) & -16).view(torch.float32)


def encode_e4m3(value: torch.Tensor) -> torch.Tensor:
    """FP32 values with ``|value| <= 448`` to E4M3 bytes, ties to even."""
    step = _pow2(_exponent(value).clamp_min(-6) - 3)
    rounded = (value / step).round() * step
    bits = rounded.contiguous().view(torch.int32)
    magnitude = bits & 0x7FFFFFFF
    normal = (magnitude >> 20) - (120 << 3)
    subnormal = (rounded.abs() * 512.0).to(torch.int32)
    code = torch.where(magnitude >= (121 << 23), normal, subnormal)
    sign = (value.contiguous().view(torch.int32) >> 31) & 1
    return (code | (sign << 7)).to(torch.uint8).view(torch.float8_e4m3fn)


def decode_e4m3(data: torch.Tensor) -> torch.Tensor:
    """E4M3 bytes to FP32."""
    code = data.contiguous().view(torch.uint8).to(torch.int32)
    mantissa = code & 7
    exponent = (code >> 3) & 15
    normal = (mantissa + 8).float() * _pow2(exponent - 10)
    magnitude = torch.where(exponent == 0, mantissa.float() * 2.0**-9, normal)
    magnitude = torch.where(
        (code & 0x7F) == 0x7F, torch.full_like(magnitude, float("nan")), magnitude
    )
    return torch.where(code >= 0x80, -magnitude, magnitude)


def e8m0_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Decode E8M0 scales (raw bytes or float8_e8m0fnu) to FP32."""
    if scale.dtype == torch.uint8:
        codes = scale.to(torch.int32)
    else:
        codes = scale.contiguous().view(torch.uint8).to(torch.int32)
    # E8M0 code 0 encodes 2**-127 (subnormal); code 255 is NaN and unused.
    return torch.where(codes == 0, torch.tensor(0x00400000, dtype=torch.int32, device=scale.device),
                       codes << 23).view(torch.float32)


def fake_fp8(x: torch.Tensor) -> torch.Tensor:
    """MXFP8 quantize-dequantize: one power-of-two scale per 32 values, BF16 out."""
    blocks = x.float().unflatten(-1, (-1, FP8_BLOCK))
    scale = _pow2_ceil_scale(blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4), _MAX_E4M3)
    return (round_e4m3((blocks / scale).clamp(-_MAX_E4M3, _MAX_E4M3)) * scale).flatten(-2).to(
        torch.bfloat16
    )


def _round_e2m1(v: torch.Tensor) -> torch.Tensor:
    m = v.abs()
    code = (
        (m > 0.25).to(torch.int32)
        + (m >= 0.75)
        + (m > 1.25)
        + (m >= 1.75)
        + (m > 2.5)
        + (m >= 3.5)
        + (m > 5.0)
    )
    level = torch.where(
        code <= 4,
        code.float() * 0.5,
        torch.where(code == 5, 3.0, torch.where(code == 6, 4.0, 6.0)),
    )
    return torch.where(v < 0, -level, level)


def fake_fp4(x: torch.Tensor, group: int = 32, e4m3_scale: bool = False) -> torch.Tensor:
    """FP4 quantize-dequantize along the last axis, returned as BF16."""
    blocks = x.float().unflatten(-1, (-1, group))
    amax = blocks.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        scale = round_e4m3(snap(amax.clamp_min(6 * 2**-9) / 6.0))
        quotient = snap(blocks / scale)
    else:
        scale = _pow2_ceil_scale(amax.clamp_min(6 * 2**-126), 6.0)
        quotient = blocks / scale
    return (_round_e2m1(quotient.clamp(-6.0, 6.0)) * scale).flatten(-2).to(torch.bfloat16)


def fast_per_row_fp8_cast(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row E4M3 quantization; returns ``(fp8, scale[M, 1])``."""
    amax = x.abs().amax(dim=-1, keepdim=True).float()
    scale = (amax + 1e-8) / FP8_MAX
    if x.device.type == "hpu":
        data = torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / scale, False, False, torch.float8_e4m3fn)[0]
    else:
        data = (x.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return data, scale


def fp8_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """HPU per-row/per-channel FP8 GEMM: ``a @ b.T``."""
    if a.device.type == "hpu":
        return torch.ops.hpu.fp8_gemm_v2(
            A=a,
            trans_A=False,
            B=b,
            trans_B=True,
            D=None,
            out_dtype=out_dtype,
            A_scale_inv=a_scale,
            B_scale_inv=b_scale,
            bias=None,
            accumulate=False,
        )
    a_f = decode_e4m3(a) * a_scale
    if b_scale.dim() == b.dim() - 1:
        b_scale = b_scale.unsqueeze(-1)
    b_f = decode_e4m3(b) * b_scale
    return torch.matmul(a_f, b_f.transpose(-1, -2)).to(out_dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if (
        x.device.type == "hpu"
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        shape = x.shape
        out, _ = torch.ops.hpu.rms_norm(x.reshape(-1, shape[-1]), weight, eps)
        return out.reshape(shape)
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return to_bf16(weight.float() * value) if x.dtype == torch.bfloat16 else weight.float() * value


def swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    inner = F.silu(gate.float().clamp(max=limit)) * up.float().clamp(-limit, limit)
    return to_bf16(inner)


def fp4_to_fp8(packed: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 ``[out, in / 2]`` E2M1 pairs and uint8 ``[out, in / 32]`` E8M0 codes
    to E4M3 ``[out, in]`` and one FP32 row scale ``[out]``."""
    rows, half = packed.shape
    groups = half * 2 // FP8_BLOCK
    if packed.dtype != torch.uint8 or scale.dtype != torch.uint8 or tuple(scale.shape) != (rows, groups):
        raise ValueError(
            f"unsupported FP4 expert layout: {packed.dtype} {tuple(packed.shape)}, "
            f"{scale.dtype} {tuple(scale.shape)}"
        )
    codes = scale.to(torch.int32)
    used = (packed.view(rows, groups, FP8_BLOCK // 2).to(torch.int32) & 0x77).amax(-1) != 0
    row_max = torch.where(used, codes, 0).amax(1)
    row_code = (row_max - 5).clamp_min(0)
    shift = (codes - row_code[:, None]).clamp(-16, 5)
    factor = ((shift + 127) << 23).view(torch.float32).repeat_interleave(FP8_BLOCK, 1)

    wide = packed.to(torch.int32)
    nibbles = torch.stack([wide & 0x0F, wide >> 4], dim=-1).flatten(-2)
    magnitude = nibbles & 7
    value = torch.where(
        magnitude <= 4,
        magnitude.float() * 0.5,
        torch.where(magnitude == 5, 3.0, torch.where(magnitude == 6, 4.0, 6.0)),
    )
    value = value * factor
    value = (value.view(torch.int32) | ((nibbles >> 3) << 31)).view(torch.float32)
    row_scale = torch.where(row_code == 0, 0x00400000, row_code << 23).view(torch.float32)
    return encode_e4m3(value), row_scale


def block_fp8_to_row_fp8(
    weight: torch.Tensor, scale: torch.Tensor, block: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold a 32x32 block-FP8 weight into Gaudi per-row FP8 + FP32 row scales."""
    rows, cols = weight.shape
    dense = decode_e4m3(weight) * e8m0_to_fp32(scale).repeat_interleave(block, 0)[:rows].repeat_interleave(
        block, 1
    )[:, :cols]
    row_scale = ((dense.abs().amax(dim=-1, keepdim=True) + 1e-8) / FP8_MAX).float()
    if weight.device.type == "hpu":
        w_fp8 = torch.ops.hpu.cast_to_fp8_v2(dense, 1.0 / row_scale, False, False, torch.float8_e4m3fn)[0]
    else:
        w_fp8 = (dense / row_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return w_fp8.contiguous(), row_scale.squeeze(-1).contiguous()


def cos_sin_rope(
    inv_freq: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 cos/sin for the given positions, each shaped ``[tokens, rotary_dim/2]``."""
    freqs = torch.outer(positions.float(), inv_freq.float())
    return freqs.cos(), freqs.sin()


def apply_rope_tail(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """GPT-J style rotation of the trailing ``2 * cos.size(-1)`` dims."""
    width = 2 * cos.size(-1)
    if _hpu_apply_rotary_pos_emb is not None and x.device.type == "hpu" and x.dtype == torch.bfloat16:
        squeezed = x.dim() == 2
        work = x.unsqueeze(1) if squeezed else x
        head, tail = work[..., :-width], work[..., -width:].contiguous()
        rot_cos = cos.to(torch.bfloat16)
        rot_sin = sin.to(torch.bfloat16)
        if inverse:
            rot_sin = -rot_sin
        rot_cos = rot_cos.repeat_interleave(2, dim=-1)
        rot_sin = rot_sin.repeat_interleave(2, dim=-1)
        if rot_cos.dim() == 2:
            rot_cos = rot_cos.unsqueeze(1)
            rot_sin = rot_sin.unsqueeze(1)
        turned = _hpu_apply_rotary_pos_emb(tail, rot_cos, rot_sin, None, 0, _HpuRotaryMode.PAIRWISE)
        out = torch.cat([head, turned], dim=-1)
        return out.squeeze(1) if squeezed else out
    head, tail = x[..., :-width], x[..., -width:].float().unflatten(-1, (-1, 2))
    shape = (cos.size(0),) + (1,) * (x.dim() - 2) + (cos.size(1),)
    cos = cos.view(shape)
    sin = sin.view(shape)
    if inverse:
        sin = -sin
    real, imag = tail[..., 0], tail[..., 1]
    turned = torch.stack([real * cos - imag * sin, real * sin + imag * cos], dim=-1).flatten(-2)
    if x.dtype == torch.bfloat16:
        turned = to_bf16(turned)
    return torch.cat([head, turned.to(x.dtype)], dim=-1)


def make_inv_freq(
    rotary_dim: int,
    base: float,
    scaling_factor: float,
    original_max_position: int,
    beta_fast: int,
    beta_slow: int,
) -> torch.Tensor:
    """vLLM ``DeepseekV4ScalingRotaryEmbedding._compute_inv_freq`` in FP32."""
    pos_freqs = base ** (
        torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cpu") / rotary_dim
    )
    inv_extrapolation = 1.0 / pos_freqs
    if scaling_factor == 1.0:
        return inv_extrapolation
    inv_interpolation = 1.0 / (scaling_factor * pos_freqs)

    def correction_dim(rotations: int) -> float:
        if base <= 1:
            return 0.0
        return rotary_dim * math.log(original_max_position / (rotations * 2 * math.pi)) / (
            2 * math.log(base)
        )

    low = max(math.floor(correction_dim(beta_fast)), 0)
    high = min(math.ceil(correction_dim(beta_slow)), rotary_dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp(
        (torch.arange(rotary_dim // 2, dtype=torch.float32, device="cpu") - low) / (high - low),
        0,
        1,
    )
    inv_mask = 1 - ramp
    return inv_interpolation * (1 - inv_mask) + inv_extrapolation * inv_mask
