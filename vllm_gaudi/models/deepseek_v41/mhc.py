# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 mHC (multi-head hyper-connections) in plain torch."""

from __future__ import annotations

import os

import torch

from .ops import to_bf16

_SINKHORN_OP_NAME = "custom_deepseek_v4_sinkhorn4_gaudi2"
_TPC_OP_LIBRARY_ENV = "VLLM_HPU_DSV4_TPC_OP_LIBRARY"
_TPC_ENABLE_ENV = "VLLM_HPU_DSV4_TPC_SINKHORN"
_DEFAULT_TPC_OP_LIBRARY = "/work/build_tpc/hpu_dsv4_sinkhorn_pt2.so"
_TPC_KERNEL_DB_NAME = "libdeepseek_v4_gaudi2_kernels.so"
_TPC_MAX_TOKENS = 16384
_SINKHORN_TPC_ITERS = 20
_SINKHORN_TPC_EPS = 1e-6

_MHC_ENABLE_ENV = "VLLM_HPU_DSV41_TPC_MHC"
_MHC_LIBS_ENV = "VLLM_HPU_DSV41_TPC_MHC_LIBRARIES"
_DEFAULT_MHC_LIBS = (
    "/work/build_tpc/hpu_dsv41_mhc_pt2.so:"
    "/work/build_tpc/hpu_dsv41_control_pt2.so"
)
_GEMV_RRMS_OP_NAME = "custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2"
_GEMV_RRMS_BATCH_OP_NAME = "custom_deepseek_v41_control_rrms_parallel_bf16_gaudi2"
_GEMV_RRMS_SWIZZLED_OP_NAME = "custom_deepseek_v41_control_rrms_swizzled_bf16_gaudi2"
_GATES_OP_NAME = "custom_deepseek_v41_mhc_gates_f32_gaudi2"
_GATES_POST_OP_NAME = "custom_deepseek_v41_mhc_gates_post_gaudi2"


def _load_sinkhorn_tpc_op():
    """Load the compiled Sinkhorn TPC op when its runtime is wired up."""
    if os.environ.get(_TPC_ENABLE_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    library = os.environ.get(_TPC_OP_LIBRARY_ENV, _DEFAULT_TPC_OP_LIBRARY)
    if not library or not os.path.isfile(library):
        return None
    # GC_KERNEL_PATH replaces Habana's default kernel DB; without our DB the
    # TPC node cannot be instantiated, so keep the Python fallback instead.
    if _TPC_KERNEL_DB_NAME not in os.environ.get("GC_KERNEL_PATH", ""):
        return None
    try:
        import habana_frameworks.torch  # noqa: F401  (registers the HPU backend)
        if not torch.hpu.is_available():
            return None
        torch.ops.load_library(library)
        op = getattr(torch.ops.custom_op, _SINKHORN_OP_NAME, None)
    except Exception:
        return None
    return op if callable(op) else None


_SINKHORN_TPC_OP = _load_sinkhorn_tpc_op()


def _load_mhc_tpc_ops():
    """Load the fused decode mHC kernels (GEMV+RRMS, gates+softmax+Sinkhorn, post+collapse)."""
    if os.environ.get(_MHC_ENABLE_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return None, None, None, None, None
    if _TPC_KERNEL_DB_NAME not in os.environ.get("GC_KERNEL_PATH", ""):
        return None, None, None, None, None
    libs = os.environ.get(_MHC_LIBS_ENV, _DEFAULT_MHC_LIBS).split(":")
    try:
        import habana_frameworks.torch  # noqa: F401
        if not torch.hpu.is_available():
            return None, None, None, None, None
        for lib in libs:
            if lib and os.path.isfile(lib):
                torch.ops.load_library(lib)
        namespace = torch.ops.custom_op
        gemv = getattr(namespace, _GEMV_RRMS_OP_NAME, None)
        gemv_batch = getattr(namespace, _GEMV_RRMS_BATCH_OP_NAME, None)
        gemv_swizzled = getattr(namespace, _GEMV_RRMS_SWIZZLED_OP_NAME, None)
        gates = getattr(namespace, _GATES_OP_NAME, None)
        gates_post = getattr(namespace, _GATES_POST_OP_NAME, None)
    except Exception:
        return None, None, None, None, None
    if callable(gemv) and callable(gates):
        return (
            gemv,
            gates,
            (gates_post if callable(gates_post) else None),
            (gemv_batch if callable(gemv_batch) else None),
            (gemv_swizzled if callable(gemv_swizzled) else None),
        )
    return None, None, None, None, None


(
    _GEMV_RRMS_TPC_OP,
    _GATES_TPC_OP,
    _GATES_POST_TPC_OP,
    _GEMV_RRMS_BATCH_OP,
    _GEMV_RRMS_SWIZZLED_OP,
) = _load_mhc_tpc_ops()


def _gemv_rrms_op(n_tokens: int):
    """Batched (N>=2) decode uses the parallel-accumulator GEMV variant."""
    if n_tokens >= 2 and _GEMV_RRMS_BATCH_OP is not None:
        return _GEMV_RRMS_BATCH_OP
    return _GEMV_RRMS_TPC_OP


def _sinkhorn4_tpc(comb: torch.Tensor, sinkhorn_iters: int, eps: float) -> torch.Tensor | None:
    """Return TPC Sinkhorn output for 4x4 gates, or None to use the Python loop."""
    if _SINKHORN_TPC_OP is None:
        return None
    if sinkhorn_iters != _SINKHORN_TPC_ITERS or eps != _SINKHORN_TPC_EPS:
        return None
    if comb.device.type != "hpu" or comb.dtype != torch.float32:
        return None
    if comb.ndim != 3 or comb.shape[0] < 1 or comb.shape[0] > _TPC_MAX_TOKENS:
        return None
    return _SINKHORN_TPC_OP((torch.softmax(comb, dim=-1) + eps).contiguous())


def _row_sum_4(c: torch.Tensor) -> torch.Tensor:
    return c[..., :, 0:1] + c[..., :, 1:2] + c[..., :, 2:3] + c[..., :, 3:4]


def _col_sum_4(c: torch.Tensor) -> torch.Tensor:
    return c[..., 0:1, :] + c[..., 1:2, :] + c[..., 2:3, :] + c[..., 3:4, :]


def _max_4(c: torch.Tensor) -> torch.Tensor:
    return torch.maximum(
        torch.maximum(c[..., :, 0:1], c[..., :, 1:2]),
        torch.maximum(c[..., :, 2:3], c[..., :, 3:4]),
    )


def hc_mixes(
    h: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    norm_eps: float,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(pre, post, comb)`` for the trunk ``h`` of shape ``[N, hc, H]``.

    ``pre``/``post`` are ``[N, hc, 1]`` and ``comb`` is ``[N, hc, hc]``.
    """
    hc = h.size(-2)
    if h.dim() != 3:
        raise ValueError(f"hc_mixes expects h [N, hc, H], got {tuple(h.shape)}")
    if (
        _GEMV_RRMS_TPC_OP is not None
        and hc == 4
        and 1 <= h.shape[0] <= 64
        and h.dtype == torch.bfloat16
        and h.device.type == "hpu"
        and fn.dtype == torch.float32
        and scale.dtype == torch.float32
        and base.dtype == torch.float32
        and sinkhorn_iters == _SINKHORN_TPC_ITERS
        and eps == _SINKHORN_TPC_EPS
    ):
        out25 = _gemv_rrms_op(h.shape[0])(h.flatten(1).contiguous(), fn, norm_eps)
        mix_rows = (2 + hc) * hc
        mixes = out25[:, :mix_rows].contiguous()
        rrms = out25[:, mix_rows : mix_rows + 1].contiguous()
        gates = _GATES_TPC_OP(mixes, rrms, scale.reshape(-1).contiguous(), base.reshape(-1).contiguous())
        n_tokens = h.shape[0]
        pre = gates[:, :hc].reshape(n_tokens, hc, 1)
        post = gates[:, hc : 2 * hc].reshape(n_tokens, hc, 1)
        comb = gates[:, 2 * hc :].reshape(n_tokens, hc, hc)
        return pre, post, comb
    flat = h.flatten(1).float()
    norm = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    fn_f = fn.float()
    if flat.shape[0] == 1:
        mixes = torch.mv(fn_f, flat[0]).unsqueeze(0) * norm
    else:
        mixes = torch.mm(flat, fn_f.T) * norm

    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(-1, hc, hc)

    if hc == 4:
        tpc_comb = _sinkhorn4_tpc(comb, sinkhorn_iters, eps)
        if tpc_comb is not None:
            comb = tpc_comb
        else:
            comb = torch.exp(comb - _max_4(comb))
            comb = comb / _row_sum_4(comb) + eps
            comb = comb / (_col_sum_4(comb) + eps)
            for _ in range(sinkhorn_iters - 1):
                comb = comb / (_row_sum_4(comb) + eps)
                comb = comb / (_col_sum_4(comb) + eps)
    else:
        comb = torch.exp(comb - comb.amax(-1, keepdim=True))
        comb = comb / comb.sum(-1, keepdim=True) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre.unsqueeze(-1), post.unsqueeze(-1), comb


def hc_pre(h: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """Weighted sum of the ``hc`` streams: ``[N, hc, H]`` x ``[N, hc, 1]`` -> ``[N, H]``."""
    if h.dim() != 3 or mix.dim() != 3:
        raise ValueError(f"hc_pre expects h [N, hc, H] and mix [N, hc, 1], got {tuple(h.shape)} {tuple(mix.shape)}")
    n_tokens, hc, hidden = h.shape
    out = torch.matmul(
        mix.float().reshape(n_tokens, 1, hc),
        h.float().reshape(n_tokens, hc, hidden),
    ).squeeze(1)
    return to_bf16(out) if h.dtype == torch.bfloat16 else out


def hc_post(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Mix a sublayer output ``y [N, H]`` back into ``residual [N, hc, H]``."""
    if y.dim() != 2 or residual.dim() != 3:
        raise ValueError(
            f"hc_post unexpected y={tuple(y.shape)} residual={tuple(residual.shape)} "
            f"post={tuple(post.shape)} comb={tuple(comb.shape)}"
        )
    mixed = torch.matmul(comb.transpose(-1, -2), residual.float())
    out = y.float().unsqueeze(-2) * post.float() + mixed
    return to_bf16(out) if residual.dtype == torch.bfloat16 else out


def expand_to_mhc(hidden: torch.Tensor, hc_mult: int) -> torch.Tensor:
    return hidden.unsqueeze(-2).expand(*hidden.shape[:-1], hc_mult, hidden.shape[-1]).contiguous()

def collapsed_decode_available(hidden: torch.Tensor, hc_mult: int) -> bool:
    """Whether the collapsed decode path (gates_post) can be used for this token batch."""
    return (
        _GATES_POST_TPC_OP is not None
        and _GEMV_RRMS_TPC_OP is not None
        and _GATES_TPC_OP is not None
        and hc_mult == 4
        and hidden.dim() == 2
        and 1 <= hidden.shape[0] <= 8
        and hidden.dtype == torch.bfloat16
        and hidden.device.type == "hpu"
    )


def hc_mixes_gates(
    h: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    norm_eps: float,
    sinkhorn_iters: int,
    eps: float,
    fn_swizzled: torch.Tensor | None = None,
):
    """Decode mHC gates tensor [N, 24] (pre, post, comb) for N <= 8, or None."""
    if (
        _GEMV_RRMS_TPC_OP is None
        or _GATES_TPC_OP is None
        or h.dim() != 3
        or not (1 <= h.shape[0] <= 8)
        or h.size(-2) != 4
        or h.dtype != torch.bfloat16
        or h.device.type != "hpu"
        or fn.dtype != torch.float32
        or scale.dtype != torch.float32
        or base.dtype != torch.float32
        or sinkhorn_iters != _SINKHORN_TPC_ITERS
        or eps != _SINKHORN_TPC_EPS
    ):
        return None
    if fn_swizzled is not None and h.shape[0] >= 2 and _GEMV_RRMS_SWIZZLED_OP is not None:
        out25 = _GEMV_RRMS_SWIZZLED_OP(h.flatten(1).contiguous(), fn_swizzled, norm_eps)
    else:
        out25 = _gemv_rrms_op(h.shape[0])(h.flatten(1).contiguous(), fn, norm_eps)
    mixes = out25[:, :24].contiguous()
    rrms = out25[:, 24:25].contiguous()
    return _GATES_TPC_OP(
        mixes, rrms, scale.reshape(-1).contiguous(), base.reshape(-1).contiguous()
    )


def hc_post_collapse(y: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor | None):
    """Fused hc_post + next hc_pre; returns (residual_new, collapsed) or None."""
    if _GATES_POST_TPC_OP is None or gates is None:
        return None
    n_tokens = y.shape[0] if y.dim() == 2 else 0
    if not (1 <= n_tokens <= 8) or residual.dim() != 3 or residual.shape[0] != n_tokens:
        return None
    return _GATES_POST_TPC_OP(y.contiguous(), residual.contiguous(), gates.contiguous())
