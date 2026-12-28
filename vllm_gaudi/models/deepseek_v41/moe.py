# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 routed + shared MoE for HPU."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)

from .linear import HpuV41Linear
from .ops import fast_per_row_fp8_cast, fp8_gemm, swiglu, tp_all_reduce_fast

_MXFP4_FP8_E4M3_BITS = (
    0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
    0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC,
)
_N256_DF_PREFETCH_OP = (
    "custom_deepseek_v41_expert_n256_moe_prequant_direct_finalize_prefetch_w2_fp8_gaudi2"
)
_N256_TOKEN_WIDE_OP = "custom_deepseek_v41_expert_n256_moe_token_wide_sat_fp8_gaudi2"
_TPC_MOE_OP_LIBRARY_ENV = "VLLM_HPU_DSV41_TPC_MOE_LIBRARY"
_DEFAULT_TPC_MOE_OP_LIBRARY = "/work/build_tpc/hpu_dsv41_moe_pt2.so"
_TPC_KERNEL_DB_NAME = "libdeepseek_v4_gaudi2_kernels.so"
_NATIVE_MOE_CHUNK_SIZE = int(os.environ.get("VLLM_HPU_DSV41_MOE_CHUNK", "128"))
_N256_AVAILABLE: bool | None = None
_ROUTER_OP_NAME = "custom_deepseek_v41_router_logits_top6_gaudi2"
_ROUTER_OP = None
_ROUTER_OP_CHECKED = False


def _router_op():
    """Fused TPC router (sqrt-softplus + bias top-6 + normalize * 1.5), or None."""
    global _ROUTER_OP, _ROUTER_OP_CHECKED
    if _ROUTER_OP_CHECKED:
        return _ROUTER_OP
    _ROUTER_OP_CHECKED = True
    try:
        library = os.environ.get(_TPC_MOE_OP_LIBRARY_ENV, _DEFAULT_TPC_MOE_OP_LIBRARY)
        if (
            library
            and os.path.isfile(library)
            and _TPC_KERNEL_DB_NAME in os.environ.get("GC_KERNEL_PATH", "")
        ):
            import habana_frameworks.torch  # noqa: F401
            if torch.hpu.is_available():
                torch.ops.load_library(library)
        op = getattr(torch.ops.custom_op, _ROUTER_OP_NAME, None)
        _ROUTER_OP = op if callable(op) else None
    except Exception:
        _ROUTER_OP = None
    return _ROUTER_OP


def _n256_available() -> bool:
    global _N256_AVAILABLE
    if _N256_AVAILABLE is None:
        mode = os.environ.get("VLLM_HPU_DSV41_MOE_N256", "auto").strip().lower()
        if mode in ("0", "false", "no", "off"):
            _N256_AVAILABLE = False
            return False
        library = os.environ.get(_TPC_MOE_OP_LIBRARY_ENV, _DEFAULT_TPC_MOE_OP_LIBRARY)
        if (
            library
            and os.path.isfile(library)
            and _TPC_KERNEL_DB_NAME in os.environ.get("GC_KERNEL_PATH", "")
        ):
            try:
                import habana_frameworks.torch  # noqa: F401
                if torch.hpu.is_available():
                    torch.ops.load_library(library)
            except Exception:
                pass
        try:
            namespace = torch.ops.custom_op
            _N256_AVAILABLE = all(
                hasattr(namespace, name) for name in (_N256_DF_PREFETCH_OP, _N256_TOKEN_WIDE_OP)
            )
        except Exception:
            _N256_AVAILABLE = False
    return _N256_AVAILABLE


def _n256_q16(packed):
    """MXFP4 E2M1 pairs ``uint8 [N, K/2]`` -> ``int16 [N/128, K*32]`` block stream."""
    import numpy as np

    rows, k_bytes = packed.shape
    stream = packed.reshape(rows // 128, 64, 2, k_bytes).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(stream).view("<i2").reshape(rows // 128, k_bytes * 64)


def _n256_s16(scales):
    """E8M0 codes ``uint8 [N, K/32]`` -> ``uint16 [N/128, (K/32)*128]`` (code << 7)."""
    import numpy as np

    rows, groups = scales.shape
    values = (scales.astype(np.int16) << 7).reshape(rows // 128, 128, groups).transpose(0, 2, 1)
    return np.ascontiguousarray(values).reshape(rows // 128, groups * 128).view("<u2")


def _n256_prepare_expert(q16, s16):
    """Build 1Cat N256 decode planes ``(q, planes, channel, sat_ok)`` for one matrix."""
    import numpy as np

    blocks, stream = q16.shape
    if blocks % 2 or stream % 4096:
        raise ValueError(f"unsupported N256 expert shape {q16.shape}")
    k = stream // 32
    n = blocks * 128
    groups = stream // 1024
    codes = (s16.reshape(blocks, groups, 128) >> 7).astype(np.int16)
    raw = q16.view(np.uint8).reshape(blocks, groups, 16, 128)
    maximum = np.maximum((raw & 7).max(2), ((raw >> 4) & 7).max(2))
    offsets = np.array([-32000, -8, -7, -7, -6, -6, -5, -5], dtype=np.int16)
    exponent = (codes - 127 + offsets[maximum]).max(1)
    nonzero = maximum != 0
    exponent[np.all(~nonzero, axis=1)] = 0
    delta = codes - 127 - exponent[:, None, :]
    if ((delta < -5) & nonzero).any():
        raise ValueError("MXFP4 expert exceeds the N256 FP8 base-LUT scale range")
    channels = np.ascontiguousarray(((exponent + 127) << 7).astype("<u2"))
    raw2 = q16.view(np.uint8).reshape(blocks, k // 2, 128)
    packed = np.empty((blocks // 2, k, 128), dtype=np.uint8)
    for half in range(2):
        rows = raw2[half::2]
        low = rows[..., 0::2]
        high = rows[..., 1::2]
        packed[:, 0::2, half * 64:(half + 1) * 64] = (low & 15) | ((high & 15) << 4)
        packed[:, 1::2, half * 64:(half + 1) * 64] = (low >> 4) | (high & 240)
    q = packed.view("<i2").reshape(n // 256, k * 64)
    scale_codes = (s16.reshape(blocks, k // 32, 128) >> 7).astype(np.uint8)
    original = scale_codes.reshape(blocks // 2, 2, k // 32, 128).transpose(0, 2, 1, 3).reshape(
        n // 256, k // 32, 256)
    channel = channels.reshape(n // 256, 256)
    channel_code = (channel >> 7).astype(np.int16)
    plane_offsets = np.ascontiguousarray(
        ((original.astype(np.int16) - channel_code[:, None, :]) * 8).astype(np.uint8))
    planes = np.concatenate((original, plane_offsets), axis=-1).view("<i2").reshape(n // 256, k * 8)
    signed = plane_offsets.view(np.int8)
    sat_ok = bool(np.all((signed >= -40) & (signed <= 48)))
    return q, planes, channel, sat_ok



_N256_AVAILABLE = _n256_available()

class HpuV41MoE(nn.Module):
    def __init__(self, vllm_config, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        parallel = vllm_config.parallel_config
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.intermediate_size = int(config.moe_intermediate_size)
        self.n_routed_experts = int(config.n_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.routed_scaling_factor = float(getattr(config, "routed_scaling_factor", 1.0))
        self.swiglu_limit = float(getattr(config, "swiglu_limit", 10.0))
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self._use_grouped_moe = bool(vllm_config.model_config.enforce_eager)

        ep_group = get_ep_group()
        self.ep_size = int(ep_group.world_size)
        self.ep_rank = int(ep_group.rank_in_group)
        if not parallel.enable_expert_parallel or self.ep_size != self.tp_size:
            raise ValueError(
                "HpuDeepseekV41 requires --enable-expert-parallel with EP size == TP size "
                f"(got EP={self.ep_size}, TP={self.tp_size}, enable_expert_parallel="
                f"{parallel.enable_expert_parallel})"
            )
        if self.n_routed_experts % self.ep_size != 0:
            raise ValueError(f"{self.n_routed_experts} experts not divisible by EP={self.ep_size}")
        self.n_local_experts = self.n_routed_experts // self.ep_size
        self.ep_start = self.ep_rank * self.n_local_experts

        shared_i = self.intermediate_size // self.tp_size
        if shared_i * self.tp_size != self.intermediate_size:
            raise ValueError(
                f"moe_intermediate_size={self.intermediate_size} not divisible by TP={self.tp_size}"
            )
        self.shared_i = shared_i

        self.gate_weight = nn.Parameter(
            torch.empty(self.n_routed_experts, self.hidden_size, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.gate_bias = nn.Parameter(
            torch.empty(self.n_routed_experts, dtype=torch.float32), requires_grad=False
        )
        self.gate_bias_vl = nn.Parameter(
            torch.empty(self.n_routed_experts, dtype=torch.float32), requires_grad=False
        )
        self.shared_gate_up = HpuV41Linear(
            self.hidden_size, 2 * shared_i, quantized=True
        )
        self.shared_down = HpuV41Linear(shared_i, self.hidden_size, quantized=True)

        self.w13_weight = nn.Parameter(
            torch.empty(
                self.n_local_experts,
                2 * self.intermediate_size,
                self.hidden_size,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        self.w13_scale = nn.Parameter(
            torch.empty(self.n_local_experts, 2 * self.intermediate_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                self.n_local_experts,
                self.hidden_size,
                self.intermediate_size,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        self.w2_scale = nn.Parameter(
            torch.empty(self.n_local_experts, self.hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        self._w13_views = None
        self._w2_views = None
        self._w13_scale_views = None
        self._w2_scale_views = None
        self._n256_blocks13 = (2 * self.intermediate_size) // 256
        self._n256_blocks2 = self.hidden_size // 256
        self.q13_weight = None
        self.s13_weight = None
        self.ch13_weight = None
        self.q2_weight = None
        self.s2_weight = None
        self.ch2_weight = None
        self.n256_lookup = None
        self._n256_loads = 0
        self._n256_sat_ok = True
        self._n256_ready = False
        self._fp8_loads = 0
        self._n256_mode = os.environ.get("VLLM_HPU_DSV41_MOE_N256", "auto").strip().lower()

    def finalize(self) -> None:
        self._n256_mode = os.environ.get("VLLM_HPU_DSV41_MOE_N256", "auto").strip().lower()
        self.shared_gate_up.finalize()
        self.shared_down.finalize()
        self._ensure_native_views()

    def _ensure_native_views(self) -> None:
        if self._w13_views is None or self._w13_views[0].device != self.w13_weight.device:
            self._w13_views = tuple(self.w13_weight[i] for i in range(self.n_local_experts))
            self._w2_views = tuple(self.w2_weight[i] for i in range(self.n_local_experts))
            self._w13_scale_views = tuple(self.w13_scale[i] for i in range(self.n_local_experts))
            self._w2_scale_views = tuple(self.w2_scale[i] for i in range(self.n_local_experts))

    def load_expert_weight(self, expert_id: int, which: str, weight: torch.Tensor, scale: torch.Tensor) -> None:
        """Store a converted FP8 expert matrix into this rank's local slot."""
        if expert_id < self.ep_start or expert_id >= self.ep_start + self.n_local_experts:
            return
        local = expert_id - self.ep_start
        if which in ("w1", "w3"):
            offset = 0 if which == "w1" else self.intermediate_size
            self.w13_weight[local, offset : offset + self.intermediate_size].copy_(weight)
            self.w13_scale[local, offset : offset + self.intermediate_size].copy_(scale)
        elif which == "w2":
            self.w2_weight[local].copy_(weight)
            self.w2_scale[local].copy_(scale)
        else:
            raise ValueError(which)
        self._fp8_loads += 1

    def _ensure_n256_buffers(self) -> None:
        if self.q13_weight is not None:
            return
        device = self.w13_weight.device
        experts = self.n_local_experts
        self.q13_weight = torch.zeros(
            experts, self._n256_blocks13, self.hidden_size * 64, dtype=torch.int16, device=device)
        self.s13_weight = torch.zeros(
            experts, self._n256_blocks13, self.hidden_size * 8, dtype=torch.int16, device=device)
        self.ch13_weight = torch.zeros(
            experts, self._n256_blocks13, 256, dtype=torch.bfloat16, device=device)
        self.q2_weight = torch.zeros(
            experts, self._n256_blocks2, self.intermediate_size * 64, dtype=torch.int16, device=device)
        self.s2_weight = torch.zeros(
            experts, self._n256_blocks2, self.intermediate_size * 8, dtype=torch.int16, device=device)
        self.ch2_weight = torch.zeros(
            experts, self._n256_blocks2, 256, dtype=torch.bfloat16, device=device)
        lookup = torch.tensor(_MXFP4_FP8_E4M3_BITS * 16, dtype=torch.uint8)
        self.n256_lookup = lookup.view(torch.bfloat16).to(device)

    def load_expert_weight_mxfp4(
        self, expert_id: int, which: str, packed: torch.Tensor, scale: torch.Tensor
    ) -> None:
        """Store one checkpoint MXFP4 matrix in the 1Cat N256 decode layout.

        ``packed`` is uint8 [out, in/2] E2M1 pairs and ``scale`` is uint8
        [out, in/32] E8M0 codes, exactly as read from the checkpoint.
        """
        import numpy as np

        if expert_id < self.ep_start or expert_id >= self.ep_start + self.n_local_experts:
            return
        local = expert_id - self.ep_start
        self._ensure_n256_buffers()
        packed_np = np.ascontiguousarray(packed.detach().cpu().view(torch.uint8).numpy())
        scale_np = np.ascontiguousarray(scale.detach().cpu().view(torch.uint8).numpy())
        device = self.q13_weight.device
        if which in ("w1", "w3"):
            if packed_np.shape != (self.intermediate_size, self.hidden_size // 2) or scale_np.shape != (
                self.intermediate_size, self.hidden_size // 32
            ):
                raise ValueError(f"unsupported {which} MXFP4 shapes {packed_np.shape} {scale_np.shape}")
            q, planes, channel, sat_ok = _n256_prepare_expert(_n256_q16(packed_np), _n256_s16(scale_np))
            half = self._n256_blocks13 // 2
            offset = 0 if which == "w1" else half
            self.q13_weight[local, offset:offset + half].copy_(torch.from_numpy(q).to(device))
            self.s13_weight[local, offset:offset + half].copy_(torch.from_numpy(planes).to(device))
            ch = torch.from_numpy(np.ascontiguousarray(channel).view(np.int16)).view(torch.bfloat16)
            self.ch13_weight[local, offset:offset + half].copy_(ch.to(device))
        elif which == "w2":
            if packed_np.shape != (self.hidden_size, self.intermediate_size // 2) or scale_np.shape != (
                self.hidden_size, self.intermediate_size // 32
            ):
                raise ValueError(f"unsupported w2 MXFP4 shapes {packed_np.shape} {scale_np.shape}")
            q, planes, channel, sat_ok = _n256_prepare_expert(_n256_q16(packed_np), _n256_s16(scale_np))
            self.q2_weight[local].copy_(torch.from_numpy(q).to(device))
            self.s2_weight[local].copy_(torch.from_numpy(planes).to(device))
            ch = torch.from_numpy(np.ascontiguousarray(channel).view(np.int16)).view(torch.bfloat16)
            self.ch2_weight[local].copy_(ch.to(device))
        else:
            raise ValueError(which)
        self._n256_sat_ok = self._n256_sat_ok and sat_ok
        self._n256_loads += 1
        if self._n256_loads >= 3 * self.n_local_experts:
            self._n256_ready = bool(self._n256_sat_ok)

    def _native_routed_experts(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        self._ensure_native_views()
        # Standard vllm-gaudi EP convention: pass the global routing table and the
        # global expert range; the fused MoE op filters to [experts_min, experts_max]
        # and indexes the local weight list relative to experts_min. With
        # total_experts + chunk_size set the kernel schedules expert chunks
        # efficiently (bit-identical to the local-id routing it replaces).
        safe_indices = indices.to(torch.int64).contiguous()
        safe_weights = weights.to(torch.bfloat16).contiguous()
        experts_min = self.ep_start
        experts_max = self.ep_start + self.n_local_experts - 1
        chunk_size = _NATIVE_MOE_CHUNK_SIZE

        def run_rows(a: torch.Tensor, scale: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.ops.hpu.mixture_of_experts.fp8_fused_weights_dynamic(
                hidden_states=a,
                expert_routing_table=idx,
                router_weights=w,
                w12=self._w13_views,
                w3=self._w2_views,
                d_scale_hidden_states=scale,
                d_scale_w12=self._w13_scale_views,
                d_scale_w3=self._w2_scale_views,
                permuted_weights=True,
                activation="silu",
                experts_min=experts_min,
                experts_max=experts_max,
                chunk_size=chunk_size,
                total_experts=self.n_routed_experts,
            )

        max_rows = 8192
        n_rows = x_fp8.shape[0]
        if n_rows <= max_rows:
            return run_rows(x_fp8, x_scale, safe_indices, safe_weights)
        chunks = []
        for start in range(0, n_rows, max_rows):
            stop = min(start + max_rows, n_rows)
            chunks.append(
                run_rows(
                    x_fp8[start:stop],
                    x_scale[start:stop],
                    safe_indices[start:stop],
                    safe_weights[start:stop],
                )
            )
        return torch.cat(chunks, dim=0)

    def _n256_routed_experts(
        self,
        x2: torch.Tensor,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """1Cat N256 MXFP4 decode: only the routed slots are decoded on chip."""
        local_ids = indices - self.ep_start
        in_local = (local_ids >= 0) & (local_ids < self.n_local_experts)
        sentinel = torch.full_like(local_ids, self.n_local_experts)
        safe_ids = torch.where(in_local, local_ids, sentinel).to(torch.int32).contiguous()
        safe_weights = torch.where(
            in_local, weights, torch.zeros_like(weights)
        ).to(torch.float32).contiguous()
        namespace = torch.ops.custom_op
        if x2.shape[0] == 1:
            operation = getattr(namespace, _N256_DF_PREFETCH_OP)
        else:
            operation = getattr(namespace, _N256_TOKEN_WIDE_OP)
        return operation(
            x2.contiguous(),
            safe_ids,
            safe_weights,
            self.q13_weight,
            self.q2_weight,
            self.s13_weight,
            self.s2_weight,
            self.n256_lookup,
            self.ch13_weight,
            self.ch2_weight,
            x_fp8,
            x_scale,
            True,
        ).float()

    def _grouped_routed_experts(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Fixed-capacity batched FP8 MoE with a lossless overflow pass per expert."""
        device = x_fp8.device
        n_tokens, top_k = indices.shape
        n_local = self.n_local_experts
        routes = n_tokens * top_k
        out = torch.zeros(n_tokens, self.hidden_size, dtype=torch.float32, device=device)
        if routes == 0:
            return out

        local_ids = indices - self.ep_start
        in_local = (local_ids >= 0) & (local_ids < n_local)
        flat_local = torch.where(
            in_local.reshape(-1), local_ids.reshape(-1), torch.full_like(local_ids.reshape(-1), n_local)
        ).to(torch.int32)
        expert_range = torch.arange(n_local, dtype=torch.int32, device=device)
        counts = (flat_local[None] == expert_range[:, None]).sum(-1, dtype=torch.int32)
        max_count = int(counts.max().item())
        if max_count == 0:
            return out

        expected = max(1, (n_tokens * top_k + self.n_routed_experts - 1) // self.n_routed_experts)
        cap = max(32, ((expected * 3 // 2 + 15) // 16) * 16)
        route_starts = counts.cumsum(0, dtype=torch.int32) - counts
        route_arange = torch.arange(routes, dtype=torch.int32, device=device)
        keys = flat_local * routes + route_arange
        order = keys.sort().values.remainder(routes).long()
        weights_flat = weights.reshape(-1).float()
        x_u8 = x_fp8.view(torch.uint8)
        window = torch.arange(cap, dtype=torch.int32, device=device)

        # The first cap routes of every expert run as one batched 3D grouped GEMM.
        valid = window[None, :] < counts[:, None]
        sorted_pos = (route_starts[:, None] + window[None, :]).clamp(0, routes - 1).long()
        slot = order.index_select(0, sorted_pos.reshape(-1)).reshape(n_local, cap)
        flat_slot = slot.reshape(-1)
        tok = (flat_slot // top_k).long()
        router_weights = torch.where(
            valid.reshape(-1), weights_flat.index_select(0, flat_slot), 0.0
        )
        a_fp8 = x_u8.index_select(0, tok).reshape(
            n_local, cap, self.hidden_size
        ).view(torch.float8_e4m3fn)
        a_scale = x_scale.index_select(0, tok).reshape(n_local, cap, 1)
        gate_up = torch.ops.hpu.fp8_gemm_v2(
            a_fp8,
            False,
            self.w13_weight,
            True,
            None,
            torch.bfloat16,
            a_scale,
            self.w13_scale.unsqueeze(1),
            None,
            False,
        )
        mid = swiglu(gate_up, self.swiglu_limit)
        mid_fp8, mid_scale = fast_per_row_fp8_cast(
            mid.reshape(n_local * cap, self.intermediate_size)
        )
        down = torch.ops.hpu.fp8_gemm_v2(
            mid_fp8.reshape(n_local, cap, self.intermediate_size),
            False,
            self.w2_weight,
            True,
            None,
            torch.bfloat16,
            mid_scale.reshape(n_local, cap, 1),
            self.w2_scale.unsqueeze(1),
            None,
            False,
        )
        contrib = down.reshape(n_local * cap, self.hidden_size).float() * router_weights.unsqueeze(-1)
        out.index_add_(0, tok, contrib)

        if max_count > cap:
            counts_cpu = counts.cpu().tolist()
            heavy_chunk = max(cap, 256)
            heavy_window = torch.arange(heavy_chunk, dtype=torch.int32, device=device)
            route_starts_cpu = [0]
            for count in counts_cpu:
                route_starts_cpu.append(route_starts_cpu[-1] + count)
            blocks = []
            for expert, count in enumerate(counts_cpu):
                for offset in range(cap, count, heavy_chunk):
                    blocks.append((expert, offset, count))
            block_chunk = 32
            w13_u8 = self.w13_weight.view(torch.uint8)
            w2_u8 = self.w2_weight.view(torch.uint8)
            for start in range(0, len(blocks), block_chunk):
                chunk = blocks[start : start + block_chunk]
                valid_blocks = len(chunk)
                while len(chunk) < block_chunk:
                    chunk.append((0, 0, 0))
                owners = torch.tensor([item[0] for item in chunk], dtype=torch.int64, device=device)
                offsets = torch.tensor([item[1] for item in chunk], dtype=torch.int32, device=device)
                counts_t = torch.tensor([item[2] for item in chunk], dtype=torch.int32, device=device)
                starts_t = torch.tensor(
                    [route_starts_cpu[item[0]] for item in chunk], dtype=torch.int32, device=device
                )
                r_idx = offsets[:, None] + heavy_window[None, :]
                valid = r_idx < counts_t[:, None]
                pos = (starts_t[:, None] + r_idx).clamp(0, routes - 1).long()
                slot = order.index_select(0, pos.reshape(-1)).reshape(block_chunk, heavy_chunk)
                flat_slot = slot.reshape(-1)
                tok_b = (flat_slot // top_k).long()
                rw_b = torch.where(
                    valid.reshape(-1), weights_flat.index_select(0, flat_slot), 0.0
                )
                a_b = x_u8.index_select(0, tok_b).reshape(
                    block_chunk, heavy_chunk, self.hidden_size
                ).view(torch.float8_e4m3fn)
                s_b = x_scale.index_select(0, tok_b).reshape(block_chunk, heavy_chunk, 1)
                w13_b = w13_u8.index_select(0, owners).view(torch.float8_e4m3fn)
                s13_b = self.w13_scale.index_select(0, owners).unsqueeze(1)
                gu_b = torch.ops.hpu.fp8_gemm_v2(
                    a_b,
                    False,
                    w13_b,
                    True,
                    None,
                    torch.bfloat16,
                    s_b,
                    s13_b,
                    None,
                    False,
                )
                mid_b = swiglu(gu_b, self.swiglu_limit)
                mf_b, ms_b = fast_per_row_fp8_cast(
                    mid_b.reshape(block_chunk * heavy_chunk, self.intermediate_size)
                )
                w2_b = w2_u8.index_select(0, owners).view(torch.float8_e4m3fn)
                s2_b = self.w2_scale.index_select(0, owners).unsqueeze(1)
                down_b = torch.ops.hpu.fp8_gemm_v2(
                    mf_b.reshape(block_chunk, heavy_chunk, self.intermediate_size),
                    False,
                    w2_b,
                    True,
                    None,
                    torch.bfloat16,
                    ms_b.reshape(block_chunk, heavy_chunk, 1),
                    s2_b,
                    None,
                    False,
                )
                out.index_add_(
                    0,
                    tok_b,
                    down_b.reshape(block_chunk * heavy_chunk, self.hidden_size).float()
                    * rw_b.unsqueeze(-1),
                )
        return out

    def _reference_routed_experts(
        self,
        x2: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        n_tokens = x2.shape[0]
        out = torch.zeros(n_tokens, self.hidden_size, dtype=torch.float32, device=x2.device)
        local_ids = indices - self.ep_start
        in_local = (local_ids >= 0) & (local_ids < self.n_local_experts)
        flat = local_ids[in_local]
        if flat.numel() > 0:
            try:
                active = torch.unique(flat).tolist()
            except Exception:
                active = list(range(self.n_local_experts))
        else:
            active = []

        for local_e in active:
            gid = self.ep_start + int(local_e)
            mask = indices == gid
            tok_idx, slot_idx = mask.nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            x_e = x2.index_select(0, tok_idx)
            xf, xs = fast_per_row_fp8_cast(x_e)
            gate_up = fp8_gemm(
                xf, xs, self.w13_weight[local_e], self.w13_scale[local_e]
            )
            mid = swiglu(gate_up, self.swiglu_limit)
            mf, ms = fast_per_row_fp8_cast(mid)
            down = fp8_gemm(mf, ms, self.w2_weight[local_e], self.w2_scale[local_e])
            w = weights[tok_idx, slot_idx].float().unsqueeze(1)
            out.index_add_(0, tok_idx, down.float() * w)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, self.hidden_size)

        logits = F.linear(x2, self.gate_weight).float()
        router_op = _router_op()
        if (
            router_op is not None
            and self.n_routed_experts == 384
            and self.top_k == 6
            and abs(self.routed_scaling_factor - 1.5) < 1e-6
            and x.device.type == "hpu"
        ):
            mask = torch.zeros(logits.shape[0], dtype=torch.bool, device=logits.device)
            ids, weights = router_op(
                logits.contiguous(),
                self.gate_bias.contiguous(),
                self.gate_bias_vl.contiguous(),
                mask,
            )
            indices = ids.to(torch.int64)
        else:
            scores = F.softplus(logits).sqrt()
            selection = scores + self.gate_bias
            indices = selection.topk(self.top_k, dim=-1).indices
            weights = scores.gather(1, indices)
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * self.routed_scaling_factor

        native_mode = os.environ.get("VLLM_HPU_DSV41_MOE_NATIVE", "auto").strip().lower()
        if native_mode in ("0", "false", "no"):
            use_native = False
        elif native_mode in ("1", "true", "yes", "always"):
            use_native = True
        elif torch.compiler.is_compiling():
            use_native = True
        else:
            use_native = x2.shape[0] >= 16
        use_native = use_native and x.device.type == "hpu"

        n256_mode = self._n256_mode
        # m=1 is the C1 decode bucket where the token-wide N256 pipeline wins;
        # wider buckets stay on the FP8 path unless FP8 weights are absent.
        fp8_absent = self._fp8_loads == 0
        use_n256 = (
            self._n256_ready
            and n256_mode not in ("0", "false", "no")
            and x.device.type == "hpu"
            and (
                (x2.shape[0] == 1 and self.top_k == 6)
                or (fp8_absent and x2.shape[0] <= 6 and self.top_k == 6)
            )
            and self.hidden_size == 5120
            and self.intermediate_size == 2304
            and _n256_available()
        )
        x_fp8 = x_scale = None
        if fp8_absent and use_native and not use_n256:
            raise RuntimeError(
                "HpuV41MoE has only MXFP4 N256 expert weights (no FP8 copies); "
                "token buckets above 6 require the FP8 weights for prefill"
            )
        if use_n256:
            x_fp8, x_scale = fast_per_row_fp8_cast(x2)
            routed = self._n256_routed_experts(x2, x_fp8, x_scale, indices, weights)
        elif use_native:
            x_fp8, x_scale = fast_per_row_fp8_cast(x2)
            if self._use_grouped_moe and x2.shape[0] >= 16:
                routed = self._grouped_routed_experts(x_fp8, x_scale, indices, weights)
            else:
                routed = self._native_routed_experts(x_fp8, x_scale, indices, weights).float()
        else:
            routed = self._reference_routed_experts(x2, indices, weights)

        shared_gu = self._shared_gate_up(x2, x_fp8, x_scale)
        shared_mid = swiglu(shared_gu, self.swiglu_limit)
        shared_out = self.shared_down(shared_mid)
        out = routed + shared_out.float()
        if self.tp_size > 1:
            out = tp_all_reduce_fast(out, self.tp_size)
        return out.to(x.dtype).reshape(orig_shape)

    def _shared_gate_up(
        self,
        x2: torch.Tensor,
        x_fp8: torch.Tensor | None,
        x_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Reuse the routed path's per-row FP8 activation cast when possible."""
        gate_up = self.shared_gate_up
        if (
            x_fp8 is not None
            and x_scale is not None
            and gate_up.bias is None
            and gate_up.weight.dtype == torch.float8_e4m3fn
            and gate_up.weight_scale is not None
        ):
            return fp8_gemm(x_fp8, x_scale, gate_up.weight, gate_up.weight_scale)
        return gate_up(x2)
