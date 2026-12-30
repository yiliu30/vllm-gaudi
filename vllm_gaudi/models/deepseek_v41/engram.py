# SPDX-License-Identifier: Apache-2.0
"""Engram host-table lookups and gated residual update for HPU."""

from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .linear import HpuV41Linear
from .ops import to_bf16

ENGRAM_EMBED_DIM = 256
ENGRAM_ENTRIES_PER_TOKEN = 24
ENGRAM_BLOCK = 32


class CompressedVocabulary:
    def __init__(self, tokenizer_path: str | Path) -> None:
        from tokenizers import Regex, Tokenizer, normalizers

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        sentinel = "\ue000"
        normalizer = normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), sentinel),
                normalizers.Strip(),
                normalizers.Replace(sentinel, " "),
            ]
        )
        key_to_id: dict[str, int] = {}
        old2new: list[int] = []
        for token_id in range(tokenizer.get_vocab_size()):
            text = tokenizer.decode([token_id], skip_special_tokens=False)
            if "\ufffd" in text:
                key = tokenizer.id_to_token(token_id)
            else:
                key = normalizer.normalize_str(text) or text
            old2new.append(key_to_id.setdefault(key, len(key_to_id)))
        self.lookup_table = np.asarray(old2new, dtype=np.int32)
        self.num_tokens = len(key_to_id)

    def __len__(self) -> int:
        return self.num_tokens


class HostNgramHasher:
    """Per-layer n-gram hashes; must match DeepInfer/gaudi_runtime exactly."""

    def __init__(self, config, compressed_vocab: int) -> None:
        from sympy import isprime

        self.ngram = int(getattr(config, "engram_max_ngram_size", 4))
        self.heads = int(getattr(config, "engram_n_heads", 8))
        bucket = int(getattr(config, "engram_vocab_size", 16_000_000))
        layer_ids = [int(i) for i in getattr(config, "engram_layer_ids", []) or []]
        used: set[int] = set()
        self.primes, self.offsets, self.multipliers = [], [], []
        for layer_id in layer_ids:
            sizes = []
            for _ in range(self.ngram - 1):
                candidate = bucket - 1
                for _ in range(self.heads):
                    candidate += 1
                    while candidate in used or not isprime(candidate):
                        candidate += 1
                    used.add(candidate)
                    sizes.append(candidate)
            self.primes.append(np.array(sizes, dtype=np.int64).reshape(self.ngram - 1, self.heads))
            self.offsets.append(np.cumsum([0, *sizes[:-1]]).astype(np.int64))
            bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
            generator = np.random.default_rng(10007 * layer_id)
            self.multipliers.append(
                generator.integers(low=0, high=bound, size=(self.ngram,), dtype=np.int64) * 2 + 1
            )

    def __call__(self, tokens: np.ndarray) -> list[np.ndarray]:
        """``tokens [N, ngram]`` (current token first) -> per-layer row ids ``[N, 24]``."""
        tokens_i = np.asarray(tokens, dtype=np.int64)
        result = []
        for primes, offsets, multipliers in zip(self.primes, self.offsets, self.multipliers):
            products = tokens_i * multipliers
            rolling, hashes = products[:, 0], []
            for i in range(1, self.ngram):
                rolling = rolling ^ products[:, i]
                hashes.append(rolling[:, None] % primes[i - 1][None, :])
            result.append(np.concatenate(hashes, axis=1) + offsets)
        return result


class _HostShard:
    def __init__(self, path: Path) -> None:
        with open(path, "rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            self.header = json.loads(handle.read(length))
        self.path = path
        self.base = 8 + length
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        if hasattr(mmap, "MADV_RANDOM"):
            try:
                import ctypes

                libc = ctypes.CDLL("libc.so.6")
                libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                libc.madvise(
                    ctypes.c_void_p(self.data.ctypes.data),
                    ctypes.c_size_t(self.data.nbytes),
                    mmap.MADV_RANDOM,
                )
            except Exception:
                pass

    def bytes_of(self, name: str) -> tuple[dict, np.ndarray]:
        info = self.header[name]
        begin, end = info["data_offsets"]
        return info, self.data[self.base + begin : self.base + end]


class HostEngramTable:
    """Read only requested Engram rows through the OS page cache."""

    _BF16_PAIR_LUT: Optional[np.ndarray] = None

    @classmethod
    def _ensure_lut(cls) -> np.ndarray:
        if cls._BF16_PAIR_LUT is None:
            u8 = torch.arange(256, dtype=torch.uint8, device="cpu")
            e4m3_lut = u8.view(torch.float8_e4m3fn).float().cpu().numpy()
            e8m0_lut = u8.view(torch.float8_e8m0fnu).float().cpu().numpy()
            with np.errstate(over="ignore", invalid="ignore"):
                vals = e8m0_lut[:, None] * e4m3_lut[None, :]
                u32 = vals.view(np.uint32)
                rounded = (
                    (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1)))
                    >> np.uint32(16)
                ).astype(np.uint16)
                nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
                cls._BF16_PAIR_LUT = np.where(nan_mask, np.uint16(0x7FC0), rounded)
        return cls._BF16_PAIR_LUT

    def __init__(self, hf_dir: Path, index: dict[str, str], weight_name: str, scale_name: str) -> None:
        self.hf_dir = Path(hf_dir)
        self.index = index
        self.weight_name = weight_name
        self.scale_name = scale_name
        self._shards: dict[str, _HostShard] = {}
        self._cached: Optional[tuple[np.ndarray, np.ndarray, int]] = None
        self._uniform_cache: dict[bytes, np.ndarray] = {}
        self._ensure_lut()

    def _file_of(self, name: str) -> _HostShard:
        shard = self.index[name]
        if shard not in self._shards:
            self._shards[shard] = _HostShard(self.hf_dir / shard)
        return self._shards[shard]

    def _decode(self, row_ids: np.ndarray, w_table: np.ndarray, s_table: np.ndarray) -> np.ndarray:
        lut = self._ensure_lut().reshape(-1)
        w_u8 = w_table[row_ids].reshape(row_ids.size, s_table.shape[1], ENGRAM_BLOCK)
        s_u8 = s_table[row_ids]
        codes = (s_u8[:, :, None].astype(np.uint16) << np.uint16(8)) | w_u8
        return lut[codes].reshape(row_ids.size, -1)

    def lookup(self, indices: np.ndarray) -> torch.Tensor:
        if self._cached is None:
            w_file = self._file_of(self.weight_name)
            s_file = self._file_of(self.scale_name)
            w_info, w_bytes = w_file.bytes_of(self.weight_name)
            s_info, s_bytes = s_file.bytes_of(self.scale_name)
            w_count, w_width = w_info["shape"]
            s_count, s_width = s_info["shape"]
            self._cached = (w_bytes.reshape(w_count, w_width), s_bytes.reshape(s_count, s_width), w_width)
        w_table, s_table, w_width = self._cached
        idx = np.asarray(indices, dtype=np.int64)
        out_shape = (idx.shape[0], idx.shape[1] * w_width)
        flat = idx.reshape(-1)
        if flat.size == 0:
            return torch.empty(out_shape, dtype=torch.bfloat16)
        if np.all(idx == idx[:1]):
            key = idx[0].tobytes()
            cached_row = self._uniform_cache.get(key)
            if cached_row is None:
                cached_row = np.ascontiguousarray(
                    self._decode(idx[0], w_table, s_table).reshape(-1)
                )
                if len(self._uniform_cache) >= 8:
                    self._uniform_cache.clear()
                self._uniform_cache[key] = cached_row
            row = np.broadcast_to(cached_row, out_shape)
            return torch.from_numpy(row.copy()).view(torch.bfloat16)
        if flat.size <= 64:
            rows = self._decode(flat, w_table, s_table).reshape(out_shape)
            return torch.from_numpy(np.ascontiguousarray(rows)).view(torch.bfloat16)
        unique_rows, inverse = np.unique(flat, return_inverse=True)
        decoded = self._decode(unique_rows, w_table, s_table)
        gathered = decoded[inverse].reshape(out_shape)
        return torch.from_numpy(np.ascontiguousarray(gathered)).view(torch.bfloat16)


def _find_tokenizer_path(model_dir: Path) -> Path:
    for candidate in (model_dir / "tokenizer.json", model_dir.parent / "tokenizer.json"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"tokenizer.json not found near {model_dir}")


@torch.compiler.disable
def _host_engram_lookup(table: HostEngramTable, rows: np.ndarray) -> torch.Tensor:
    """Run the numpy/mmap Engram lookup eagerly, outside the compiled graph."""
    return table.lookup(rows)


def _tensor_bytes_view(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float8_e8m0fnu:
        return t.view(torch.uint8)
    return t.view(torch.uint8) if t.element_size() == 1 else t


class HpuV41Engram(nn.Module):
    _CHUNK_TOKENS = 4096
    _COMPILED_MAX_TOKENS = 64
    _COMPILE_ENV = "VLLM_HPU_DSV41_COMPILE_ENGRAM"

    def __init__(self, config, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hc_mult = int(getattr(config, "hc_mult", 4))
        self.n_embed = int(getattr(config, "hidden_size", 5120))
        self.eps = float(getattr(config, "rms_norm_eps", 1e-20))
        self.clamp_value = 1e-6
        self.wkv = HpuV41Linear(
            ENGRAM_ENTRIES_PER_TOKEN * ENGRAM_EMBED_DIM,
            (self.hc_mult + 1) * self.n_embed,
            quantized=True,
        )
        self.q_weight = nn.Parameter(
            torch.empty(self.hc_mult, self.n_embed, dtype=torch.bfloat16), requires_grad=False
        )
        self.k_weight = nn.Parameter(
            torch.empty(self.hc_mult, self.n_embed, dtype=torch.bfloat16), requires_grad=False
        )
        self.weight_fused: Optional[torch.Tensor] = None
        self._compiled_apply = None

    def finalize(self) -> None:
        self.wkv.finalize()
        self.weight_fused = (self.q_weight.float() * self.k_weight.float()).contiguous()

    @staticmethod
    def _tp_info():
        try:
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
                model_parallel_is_initialized,
                tensor_model_parallel_all_gather,
            )
        except Exception:
            return 0, 1, None
        if not model_parallel_is_initialized():
            return 0, 1, None
        return (
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
            tensor_model_parallel_all_gather,
        )

    def _gate(self, stream: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        eps = self.eps
        norm = torch.rsqrt(stream.square().mean(-1) + eps) * torch.rsqrt(
            key.square().mean(-1) + eps
        )
        dot = (stream * self.weight_fused * key).sum(-1) * norm * (self.n_embed**-0.5)
        root = dot.abs().clamp_min(self.clamp_value).sqrt()
        return torch.sigmoid(torch.where(dot < 0, -root, root))

    def _gate_chunked(self, hidden_states: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        n_tokens = hidden_states.shape[0]
        gate = torch.empty(
            (n_tokens, hidden_states.shape[1]), dtype=torch.float32, device=hidden_states.device
        )
        for start in range(0, n_tokens, self._CHUNK_TOKENS):
            stop = min(start + self._CHUNK_TOKENS, n_tokens)
            gate[start:stop] = self._gate(hidden_states[start:stop].float(), key[start:stop])
        return gate

    def _apply_gate(
        self, hidden_states: torch.Tensor, gate: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        n_tokens = hidden_states.shape[0]
        out = torch.empty_like(hidden_states)
        for start in range(0, n_tokens, self._CHUNK_TOKENS):
            stop = min(start + self._CHUNK_TOKENS, n_tokens)
            stream = hidden_states[start:stop].float()
            chunk = stream + gate[start:stop].unsqueeze(-1) * value[start:stop].float().unsqueeze(1)
            out[start:stop] = to_bf16(chunk)
        return out

    def forward(self, hidden_states: torch.Tensor, rows: np.ndarray, host_table: HostEngramTable) -> torch.Tensor:
        n_tokens, hc_mult, hidden = hidden_states.shape
        tp_rank, tp_size, all_gather = self._tp_info()
        use_sp = (
            tp_size > 1
            and all_gather is not None
            and hidden_states.device.type == "hpu"
            and n_tokens >= 128
            and n_tokens % tp_size == 0
            and rows.shape[0] == n_tokens
        )
        if not use_sp:
            embeddings = _host_engram_lookup(host_table, rows).to(hidden_states.device)
            if embeddings.shape[0] != n_tokens:
                raise RuntimeError(
                    f"v41 engram lookup mismatch hidden={tuple(hidden_states.shape)} "
                    f"rows={rows.shape} embeddings={tuple(embeddings.shape)}"
                )
            return self._tensor_forward(hidden_states, embeddings)

        local_tokens = n_tokens // tp_size
        start = tp_rank * local_tokens
        stop = start + local_tokens
        local_rows = rows[start:stop]
        local_hidden = hidden_states[start:stop]
        local_embeddings = _host_engram_lookup(host_table, local_rows).to(hidden_states.device)
        if local_embeddings.shape[0] != local_tokens:
            raise RuntimeError(
                f"v41 sharded engram lookup mismatch hidden={tuple(hidden_states.shape)} "
                f"rows={rows.shape} local_embeddings={tuple(local_embeddings.shape)}"
            )
        local_kv = self.wkv(local_embeddings)
        local_kv = local_kv.unflatten(-1, (hc_mult + 1, hidden))
        local_key = local_kv[:, :hc_mult].float()
        local_value = local_kv[:, hc_mult]
        local_gate = self._gate_chunked(local_hidden, local_key)

        full_value = all_gather(local_value.contiguous(), dim=0)
        full_gate = all_gather(local_gate.contiguous(), dim=0)
        return self._apply_gate(hidden_states, full_gate, full_value)

    def _apply_tensors(self, hidden_states: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        kv = self.wkv(embeddings)
        kv = kv.unflatten(-1, (self.hc_mult + 1, self.n_embed))
        key = kv[:, : self.hc_mult].float()
        value = kv[:, self.hc_mult]
        gate = self._gate_chunked(hidden_states, key)
        return self._apply_gate(hidden_states, gate, value)

    def _tensor_forward(self, hidden_states: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        enabled = os.environ.get(self._COMPILE_ENV, "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        if (
            enabled
            and hidden_states.device.type == "hpu"
            and hidden_states.shape[0] <= self._COMPILED_MAX_TOKENS
        ):
            if self._compiled_apply is None:
                self._compiled_apply = torch.compile(
                    self._apply_tensors,
                    backend="hpu_backend",
                    dynamic=False,
                    fullgraph=True,
                )
            return self._compiled_apply(hidden_states, embeddings)
        return self._apply_tensors(hidden_states, embeddings)
