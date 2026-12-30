# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram gating and non-sharded forward path."""

from types import SimpleNamespace

import torch

from vllm_gaudi.models.deepseek_v41.engram import HpuV41Engram


def test_engram_forward_matches_reference_formula():
    torch.manual_seed(0)
    n_tokens, hc_mult, dim = 5, 2, 8
    input_dim = 12
    engram = HpuV41Engram.__new__(HpuV41Engram)
    torch.nn.Module.__init__(engram)
    engram.hc_mult = hc_mult
    engram.n_embed = dim
    engram.eps = 1e-6
    engram.clamp_value = 1e-6
    engram._CHUNK_TOKENS = 2
    engram.wkv = torch.nn.Linear(input_dim, (hc_mult + 1) * dim, bias=False, dtype=torch.bfloat16)
    engram.weight_fused = torch.randn(hc_mult, dim)
    hidden = torch.randn(n_tokens, hc_mult, dim, dtype=torch.bfloat16)
    embeddings = torch.randn(n_tokens, input_dim, dtype=torch.bfloat16)
    table = SimpleNamespace(lookup=lambda rows: embeddings)

    actual = engram.forward(hidden, rows=torch.zeros(n_tokens, 24), host_table=table)

    kv = engram.wkv(embeddings).unflatten(-1, (hc_mult + 1, dim))
    key = kv[:, :hc_mult].float()
    value = kv[:, hc_mult].float()
    stream = hidden.float()
    norm = torch.rsqrt(stream.square().mean(-1) + engram.eps) * torch.rsqrt(
        key.square().mean(-1) + engram.eps
    )
    dot = (stream * engram.weight_fused * key).sum(-1) * norm * (dim**-0.5)
    root = dot.abs().clamp_min(engram.clamp_value).sqrt()
    gate = torch.sigmoid(torch.where(dot < 0, -root, root))
    expected = (stream + gate.unsqueeze(-1) * value.unsqueeze(1)).to(torch.bfloat16)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
