# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 attention helpers: sink softmax, layer-name rewrite, HPU SDPA sink."""

import pytest
import torch

from vllm_gaudi.models.deepseek_v41.attention import (
    _HpuFusedSDPA,
    _attend_fast,
    _attend_fsdpa,
    replace_layer_index,
)


def _reference_attention(query, keys, valid, sink, scale):
    scores = torch.matmul(query.float(), keys.float().transpose(1, 2)) * scale
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    sink_col = sink.float().view(1, -1, 1).expand(scores.size(0), scores.size(1), 1)
    probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :-1]
    return torch.matmul(probs, keys.float()).to(keys.dtype)


def test_replace_layer_index():
    assert replace_layer_index("model.layers.17.attn", 2) == "model.layers.2.attn"
    with pytest.raises(ValueError):
        replace_layer_index("model.layers.attn", 2)


def test_attend_fast_applies_sink_once_and_handles_all_invalid_rows():
    torch.manual_seed(0)
    batch, heads, head_dim, kv_len = 2, 3, 8, 5
    query = torch.randn(batch, heads, head_dim)
    keys = torch.randn(batch, kv_len, head_dim)
    sink = torch.randn(heads)
    valid = torch.tensor(
        [
            [True, True, False, True, False],
            [False, False, False, False, False],
        ]
    )
    scale = head_dim**-0.5

    actual = _attend_fast(query, keys, valid, sink, scale)
    expected = _reference_attention(query, keys, valid, sink, scale)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]), rtol=0, atol=0)


def _hpu_available():
    try:
        return hasattr(torch, "hpu") and torch.hpu.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _hpu_available() or _HpuFusedSDPA is None, reason="HPU fused SDPA unavailable")
def test_attend_fsdpa_matches_sink_reference_on_hpu():
    torch.manual_seed(1)
    batch, heads, head_dim, kv_len = 2, 4, 32, 9
    query = torch.randn(batch, heads, head_dim, dtype=torch.bfloat16, device="hpu")
    keys = torch.randn(batch, kv_len, head_dim, dtype=torch.bfloat16, device="hpu")
    sink = torch.randn(heads, dtype=torch.float32, device="hpu")
    valid = torch.ones(batch, kv_len, dtype=torch.bool, device="hpu")
    valid[:, 1] = False
    valid[1, 3:] = False
    scale = head_dim**-0.5

    actual = _attend_fsdpa(query, keys, valid, sink, scale).float()
    expected = _attend_fast(query, keys, valid, sink, scale).float()

    relative_error = (actual - expected).norm() / expected.norm()
    assert relative_error < 5e-2
