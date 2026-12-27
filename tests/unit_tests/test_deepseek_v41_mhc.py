# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 mHC mixing and explicit-sum Sinkhorn equivalence."""

import pytest
import torch

from vllm_gaudi.models.deepseek_v41.mhc import _col_sum_4, _row_sum_4, hc_mixes, hc_post, hc_pre


def _reference_hc_mixes(h, fn, scale, base, *, norm_eps, sinkhorn_iters, eps):
    hc = h.size(-2)
    flat = h.flatten(1).float()
    norm = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    mixes = torch.mm(flat, fn.float().T) * norm
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(-1, hc, hc)
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre.unsqueeze(-1), post.unsqueeze(-1), comb


def test_explicit_four_term_sums_match_torch_sum():
    values = torch.randn(5, 4, 4)
    torch.testing.assert_close(_row_sum_4(values), values.sum(-1, keepdim=True), rtol=0, atol=0)
    torch.testing.assert_close(_col_sum_4(values), values.sum(-2, keepdim=True), rtol=0, atol=0)


@pytest.mark.parametrize("sinkhorn_iters", [1, 5, 20])
def test_hc_mixes_four_streams_matches_generic_sinkhorn(sinkhorn_iters):
    torch.manual_seed(0)
    n_tokens, hc, hidden = 3, 4, 16
    mix_rows = (2 + hc) * hc
    h = torch.randn(n_tokens, hc, hidden)
    fn = torch.randn(mix_rows, hc * hidden)
    scale = torch.randn(3)
    base = torch.randn(mix_rows)
    kwargs = dict(norm_eps=1e-6, sinkhorn_iters=sinkhorn_iters, eps=1e-6)

    actual = hc_mixes(h, fn, scale, base, **kwargs)
    expected = _reference_hc_mixes(h, fn, scale, base, **kwargs)

    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-7)


def test_hc_mixes_non_four_streams_uses_generic_path():
    torch.manual_seed(1)
    n_tokens, hc, hidden = 2, 3, 8
    mix_rows = (2 + hc) * hc
    h = torch.randn(n_tokens, hc, hidden)
    fn = torch.randn(mix_rows, hc * hidden)
    scale = torch.randn(3)
    base = torch.randn(mix_rows)
    kwargs = dict(norm_eps=1e-6, sinkhorn_iters=4, eps=1e-6)

    actual = hc_mixes(h, fn, scale, base, **kwargs)
    expected = _reference_hc_mixes(h, fn, scale, base, **kwargs)

    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-7)


def test_hc_pre_and_hc_post_round_trip_shapes():
    torch.manual_seed(2)
    n_tokens, hc, hidden = 2, 4, 8
    h = torch.randn(n_tokens, hc, hidden)
    mix = torch.rand(n_tokens, hc, 1)
    y = torch.randn(n_tokens, hidden)
    post = torch.rand(n_tokens, hc, 1)
    comb = torch.softmax(torch.randn(n_tokens, hc, hc), dim=-1)

    pre_out = hc_pre(h, mix)
    post_out = hc_post(y, h, post, comb)

    assert pre_out.shape == (n_tokens, hidden)
    assert post_out.shape == (n_tokens, hc, hidden)
    expected_pre = (mix.squeeze(-1).unsqueeze(-1) * h).sum(dim=1)
    torch.testing.assert_close(pre_out, expected_pre, rtol=1e-5, atol=1e-5)
    expected_post = y.unsqueeze(-2) * post + torch.einsum("nij,nih->njh", comb, h)
    torch.testing.assert_close(post_out, expected_post, rtol=1e-5, atol=1e-5)
