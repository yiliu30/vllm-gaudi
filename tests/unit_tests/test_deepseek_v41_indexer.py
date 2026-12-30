# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 indexer physical-slot mapping for short contexts."""

from types import SimpleNamespace

import torch

from vllm_gaudi.models.deepseek_v41.indexer import HpuV41Indexer, _assign_tp_tiles


def test_fill_short_topk_writes_physical_slots_across_pages():
    indexer = HpuV41Indexer.__new__(HpuV41Indexer)
    indexer.topk_tokens = 4
    indexer.states_per_block = 2
    state = SimpleNamespace(
        block_table=torch.tensor([[5, 7], [0, 9]], dtype=torch.int32),
        num_rows=2,
        seq_len=1,
        topk=torch.full((2, 4), -99, dtype=torch.int32),
    )
    visible = torch.tensor([3, 1], dtype=torch.int32)

    indexer._fill_short_topk(state, visible)

    expected = torch.tensor(
        [
            [5 * 128, 5 * 128 + 1, 7 * 128, -1],
            [-1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    torch.testing.assert_close(state.topk, expected, rtol=0, atol=0)


def test_tp_tile_assignment_covers_each_tile_once():
    row_tiles = [
        (0, 768, [0, 256, 512]),
        (1, 512, [0, 256]),
        (2, 1024, [0, 256, 512, 768]),
        (3, 256, [0]),
    ]
    per_rank = [_assign_tp_tiles(row_tiles, rank, 4) for rank in range(4)]
    seen = []
    for assigned in per_rank:
        for row, _, starts in assigned:
            seen.extend((row, start) for start in starts)
    expected = [(row, start) for row, _, starts in row_tiles for start in starts]
    assert sorted(seen) == sorted(expected)
    assert len(seen) == len(expected)


def test_candidate_compaction_matches_full_width_topk():
    indexer = HpuV41Indexer.__new__(HpuV41Indexer)
    indexer.topk_tokens = 3
    scores = torch.arange(40, dtype=torch.float32).reshape(2, 20)
    vis = torch.tensor([8, 7], dtype=torch.int32)
    candidate_blocks = torch.tensor([[0, 2, -1], [1, 2, 3]], dtype=torch.int32)

    idx, selected, top = indexer._best_logical_indices(scores, vis, candidate_blocks, 2)

    keep = torch.zeros_like(scores, dtype=torch.bool)
    for row in range(2):
        for block in candidate_blocks[row].tolist():
            if block >= 0:
                keep[row, block * 2 : block * 2 + 2] = True
    masked = scores.masked_fill(~(keep & (torch.arange(20).unsqueeze(0) < vis.unsqueeze(1))), float("-inf"))
    expected_scores, expected_idx = masked.topk(3, dim=-1)
    expected_idx = expected_idx.sort(dim=-1).values
    expected_scores = masked.gather(1, expected_idx)

    assert top == 3
    torch.testing.assert_close(idx, expected_idx, rtol=0, atol=0)
    torch.testing.assert_close(selected, expected_scores, rtol=0, atol=0)
