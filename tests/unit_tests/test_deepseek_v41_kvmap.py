# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 logical-to-physical KV-slot mapping and decode dispatch."""

from types import SimpleNamespace

import torch

from vllm_gaudi.models.deepseek_v41.kvmap import (
    BLOCK_SIZE,
    build_window_slots,
    is_decode_step,
    map_group_positions_to_slots,
    map_positions_to_slots,
)


def test_map_positions_to_slots_handles_null_and_out_of_range_blocks():
    block_table = torch.tensor([[0, 5, 9], [7, 0, 0]], dtype=torch.int32)
    token_req = torch.tensor([0, 0, 0, 0, 1, 1, 0], dtype=torch.int32)
    positions = torch.tensor([0, 127, 128, 255, 0, 128, 384], dtype=torch.int32)
    valid = torch.tensor([True, True, True, True, True, True, True])

    slots = map_positions_to_slots(block_table, token_req, positions, valid)

    expected = torch.tensor(
        [-1, -1, 5 * BLOCK_SIZE, 5 * BLOCK_SIZE + 127, 7 * BLOCK_SIZE, -1, -1],
        dtype=torch.int32,
    )
    torch.testing.assert_close(slots, expected, rtol=0, atol=0)


def test_map_positions_to_slots_respects_valid_mask():
    block_table = torch.tensor([[5, 9]], dtype=torch.int32)
    token_req = torch.tensor([0, 0], dtype=torch.int32)
    positions = torch.tensor([3, 130], dtype=torch.int32)
    valid = torch.tensor([True, False])

    slots = map_positions_to_slots(block_table, token_req, positions, valid)

    expected = torch.tensor([5 * BLOCK_SIZE + 3, -1], dtype=torch.int32)
    torch.testing.assert_close(slots, expected, rtol=0, atol=0)


def test_map_group_positions_to_slots_ratio_two_uses_first_half_of_page():
    block_table = torch.tensor([[0, 5, 9]], dtype=torch.int32)
    token_req = torch.zeros(6, dtype=torch.int32)
    group_positions = torch.tensor([0, 63, 64, 65, 115, 192], dtype=torch.int32)

    slots = map_group_positions_to_slots(
        block_table,
        token_req,
        group_positions,
        states_per_block=64,
    )

    expected = torch.tensor(
        [
            -1,
            -1,
            5 * BLOCK_SIZE,
            5 * BLOCK_SIZE + 1,
            5 * BLOCK_SIZE + 51,
            -1,
        ],
        dtype=torch.int32,
    )
    torch.testing.assert_close(slots, expected, rtol=0, atol=0)


def test_map_group_positions_to_slots_ratio_one_uses_full_page():
    block_table = torch.tensor([[0, 7]], dtype=torch.int32)
    token_req = torch.zeros(3, dtype=torch.int32)
    group_positions = torch.tensor([0, 127, 128], dtype=torch.int32)

    slots = map_group_positions_to_slots(
        block_table,
        token_req,
        group_positions,
        states_per_block=BLOCK_SIZE,
    )

    expected = torch.tensor([-1, -1, 7 * BLOCK_SIZE], dtype=torch.int32)
    torch.testing.assert_close(slots, expected, rtol=0, atol=0)


def test_build_window_slots_crosses_block_boundary_and_masks_prefix():
    block_table = torch.tensor([[0, 5, 9]], dtype=torch.int32)
    token_req = torch.zeros(2, dtype=torch.int32)
    positions = torch.tensor([130, 0], dtype=torch.int32)
    valid = torch.tensor([True, True])

    slots = build_window_slots(block_table, token_req, positions, valid, window=4)

    expected = torch.tensor(
        [
            [-1, 5 * BLOCK_SIZE, 5 * BLOCK_SIZE + 1, 5 * BLOCK_SIZE + 2],
            [-1, -1, -1, -1],
        ],
        dtype=torch.int64,
    )
    torch.testing.assert_close(slots, expected, rtol=0, atol=0)


def test_build_window_slots_honors_replay_min_position():
    block_table = torch.tensor([[5, 9]], dtype=torch.int32)
    token_req = torch.zeros(2, dtype=torch.int32)
    positions = torch.tensor([130, 131], dtype=torch.int32)
    valid = torch.tensor([True, True])
    min_positions = torch.tensor([129, 129], dtype=torch.int32)

    slots = build_window_slots(
        block_table,
        token_req,
        positions,
        valid,
        window=4,
        min_positions=min_positions,
    )

    expected = torch.tensor(
        [
            [-1, -1, 9 * BLOCK_SIZE + 1, 9 * BLOCK_SIZE + 2],
            [-1, 9 * BLOCK_SIZE + 1, 9 * BLOCK_SIZE + 2, 9 * BLOCK_SIZE + 3],
        ],
        dtype=torch.int64,
    )
    torch.testing.assert_close(slots, expected, rtol=0, atol=0)


def test_decode_dispatch_uses_seq_len_not_total_tokens():
    assert is_decode_step(SimpleNamespace(seq_len=1, num_rows=16))
    assert not is_decode_step(SimpleNamespace(seq_len=512, num_rows=1))
    assert not is_decode_step(SimpleNamespace(seq_len=128, num_rows=8))
