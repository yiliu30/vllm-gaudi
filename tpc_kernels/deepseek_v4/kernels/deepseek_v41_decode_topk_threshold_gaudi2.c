// SPDX-License-Identifier: Apache-2.0
#define DSV41_SCORE_KEY_BITS 32
#include "deepseek_v41_score_order.h"
#include "deepseek_v41_selection_bitmap.h"

static inline int64 broadcast_sum(int64 value) {
    value += v_i32_mov_dual_group_all_b(
        value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    value += v_i32_mov_dual_group_all_b(
        value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    value += v_i32_mov_group_b(value, 0xffffffff, 63, 0);
    #pragma loop_unroll(3)
    for (int shift = 4; shift > 0; shift >>= 1) {
        const uint64 mask =
            ((((uint64)V_LANE_ID_32 & 7) ^ shift) | 0x80) * 0x01010101;
        value += v_i32_shuffle_b(value, *((const uchar256*)&mask), 0, 0);
    }
    return value;
}

__local__ uint128 selection_keys[64];

static inline int64 count_ge(int tiles, uint64 trial) {
    int64 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int tile = 0;
    for (; tile + 3 < tiles; tile += 4) {
        const uint128 k0 = selection_keys[tile];
        const uint128 k1 = selection_keys[tile + 1];
        const uint128 k2 = selection_keys[tile + 2];
        const uint128 k3 = selection_keys[tile + 3];
        c0 += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(k0.v1, trial), 0);
        c0 += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(k0.v2, trial), 0);
        c1 += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(k1.v1, trial), 0);
        c1 += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(k1.v2, trial), 0);
        c2 += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(k2.v1, trial), 0);
        c2 += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(k2.v2, trial), 0);
        c3 += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(k3.v1, trial), 0);
        c3 += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(k3.v2, trial), 0);
    }
    int64 counts = (c0 + c1) + (c2 + c3);
    for (; tile < tiles; ++tile) {
        const uint128 key = selection_keys[tile];
        counts += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(key.v1, trial), 0);
        counts += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_geq_b(key.v2, trial), 0);
    }
    return broadcast_sum(counts);
}

static inline int64 count_gt(int tiles, uint64 threshold) {
    int64 counts = 0;
    for (int tile = 0; tile < tiles; ++tile) {
        const uint128 key = selection_keys[tile];
        counts += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_grt_b(key.v1, threshold), 0);
        counts += v_i32_mov_vb((int64)1, 0, (int64)0, v_u32_cmp_grt_b(key.v2, threshold), 0);
    }
    return broadcast_sum(counts);
}

void main(tensor scores, tensor metadata, int width, int topk) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int tiles = width / 128;
    const int word_capacity = width / 32;
    for (int row = begin[1]; row < end[1]; ++row) {
        for (int tile = 0; tile < tiles; ++tile) {
            const int col = tile * 128;
            const uint64 k0 = dsv41_score_key(
                v_f32_ld_tnsr_b((int5){col, row}, scores));
            const uint64 k1 = dsv41_score_key(
                v_f32_ld_tnsr_b((int5){col + 64, row}, scores));
            selection_keys[tile] = (uint128){k0, k1};
        }
        uint64 threshold = 0;
        for (int bit = 31; bit >= 0; --bit) {
            const uint64 trial = threshold | (1u << bit);
            const int64 total = count_ge(tiles, trial);
            threshold = v_u32_sel_geq_i32_b(total, topk, trial, threshold);
        }
        v_i32_st_tnsr_partial((int5){0, row}, metadata,
                              count_gt(tiles, threshold), 0, 0);
        for (int tile = 0; tile < tiles; ++tile) {
            const uint128 key = selection_keys[tile];
            const uint64 greater = pack_words(
                pack_half(v_u32_cmp_grt_b(key.v1, threshold)),
                pack_half(v_u32_cmp_grt_b(key.v2, threshold)));
            const uint64 equal = pack_words(
                pack_half(v_u32_cmp_eq_b(key.v1, threshold)),
                pack_half(v_u32_cmp_eq_b(key.v2, threshold)));
            v_u32_st_tnsr_partial((int5){1 + tile * 4, row}, metadata,
                                  greater, 3, 0);
            v_u32_st_tnsr_partial(
                (int5){1 + word_capacity + tile * 4, row}, metadata,
                equal, 3, 0);
        }
    }
}
