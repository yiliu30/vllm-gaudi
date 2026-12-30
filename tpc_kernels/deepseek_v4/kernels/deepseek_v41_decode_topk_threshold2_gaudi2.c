// SPDX-License-Identifier: Apache-2.0
// Width <= 9216 exact 32-bit radix decode threshold with per-worker prefixes.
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

__local__ uint128 selection_keys[72];

static inline int64 count_ge(int tiles, uint64 trial) {
    int64 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int tile = 0;
    for (; tile + 3 < tiles; tile += 4) {
        const uint128 k0 = selection_keys[tile];
        const uint128 k1 = selection_keys[tile + 1];
        const uint128 k2 = selection_keys[tile + 2];
        const uint128 k3 = selection_keys[tile + 3];
        c0 = v_i32_add_vb(c0, 1, 0, c0, v_u32_cmp_geq_b(k0.v1, trial), 0);
        c0 = v_i32_add_vb(c0, 1, 0, c0, v_u32_cmp_geq_b(k0.v2, trial), 0);
        c1 = v_i32_add_vb(c1, 1, 0, c1, v_u32_cmp_geq_b(k1.v1, trial), 0);
        c1 = v_i32_add_vb(c1, 1, 0, c1, v_u32_cmp_geq_b(k1.v2, trial), 0);
        c2 = v_i32_add_vb(c2, 1, 0, c2, v_u32_cmp_geq_b(k2.v1, trial), 0);
        c2 = v_i32_add_vb(c2, 1, 0, c2, v_u32_cmp_geq_b(k2.v2, trial), 0);
        c3 = v_i32_add_vb(c3, 1, 0, c3, v_u32_cmp_geq_b(k3.v1, trial), 0);
        c3 = v_i32_add_vb(c3, 1, 0, c3, v_u32_cmp_geq_b(k3.v2, trial), 0);
    }
    int64 counts = (c0 + c1) + (c2 + c3);
    for (; tile < tiles; ++tile) {
        const uint128 key = selection_keys[tile];
        counts = v_i32_add_vb(counts, 1, 0, counts, v_u32_cmp_geq_b(key.v1, trial), 0);
        counts = v_i32_add_vb(counts, 1, 0, counts, v_u32_cmp_geq_b(key.v2, trial), 0);
    }
    return broadcast_sum(counts);
}

void main(tensor scores, tensor block_table, tensor token_request,
          tensor visible, tensor metadata, int width, int topk,
          int states_per_block, int workers) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int tiles = width / 128;
    const int word_capacity = width / 32;
    const int prefix_base = 1 + 2 * word_capacity;
    const int max_blocks = get_dim_size(block_table, 0);
    const int64 lanes = (int64)V_LANE_ID_32;
    for (int row = begin[1]; row < end[1]; ++row) {
        const int vis = s_i32_ld_g(gen_addr((int5){row}, visible));
        const int treq = s_i32_ld_g(gen_addr((int5){row}, token_request));
        for (int tile = 0; tile < tiles; ++tile) {
            const int col = tile * 128;
            int blk0 = 0, blk1 = 0;
            if (states_per_block == 128) {
                if (tile < max_blocks)
                    blk0 = s_i32_ld_g(gen_addr((int5){tile, treq}, block_table));
                blk1 = blk0;
            } else {
                const int b0 = tile * 2, b1 = b0 + 1;
                if (b0 < max_blocks)
                    blk0 = s_i32_ld_g(gen_addr((int5){b0, treq}, block_table));
                if (b1 < max_blocks)
                    blk1 = s_i32_ld_g(gen_addr((int5){b1, treq}, block_table));
            }
            uint64 k0 = 0, k1 = 0;
            if (blk0 > 0 && col < vis) {
                k0 = dsv41_score_key(
                    v_f32_ld_tnsr_b((int5){col, row}, scores));
                k0 = v_u32_mov_vb(
                    k0, 0, (uint64)0,
                    v_i32_cmp_less_b(lanes + col, vis), 0);
            }
            if (blk1 > 0 && col + 64 < vis) {
                k1 = dsv41_score_key(
                    v_f32_ld_tnsr_b((int5){col + 64, row}, scores));
                k1 = v_u32_mov_vb(
                    k1, 0, (uint64)0,
                    v_i32_cmp_less_b(lanes + col + 64, vis), 0);
            }
            selection_keys[tile] = (uint128){k0, k1};
        }
        uint64 threshold = 0;
        for (int bit = 31; bit >= 0; --bit) {
            const uint64 trial = threshold | (1u << bit);
            const int64 total = count_ge(tiles, trial);
            threshold = v_u32_sel_geq_i32_b(total, topk, trial, threshold);
        }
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
        int64 greater_running = 0, equal_running = 0;
        for (int worker = 0; worker < workers; ++worker) {
            const int first = tiles * worker / workers;
            const int last = tiles * (worker + 1) / workers;
            int64 wg = 0, we = 0;
            for (int tile = first; tile < last; ++tile) {
                const uint128 key = selection_keys[tile];
                wg = v_i32_add_vb(wg, 1, 0, wg,
                                  v_u32_cmp_grt_b(key.v1, threshold), 0);
                wg = v_i32_add_vb(wg, 1, 0, wg,
                                  v_u32_cmp_grt_b(key.v2, threshold), 0);
                we = v_i32_add_vb(we, 1, 0, we,
                                  v_u32_cmp_eq_b(key.v1, threshold), 0);
                we = v_i32_add_vb(we, 1, 0, we,
                                  v_u32_cmp_eq_b(key.v2, threshold), 0);
            }
            v_i32_st_tnsr_partial((int5){prefix_base + worker * 2, row},
                                  metadata, greater_running, 0, 0);
            v_i32_st_tnsr_partial((int5){prefix_base + worker * 2 + 1, row},
                                  metadata, equal_running, 0, 0);
            greater_running += broadcast_sum(wg);
            equal_running += broadcast_sum(we);
        }
        v_i32_st_tnsr_partial((int5){0, row}, metadata,
                              greater_running, 0, 0);
    }
}
