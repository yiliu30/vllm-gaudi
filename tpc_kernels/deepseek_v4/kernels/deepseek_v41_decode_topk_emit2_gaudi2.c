// SPDX-License-Identifier: Apache-2.0
// 24-worker ordered slot emit using threshold2 per-worker prefix counts.
void main(tensor metadata, tensor block_table, tensor token_req,
          tensor visible, tensor output, int meta_width, int topk,
          int states_per_block, int workers) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int word_capacity = (meta_width - 1 - 2 * workers) / 2;
    const int tiles = word_capacity / 4;
    const int prefix_base = 1 + 2 * word_capacity;
    const int shift = states_per_block == 128 ? 7 : 6;
    const int local_mask = states_per_block - 1;
    const int max_blocks = get_dim_size(block_table, 0);
    const int64 lanes = (int64)V_LANE_ID_32;
    for (int row = begin[1]; row < end[1]; ++row) {
        const int greater = s_i32_ld_g(gen_addr((int5){0, row}, metadata));
        const int equal_budget = topk - greater;
        const int treq = s_i32_ld_g(gen_addr((int5){row}, token_req));
        const int vis = s_i32_ld_g(gen_addr((int5){row}, visible));
        for (int worker = begin[0]; worker < end[0]; ++worker) {
            const int tile_first = tiles * worker / workers;
            const int tile_last = tiles * (worker + 1) / workers;
            const int word_first = tile_first * 4;
            const int word_last = tile_last * 4;
            const int greater_before = s_i32_ld_g(
                gen_addr((int5){prefix_base + worker * 2, row}, metadata));
            const int equal_before = s_i32_ld_g(
                gen_addr((int5){prefix_base + worker * 2 + 1, row}, metadata));
            const int equal_used = equal_before < equal_budget ? equal_before : equal_budget;
            int written = greater_before + (equal_used < 0 ? 0 : equal_used);
            int equal_left = equal_budget - (equal_used < 0 ? 0 : equal_used);
            if (equal_left < 0) equal_left = 0;
            int out_pos = written;
            int buffered = 0;
            int64 buffered_slots = 0;
            int cached_block = -1;
            int cached_blk = 0;
            for (int word = word_first; word < word_last; ++word) {
                unsigned keep = s_u32_ld_g(
                    gen_addr((int5){1 + word, row}, metadata));
                unsigned equal = s_u32_ld_g(
                    gen_addr((int5){1 + word_capacity + word, row}, metadata));
                while (equal && equal_left > 0) {
                    keep |= equal & -equal;
                    equal &= equal - 1;
                    --equal_left;
                }
                while (keep && written < topk) {
                    const int col = word * 32 +
                        s_u32_find_first(keep, SW_FIND_ONE | SW_LSB);
                    const int block = col >> shift;
                    if (block != cached_block) {
                        cached_block = block;
                        cached_blk = 0;
                        if (block < max_blocks)
                            cached_blk = s_i32_ld_g(
                                gen_addr((int5){block, treq}, block_table));
                    }
                    int slot = -1;
                    if (cached_blk > 0 && col < vis)
                        slot = cached_blk * 128 + (col & local_mask);
                    buffered_slots = v_i32_mov_vb(
                        slot, 0, buffered_slots,
                        v_i32_cmp_eq_b(lanes, buffered), 0);
                    ++buffered;
                    if (buffered == 64) {
                        v_i32_st_tnsr((int5){out_pos, row}, output, buffered_slots);
                        out_pos += 64;
                        buffered = 0;
                    }
                    ++written;
                    keep &= keep - 1;
                }
            }
            if (buffered) {
                v_i32_st_tnsr_partial((int5){out_pos, row}, output,
                                      buffered_slots, buffered - 1, 0);
                out_pos += buffered;
            }
            if (worker == workers - 1) {
                while (out_pos + 64 <= topk) {
                    v_i32_st_tnsr((int5){out_pos, row}, output, (int64)-1);
                    out_pos += 64;
                }
                if (out_pos < topk) {
                    v_i32_st_tnsr_partial((int5){out_pos, row}, output,
                                          (int64)-1, topk - out_pos - 1, 0);
                }
            }
        }
    }
}
