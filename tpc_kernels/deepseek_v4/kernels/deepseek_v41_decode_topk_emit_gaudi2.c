// SPDX-License-Identifier: Apache-2.0
void main(tensor metadata, tensor block_table, tensor token_req,
          tensor visible, tensor output, int meta_width, int topk,
          int states_per_block) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int word_capacity = (meta_width - 1) / 2;
    const int shift = states_per_block == 128 ? 7 : 6;
    const int local_mask = states_per_block - 1;
    const int max_blocks = get_dim_size(block_table, 0);
    for (int row = begin[1]; row < end[1]; ++row) {
        const int greater = s_i32_ld_g(gen_addr((int5){0, row}, metadata));
        int equal_budget = topk - greater;
        const int treq = s_i32_ld_g(gen_addr((int5){row}, token_req));
        const int vis = s_i32_ld_g(gen_addr((int5){row}, visible));
        int written = 0;
        int cached_block = -1;
        int cached_blk = 0;
        for (int word = 0; word < word_capacity; ++word) {
            unsigned keep = s_u32_ld_g(
                gen_addr((int5){1 + word, row}, metadata));
            unsigned equal = s_u32_ld_g(
                gen_addr((int5){1 + word_capacity + word, row}, metadata));
            while (equal && equal_budget > 0) {
                keep |= equal & -equal;
                equal &= equal - 1;
                --equal_budget;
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
                const int blk = cached_blk;
                int slot = -1;
                if (blk > 0 && col < vis)
                    slot = blk * 128 + (col & local_mask);
                s_i32_st_g(gen_addr((int5){written, row}, output), slot);
                ++written;
                keep &= keep - 1;
            }
        }
        while (written < topk) {
            s_i32_st_g(gen_addr((int5){written, row}, output), -1);
            ++written;
        }
    }
}
