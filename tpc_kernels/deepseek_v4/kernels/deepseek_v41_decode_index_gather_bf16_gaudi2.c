// SPDX-License-Identifier: Apache-2.0
// Copy block-mapped indexer key pairs as int32 vectors (a BF16x2 view).
void main(tensor cache, tensor block_table, tensor token_request, tensor output,
          int width, int states_per_block) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int shift = states_per_block == 128 ? 7 : 6;
    const int n_blocks = width >> shift;
    const int max_blocks = get_dim_size(block_table, 0);
    for (int row = begin[1]; row < end[1]; ++row) {
        const int treq = s_i32_ld_g(gen_addr((int5){row}, token_request));
        for (int worker = begin[0]; worker < end[0]; ++worker) {
            const int first = n_blocks * worker / 24;
            const int last = n_blocks * (worker + 1) / 24;
            for (int block = first; block < last; ++block) {
                int blk = 0;
                if (block < max_blocks)
                    blk = s_i32_ld_g(gen_addr((int5){block, treq}, block_table));
                const int cache_base = (blk > 0 ? blk : 0) * 128;
                const int col_base = block << shift;
                for (int local = 0; local < states_per_block; local += 8) {
                    const int64 w0 = v_i32_ld_tnsr_b(
                        (int5){0, cache_base + local}, cache);
                    const int64 w1 = v_i32_ld_tnsr_b(
                        (int5){0, cache_base + local + 1}, cache);
                    const int64 w2 = v_i32_ld_tnsr_b(
                        (int5){0, cache_base + local + 2}, cache);
                    const int64 w3 = v_i32_ld_tnsr_b(
                        (int5){0, cache_base + local + 3}, cache);
                    const int64 w4 = v_i32_ld_tnsr_b(
                        (int5){0, cache_base + local + 4}, cache);
                    const int64 w5 = v_i32_ld_tnsr_b(
                        (int5){0, cache_base + local + 5}, cache);
                    const int64 w6 = v_i32_ld_tnsr_b(
                        (int5){0, cache_base + local + 6}, cache);
                    const int64 w7 = v_i32_ld_tnsr_b(
                        (int5){0, cache_base + local + 7}, cache);
                    v_i32_st_tnsr((int5){0, col_base + local, row}, output, w0);
                    v_i32_st_tnsr((int5){0, col_base + local + 1, row}, output, w1);
                    v_i32_st_tnsr((int5){0, col_base + local + 2, row}, output, w2);
                    v_i32_st_tnsr((int5){0, col_base + local + 3, row}, output, w3);
                    v_i32_st_tnsr((int5){0, col_base + local + 4, row}, output, w4);
                    v_i32_st_tnsr((int5){0, col_base + local + 5, row}, output, w5);
                    v_i32_st_tnsr((int5){0, col_base + local + 6, row}, output, w6);
                    v_i32_st_tnsr((int5){0, col_base + local + 7, row}, output, w7);
                }
            }
        }
    }
}
