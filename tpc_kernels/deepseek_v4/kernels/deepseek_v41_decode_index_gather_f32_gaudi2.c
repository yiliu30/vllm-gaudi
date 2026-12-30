// SPDX-License-Identifier: Apache-2.0
// Gather logical indexer keys directly through block_table and widen to FP32.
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
                for (int local = 0; local < states_per_block; local += 4) {
                    const bfloat128 k0 = v_bf16_ld_tnsr_b(
                        (int5){0, cache_base + local}, cache);
                    const bfloat128 k1 = v_bf16_ld_tnsr_b(
                        (int5){0, cache_base + local + 1}, cache);
                    const bfloat128 k2 = v_bf16_ld_tnsr_b(
                        (int5){0, cache_base + local + 2}, cache);
                    const bfloat128 k3 = v_bf16_ld_tnsr_b(
                        (int5){0, cache_base + local + 3}, cache);
                    const float128 f0 = convert_bfloat128_to_float128(k0, SW_LINEAR);
                    const float128 f1 = convert_bfloat128_to_float128(k1, SW_LINEAR);
                    const float128 f2 = convert_bfloat128_to_float128(k2, SW_LINEAR);
                    const float128 f3 = convert_bfloat128_to_float128(k3, SW_LINEAR);
                    const int col = col_base + local;
                    v_f32_st_tnsr((int5){0, col, row}, output, f0.v1);
                    v_f32_st_tnsr((int5){64, col, row}, output, f0.v2);
                    v_f32_st_tnsr((int5){0, col + 1, row}, output, f1.v1);
                    v_f32_st_tnsr((int5){64, col + 1, row}, output, f1.v2);
                    v_f32_st_tnsr((int5){0, col + 2, row}, output, f2.v1);
                    v_f32_st_tnsr((int5){64, col + 2, row}, output, f2.v2);
                    v_f32_st_tnsr((int5){0, col + 3, row}, output, f3.v1);
                    v_f32_st_tnsr((int5){64, col + 3, row}, output, f3.v2);
                }
            }
        }
    }
}
