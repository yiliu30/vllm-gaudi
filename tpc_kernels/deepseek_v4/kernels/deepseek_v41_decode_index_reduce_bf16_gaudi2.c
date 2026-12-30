// SPDX-License-Identifier: Apache-2.0
// Exact ReLU + weighted sequential head sum + causal/block mask from BF16 dots.
#pragma clang fp contract(off)
void main(tensor part, tensor weights, tensor block_table, tensor token_request,
          tensor visible, tensor output, int width, int states_per_block) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int tiles = width / 128;
    const int max_blocks = get_dim_size(block_table, 0);
    const int64 lanes = (int64)V_LANE_ID_32;
    for (int row = begin[1]; row < end[1]; ++row) {
        const int vis = s_i32_ld_g(gen_addr((int5){row}, visible));
        const int treq = s_i32_ld_g(gen_addr((int5){row}, token_request));
        for (int worker = begin[0]; worker < end[0]; ++worker) {
            const int first = tiles * worker / 24;
            const int last = tiles * (worker + 1) / 24;
            for (int tile = first; tile < last; ++tile) {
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
                float64 acc0 = 0.0f, acc1 = 0.0f;
                for (int hb = 0; hb < 32; hb += 4) {
                    const float w0 = s_f32_ld_g(gen_addr((int5){hb, row}, weights));
                    const float w1 = s_f32_ld_g(gen_addr((int5){hb + 1, row}, weights));
                    const float w2 = s_f32_ld_g(gen_addr((int5){hb + 2, row}, weights));
                    const float w3 = s_f32_ld_g(gen_addr((int5){hb + 3, row}, weights));
                    const bfloat128 pk0 = v_bf16_ld_tnsr_b((int5){col, hb, row}, part);
                    const bfloat128 pk1 = v_bf16_ld_tnsr_b((int5){col, hb + 1, row}, part);
                    const bfloat128 pk2 = v_bf16_ld_tnsr_b((int5){col, hb + 2, row}, part);
                    const bfloat128 pk3 = v_bf16_ld_tnsr_b((int5){col, hb + 3, row}, part);
                    const float128 f0 = convert_bfloat128_to_float128(pk0, SW_LINEAR);
                    const float128 f1 = convert_bfloat128_to_float128(pk1, SW_LINEAR);
                    const float128 f2 = convert_bfloat128_to_float128(pk2, SW_LINEAR);
                    const float128 f3 = convert_bfloat128_to_float128(pk3, SW_LINEAR);
                    acc0 = acc0 + v_f32_max_b(f0.v1, 0.0f) * w0;
                    acc1 = acc1 + v_f32_max_b(f0.v2, 0.0f) * w0;
                    acc0 = acc0 + v_f32_max_b(f1.v1, 0.0f) * w1;
                    acc1 = acc1 + v_f32_max_b(f1.v2, 0.0f) * w1;
                    acc0 = acc0 + v_f32_max_b(f2.v1, 0.0f) * w2;
                    acc1 = acc1 + v_f32_max_b(f2.v2, 0.0f) * w2;
                    acc0 = acc0 + v_f32_max_b(f3.v1, 0.0f) * w3;
                    acc1 = acc1 + v_f32_max_b(f3.v2, 0.0f) * w3;
                }
                const float64 neg_inf = as_float64((int64)0xff800000);
                if (blk0 <= 0) {
                    acc0 = neg_inf;
                } else {
                    acc0 = v_f32_mov_vb(acc0, 0, neg_inf,
                        v_i32_cmp_less_b(lanes + col, vis), 0);
                }
                if (blk1 <= 0) {
                    acc1 = neg_inf;
                } else {
                    acc1 = v_f32_mov_vb(acc1, 0, neg_inf,
                        v_i32_cmp_less_b(lanes + col + 64, vis), 0);
                }
                v_f32_st_tnsr((int5){col, row}, output, acc0);
                v_f32_st_tnsr((int5){col + 64, row}, output, acc1);
            }
        }
    }
}
