// SPDX-License-Identifier: Apache-2.0
// Exact FP32 ReLU + weighted sequential head sum + causal/block mask.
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
                    const float64 p00 = v_f32_ld_tnsr_b((int5){col, hb, row}, part);
                    const float64 p01 = v_f32_ld_tnsr_b((int5){col + 64, hb, row}, part);
                    const float64 p10 = v_f32_ld_tnsr_b((int5){col, hb + 1, row}, part);
                    const float64 p11 = v_f32_ld_tnsr_b((int5){col + 64, hb + 1, row}, part);
                    const float64 p20 = v_f32_ld_tnsr_b((int5){col, hb + 2, row}, part);
                    const float64 p21 = v_f32_ld_tnsr_b((int5){col + 64, hb + 2, row}, part);
                    const float64 p30 = v_f32_ld_tnsr_b((int5){col, hb + 3, row}, part);
                    const float64 p31 = v_f32_ld_tnsr_b((int5){col + 64, hb + 3, row}, part);
                    acc0 = acc0 + v_f32_max_b(p00, 0.0f) * w0;
                    acc1 = acc1 + v_f32_max_b(p01, 0.0f) * w0;
                    acc0 = acc0 + v_f32_max_b(p10, 0.0f) * w1;
                    acc1 = acc1 + v_f32_max_b(p11, 0.0f) * w1;
                    acc0 = acc0 + v_f32_max_b(p20, 0.0f) * w2;
                    acc1 = acc1 + v_f32_max_b(p21, 0.0f) * w2;
                    acc0 = acc0 + v_f32_max_b(p30, 0.0f) * w3;
                    acc1 = acc1 + v_f32_max_b(p31, 0.0f) * w3;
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
