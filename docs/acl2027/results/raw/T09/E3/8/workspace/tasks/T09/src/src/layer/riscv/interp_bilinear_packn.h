// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Wide-LMUL vresize for the packn (fp32) path.
// The header is only included under #if __riscv_vector, so the original
// xtheadvector / non-RVV guards in interp_riscv.cpp stay untouched.
// Set this to 0 (or define it as 0 from the command line) to fall back to the
// original m1 implementation without changing the default build.
#ifndef NCNN_INTERP_RVV_WIDE_VRESIZE
#define NCNN_INTERP_RVV_WIDE_VRESIZE 1
#endif

static void resize_bilinear_image_packn(const Mat& src, Mat& dst, float* alpha, int* xofs, float* beta, int* yofs)
{
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);

    int w = dst.w;
    int h = dst.h;

    // loop body
    Mat rowsbuf0(w, (size_t)packn * 4u, packn);
    Mat rowsbuf1(w, (size_t)packn * 4u, packn);
    float* rows0 = rowsbuf0;
    float* rows1 = rowsbuf1;

    int prev_sy1 = -2;

    for (int dy = 0; dy < h; dy++)
    {
        int sy = yofs[dy];

        if (sy == prev_sy1)
        {
            // reuse all rows
        }
        else if (sy == prev_sy1 + 1)
        {
            // hresize one row
            float* rows0_old = rows0;
            rows0 = rows1;
            rows1 = rows0_old;
            const float* S1 = src.row(sy + 1);

            const float* alphap = alpha;
            float* rows1p = rows1;
            int dx = 0;
            for (; dx < w; dx++)
            {
                int sx = xofs[dx] * packn;
                const float* S1p = S1 + sx;

                vfloat32m1_t _S10 = __riscv_vle32_v_f32m1(S1p, vl);
                vfloat32m1_t _S11 = __riscv_vle32_v_f32m1(S1p + packn, vl);
                vfloat32m1_t _rows1 = __riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S10, alphap[0], vl), alphap[1], _S11, vl);

                __riscv_vse32_v_f32m1(rows1p + dx * packn, _rows1, vl);

                alphap += 2;
            }
        }
        else
        {
            // hresize two rows
            const float* S0 = src.row(sy);
            const float* S1 = src.row(sy + 1);

            const float* alphap = alpha;
            float* rows0p = rows0;
            float* rows1p = rows1;
            int dx = 0;
            for (; dx < w; dx++)
            {
                int sx = xofs[dx] * packn;
                const float* S0p = S0 + sx;
                const float* S1p = S1 + sx;

                vfloat32m1_t _S00 = __riscv_vle32_v_f32m1(S0p, vl);
                vfloat32m1_t _S01 = __riscv_vle32_v_f32m1(S0p + packn, vl);
                vfloat32m1_t _S10 = __riscv_vle32_v_f32m1(S1p, vl);
                vfloat32m1_t _S11 = __riscv_vle32_v_f32m1(S1p + packn, vl);
                vfloat32m1_t _rows0 = __riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S00, alphap[0], vl), alphap[1], _S01, vl);
                vfloat32m1_t _rows1 = __riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S10, alphap[0], vl), alphap[1], _S11, vl);

                __riscv_vse32_v_f32m1(rows0p + dx * packn, _rows0, vl);
                __riscv_vse32_v_f32m1(rows1p + dx * packn, _rows1, vl);

                alphap += 2;
            }
        }

        prev_sy1 = sy;

        // vresize
        float b0 = beta[0];
        float b1 = beta[1];

        float* rows0p = rows0;
        float* rows1p = rows1;
        float* Dp = dst.row(dy);

        int dx = 0;
#if NCNN_INTERP_RVV_WIDE_VRESIZE
        // vresize is a low live-set, contiguous, uniform-coefficient loop:
        // adjacent dx do exactly the same thing on consecutive blocks of
        // packn floats, so merge 4 of them into one m4 register group.
        // budget: L*NR + R_op = 4*2 + 4 = 12 <= 32 (no spill, no join/split).
        const size_t vl4 = __riscv_vsetvl_e32m4(packn * 4);
        for (; dx + 4 <= w; dx += 4)
        {
            vfloat32m4_t _rows0 = __riscv_vle32_v_f32m4(rows0p, vl4);
            vfloat32m4_t _rows1 = __riscv_vle32_v_f32m4(rows1p, vl4);

            vfloat32m4_t _Dp = __riscv_vfmacc_vf_f32m4(__riscv_vfmul_vf_f32m4(_rows0, b0, vl4), b1, _rows1, vl4);

            __riscv_vse32_v_f32m4(Dp, _Dp, vl4);

            Dp += packn * 4;
            rows0p += packn * 4;
            rows1p += packn * 4;
        }
#endif
        // remaining dx (or all dx when the wide path is disabled): original m1
        for (; dx < w; dx++)
        {
            vfloat32m1_t _rows0 = __riscv_vle32_v_f32m1(rows0p, vl);
            vfloat32m1_t _rows1 = __riscv_vle32_v_f32m1(rows1p, vl);

            vfloat32m1_t _Dp = __riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_rows0, b0, vl), b1, _rows1, vl);

            __riscv_vse32_v_f32m1(Dp, _Dp, vl);

            Dp += packn;
            rows0p += packn;
            rows1p += packn;
        }

        beta += 2;
    }
}
