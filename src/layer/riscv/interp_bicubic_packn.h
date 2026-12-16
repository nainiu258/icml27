// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RVV_INTERP_HRESIZE_LMUL4
// (LMUL=4, NR=4): the 4 taps of one source row are 4*packn contiguous floats,
// so they are loaded/weighted as one m4 vector with a k-step interleaved alpha
// vector, then folded back to packn lanes. No gather / vslideup is needed.
static inline vfloat32m1_t rvv_interp_hrow_m4(const float* Sp, const float* a4, int packn, size_t vl4, size_t vl1)
{
    vfloat32m4_t _S = __riscv_vle32_v_f32m4(Sp - packn, vl4);
    vfloat32m4_t _A = __riscv_vle32_v_f32m4(a4, vl4);
    vfloat32m4_t _P = __riscv_vfmul_vv_f32m4(_S, _A, vl4);
    vfloat32m1_t p0 = __riscv_vget_v_f32m4_f32m1(_P, 0);
    vfloat32m1_t p1 = __riscv_vget_v_f32m4_f32m1(_P, 1);
    vfloat32m1_t p2 = __riscv_vget_v_f32m4_f32m1(_P, 2);
    vfloat32m1_t p3 = __riscv_vget_v_f32m4_f32m1(_P, 3);
    return __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(p0, p1, vl1), __riscv_vfadd_vv_f32m1(p2, p3, vl1), vl1);
}
#endif

static void resize_bicubic_image_packn(const Mat& src, Mat& dst, float* alpha, int* xofs, float* beta, int* yofs
#if NCNN_RVV_INTERP_HRESIZE_LMUL4
                                       , const float* alpha4
#endif
)
{
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
#if NCNN_RVV_INTERP_HRESIZE_LMUL4
    const size_t vl4 = __riscv_vsetvl_e32m4((size_t)packn * 4);
#endif

    int w = dst.w;
    int h = dst.h;

    // loop body
    Mat rowsbuf0(w, (size_t)packn * 4u, packn);
    Mat rowsbuf1(w, (size_t)packn * 4u, packn);
    Mat rowsbuf2(w, (size_t)packn * 4u, packn);
    Mat rowsbuf3(w, (size_t)packn * 4u, packn);
    float* rows0 = rowsbuf0;
    float* rows1 = rowsbuf1;
    float* rows2 = rowsbuf2;
    float* rows3 = rowsbuf3;

    int prev_sy1 = -3;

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
            rows1 = rows2;
            rows2 = rows3;
            rows3 = rows0_old;
            const float* S3 = src.row(sy + 2);

            const float* alphap = alpha;
            float* rows3p = rows3;
            for (int dx = 0; dx < w; dx++)
            {
                int sx = xofs[dx] * packn;
                const float* S3p = S3 + sx;

                #if NCNN_RVV_INTERP_HRESIZE_LMUL4
                vfloat32m1_t _rows3 = rvv_interp_hrow_m4(S3p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                #else
                vfloat32m1_t _S30 = __riscv_vle32_v_f32m1(S3p - packn, vl);
                vfloat32m1_t _S31 = __riscv_vle32_v_f32m1(S3p, vl);
                vfloat32m1_t _S32 = __riscv_vle32_v_f32m1(S3p + packn, vl);
                vfloat32m1_t _S33 = __riscv_vle32_v_f32m1(S3p + packn * 2, vl);
                vfloat32m1_t _rows3 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S30, alphap[0], vl), alphap[1], _S31, vl), alphap[2], _S32, vl), alphap[3], _S33, vl);
                #endif

                __riscv_vse32_v_f32m1(rows3p + dx * packn, _rows3, vl);

                alphap += 4;
            }
        }
        else if (sy == prev_sy1 + 2)
        {
            // hresize two rows
            float* rows0_old = rows0;
            float* rows1_old = rows1;
            rows0 = rows2;
            rows1 = rows3;
            rows2 = rows0_old;
            rows3 = rows1_old;
            const float* S2 = src.row(sy + 1);
            const float* S3 = src.row(sy + 2);

            const float* alphap = alpha;
            float* rows2p = rows2;
            float* rows3p = rows3;
            for (int dx = 0; dx < w; dx++)
            {
                int sx = xofs[dx] * packn;
                const float* S2p = S2 + sx;
                const float* S3p = S3 + sx;

                #if NCNN_RVV_INTERP_HRESIZE_LMUL4
                vfloat32m1_t _rows2 = rvv_interp_hrow_m4(S2p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                vfloat32m1_t _rows3 = rvv_interp_hrow_m4(S3p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                #else
                vfloat32m1_t _S20 = __riscv_vle32_v_f32m1(S2p - packn, vl);
                vfloat32m1_t _S21 = __riscv_vle32_v_f32m1(S2p, vl);
                vfloat32m1_t _S22 = __riscv_vle32_v_f32m1(S2p + packn, vl);
                vfloat32m1_t _S23 = __riscv_vle32_v_f32m1(S2p + packn * 2, vl);
                vfloat32m1_t _S30 = __riscv_vle32_v_f32m1(S3p - packn, vl);
                vfloat32m1_t _S31 = __riscv_vle32_v_f32m1(S3p, vl);
                vfloat32m1_t _S32 = __riscv_vle32_v_f32m1(S3p + packn, vl);
                vfloat32m1_t _S33 = __riscv_vle32_v_f32m1(S3p + packn * 2, vl);
                vfloat32m1_t _rows2 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S20, alphap[0], vl), alphap[1], _S21, vl), alphap[2], _S22, vl), alphap[3], _S23, vl);
                vfloat32m1_t _rows3 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S30, alphap[0], vl), alphap[1], _S31, vl), alphap[2], _S32, vl), alphap[3], _S33, vl);
                #endif

                __riscv_vse32_v_f32m1(rows2p + dx * packn, _rows2, vl);
                __riscv_vse32_v_f32m1(rows3p + dx * packn, _rows3, vl);

                alphap += 4;
            }
        }
        else if (sy == prev_sy1 + 3)
        {
            // hresize three rows
            float* rows0_old = rows0;
            float* rows1_old = rows1;
            float* rows2_old = rows2;
            rows0 = rows3;
            rows1 = rows0_old;
            rows2 = rows1_old;
            rows3 = rows2_old;
            const float* S1 = src.row(sy);
            const float* S2 = src.row(sy + 1);
            const float* S3 = src.row(sy + 2);

            const float* alphap = alpha;
            float* rows1p = rows1;
            float* rows2p = rows2;
            float* rows3p = rows3;
            for (int dx = 0; dx < w; dx++)
            {
                int sx = xofs[dx] * packn;
                const float* S1p = S1 + sx;
                const float* S2p = S2 + sx;
                const float* S3p = S3 + sx;

                #if NCNN_RVV_INTERP_HRESIZE_LMUL4
                vfloat32m1_t _rows1 = rvv_interp_hrow_m4(S1p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                vfloat32m1_t _rows2 = rvv_interp_hrow_m4(S2p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                vfloat32m1_t _rows3 = rvv_interp_hrow_m4(S3p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                #else
                vfloat32m1_t _S10 = __riscv_vle32_v_f32m1(S1p - packn, vl);
                vfloat32m1_t _S11 = __riscv_vle32_v_f32m1(S1p, vl);
                vfloat32m1_t _S12 = __riscv_vle32_v_f32m1(S1p + packn, vl);
                vfloat32m1_t _S13 = __riscv_vle32_v_f32m1(S1p + packn * 2, vl);
                vfloat32m1_t _S20 = __riscv_vle32_v_f32m1(S2p - packn, vl);
                vfloat32m1_t _S21 = __riscv_vle32_v_f32m1(S2p, vl);
                vfloat32m1_t _S22 = __riscv_vle32_v_f32m1(S2p + packn, vl);
                vfloat32m1_t _S23 = __riscv_vle32_v_f32m1(S2p + packn * 2, vl);
                vfloat32m1_t _S30 = __riscv_vle32_v_f32m1(S3p - packn, vl);
                vfloat32m1_t _S31 = __riscv_vle32_v_f32m1(S3p, vl);
                vfloat32m1_t _S32 = __riscv_vle32_v_f32m1(S3p + packn, vl);
                vfloat32m1_t _S33 = __riscv_vle32_v_f32m1(S3p + packn * 2, vl);
                vfloat32m1_t _rows1 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S10, alphap[0], vl), alphap[1], _S11, vl), alphap[2], _S12, vl), alphap[3], _S13, vl);
                vfloat32m1_t _rows2 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S20, alphap[0], vl), alphap[1], _S21, vl), alphap[2], _S22, vl), alphap[3], _S23, vl);
                vfloat32m1_t _rows3 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S30, alphap[0], vl), alphap[1], _S31, vl), alphap[2], _S32, vl), alphap[3], _S33, vl);
                #endif

                __riscv_vse32_v_f32m1(rows1p + dx * packn, _rows1, vl);
                __riscv_vse32_v_f32m1(rows2p + dx * packn, _rows2, vl);
                __riscv_vse32_v_f32m1(rows3p + dx * packn, _rows3, vl);

                alphap += 4;
            }
        }
        else
        {
            // hresize four rows
            const float* S0 = src.row(sy - 1);
            const float* S1 = src.row(sy);
            const float* S2 = src.row(sy + 1);
            const float* S3 = src.row(sy + 2);

            const float* alphap = alpha;
            float* rows0p = rows0;
            float* rows1p = rows1;
            float* rows2p = rows2;
            float* rows3p = rows3;
            for (int dx = 0; dx < w; dx++)
            {
                int sx = xofs[dx] * packn;
                const float* S0p = S0 + sx;
                const float* S1p = S1 + sx;
                const float* S2p = S2 + sx;
                const float* S3p = S3 + sx;

                #if NCNN_RVV_INTERP_HRESIZE_LMUL4
                vfloat32m1_t _rows0 = rvv_interp_hrow_m4(S0p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                vfloat32m1_t _rows1 = rvv_interp_hrow_m4(S1p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                vfloat32m1_t _rows2 = rvv_interp_hrow_m4(S2p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                vfloat32m1_t _rows3 = rvv_interp_hrow_m4(S3p, alpha4 + (size_t)dx * packn * 4, packn, vl4, vl);
                #else
                vfloat32m1_t _S00 = __riscv_vle32_v_f32m1(S0p - packn, vl);
                vfloat32m1_t _S01 = __riscv_vle32_v_f32m1(S0p, vl);
                vfloat32m1_t _S02 = __riscv_vle32_v_f32m1(S0p + packn, vl);
                vfloat32m1_t _S03 = __riscv_vle32_v_f32m1(S0p + packn * 2, vl);
                vfloat32m1_t _S10 = __riscv_vle32_v_f32m1(S1p - packn, vl);
                vfloat32m1_t _S11 = __riscv_vle32_v_f32m1(S1p, vl);
                vfloat32m1_t _S12 = __riscv_vle32_v_f32m1(S1p + packn, vl);
                vfloat32m1_t _S13 = __riscv_vle32_v_f32m1(S1p + packn * 2, vl);
                vfloat32m1_t _S20 = __riscv_vle32_v_f32m1(S2p - packn, vl);
                vfloat32m1_t _S21 = __riscv_vle32_v_f32m1(S2p, vl);
                vfloat32m1_t _S22 = __riscv_vle32_v_f32m1(S2p + packn, vl);
                vfloat32m1_t _S23 = __riscv_vle32_v_f32m1(S2p + packn * 2, vl);
                vfloat32m1_t _S30 = __riscv_vle32_v_f32m1(S3p - packn, vl);
                vfloat32m1_t _S31 = __riscv_vle32_v_f32m1(S3p, vl);
                vfloat32m1_t _S32 = __riscv_vle32_v_f32m1(S3p + packn, vl);
                vfloat32m1_t _S33 = __riscv_vle32_v_f32m1(S3p + packn * 2, vl);
                vfloat32m1_t _rows0 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S00, alphap[0], vl), alphap[1], _S01, vl), alphap[2], _S02, vl), alphap[3], _S03, vl);
                vfloat32m1_t _rows1 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S10, alphap[0], vl), alphap[1], _S11, vl), alphap[2], _S12, vl), alphap[3], _S13, vl);
                vfloat32m1_t _rows2 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S20, alphap[0], vl), alphap[1], _S21, vl), alphap[2], _S22, vl), alphap[3], _S23, vl);
                vfloat32m1_t _rows3 = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S30, alphap[0], vl), alphap[1], _S31, vl), alphap[2], _S32, vl), alphap[3], _S33, vl);
                #endif

                __riscv_vse32_v_f32m1(rows0p + dx * packn, _rows0, vl);
                __riscv_vse32_v_f32m1(rows1p + dx * packn, _rows1, vl);
                __riscv_vse32_v_f32m1(rows2p + dx * packn, _rows2, vl);
                __riscv_vse32_v_f32m1(rows3p + dx * packn, _rows3, vl);

                alphap += 4;
            }
        }

        prev_sy1 = sy;

        // vresize
        float b0 = beta[0];
        float b1 = beta[1];
        float b2 = beta[2];
        float b3 = beta[3];

        float* rows0p = rows0;
        float* rows1p = rows1;
        float* rows2p = rows2;
        float* rows3p = rows3;
        float* Dp = dst.row(dy);

        int dx = 0;
#if NCNN_RVV_INTERP_VRESIZE_WIDE
        // 4 rows of beta are constant across dx for this output row; one wide
        // vector covers IT2_VR_N consecutive dx groups with at most 2 live
        // wide registers (2 * LMUL <= 16 vregs), keeping the 32-register budget
        const size_t vlw = IT2_VR_VL((size_t)packn * IT2_VR_N);
#if NCNN_RVV_INTERP_VRESIZE_NR > 1
        const int step = packn * IT2_VR_N * NCNN_RVV_INTERP_VRESIZE_NR;
        for (; dx + IT2_VR_N * NCNN_RVV_INTERP_VRESIZE_NR <= w; dx += IT2_VR_N * NCNN_RVV_INTERP_VRESIZE_NR)
        {
            IT2_VR_BIC_BODYS

            Dp += step;
            rows0p += step;
            rows1p += step;
            rows2p += step;
            rows3p += step;
        }
#endif
        for (; dx + IT2_VR_N <= w; dx += IT2_VR_N)
        {
            IT2_VR_BIC_BODY(0)

            Dp += packn * IT2_VR_N;
            rows0p += packn * IT2_VR_N;
            rows1p += packn * IT2_VR_N;
            rows2p += packn * IT2_VR_N;
            rows3p += packn * IT2_VR_N;
        }
#endif

        const size_t vl1 = __riscv_vsetvl_e32m1(packn);
        for (; dx < w; dx++)
        {
            vfloat32m1_t _rows0 = __riscv_vle32_v_f32m1(rows0p, vl1);
            vfloat32m1_t _rows1 = __riscv_vle32_v_f32m1(rows1p, vl1);
            vfloat32m1_t _rows2 = __riscv_vle32_v_f32m1(rows2p, vl1);
            vfloat32m1_t _rows3 = __riscv_vle32_v_f32m1(rows3p, vl1);

            vfloat32m1_t _Dp = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_rows0, b0, vl1), b1, _rows1, vl1), b2, _rows2, vl1), b3, _rows3, vl1);

            __riscv_vse32_v_f32m1(Dp, _Dp, vl1);

            Dp += packn;
            rows0p += packn;
            rows1p += packn;
            rows2p += packn;
            rows3p += packn;
        }

        beta += 4;
    }
}
