// Replicate one m1 kernel tap into both halves of an m2 register group.
// Used only by the LMUL=2 widening path (never on xtheadvector builds).
#if !defined(NCNN_CONVDW_WIDEN_OFF) && !defined(__riscv_xtheadvector)
static inline vfloat32m2_t convdw_widen2(const float* p, size_t vl1, size_t vl)
{
    vfloat32m1_t k = __riscv_vle32_v_f32m1(p, vl1);
    vfloat32m2_t d = __riscv_vfmv_v_f_f32m2(0.f, vl);
    d = __riscv_vset_v_f32m1_f32m2(d, 0, k);
    d = __riscv_vset_v_f32m1_f32m2(d, 1, k);
    return d;
}

#endif

// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static void convdw3x3s1_packn_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
// xtheadvector (RVV 0.7.1) has no LMUL=2 register groups; the original m1
// implementation is kept verbatim as the guarded fallback path. Defining
// NCNN_CONVDW_WIDEN_OFF restores the original implementation on any build.
#if defined(NCNN_CONVDW_WIDEN_OFF) || defined(__riscv_xtheadvector)


    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);

    int w = bottom_blob.w;

    int outw = top_blob.w;
    int outh = top_blob.h;

    const int group = bottom_blob.c;

    const float* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int g = 0; g < group; g++)
    {
        Mat out = top_blob.channel(g);

        vfloat32m1_t _bias0 = bias ? __riscv_vle32_v_f32m1(bias + g * packn, vl) : __riscv_vfmv_v_f_f32m1(0.f, vl);

        const float* k0 = kernel.row(g);

        float* outptr0 = out.row(0);
        float* outptr1 = out.row(1);

        const Mat img0 = bottom_blob.channel(g);

        const float* r0 = img0.row(0);
        const float* r1 = img0.row(1);
        const float* r2 = img0.row(2);
        const float* r3 = img0.row(3);

        vfloat32m1_t _k00 = __riscv_vle32_v_f32m1(k0, vl);
        vfloat32m1_t _k01 = __riscv_vle32_v_f32m1(k0 + packn, vl);
        vfloat32m1_t _k02 = __riscv_vle32_v_f32m1(k0 + packn * 2, vl);
        vfloat32m1_t _k10 = __riscv_vle32_v_f32m1(k0 + packn * 3, vl);
        vfloat32m1_t _k11 = __riscv_vle32_v_f32m1(k0 + packn * 4, vl);
        vfloat32m1_t _k12 = __riscv_vle32_v_f32m1(k0 + packn * 5, vl);
        vfloat32m1_t _k20 = __riscv_vle32_v_f32m1(k0 + packn * 6, vl);
        vfloat32m1_t _k21 = __riscv_vle32_v_f32m1(k0 + packn * 7, vl);
        vfloat32m1_t _k22 = __riscv_vle32_v_f32m1(k0 + packn * 8, vl);

        int i = 0;
        for (; i + 1 < outh; i += 2)
        {
            int j = 0;
            for (; j + 1 < outw; j += 2)
            {
                vfloat32m1_t _sum00 = _bias0;
                vfloat32m1_t _sum01 = _bias0;
                vfloat32m1_t _sum10 = _bias0;
                vfloat32m1_t _sum11 = _bias0;

                vfloat32m1_t _r00 = __riscv_vle32_v_f32m1(r0, vl);
                vfloat32m1_t _r01 = __riscv_vle32_v_f32m1(r0 + packn, vl);
                vfloat32m1_t _r02 = __riscv_vle32_v_f32m1(r0 + packn * 2, vl);
                vfloat32m1_t _r03 = __riscv_vle32_v_f32m1(r0 + packn * 3, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k00, _r00, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k01, _r01, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k02, _r02, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k00, _r01, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k01, _r02, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k02, _r03, vl);

                vfloat32m1_t _r10 = __riscv_vle32_v_f32m1(r1, vl);
                vfloat32m1_t _r11 = __riscv_vle32_v_f32m1(r1 + packn, vl);
                vfloat32m1_t _r12 = __riscv_vle32_v_f32m1(r1 + packn * 2, vl);
                vfloat32m1_t _r13 = __riscv_vle32_v_f32m1(r1 + packn * 3, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k10, _r10, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k11, _r11, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k12, _r12, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k10, _r11, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k11, _r12, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k12, _r13, vl);
                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k00, _r10, vl);
                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k01, _r11, vl);
                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k02, _r12, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k00, _r11, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k01, _r12, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k02, _r13, vl);

                vfloat32m1_t _r20 = __riscv_vle32_v_f32m1(r2, vl);
                vfloat32m1_t _r21 = __riscv_vle32_v_f32m1(r2 + packn, vl);
                vfloat32m1_t _r22 = __riscv_vle32_v_f32m1(r2 + packn * 2, vl);
                vfloat32m1_t _r23 = __riscv_vle32_v_f32m1(r2 + packn * 3, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k20, _r20, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k21, _r21, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k22, _r22, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k20, _r21, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k21, _r22, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k22, _r23, vl);
                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k10, _r20, vl);
                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k11, _r21, vl);
                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k12, _r22, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k10, _r21, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k11, _r22, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k12, _r23, vl);

                vfloat32m1_t _r30 = __riscv_vle32_v_f32m1(r3, vl);
                vfloat32m1_t _r31 = __riscv_vle32_v_f32m1(r3 + packn, vl);
                vfloat32m1_t _r32 = __riscv_vle32_v_f32m1(r3 + packn * 2, vl);
                vfloat32m1_t _r33 = __riscv_vle32_v_f32m1(r3 + packn * 3, vl);

                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k20, _r30, vl);
                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k21, _r31, vl);
                _sum10 = __riscv_vfmacc_vv_f32m1(_sum10, _k22, _r32, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k20, _r31, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k21, _r32, vl);
                _sum11 = __riscv_vfmacc_vv_f32m1(_sum11, _k22, _r33, vl);

                __riscv_vse32_v_f32m1(outptr0, _sum00, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn, _sum01, vl);
                __riscv_vse32_v_f32m1(outptr1, _sum10, vl);
                __riscv_vse32_v_f32m1(outptr1 + packn, _sum11, vl);

                outptr0 += packn * 2;
                outptr1 += packn * 2;

                r0 += packn * 2;
                r1 += packn * 2;
                r2 += packn * 2;
                r3 += packn * 2;
            }
            for (; j < outw; j++)
            {
                vfloat32m1_t _sum0 = _bias0;
                vfloat32m1_t _sum1 = _bias0;

                vfloat32m1_t _r00 = __riscv_vle32_v_f32m1(r0, vl);
                vfloat32m1_t _r01 = __riscv_vle32_v_f32m1(r0 + packn, vl);
                vfloat32m1_t _r02 = __riscv_vle32_v_f32m1(r0 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k00, _r00, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k01, _r01, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k02, _r02, vl);

                vfloat32m1_t _r10 = __riscv_vle32_v_f32m1(r1, vl);
                vfloat32m1_t _r11 = __riscv_vle32_v_f32m1(r1 + packn, vl);
                vfloat32m1_t _r12 = __riscv_vle32_v_f32m1(r1 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k10, _r10, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k11, _r11, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k12, _r12, vl);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k00, _r10, vl);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k01, _r11, vl);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k02, _r12, vl);

                vfloat32m1_t _r20 = __riscv_vle32_v_f32m1(r2, vl);
                vfloat32m1_t _r21 = __riscv_vle32_v_f32m1(r2 + packn, vl);
                vfloat32m1_t _r22 = __riscv_vle32_v_f32m1(r2 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k20, _r20, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k21, _r21, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k22, _r22, vl);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k10, _r20, vl);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k11, _r21, vl);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k12, _r22, vl);

                vfloat32m1_t _r30 = __riscv_vle32_v_f32m1(r3, vl);
                vfloat32m1_t _r31 = __riscv_vle32_v_f32m1(r3 + packn, vl);
                vfloat32m1_t _r32 = __riscv_vle32_v_f32m1(r3 + packn * 2, vl);

                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k20, _r30, vl);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k21, _r31, vl);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k22, _r32, vl);

                __riscv_vse32_v_f32m1(outptr0, _sum0, vl);
                __riscv_vse32_v_f32m1(outptr1, _sum1, vl);

                outptr0 += packn;
                outptr1 += packn;

                r0 += packn;
                r1 += packn;
                r2 += packn;
                r3 += packn;
            }

            r0 += 2 * packn + w * packn;
            r1 += 2 * packn + w * packn;
            r2 += 2 * packn + w * packn;
            r3 += 2 * packn + w * packn;

            outptr0 += outw * packn;
            outptr1 += outw * packn;
        }
        for (; i < outh; i++)
        {
            int j = 0;
            for (; j + 1 < outw; j += 2)
            {
                vfloat32m1_t _sum00 = _bias0;
                vfloat32m1_t _sum01 = _bias0;

                vfloat32m1_t _r00 = __riscv_vle32_v_f32m1(r0, vl);
                vfloat32m1_t _r01 = __riscv_vle32_v_f32m1(r0 + packn, vl);
                vfloat32m1_t _r02 = __riscv_vle32_v_f32m1(r0 + packn * 2, vl);
                vfloat32m1_t _r03 = __riscv_vle32_v_f32m1(r0 + packn * 3, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k00, _r00, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k01, _r01, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k02, _r02, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k00, _r01, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k01, _r02, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k02, _r03, vl);

                vfloat32m1_t _r10 = __riscv_vle32_v_f32m1(r1, vl);
                vfloat32m1_t _r11 = __riscv_vle32_v_f32m1(r1 + packn, vl);
                vfloat32m1_t _r12 = __riscv_vle32_v_f32m1(r1 + packn * 2, vl);
                vfloat32m1_t _r13 = __riscv_vle32_v_f32m1(r1 + packn * 3, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k10, _r10, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k11, _r11, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k12, _r12, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k10, _r11, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k11, _r12, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k12, _r13, vl);

                vfloat32m1_t _r20 = __riscv_vle32_v_f32m1(r2, vl);
                vfloat32m1_t _r21 = __riscv_vle32_v_f32m1(r2 + packn, vl);
                vfloat32m1_t _r22 = __riscv_vle32_v_f32m1(r2 + packn * 2, vl);
                vfloat32m1_t _r23 = __riscv_vle32_v_f32m1(r2 + packn * 3, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k20, _r20, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k21, _r21, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k22, _r22, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k20, _r21, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k21, _r22, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k22, _r23, vl);

                __riscv_vse32_v_f32m1(outptr0, _sum00, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn, _sum01, vl);

                outptr0 += packn * 2;

                r0 += packn * 2;
                r1 += packn * 2;
                r2 += packn * 2;
            }
            for (; j < outw; j++)
            {
                vfloat32m1_t _sum0 = _bias0;

                vfloat32m1_t _r00 = __riscv_vle32_v_f32m1(r0, vl);
                vfloat32m1_t _r01 = __riscv_vle32_v_f32m1(r0 + packn, vl);
                vfloat32m1_t _r02 = __riscv_vle32_v_f32m1(r0 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k00, _r00, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k01, _r01, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k02, _r02, vl);

                vfloat32m1_t _r10 = __riscv_vle32_v_f32m1(r1, vl);
                vfloat32m1_t _r11 = __riscv_vle32_v_f32m1(r1 + packn, vl);
                vfloat32m1_t _r12 = __riscv_vle32_v_f32m1(r1 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k10, _r10, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k11, _r11, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k12, _r12, vl);

                vfloat32m1_t _r20 = __riscv_vle32_v_f32m1(r2, vl);
                vfloat32m1_t _r21 = __riscv_vle32_v_f32m1(r2 + packn, vl);
                vfloat32m1_t _r22 = __riscv_vle32_v_f32m1(r2 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k20, _r20, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k21, _r21, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k22, _r22, vl);

                __riscv_vse32_v_f32m1(outptr0, _sum0, vl);

                outptr0 += packn;

                r0 += packn;
                r1 += packn;
                r2 += packn;
            }

            r0 += 2 * packn;
            r1 += 2 * packn;
            r2 += 2 * packn;
        }
    }
#else

    // LMUL=2 widening: one vector register group covers two adjacent output
    // columns. All kernel taps are duplicated once per group (outside the hot
    // loop) so that every m2 FMA replaces two m1 FMAs. The accumulation order
    // of each lane is unchanged, hence bit-identical results.
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m2(packn * 2);
    const size_t vl1 = __riscv_vsetvl_e32m1(packn);

    int w = bottom_blob.w;

    int outw = top_blob.w;
    int outh = top_blob.h;

    const int group = bottom_blob.c;

    const float* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int g = 0; g < group; g++)
    {
        Mat out = top_blob.channel(g);

        vfloat32m1_t _bias1 = bias ? __riscv_vle32_v_f32m1(bias + g * packn, vl1) : __riscv_vfmv_v_f_f32m1(0.f, vl1);
        vfloat32m2_t _bias0 = __riscv_vfmv_v_f_f32m2(0.f, vl);
        _bias0 = __riscv_vset_v_f32m1_f32m2(_bias0, 0, _bias1);
        _bias0 = __riscv_vset_v_f32m1_f32m2(_bias0, 1, _bias1);

        const float* k0 = kernel.row(g);

        vfloat32m2_t _k00 = convdw_widen2(k0, vl1, vl);
        vfloat32m2_t _k01 = convdw_widen2(k0 + packn, vl1, vl);
        vfloat32m2_t _k02 = convdw_widen2(k0 + packn * 2, vl1, vl);
        vfloat32m2_t _k10 = convdw_widen2(k0 + packn * 3, vl1, vl);
        vfloat32m2_t _k11 = convdw_widen2(k0 + packn * 4, vl1, vl);
        vfloat32m2_t _k12 = convdw_widen2(k0 + packn * 5, vl1, vl);
        vfloat32m2_t _k20 = convdw_widen2(k0 + packn * 6, vl1, vl);
        vfloat32m2_t _k21 = convdw_widen2(k0 + packn * 7, vl1, vl);
        vfloat32m2_t _k22 = convdw_widen2(k0 + packn * 8, vl1, vl);

        float* outptr0 = out.row(0);
        float* outptr1 = out.row(1);

        const Mat img0 = bottom_blob.channel(g);

        const float* r0 = img0.row(0);
        const float* r1 = img0.row(1);
        const float* r2 = img0.row(2);
        const float* r3 = img0.row(3);

        int i = 0;
        for (; i + 1 < outh; i += 2)
        {
            int j = 0;
            for (; j + 1 < outw; j += 2)
            {
                vfloat32m2_t _sum0 = _bias0;
                vfloat32m2_t _sum1 = _bias0;

                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k00, __riscv_vle32_v_f32m2(r0, vl), vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k01, __riscv_vle32_v_f32m2(r0 + packn, vl), vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k02, __riscv_vle32_v_f32m2(r0 + packn * 2, vl), vl);

                vfloat32m2_t _r10 = __riscv_vle32_v_f32m2(r1, vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k10, _r10, vl);
                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k00, _r10, vl);
                vfloat32m2_t _r11 = __riscv_vle32_v_f32m2(r1 + packn, vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k11, _r11, vl);
                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k01, _r11, vl);
                vfloat32m2_t _r12 = __riscv_vle32_v_f32m2(r1 + packn * 2, vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k12, _r12, vl);
                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k02, _r12, vl);

                vfloat32m2_t _r20 = __riscv_vle32_v_f32m2(r2, vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k20, _r20, vl);
                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k10, _r20, vl);
                vfloat32m2_t _r21 = __riscv_vle32_v_f32m2(r2 + packn, vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k21, _r21, vl);
                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k11, _r21, vl);
                vfloat32m2_t _r22 = __riscv_vle32_v_f32m2(r2 + packn * 2, vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k22, _r22, vl);
                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k12, _r22, vl);

                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k20, __riscv_vle32_v_f32m2(r3, vl), vl);
                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k21, __riscv_vle32_v_f32m2(r3 + packn, vl), vl);
                _sum1 = __riscv_vfmacc_vv_f32m2(_sum1, _k22, __riscv_vle32_v_f32m2(r3 + packn * 2, vl), vl);

                __riscv_vse32_v_f32m2(outptr0, _sum0, vl);
                __riscv_vse32_v_f32m2(outptr1, _sum1, vl);

                outptr0 += packn * 2;
                outptr1 += packn * 2;

                r0 += packn * 2;
                r1 += packn * 2;
                r2 += packn * 2;
                r3 += packn * 2;
            }
            for (; j < outw; j++)
            {
                vfloat32m1_t _k00_1 = __riscv_vget_v_f32m2_f32m1(_k00, 0);
                vfloat32m1_t _k01_1 = __riscv_vget_v_f32m2_f32m1(_k01, 0);
                vfloat32m1_t _k02_1 = __riscv_vget_v_f32m2_f32m1(_k02, 0);
                vfloat32m1_t _k10_1 = __riscv_vget_v_f32m2_f32m1(_k10, 0);
                vfloat32m1_t _k11_1 = __riscv_vget_v_f32m2_f32m1(_k11, 0);
                vfloat32m1_t _k12_1 = __riscv_vget_v_f32m2_f32m1(_k12, 0);
                vfloat32m1_t _k20_1 = __riscv_vget_v_f32m2_f32m1(_k20, 0);
                vfloat32m1_t _k21_1 = __riscv_vget_v_f32m2_f32m1(_k21, 0);
                vfloat32m1_t _k22_1 = __riscv_vget_v_f32m2_f32m1(_k22, 0);

                vfloat32m1_t _sum0 = __riscv_vget_v_f32m2_f32m1(_bias0, 0);
                vfloat32m1_t _sum1 = __riscv_vget_v_f32m2_f32m1(_bias0, 0);

                vfloat32m1_t _r00 = __riscv_vle32_v_f32m1(r0, vl1);
                vfloat32m1_t _r01 = __riscv_vle32_v_f32m1(r0 + packn, vl1);
                vfloat32m1_t _r02 = __riscv_vle32_v_f32m1(r0 + packn * 2, vl1);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k00_1, _r00, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k01_1, _r01, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k02_1, _r02, vl1);

                vfloat32m1_t _r10 = __riscv_vle32_v_f32m1(r1, vl1);
                vfloat32m1_t _r11 = __riscv_vle32_v_f32m1(r1 + packn, vl1);
                vfloat32m1_t _r12 = __riscv_vle32_v_f32m1(r1 + packn * 2, vl1);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k10_1, _r10, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k11_1, _r11, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k12_1, _r12, vl1);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k00_1, _r10, vl1);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k01_1, _r11, vl1);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k02_1, _r12, vl1);

                vfloat32m1_t _r20 = __riscv_vle32_v_f32m1(r2, vl1);
                vfloat32m1_t _r21 = __riscv_vle32_v_f32m1(r2 + packn, vl1);
                vfloat32m1_t _r22 = __riscv_vle32_v_f32m1(r2 + packn * 2, vl1);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k20_1, _r20, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k21_1, _r21, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k22_1, _r22, vl1);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k10_1, _r20, vl1);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k11_1, _r21, vl1);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k12_1, _r22, vl1);

                vfloat32m1_t _r30 = __riscv_vle32_v_f32m1(r3, vl1);
                vfloat32m1_t _r31 = __riscv_vle32_v_f32m1(r3 + packn, vl1);
                vfloat32m1_t _r32 = __riscv_vle32_v_f32m1(r3 + packn * 2, vl1);

                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k20_1, _r30, vl1);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k21_1, _r31, vl1);
                _sum1 = __riscv_vfmacc_vv_f32m1(_sum1, _k22_1, _r32, vl1);

                __riscv_vse32_v_f32m1(outptr0, _sum0, vl1);
                __riscv_vse32_v_f32m1(outptr1, _sum1, vl1);

                outptr0 += packn;
                outptr1 += packn;

                r0 += packn;
                r1 += packn;
                r2 += packn;
                r3 += packn;
            }

            r0 += 2 * packn + w * packn;
            r1 += 2 * packn + w * packn;
            r2 += 2 * packn + w * packn;
            r3 += 2 * packn + w * packn;

            outptr0 += outw * packn;
            outptr1 += outw * packn;
        }
        for (; i < outh; i++)
        {
            int j = 0;
            for (; j + 1 < outw; j += 2)
            {
                vfloat32m2_t _sum0 = _bias0;

                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k00, __riscv_vle32_v_f32m2(r0, vl), vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k01, __riscv_vle32_v_f32m2(r0 + packn, vl), vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k02, __riscv_vle32_v_f32m2(r0 + packn * 2, vl), vl);

                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k10, __riscv_vle32_v_f32m2(r1, vl), vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k11, __riscv_vle32_v_f32m2(r1 + packn, vl), vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k12, __riscv_vle32_v_f32m2(r1 + packn * 2, vl), vl);

                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k20, __riscv_vle32_v_f32m2(r2, vl), vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k21, __riscv_vle32_v_f32m2(r2 + packn, vl), vl);
                _sum0 = __riscv_vfmacc_vv_f32m2(_sum0, _k22, __riscv_vle32_v_f32m2(r2 + packn * 2, vl), vl);

                __riscv_vse32_v_f32m2(outptr0, _sum0, vl);

                outptr0 += packn * 2;

                r0 += packn * 2;
                r1 += packn * 2;
                r2 += packn * 2;
            }
            for (; j < outw; j++)
            {
                vfloat32m1_t _k00_1 = __riscv_vget_v_f32m2_f32m1(_k00, 0);
                vfloat32m1_t _k01_1 = __riscv_vget_v_f32m2_f32m1(_k01, 0);
                vfloat32m1_t _k02_1 = __riscv_vget_v_f32m2_f32m1(_k02, 0);
                vfloat32m1_t _k10_1 = __riscv_vget_v_f32m2_f32m1(_k10, 0);
                vfloat32m1_t _k11_1 = __riscv_vget_v_f32m2_f32m1(_k11, 0);
                vfloat32m1_t _k12_1 = __riscv_vget_v_f32m2_f32m1(_k12, 0);
                vfloat32m1_t _k20_1 = __riscv_vget_v_f32m2_f32m1(_k20, 0);
                vfloat32m1_t _k21_1 = __riscv_vget_v_f32m2_f32m1(_k21, 0);
                vfloat32m1_t _k22_1 = __riscv_vget_v_f32m2_f32m1(_k22, 0);

                vfloat32m1_t _sum0 = __riscv_vget_v_f32m2_f32m1(_bias0, 0);

                vfloat32m1_t _r00 = __riscv_vle32_v_f32m1(r0, vl1);
                vfloat32m1_t _r01 = __riscv_vle32_v_f32m1(r0 + packn, vl1);
                vfloat32m1_t _r02 = __riscv_vle32_v_f32m1(r0 + packn * 2, vl1);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k00_1, _r00, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k01_1, _r01, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k02_1, _r02, vl1);

                vfloat32m1_t _r10 = __riscv_vle32_v_f32m1(r1, vl1);
                vfloat32m1_t _r11 = __riscv_vle32_v_f32m1(r1 + packn, vl1);
                vfloat32m1_t _r12 = __riscv_vle32_v_f32m1(r1 + packn * 2, vl1);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k10_1, _r10, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k11_1, _r11, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k12_1, _r12, vl1);

                vfloat32m1_t _r20 = __riscv_vle32_v_f32m1(r2, vl1);
                vfloat32m1_t _r21 = __riscv_vle32_v_f32m1(r2 + packn, vl1);
                vfloat32m1_t _r22 = __riscv_vle32_v_f32m1(r2 + packn * 2, vl1);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k20_1, _r20, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k21_1, _r21, vl1);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k22_1, _r22, vl1);

                __riscv_vse32_v_f32m1(outptr0, _sum0, vl1);

                outptr0 += packn;

                r0 += packn;
                r1 += packn;
                r2 += packn;
            }

            r0 += 2 * packn;
            r1 += 2 * packn;
            r2 += 2 * packn;
        }
    }
#endif
}

static void convdw3x3s2_packn_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);

    int w = bottom_blob.w;

    int outw = top_blob.w;
    int outh = top_blob.h;

    const int group = bottom_blob.c;

    const int tailstep = (w - 2 * outw + w) * packn;

    const float* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int g = 0; g < group; g++)
    {
        Mat out = top_blob.channel(g);

        vfloat32m1_t _bias0 = bias ? __riscv_vle32_v_f32m1(bias + g * packn, vl) : __riscv_vfmv_v_f_f32m1(0.f, vl);

        const float* k0 = kernel.row(g);

        float* outptr0 = out;

        const Mat img0 = bottom_blob.channel(g);

        const float* r0 = img0.row(0);
        const float* r1 = img0.row(1);
        const float* r2 = img0.row(2);

        vfloat32m1_t _k00 = __riscv_vle32_v_f32m1(k0, vl);
        vfloat32m1_t _k01 = __riscv_vle32_v_f32m1(k0 + packn, vl);
        vfloat32m1_t _k02 = __riscv_vle32_v_f32m1(k0 + packn * 2, vl);
        vfloat32m1_t _k10 = __riscv_vle32_v_f32m1(k0 + packn * 3, vl);
        vfloat32m1_t _k11 = __riscv_vle32_v_f32m1(k0 + packn * 4, vl);
        vfloat32m1_t _k12 = __riscv_vle32_v_f32m1(k0 + packn * 5, vl);
        vfloat32m1_t _k20 = __riscv_vle32_v_f32m1(k0 + packn * 6, vl);
        vfloat32m1_t _k21 = __riscv_vle32_v_f32m1(k0 + packn * 7, vl);
        vfloat32m1_t _k22 = __riscv_vle32_v_f32m1(k0 + packn * 8, vl);

        int i = 0;
        for (; i < outh; i++)
        {
            int j = 0;
            for (; j + 1 < outw; j += 2)
            {
                vfloat32m1_t _sum00 = _bias0;
                vfloat32m1_t _sum01 = _bias0;

                vfloat32m1_t _r00 = __riscv_vle32_v_f32m1(r0, vl);
                vfloat32m1_t _r01 = __riscv_vle32_v_f32m1(r0 + packn, vl);
                vfloat32m1_t _r02 = __riscv_vle32_v_f32m1(r0 + packn * 2, vl);
                vfloat32m1_t _r03 = __riscv_vle32_v_f32m1(r0 + packn * 3, vl);
                vfloat32m1_t _r04 = __riscv_vle32_v_f32m1(r0 + packn * 4, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k00, _r00, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k01, _r01, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k02, _r02, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k00, _r02, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k01, _r03, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k02, _r04, vl);

                vfloat32m1_t _r10 = __riscv_vle32_v_f32m1(r1, vl);
                vfloat32m1_t _r11 = __riscv_vle32_v_f32m1(r1 + packn, vl);
                vfloat32m1_t _r12 = __riscv_vle32_v_f32m1(r1 + packn * 2, vl);
                vfloat32m1_t _r13 = __riscv_vle32_v_f32m1(r1 + packn * 3, vl);
                vfloat32m1_t _r14 = __riscv_vle32_v_f32m1(r1 + packn * 4, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k10, _r10, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k11, _r11, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k12, _r12, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k10, _r12, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k11, _r13, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k12, _r14, vl);

                vfloat32m1_t _r20 = __riscv_vle32_v_f32m1(r2, vl);
                vfloat32m1_t _r21 = __riscv_vle32_v_f32m1(r2 + packn, vl);
                vfloat32m1_t _r22 = __riscv_vle32_v_f32m1(r2 + packn * 2, vl);
                vfloat32m1_t _r23 = __riscv_vle32_v_f32m1(r2 + packn * 3, vl);
                vfloat32m1_t _r24 = __riscv_vle32_v_f32m1(r2 + packn * 4, vl);

                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k20, _r20, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k21, _r21, vl);
                _sum00 = __riscv_vfmacc_vv_f32m1(_sum00, _k22, _r22, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k20, _r22, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k21, _r23, vl);
                _sum01 = __riscv_vfmacc_vv_f32m1(_sum01, _k22, _r24, vl);

                __riscv_vse32_v_f32m1(outptr0, _sum00, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn, _sum01, vl);

                outptr0 += packn * 2;

                r0 += packn * 4;
                r1 += packn * 4;
                r2 += packn * 4;
            }
            for (; j < outw; j++)
            {
                vfloat32m1_t _sum0 = _bias0;

                vfloat32m1_t _r00 = __riscv_vle32_v_f32m1(r0, vl);
                vfloat32m1_t _r01 = __riscv_vle32_v_f32m1(r0 + packn, vl);
                vfloat32m1_t _r02 = __riscv_vle32_v_f32m1(r0 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k00, _r00, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k01, _r01, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k02, _r02, vl);

                vfloat32m1_t _r10 = __riscv_vle32_v_f32m1(r1, vl);
                vfloat32m1_t _r11 = __riscv_vle32_v_f32m1(r1 + packn, vl);
                vfloat32m1_t _r12 = __riscv_vle32_v_f32m1(r1 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k10, _r10, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k11, _r11, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k12, _r12, vl);

                vfloat32m1_t _r20 = __riscv_vle32_v_f32m1(r2, vl);
                vfloat32m1_t _r21 = __riscv_vle32_v_f32m1(r2 + packn, vl);
                vfloat32m1_t _r22 = __riscv_vle32_v_f32m1(r2 + packn * 2, vl);

                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k20, _r20, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k21, _r21, vl);
                _sum0 = __riscv_vfmacc_vv_f32m1(_sum0, _k22, _r22, vl);

                __riscv_vse32_v_f32m1(outptr0, _sum0, vl);

                outptr0 += packn;

                r0 += packn * 2;
                r1 += packn * 2;
                r2 += packn * 2;
            }

            r0 += tailstep;
            r1 += tailstep;
            r2 += tailstep;
        }
    }
}
