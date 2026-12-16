// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Fallback switch: set NCNN_CONVDW_RVV_WIDEWIN to 0 (or build with
// -DNCNN_CONVDW_RVV_WIDEWIN=0) to restore the original m1 implementation.
// The whole file stays under the __riscv_vector protection so xtheadvector
// builds keep using the original non-RVV path.
#ifndef NCNN_CONVDW_RVV_WIDEWIN
#define NCNN_CONVDW_RVV_WIDEWIN 1
#endif

#if __riscv_vector

#if NCNN_CONVDW_RVV_WIDEWIN
static void convdw3x3s1_packn_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int packn = csrr_vlenb() / 4;
    const size_t vl4 = __riscv_vsetvl_e32m4(packn * 4);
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


        const size_t vl2 = __riscv_vsetvl_e32m2(packn * 2);
        const size_t vl = __riscv_vsetvl_e32m1(packn);

        int i = 0;
        for (; i + 1 < outh; i += 2)
        {
            int j = 0;
            // 4 output columns x 2 output rows. One m4 + one m2 contiguous
            // load per input row fills the 6-column sliding window; vget
            // splits the wide group into m1 lane groups without extra insns.
            // live vector registers: 8 sums + 9 weights + 6 window + 1 bias = 24
            for (; j + 3 < outw; j += 4)
            {
                vfloat32m1_t _s00 = _bias0;
                vfloat32m1_t _s01 = _bias0;
                vfloat32m1_t _s02 = _bias0;
                vfloat32m1_t _s03 = _bias0;
                vfloat32m1_t _s10 = _bias0;
                vfloat32m1_t _s11 = _bias0;
                vfloat32m1_t _s12 = _bias0;
                vfloat32m1_t _s13 = _bias0;

                vfloat32m4_t _t0 = __riscv_vle32_v_f32m4(r0, vl4);
                vfloat32m2_t _u0 = __riscv_vle32_v_f32m2(r0 + packn * 4, vl2);
                vfloat32m1_t _c0_0 = __riscv_vget_v_f32m4_f32m1(_t0, 0);
                vfloat32m1_t _c0_1 = __riscv_vget_v_f32m4_f32m1(_t0, 1);
                vfloat32m1_t _c0_2 = __riscv_vget_v_f32m4_f32m1(_t0, 2);
                vfloat32m1_t _c0_3 = __riscv_vget_v_f32m4_f32m1(_t0, 3);
                vfloat32m1_t _c0_4 = __riscv_vget_v_f32m2_f32m1(_u0, 0);
                vfloat32m1_t _c0_5 = __riscv_vget_v_f32m2_f32m1(_u0, 1);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k00, _c0_0, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k00, _c0_1, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k00, _c0_2, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k00, _c0_3, vl);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k01, _c0_1, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k01, _c0_2, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k01, _c0_3, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k01, _c0_4, vl);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k02, _c0_2, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k02, _c0_3, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k02, _c0_4, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k02, _c0_5, vl);
                __asm__ __volatile__("" ::: "memory");

                vfloat32m4_t _t1 = __riscv_vle32_v_f32m4(r1, vl4);
                vfloat32m2_t _u1 = __riscv_vle32_v_f32m2(r1 + packn * 4, vl2);
                vfloat32m1_t _c1_0 = __riscv_vget_v_f32m4_f32m1(_t1, 0);
                vfloat32m1_t _c1_1 = __riscv_vget_v_f32m4_f32m1(_t1, 1);
                vfloat32m1_t _c1_2 = __riscv_vget_v_f32m4_f32m1(_t1, 2);
                vfloat32m1_t _c1_3 = __riscv_vget_v_f32m4_f32m1(_t1, 3);
                vfloat32m1_t _c1_4 = __riscv_vget_v_f32m2_f32m1(_u1, 0);
                vfloat32m1_t _c1_5 = __riscv_vget_v_f32m2_f32m1(_u1, 1);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k10, _c1_0, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k10, _c1_1, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k10, _c1_2, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k10, _c1_3, vl);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k11, _c1_1, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k11, _c1_2, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k11, _c1_3, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k11, _c1_4, vl);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k12, _c1_2, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k12, _c1_3, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k12, _c1_4, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k12, _c1_5, vl);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k00, _c1_0, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k00, _c1_1, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k00, _c1_2, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k00, _c1_3, vl);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k01, _c1_1, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k01, _c1_2, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k01, _c1_3, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k01, _c1_4, vl);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k02, _c1_2, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k02, _c1_3, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k02, _c1_4, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k02, _c1_5, vl);
                __asm__ __volatile__("" ::: "memory");

                vfloat32m4_t _t2 = __riscv_vle32_v_f32m4(r2, vl4);
                vfloat32m2_t _u2 = __riscv_vle32_v_f32m2(r2 + packn * 4, vl2);
                vfloat32m1_t _c2_0 = __riscv_vget_v_f32m4_f32m1(_t2, 0);
                vfloat32m1_t _c2_1 = __riscv_vget_v_f32m4_f32m1(_t2, 1);
                vfloat32m1_t _c2_2 = __riscv_vget_v_f32m4_f32m1(_t2, 2);
                vfloat32m1_t _c2_3 = __riscv_vget_v_f32m4_f32m1(_t2, 3);
                vfloat32m1_t _c2_4 = __riscv_vget_v_f32m2_f32m1(_u2, 0);
                vfloat32m1_t _c2_5 = __riscv_vget_v_f32m2_f32m1(_u2, 1);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k20, _c2_0, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k20, _c2_1, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k20, _c2_2, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k20, _c2_3, vl);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k21, _c2_1, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k21, _c2_2, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k21, _c2_3, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k21, _c2_4, vl);
                _s00 = __riscv_vfmacc_vv_f32m1(_s00, _k22, _c2_2, vl);
                _s01 = __riscv_vfmacc_vv_f32m1(_s01, _k22, _c2_3, vl);
                _s02 = __riscv_vfmacc_vv_f32m1(_s02, _k22, _c2_4, vl);
                _s03 = __riscv_vfmacc_vv_f32m1(_s03, _k22, _c2_5, vl);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k10, _c2_0, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k10, _c2_1, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k10, _c2_2, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k10, _c2_3, vl);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k11, _c2_1, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k11, _c2_2, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k11, _c2_3, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k11, _c2_4, vl);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k12, _c2_2, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k12, _c2_3, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k12, _c2_4, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k12, _c2_5, vl);
                __asm__ __volatile__("" ::: "memory");

                vfloat32m4_t _t3 = __riscv_vle32_v_f32m4(r3, vl4);
                vfloat32m2_t _u3 = __riscv_vle32_v_f32m2(r3 + packn * 4, vl2);
                vfloat32m1_t _c3_0 = __riscv_vget_v_f32m4_f32m1(_t3, 0);
                vfloat32m1_t _c3_1 = __riscv_vget_v_f32m4_f32m1(_t3, 1);
                vfloat32m1_t _c3_2 = __riscv_vget_v_f32m4_f32m1(_t3, 2);
                vfloat32m1_t _c3_3 = __riscv_vget_v_f32m4_f32m1(_t3, 3);
                vfloat32m1_t _c3_4 = __riscv_vget_v_f32m2_f32m1(_u3, 0);
                vfloat32m1_t _c3_5 = __riscv_vget_v_f32m2_f32m1(_u3, 1);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k20, _c3_0, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k20, _c3_1, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k20, _c3_2, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k20, _c3_3, vl);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k21, _c3_1, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k21, _c3_2, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k21, _c3_3, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k21, _c3_4, vl);
                _s10 = __riscv_vfmacc_vv_f32m1(_s10, _k22, _c3_2, vl);
                _s11 = __riscv_vfmacc_vv_f32m1(_s11, _k22, _c3_3, vl);
                _s12 = __riscv_vfmacc_vv_f32m1(_s12, _k22, _c3_4, vl);
                _s13 = __riscv_vfmacc_vv_f32m1(_s13, _k22, _c3_5, vl);
                __asm__ __volatile__("" ::: "memory");

                __riscv_vse32_v_f32m1(outptr0 + packn * 0, _s00, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn * 1, _s01, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn * 2, _s02, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn * 3, _s03, vl);
                __riscv_vse32_v_f32m1(outptr1 + packn * 0, _s10, vl);
                __riscv_vse32_v_f32m1(outptr1 + packn * 1, _s11, vl);
                __riscv_vse32_v_f32m1(outptr1 + packn * 2, _s12, vl);
                __riscv_vse32_v_f32m1(outptr1 + packn * 3, _s13, vl);

                outptr0 += packn * 4;
                outptr1 += packn * 4;

                r0 += packn * 4;
                r1 += packn * 4;
                r2 += packn * 4;
                r3 += packn * 4;
            }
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
}
#else
// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static void convdw3x3s1_packn_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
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
}
#endif // NCNN_CONVDW_RVV_WIDEWIN

#if NCNN_CONVDW_RVV_WIDEWIN
static void convdw3x3s2_packn_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int packn = csrr_vlenb() / 4;
    const size_t vl4 = __riscv_vsetvl_e32m4(packn * 4);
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
            // 4 stride-2 output columns share one 9-column contiguous window
            // per input row (m4 + m4 + m1 wide loads, vget splits are free).
            // live vector registers: 4 sums + 9 weights + 9 window + 1 bias = 23
            for (; j + 3 < outw; j += 4)
            {
                vfloat32m1_t _s0 = _bias0;
                vfloat32m1_t _s1 = _bias0;
                vfloat32m1_t _s2 = _bias0;
                vfloat32m1_t _s3 = _bias0;

                vfloat32m4_t _t0 = __riscv_vle32_v_f32m4(r0, vl4);
                vfloat32m4_t _u0 = __riscv_vle32_v_f32m4(r0 + packn * 4, vl4);
                vfloat32m1_t _c0_0 = __riscv_vget_v_f32m4_f32m1(_t0, 0);
                vfloat32m1_t _c0_1 = __riscv_vget_v_f32m4_f32m1(_t0, 1);
                vfloat32m1_t _c0_2 = __riscv_vget_v_f32m4_f32m1(_t0, 2);
                vfloat32m1_t _c0_3 = __riscv_vget_v_f32m4_f32m1(_t0, 3);
                vfloat32m1_t _c0_4 = __riscv_vget_v_f32m4_f32m1(_u0, 0);
                vfloat32m1_t _c0_5 = __riscv_vget_v_f32m4_f32m1(_u0, 1);
                vfloat32m1_t _c0_6 = __riscv_vget_v_f32m4_f32m1(_u0, 2);
                vfloat32m1_t _c0_7 = __riscv_vget_v_f32m4_f32m1(_u0, 3);
                vfloat32m1_t _c0_8 = __riscv_vle32_v_f32m1(r0 + packn * 8, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k00, _c0_0, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k00, _c0_2, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k00, _c0_4, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k00, _c0_6, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k01, _c0_1, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k01, _c0_3, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k01, _c0_5, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k01, _c0_7, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k02, _c0_2, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k02, _c0_4, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k02, _c0_6, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k02, _c0_8, vl);
                __asm__ __volatile__("" ::: "memory");

                vfloat32m4_t _t1 = __riscv_vle32_v_f32m4(r1, vl4);
                vfloat32m4_t _u1 = __riscv_vle32_v_f32m4(r1 + packn * 4, vl4);
                vfloat32m1_t _c1_0 = __riscv_vget_v_f32m4_f32m1(_t1, 0);
                vfloat32m1_t _c1_1 = __riscv_vget_v_f32m4_f32m1(_t1, 1);
                vfloat32m1_t _c1_2 = __riscv_vget_v_f32m4_f32m1(_t1, 2);
                vfloat32m1_t _c1_3 = __riscv_vget_v_f32m4_f32m1(_t1, 3);
                vfloat32m1_t _c1_4 = __riscv_vget_v_f32m4_f32m1(_u1, 0);
                vfloat32m1_t _c1_5 = __riscv_vget_v_f32m4_f32m1(_u1, 1);
                vfloat32m1_t _c1_6 = __riscv_vget_v_f32m4_f32m1(_u1, 2);
                vfloat32m1_t _c1_7 = __riscv_vget_v_f32m4_f32m1(_u1, 3);
                vfloat32m1_t _c1_8 = __riscv_vle32_v_f32m1(r1 + packn * 8, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k10, _c1_0, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k10, _c1_2, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k10, _c1_4, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k10, _c1_6, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k11, _c1_1, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k11, _c1_3, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k11, _c1_5, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k11, _c1_7, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k12, _c1_2, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k12, _c1_4, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k12, _c1_6, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k12, _c1_8, vl);
                __asm__ __volatile__("" ::: "memory");

                vfloat32m4_t _t2 = __riscv_vle32_v_f32m4(r2, vl4);
                vfloat32m4_t _u2 = __riscv_vle32_v_f32m4(r2 + packn * 4, vl4);
                vfloat32m1_t _c2_0 = __riscv_vget_v_f32m4_f32m1(_t2, 0);
                vfloat32m1_t _c2_1 = __riscv_vget_v_f32m4_f32m1(_t2, 1);
                vfloat32m1_t _c2_2 = __riscv_vget_v_f32m4_f32m1(_t2, 2);
                vfloat32m1_t _c2_3 = __riscv_vget_v_f32m4_f32m1(_t2, 3);
                vfloat32m1_t _c2_4 = __riscv_vget_v_f32m4_f32m1(_u2, 0);
                vfloat32m1_t _c2_5 = __riscv_vget_v_f32m4_f32m1(_u2, 1);
                vfloat32m1_t _c2_6 = __riscv_vget_v_f32m4_f32m1(_u2, 2);
                vfloat32m1_t _c2_7 = __riscv_vget_v_f32m4_f32m1(_u2, 3);
                vfloat32m1_t _c2_8 = __riscv_vle32_v_f32m1(r2 + packn * 8, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k20, _c2_0, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k20, _c2_2, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k20, _c2_4, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k20, _c2_6, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k21, _c2_1, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k21, _c2_3, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k21, _c2_5, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k21, _c2_7, vl);
                _s0 = __riscv_vfmacc_vv_f32m1(_s0, _k22, _c2_2, vl);
                _s1 = __riscv_vfmacc_vv_f32m1(_s1, _k22, _c2_4, vl);
                _s2 = __riscv_vfmacc_vv_f32m1(_s2, _k22, _c2_6, vl);
                _s3 = __riscv_vfmacc_vv_f32m1(_s3, _k22, _c2_8, vl);
                __asm__ __volatile__("" ::: "memory");

                __riscv_vse32_v_f32m1(outptr0 + packn * 0, _s0, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn * 1, _s1, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn * 2, _s2, vl);
                __riscv_vse32_v_f32m1(outptr0 + packn * 3, _s3, vl);

                outptr0 += packn * 4;

                r0 += packn * 8;
                r1 += packn * 8;
                r2 += packn * 8;
            }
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
#else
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
#endif // NCNN_CONVDW_RVV_WIDEWIN

#endif // __riscv_vector
