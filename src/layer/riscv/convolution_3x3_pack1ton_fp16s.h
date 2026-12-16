// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause


// register-aware pack1ton convolution: trade (LMUL, NR) under the 32-vreg budget
//   L * NR + L <= 32   (NR accumulators of LMUL L, L vregs for the wide weight operand)
// weights are repacked per k step (q, kernel tap) into the interleaved layout
//   [pg][k][g0 packn][g1 packn]...[g(L-1) packn]
// so one contiguous wide weight load feeds all NR spatial-column accumulators.
// NCNN_RVV_PACK1TON_LMUL = 1 falls back to the original m1 path.
#ifndef NCNN_RVV_PACK1TON_LMUL
#define NCNN_RVV_PACK1TON_LMUL 2
#endif
#ifndef NCNN_RVV_PACK1TON_NR
#define NCNN_RVV_PACK1TON_NR 14
#endif
#if __riscv_vector && !defined(__riscv_xtheadvector) && (NCNN_RVV_PACK1TON_LMUL == 2 || NCNN_RVV_PACK1TON_LMUL == 4) && NCNN_RVV_PACK1TON_NR >= 1 && (NCNN_RVV_PACK1TON_LMUL * (NCNN_RVV_PACK1TON_NR + 1)) <= 32
#define NCNN_RVV_PACK1TON_RA 1
#else
#define NCNN_RVV_PACK1TON_RA 0
#endif

#if NCNN_RVV_PACK1TON_RA
#if NCNN_RVV_PACK1TON_LMUL == 2
#define NCNN_P1T_WT vfloat16m2_t
#define NCNN_P1T_VSETW(n) __riscv_vsetvl_e16m2(n)
#define NCNN_P1T_VLEW(p, v) __riscv_vle16_v_f16m2(p, v)
#define NCNN_P1T_FMAW(a, s, w, v) __riscv_vfmacc_vf_f16m2(a, s, w, v)
#define NCNN_P1T_JOIN(a, b, c, d) __riscv_vcreate_v_f16m1_f16m2(a, b)
#define NCNN_P1T_GET(v, i) __riscv_vget_v_f16m2_f16m1(v, i)
#define NCNN_P1T_VLE1(p, v) __riscv_vle16_v_f16m1(p, v)
#define NCNN_P1T_VSE1(p, x, v) __riscv_vse16_v_f16m1(p, x, v)
#define NCNN_P1T_FMA1(a, s, k, v) __riscv_vfmacc_vf_f16m1(a, s, k, v)
#endif
#if NCNN_RVV_PACK1TON_LMUL == 4
#define NCNN_P1T_WT vfloat16m4_t
#define NCNN_P1T_VSETW(n) __riscv_vsetvl_e16m4(n)
#define NCNN_P1T_VLEW(p, v) __riscv_vle16_v_f16m4(p, v)
#define NCNN_P1T_FMAW(a, s, w, v) __riscv_vfmacc_vf_f16m4(a, s, w, v)
#define NCNN_P1T_JOIN(a, b, c, d) __riscv_vcreate_v_f16m1_f16m4(a, b, c, d)
#define NCNN_P1T_GET(v, i) __riscv_vget_v_f16m4_f16m1(v, i)
#define NCNN_P1T_VLE1(p, v) __riscv_vle16_v_f16m1(p, v)
#define NCNN_P1T_VSE1(p, x, v) __riscv_vse16_v_f16m1(p, x, v)
#define NCNN_P1T_FMA1(a, s, k, v) __riscv_vfmacc_vf_f16m1(a, s, k, v)
#endif
#if NCNN_RVV_PACK1TON_NR == 1
#define NCNN_P1T_ACC(F) F(_s0, 0)
#elif NCNN_RVV_PACK1TON_NR == 2
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1)
#elif NCNN_RVV_PACK1TON_NR == 3
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2)
#elif NCNN_RVV_PACK1TON_NR == 4
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3)
#elif NCNN_RVV_PACK1TON_NR == 5
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4)
#elif NCNN_RVV_PACK1TON_NR == 6
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5)
#elif NCNN_RVV_PACK1TON_NR == 7
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6)
#elif NCNN_RVV_PACK1TON_NR == 8
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7)
#elif NCNN_RVV_PACK1TON_NR == 9
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7) F(_s8, 8)
#elif NCNN_RVV_PACK1TON_NR == 10
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7) F(_s8, 8) F(_s9, 9)
#elif NCNN_RVV_PACK1TON_NR == 11
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7) F(_s8, 8) F(_s9, 9) F(_s10, 10)
#elif NCNN_RVV_PACK1TON_NR == 12
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7) F(_s8, 8) F(_s9, 9) F(_s10, 10) F(_s11, 11)
#elif NCNN_RVV_PACK1TON_NR == 13
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7) F(_s8, 8) F(_s9, 9) F(_s10, 10) F(_s11, 11) F(_s12, 12)
#elif NCNN_RVV_PACK1TON_NR == 14
#define NCNN_P1T_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7) F(_s8, 8) F(_s9, 9) F(_s10, 10) F(_s11, 11) F(_s12, 12) F(_s13, 13)
#endif
#define NCNN_P1T_DECL(acc, n) NCNN_P1T_WT acc;
#define NCNN_P1T_FMA(acc, n) acc = NCNN_P1T_FMAW(acc, rr[kr][stride * (n) + kc], _w, vlw);
#if NCNN_RVV_PACK1TON_LMUL == 2
#define NCNN_P1T_LOAD(acc, n) acc = NCNN_P1T_JOIN(NCNN_P1T_VLE1(outp0 + (size_t)(n) * packn, vl), NCNN_P1T_VLE1(outp1 + (size_t)(n) * packn, vl), 0, 0);
#define NCNN_P1T_STORE(acc, n) NCNN_P1T_VSE1(outp0 + (size_t)(n) * packn, NCNN_P1T_GET(acc, 0), vl); NCNN_P1T_VSE1(outp1 + (size_t)(n) * packn, NCNN_P1T_GET(acc, 1), vl);
#else
#define NCNN_P1T_LOAD(acc, n) acc = NCNN_P1T_JOIN(NCNN_P1T_VLE1(outp0 + (size_t)(n) * packn, vl), NCNN_P1T_VLE1(outp1 + (size_t)(n) * packn, vl), NCNN_P1T_VLE1(outp2 + (size_t)(n) * packn, vl), NCNN_P1T_VLE1(outp3 + (size_t)(n) * packn, vl));
#define NCNN_P1T_STORE(acc, n) NCNN_P1T_VSE1(outp0 + (size_t)(n) * packn, NCNN_P1T_GET(acc, 0), vl); NCNN_P1T_VSE1(outp1 + (size_t)(n) * packn, NCNN_P1T_GET(acc, 1), vl); NCNN_P1T_VSE1(outp2 + (size_t)(n) * packn, NCNN_P1T_GET(acc, 2), vl); NCNN_P1T_VSE1(outp3 + (size_t)(n) * packn, NCNN_P1T_GET(acc, 3), vl);
#endif
#endif // NCNN_RVV_PACK1TON_RA

#if NCNN_RVV_PACK1TON_RA
static void conv3x3s1_pack1ton_fp16sa_rvv_ra(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int packn = csrr_vlenb() / 2;
    const size_t vl = __riscv_vsetvl_e16m1(packn);
    const int L = NCNN_RVV_PACK1TON_LMUL;
    const int NR = NCNN_RVV_PACK1TON_NR;
    const size_t vlw = NCNN_P1T_VSETW(L * packn);
    const int maxk = 9;
    const int KW = 3;
    const int KH = 3;
    const int stride = 1;

    const int inch = bottom_blob.c;
    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int outch = top_blob.c;
    const int npg = outch / L;

    // [pg][q][tap][g0 packn]...[g(L-1) packn] interleaved weight buffer
    Mat kernel_ra;
    kernel_ra.create((int)((size_t)npg * inch * maxk * L * packn), (size_t)2u, 1);
    {
        __fp16* dst = kernel_ra;
        for (int pp = 0; pp < npg; pp++)
        {
            for (int q = 0; q < inch; q++)
            {
                for (int t = 0; t < maxk; t++)
                {
                    for (int g = 0; g < L; g++)
                    {
                        const __fp16* src0 = kernel.channel(pp * L + g);
                        const __fp16* src = src0 + ((size_t)q * maxk + t) * packn;
                        vfloat16m1_t _v = __riscv_vle16_v_f16m1(src, vl);
                        __riscv_vse16_v_f16m1(dst, _v, vl);
                        dst += packn;
                    }
                }
            }
        }
    }

    const __fp16* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int pp = 0; pp < npg; pp++)
    {
        const int p = pp * L;

#if NCNN_RVV_PACK1TON_LMUL >= 1
        vfloat16m1_t _b0 = bias ? __riscv_vle16_v_f16m1(bias + (p + 0) * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        top_blob.channel(p + 0).fill(_b0);
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 2
        vfloat16m1_t _b1 = bias ? __riscv_vle16_v_f16m1(bias + (p + 1) * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        top_blob.channel(p + 1).fill(_b1);
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 3
        vfloat16m1_t _b2 = bias ? __riscv_vle16_v_f16m1(bias + (p + 2) * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        top_blob.channel(p + 2).fill(_b2);
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 4
        vfloat16m1_t _b3 = bias ? __riscv_vle16_v_f16m1(bias + (p + 3) * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        top_blob.channel(p + 3).fill(_b3);
#endif

        __fp16* kwg0 = kernel_ra;
        __fp16* kwg = kwg0 + (size_t)pp * inch * maxk * L * packn;

        for (int i = 0; i < outh; i++)
        {
            int j = 0;
            for (; j + NR - 1 < outw; j += NR)
            {
                const size_t outoff = (size_t)i * outw * packn + (size_t)j * packn;
#if NCNN_RVV_PACK1TON_LMUL >= 1
                __fp16* outp0 = top_blob.channel(p + 0);
                outp0 += outoff;
#else
                __fp16* outp0 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 2
                __fp16* outp1 = top_blob.channel(p + 1);
                outp1 += outoff;
#else
                __fp16* outp1 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 3
                __fp16* outp2 = top_blob.channel(p + 2);
                outp2 += outoff;
#else
                __fp16* outp2 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 4
                __fp16* outp3 = top_blob.channel(p + 3);
                outp3 += outoff;
#else
                __fp16* outp3 = outp0;
#endif
                NCNN_P1T_ACC(NCNN_P1T_DECL)
                NCNN_P1T_ACC(NCNN_P1T_LOAD)

                for (int q = 0; q < inch; q++)
                {
                    const Mat img0 = bottom_blob.channel(q);
                    const __fp16* rr[KH];
                    rr[0] = img0.row<const __fp16>(stride * i + 0) + stride * j;
                    rr[1] = img0.row<const __fp16>(stride * i + 1) + stride * j;
                    rr[2] = img0.row<const __fp16>(stride * i + 2) + stride * j;
                    const __fp16* kw = kwg + (size_t)q * maxk * L * packn;
                    for (int kr = 0; kr < KH; kr++)
                    {
                        for (int kc = 0; kc < KW; kc++)
                        {
                            const int t = kr * KW + kc;
                            NCNN_P1T_WT _w = NCNN_P1T_VLEW(kw + t * L * packn, vlw);
                            NCNN_P1T_ACC(NCNN_P1T_FMA)
                        }
                    }
                }

                NCNN_P1T_ACC(NCNN_P1T_STORE)
            }

            // remaining columns: m1 path
            for (; j < outw; j++)
            {
                for (int g = 0; g < L; g++)
                {
                    __fp16* outptr0 = top_blob.channel(p + g);
                    __fp16* outptr = outptr0 + (size_t)i * outw * packn + (size_t)j * packn;
                    vfloat16m1_t _sum = __riscv_vle16_v_f16m1(outptr, vl);
                    for (int q = 0; q < inch; q++)
                    {
                        const Mat img0 = bottom_blob.channel(q);
                        const __fp16* rr[KH];
                        rr[0] = img0.row<const __fp16>(stride * i + 0);
                        rr[1] = img0.row<const __fp16>(stride * i + 1);
                        rr[2] = img0.row<const __fp16>(stride * i + 2);
                        const __fp16* kptr0 = kernel.channel(p + g);
                        const __fp16* kptr = kptr0 + (size_t)q * maxk * packn;
                        for (int kr = 0; kr < KH; kr++)
                        {
                            for (int kc = 0; kc < KW; kc++)
                            {
                                vfloat16m1_t _k = __riscv_vle16_v_f16m1(kptr + (kr * KW + kc) * packn, vl);
                                _sum = NCNN_P1T_FMA1(_sum, rr[kr][stride * j + kc], _k, vl);
                            }
                        }
                    }
                    __riscv_vse16_v_f16m1(outptr, _sum, vl);
                }
            }
        }
    }
}

static void conv3x3s2_pack1ton_fp16sa_rvv_ra(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int packn = csrr_vlenb() / 2;
    const size_t vl = __riscv_vsetvl_e16m1(packn);
    const int L = NCNN_RVV_PACK1TON_LMUL;
    const int NR = NCNN_RVV_PACK1TON_NR;
    const size_t vlw = NCNN_P1T_VSETW(L * packn);
    const int maxk = 9;
    const int KW = 3;
    const int KH = 3;
    const int stride = 2;

    const int inch = bottom_blob.c;
    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int outch = top_blob.c;
    const int npg = outch / L;

    // [pg][q][tap][g0 packn]...[g(L-1) packn] interleaved weight buffer
    Mat kernel_ra;
    kernel_ra.create((int)((size_t)npg * inch * maxk * L * packn), (size_t)2u, 1);
    {
        __fp16* dst = kernel_ra;
        for (int pp = 0; pp < npg; pp++)
        {
            for (int q = 0; q < inch; q++)
            {
                for (int t = 0; t < maxk; t++)
                {
                    for (int g = 0; g < L; g++)
                    {
                        const __fp16* src0 = kernel.channel(pp * L + g);
                        const __fp16* src = src0 + ((size_t)q * maxk + t) * packn;
                        vfloat16m1_t _v = __riscv_vle16_v_f16m1(src, vl);
                        __riscv_vse16_v_f16m1(dst, _v, vl);
                        dst += packn;
                    }
                }
            }
        }
    }

    const __fp16* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int pp = 0; pp < npg; pp++)
    {
        const int p = pp * L;

#if NCNN_RVV_PACK1TON_LMUL >= 1
        vfloat16m1_t _b0 = bias ? __riscv_vle16_v_f16m1(bias + (p + 0) * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        top_blob.channel(p + 0).fill(_b0);
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 2
        vfloat16m1_t _b1 = bias ? __riscv_vle16_v_f16m1(bias + (p + 1) * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        top_blob.channel(p + 1).fill(_b1);
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 3
        vfloat16m1_t _b2 = bias ? __riscv_vle16_v_f16m1(bias + (p + 2) * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        top_blob.channel(p + 2).fill(_b2);
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 4
        vfloat16m1_t _b3 = bias ? __riscv_vle16_v_f16m1(bias + (p + 3) * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        top_blob.channel(p + 3).fill(_b3);
#endif

#if NCNN_RVV_PACK1TON_LMUL >= 1
        __fp16* outp0 = top_blob.channel(p + 0);
#else
        __fp16* outp0 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 2
        __fp16* outp1 = top_blob.channel(p + 1);
#else
        __fp16* outp1 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 3
        __fp16* outp2 = top_blob.channel(p + 2);
#else
        __fp16* outp2 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 4
        __fp16* outp3 = top_blob.channel(p + 3);
#else
        __fp16* outp3 = outp0;
#endif
        __fp16* kwg0 = kernel_ra;
        __fp16* kwg = kwg0 + (size_t)pp * inch * maxk * L * packn;

        for (int i = 0; i < outh; i++)
        {
            int j = 0;
            for (; j + NR - 1 < outw; j += NR)
            {
                const size_t outoff = (size_t)i * outw * packn + (size_t)j * packn;
#if NCNN_RVV_PACK1TON_LMUL >= 1
                __fp16* outp0 = top_blob.channel(p + 0);
                outp0 += outoff;
#else
                __fp16* outp0 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 2
                __fp16* outp1 = top_blob.channel(p + 1);
                outp1 += outoff;
#else
                __fp16* outp1 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 3
                __fp16* outp2 = top_blob.channel(p + 2);
                outp2 += outoff;
#else
                __fp16* outp2 = outp0;
#endif
#if NCNN_RVV_PACK1TON_LMUL >= 4
                __fp16* outp3 = top_blob.channel(p + 3);
                outp3 += outoff;
#else
                __fp16* outp3 = outp0;
#endif
                NCNN_P1T_ACC(NCNN_P1T_DECL)
                NCNN_P1T_ACC(NCNN_P1T_LOAD)

                for (int q = 0; q < inch; q++)
                {
                    const Mat img0 = bottom_blob.channel(q);
                    const __fp16* rr[KH];
                    rr[0] = img0.row<const __fp16>(stride * i + 0) + stride * j;
                    rr[1] = img0.row<const __fp16>(stride * i + 1) + stride * j;
                    rr[2] = img0.row<const __fp16>(stride * i + 2) + stride * j;
                    const __fp16* kw = kwg + (size_t)q * maxk * L * packn;
                    for (int kr = 0; kr < KH; kr++)
                    {
                        for (int kc = 0; kc < KW; kc++)
                        {
                            const int t = kr * KW + kc;
                            NCNN_P1T_WT _w = NCNN_P1T_VLEW(kw + t * L * packn, vlw);
                            NCNN_P1T_ACC(NCNN_P1T_FMA)
                        }
                    }
                }

                NCNN_P1T_ACC(NCNN_P1T_STORE)
            }

            // remaining columns: m1 path
            for (; j < outw; j++)
            {
                for (int g = 0; g < L; g++)
                {
                    __fp16* outptr0 = top_blob.channel(p + g);
                    __fp16* outptr = outptr0 + (size_t)i * outw * packn + (size_t)j * packn;
                    vfloat16m1_t _sum = __riscv_vle16_v_f16m1(outptr, vl);
                    for (int q = 0; q < inch; q++)
                    {
                        const Mat img0 = bottom_blob.channel(q);
                        const __fp16* rr[KH];
                        rr[0] = img0.row<const __fp16>(stride * i + 0);
                        rr[1] = img0.row<const __fp16>(stride * i + 1);
                        rr[2] = img0.row<const __fp16>(stride * i + 2);
                        const __fp16* kptr0 = kernel.channel(p + g);
                        const __fp16* kptr = kptr0 + (size_t)q * maxk * packn;
                        for (int kr = 0; kr < KH; kr++)
                        {
                            for (int kc = 0; kc < KW; kc++)
                            {
                                vfloat16m1_t _k = __riscv_vle16_v_f16m1(kptr + (kr * KW + kc) * packn, vl);
                                _sum = NCNN_P1T_FMA1(_sum, rr[kr][stride * j + kc], _k, vl);
                            }
                        }
                    }
                    __riscv_vse16_v_f16m1(outptr, _sum, vl);
                }
            }
        }
    }
}

#endif // NCNN_RVV_PACK1TON_RA

static void conv3x3s1_pack1ton_fp16sa_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int packn = csrr_vlenb() / 2;
    const size_t vl = __riscv_vsetvl_e16m1(packn);

    int inch = bottom_blob.c;
    int outw = top_blob.w;
    int outh = top_blob.h;
    int outch = top_blob.c;

    const __fp16* bias = _bias;

        int p_start = 0;
#if NCNN_RVV_PACK1TON_RA
    if (outch >= NCNN_RVV_PACK1TON_LMUL)
    {
        conv3x3s1_pack1ton_fp16sa_rvv_ra(bottom_blob, top_blob, kernel, _bias, opt);
        p_start = outch / NCNN_RVV_PACK1TON_LMUL * NCNN_RVV_PACK1TON_LMUL;
    }
#endif
#pragma omp parallel for num_threads(opt.num_threads)
    for (int p = p_start; p < outch; p++)
    {
        Mat out0 = top_blob.channel(p);

        vfloat16m1_t _bias0 = bias ? __riscv_vle16_v_f16m1(bias + p * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        out0.fill(_bias0);

        const __fp16* k0 = kernel.channel(p);

        int q = 0;
        for (; q < inch; q++)
        {
            __fp16* outptr0 = out0;

            const Mat img0 = bottom_blob.channel(q);

            const __fp16* r0 = img0.row<const __fp16>(0);
            const __fp16* r1 = img0.row<const __fp16>(1);
            const __fp16* r2 = img0.row<const __fp16>(2);

            vfloat16m1_t _k00 = __riscv_vle16_v_f16m1(k0, vl);
            vfloat16m1_t _k01 = __riscv_vle16_v_f16m1(k0 + packn, vl);
            vfloat16m1_t _k02 = __riscv_vle16_v_f16m1(k0 + packn * 2, vl);
            vfloat16m1_t _k10 = __riscv_vle16_v_f16m1(k0 + packn * 3, vl);
            vfloat16m1_t _k11 = __riscv_vle16_v_f16m1(k0 + packn * 4, vl);
            vfloat16m1_t _k12 = __riscv_vle16_v_f16m1(k0 + packn * 5, vl);
            vfloat16m1_t _k20 = __riscv_vle16_v_f16m1(k0 + packn * 6, vl);
            vfloat16m1_t _k21 = __riscv_vle16_v_f16m1(k0 + packn * 7, vl);
            vfloat16m1_t _k22 = __riscv_vle16_v_f16m1(k0 + packn * 8, vl);

            int i = 0;
            for (; i < outh; i++)
            {
                int j = 0;
                for (; j + 7 < outw; j += 8)
                {
                    vfloat16m1_t _sum0 = __riscv_vle16_v_f16m1(outptr0, vl);
                    vfloat16m1_t _sum1 = __riscv_vle16_v_f16m1(outptr0 + packn, vl);
                    vfloat16m1_t _sum2 = __riscv_vle16_v_f16m1(outptr0 + packn * 2, vl);
                    vfloat16m1_t _sum3 = __riscv_vle16_v_f16m1(outptr0 + packn * 3, vl);
                    vfloat16m1_t _sum4 = __riscv_vle16_v_f16m1(outptr0 + packn * 4, vl);
                    vfloat16m1_t _sum5 = __riscv_vle16_v_f16m1(outptr0 + packn * 5, vl);
                    vfloat16m1_t _sum6 = __riscv_vle16_v_f16m1(outptr0 + packn * 6, vl);
                    vfloat16m1_t _sum7 = __riscv_vle16_v_f16m1(outptr0 + packn * 7, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[0], _k00, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[1], _k00, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[2], _k00, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[3], _k00, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r0[4], _k00, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r0[5], _k00, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r0[6], _k00, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r0[7], _k00, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[1], _k01, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[2], _k01, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[3], _k01, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[4], _k01, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r0[5], _k01, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r0[6], _k01, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r0[7], _k01, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r0[8], _k01, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[2], _k02, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[3], _k02, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[4], _k02, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[5], _k02, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r0[6], _k02, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r0[7], _k02, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r0[8], _k02, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r0[9], _k02, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[0], _k10, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[1], _k10, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[2], _k10, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[3], _k10, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r1[4], _k10, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r1[5], _k10, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r1[6], _k10, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r1[7], _k10, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[1], _k11, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[2], _k11, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[3], _k11, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[4], _k11, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r1[5], _k11, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r1[6], _k11, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r1[7], _k11, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r1[8], _k11, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[2], _k12, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[3], _k12, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[4], _k12, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[5], _k12, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r1[6], _k12, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r1[7], _k12, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r1[8], _k12, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r1[9], _k12, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[0], _k20, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[1], _k20, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[2], _k20, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[3], _k20, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r2[4], _k20, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r2[5], _k20, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r2[6], _k20, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r2[7], _k20, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[1], _k21, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[2], _k21, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[3], _k21, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[4], _k21, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r2[5], _k21, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r2[6], _k21, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r2[7], _k21, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r2[8], _k21, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[2], _k22, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[3], _k22, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[4], _k22, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[5], _k22, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r2[6], _k22, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r2[7], _k22, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r2[8], _k22, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r2[9], _k22, vl);

                    __riscv_vse16_v_f16m1(outptr0, _sum0, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn, _sum1, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 2, _sum2, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 3, _sum3, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 4, _sum4, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 5, _sum5, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 6, _sum6, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 7, _sum7, vl);

                    outptr0 += packn * 8;

                    r0 += 8;
                    r1 += 8;
                    r2 += 8;
                }
                for (; j + 3 < outw; j += 4)
                {
                    vfloat16m1_t _sum0 = __riscv_vle16_v_f16m1(outptr0, vl);
                    vfloat16m1_t _sum1 = __riscv_vle16_v_f16m1(outptr0 + packn, vl);
                    vfloat16m1_t _sum2 = __riscv_vle16_v_f16m1(outptr0 + packn * 2, vl);
                    vfloat16m1_t _sum3 = __riscv_vle16_v_f16m1(outptr0 + packn * 3, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[0], _k00, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[1], _k00, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[2], _k00, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[3], _k00, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[1], _k01, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[2], _k01, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[3], _k01, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[4], _k01, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[2], _k02, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[3], _k02, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[4], _k02, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[5], _k02, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[0], _k10, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[1], _k10, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[2], _k10, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[3], _k10, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[1], _k11, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[2], _k11, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[3], _k11, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[4], _k11, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[2], _k12, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[3], _k12, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[4], _k12, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[5], _k12, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[0], _k20, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[1], _k20, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[2], _k20, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[3], _k20, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[1], _k21, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[2], _k21, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[3], _k21, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[4], _k21, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[2], _k22, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[3], _k22, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[4], _k22, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[5], _k22, vl);

                    __riscv_vse16_v_f16m1(outptr0, _sum0, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn, _sum1, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 2, _sum2, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 3, _sum3, vl);

                    outptr0 += packn * 4;

                    r0 += 4;
                    r1 += 4;
                    r2 += 4;
                }
                for (; j + 1 < outw; j += 2)
                {
                    vfloat16m1_t _sum0 = __riscv_vle16_v_f16m1(outptr0, vl);
                    vfloat16m1_t _sum1 = __riscv_vle16_v_f16m1(outptr0 + packn, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[0], _k00, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[1], _k00, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[1], _k01, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[2], _k01, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[2], _k02, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[3], _k02, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[0], _k10, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[1], _k10, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[1], _k11, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[2], _k11, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[2], _k12, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[3], _k12, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[0], _k20, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[1], _k20, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[1], _k21, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[2], _k21, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[2], _k22, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[3], _k22, vl);

                    __riscv_vse16_v_f16m1(outptr0, _sum0, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn, _sum1, vl);

                    outptr0 += packn * 2;

                    r0 += 2;
                    r1 += 2;
                    r2 += 2;
                }
                for (; j < outw; j++)
                {
                    vfloat16m1_t _sum0 = __riscv_vle16_v_f16m1(outptr0, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[0], _k00, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[1], _k01, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[2], _k02, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[0], _k10, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[1], _k11, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[2], _k12, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[0], _k20, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[1], _k21, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[2], _k22, vl);

                    __riscv_vse16_v_f16m1(outptr0, _sum0, vl);

                    outptr0 += packn;

                    r0 += 1;
                    r1 += 1;
                    r2 += 1;
                }

                r0 += 2;
                r1 += 2;
                r2 += 2;
            }

            k0 += 9 * packn;
        }
    }
}

static void conv3x3s2_pack1ton_fp16sa_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int packn = csrr_vlenb() / 2;
    const size_t vl = __riscv_vsetvl_e16m1(packn);

    int w = bottom_blob.w;
    int inch = bottom_blob.c;
    int outw = top_blob.w;
    int outh = top_blob.h;
    int outch = top_blob.c;

    const int tailstep = w - 2 * outw + w;

    const __fp16* bias = _bias;

        int p_start = 0;
#if NCNN_RVV_PACK1TON_RA
    if (outch >= NCNN_RVV_PACK1TON_LMUL)
    {
        conv3x3s2_pack1ton_fp16sa_rvv_ra(bottom_blob, top_blob, kernel, _bias, opt);
        p_start = outch / NCNN_RVV_PACK1TON_LMUL * NCNN_RVV_PACK1TON_LMUL;
    }
#endif
#pragma omp parallel for num_threads(opt.num_threads)
    for (int p = p_start; p < outch; p++)
    {
        Mat out0 = top_blob.channel(p);

        vfloat16m1_t _bias0 = bias ? __riscv_vle16_v_f16m1(bias + p * packn, vl) : __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
        out0.fill(_bias0);

        const __fp16* k0 = kernel.channel(p);

        int q = 0;
        for (; q < inch; q++)
        {
            __fp16* outptr0 = out0;

            const Mat img0 = bottom_blob.channel(q);

            const __fp16* r0 = img0.row<const __fp16>(0);
            const __fp16* r1 = img0.row<const __fp16>(1);
            const __fp16* r2 = img0.row<const __fp16>(2);

            vfloat16m1_t _k00 = __riscv_vle16_v_f16m1(k0, vl);
            vfloat16m1_t _k01 = __riscv_vle16_v_f16m1(k0 + packn, vl);
            vfloat16m1_t _k02 = __riscv_vle16_v_f16m1(k0 + packn * 2, vl);
            vfloat16m1_t _k10 = __riscv_vle16_v_f16m1(k0 + packn * 3, vl);
            vfloat16m1_t _k11 = __riscv_vle16_v_f16m1(k0 + packn * 4, vl);
            vfloat16m1_t _k12 = __riscv_vle16_v_f16m1(k0 + packn * 5, vl);
            vfloat16m1_t _k20 = __riscv_vle16_v_f16m1(k0 + packn * 6, vl);
            vfloat16m1_t _k21 = __riscv_vle16_v_f16m1(k0 + packn * 7, vl);
            vfloat16m1_t _k22 = __riscv_vle16_v_f16m1(k0 + packn * 8, vl);

            int i = 0;
            for (; i < outh; i++)
            {
                int j = 0;
                for (; j + 7 < outw; j += 8)
                {
                    vfloat16m1_t _sum0 = __riscv_vle16_v_f16m1(outptr0, vl);
                    vfloat16m1_t _sum1 = __riscv_vle16_v_f16m1(outptr0 + packn, vl);
                    vfloat16m1_t _sum2 = __riscv_vle16_v_f16m1(outptr0 + packn * 2, vl);
                    vfloat16m1_t _sum3 = __riscv_vle16_v_f16m1(outptr0 + packn * 3, vl);
                    vfloat16m1_t _sum4 = __riscv_vle16_v_f16m1(outptr0 + packn * 4, vl);
                    vfloat16m1_t _sum5 = __riscv_vle16_v_f16m1(outptr0 + packn * 5, vl);
                    vfloat16m1_t _sum6 = __riscv_vle16_v_f16m1(outptr0 + packn * 6, vl);
                    vfloat16m1_t _sum7 = __riscv_vle16_v_f16m1(outptr0 + packn * 7, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[0], _k00, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[2], _k00, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[4], _k00, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[6], _k00, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r0[8], _k00, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r0[10], _k00, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r0[12], _k00, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r0[14], _k00, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[1], _k01, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[3], _k01, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[5], _k01, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[7], _k01, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r0[9], _k01, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r0[11], _k01, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r0[13], _k01, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r0[15], _k01, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[2], _k02, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[4], _k02, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[6], _k02, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[8], _k02, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r0[10], _k02, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r0[12], _k02, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r0[14], _k02, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r0[16], _k02, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[0], _k10, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[2], _k10, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[4], _k10, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[6], _k10, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r1[8], _k10, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r1[10], _k10, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r1[12], _k10, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r1[14], _k10, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[1], _k11, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[3], _k11, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[5], _k11, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[7], _k11, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r1[9], _k11, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r1[11], _k11, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r1[13], _k11, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r1[15], _k11, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[2], _k12, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[4], _k12, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[6], _k12, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[8], _k12, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r1[10], _k12, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r1[12], _k12, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r1[14], _k12, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r1[16], _k12, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[0], _k20, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[2], _k20, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[4], _k20, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[6], _k20, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r2[8], _k20, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r2[10], _k20, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r2[12], _k20, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r2[14], _k20, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[1], _k21, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[3], _k21, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[5], _k21, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[7], _k21, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r2[9], _k21, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r2[11], _k21, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r2[13], _k21, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r2[15], _k21, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[2], _k22, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[4], _k22, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[6], _k22, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[8], _k22, vl);
                    _sum4 = __riscv_vfmacc_vf_f16m1(_sum4, r2[10], _k22, vl);
                    _sum5 = __riscv_vfmacc_vf_f16m1(_sum5, r2[12], _k22, vl);
                    _sum6 = __riscv_vfmacc_vf_f16m1(_sum6, r2[14], _k22, vl);
                    _sum7 = __riscv_vfmacc_vf_f16m1(_sum7, r2[16], _k22, vl);

                    __riscv_vse16_v_f16m1(outptr0, _sum0, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn, _sum1, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 2, _sum2, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 3, _sum3, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 4, _sum4, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 5, _sum5, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 6, _sum6, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 7, _sum7, vl);

                    outptr0 += packn * 8;

                    r0 += 16;
                    r1 += 16;
                    r2 += 16;
                }
                for (; j + 3 < outw; j += 4)
                {
                    vfloat16m1_t _sum0 = __riscv_vle16_v_f16m1(outptr0, vl);
                    vfloat16m1_t _sum1 = __riscv_vle16_v_f16m1(outptr0 + packn, vl);
                    vfloat16m1_t _sum2 = __riscv_vle16_v_f16m1(outptr0 + packn * 2, vl);
                    vfloat16m1_t _sum3 = __riscv_vle16_v_f16m1(outptr0 + packn * 3, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[0], _k00, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[2], _k00, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[4], _k00, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[6], _k00, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[1], _k01, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[3], _k01, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[5], _k01, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[7], _k01, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[2], _k02, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[4], _k02, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r0[6], _k02, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r0[8], _k02, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[0], _k10, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[2], _k10, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[4], _k10, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[6], _k10, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[1], _k11, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[3], _k11, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[5], _k11, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[7], _k11, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[2], _k12, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[4], _k12, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r1[6], _k12, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r1[8], _k12, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[0], _k20, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[2], _k20, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[4], _k20, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[6], _k20, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[1], _k21, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[3], _k21, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[5], _k21, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[7], _k21, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[2], _k22, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[4], _k22, vl);
                    _sum2 = __riscv_vfmacc_vf_f16m1(_sum2, r2[6], _k22, vl);
                    _sum3 = __riscv_vfmacc_vf_f16m1(_sum3, r2[8], _k22, vl);

                    __riscv_vse16_v_f16m1(outptr0, _sum0, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn, _sum1, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 2, _sum2, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn * 3, _sum3, vl);

                    outptr0 += packn * 4;

                    r0 += 8;
                    r1 += 8;
                    r2 += 8;
                }
                for (; j + 1 < outw; j += 2)
                {
                    vfloat16m1_t _sum0 = __riscv_vle16_v_f16m1(outptr0, vl);
                    vfloat16m1_t _sum1 = __riscv_vle16_v_f16m1(outptr0 + packn, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[0], _k00, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[2], _k00, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[1], _k01, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[3], _k01, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[2], _k02, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r0[4], _k02, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[0], _k10, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[2], _k10, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[1], _k11, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[3], _k11, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[2], _k12, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r1[4], _k12, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[0], _k20, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[2], _k20, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[1], _k21, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[3], _k21, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[2], _k22, vl);
                    _sum1 = __riscv_vfmacc_vf_f16m1(_sum1, r2[4], _k22, vl);

                    __riscv_vse16_v_f16m1(outptr0, _sum0, vl);
                    __riscv_vse16_v_f16m1(outptr0 + packn, _sum1, vl);

                    outptr0 += packn * 2;

                    r0 += 4;
                    r1 += 4;
                    r2 += 4;
                }
                for (; j < outw; j++)
                {
                    vfloat16m1_t _sum0 = __riscv_vle16_v_f16m1(outptr0, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[0], _k00, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[1], _k01, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r0[2], _k02, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[0], _k10, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[1], _k11, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r1[2], _k12, vl);

                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[0], _k20, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[1], _k21, vl);
                    _sum0 = __riscv_vfmacc_vf_f16m1(_sum0, r2[2], _k22, vl);

                    __riscv_vse16_v_f16m1(outptr0, _sum0, vl);

                    outptr0 += packn;

                    r0 += 2;
                    r1 += 2;
                    r2 += 2;
                }

                r0 += tailstep;
                r1 += tailstep;
                r2 += tailstep;
            }

            k0 += 9 * packn;
        }
    }
}
