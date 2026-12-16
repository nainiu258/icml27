// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// register-aware int8 depthwise codegen, same switch as the fp32 headers.
// baseline already uses i32m4 accumulators (LMUL=4) for 4 int32 channel packs;
// the register-aware variant spends the 32 vreg budget on NR i32m8
// accumulators (LMUL=8), mapping the 2 lane groups onto 2 consecutive output
// columns. weights are k-step interleaved [k][g0 packn][g1 packn].
#if __riscv_vector && !defined(__riscv_xtheadvector)
#ifndef NCNN_RVV_CONVDW_REGAWARE
#define NCNN_RVV_CONVDW_REGAWARE 1
#endif
#if NCNN_RVV_CONVDW_REGAWARE != 1
#define NCNN_RVV_CONVDW_INT8_ENABLED 1
#if NCNN_RVV_CONVDW_REGAWARE == 2 || NCNN_RVV_CONVDW_REGAWARE == 12
#define NCNN_RVV_CONVDW_INT8_NR 2
#elif NCNN_RVV_CONVDW_REGAWARE == 7 || NCNN_RVV_CONVDW_REGAWARE == 17
#define NCNN_RVV_CONVDW_INT8_NR 7
#else
#define NCNN_RVV_CONVDW_INT8_NR 4
#endif

static inline void convdw_ra_int8_fma(int, const Mat&, vint16m4_t, int, int, int, int, int, size_t)
{
}

template<typename... T>
static inline void convdw_ra_int8_fma(int q, const Mat& img, vint16m4_t kw, int i0, int j, int kr, int kc, int packn, size_t vl, vint32m8_t& s0, T&... ss)
{
    vint8m2_t r8 = __riscv_vle8_v_i8m2(img.row<const signed char>(i0 + q + kr) + (size_t)(j + kc) * packn, vl);
    vint16m4_t r = __riscv_vwadd_vx_i16m4(r8, 0, vl);
    s0 = __riscv_vwmacc_vv_i32m8(s0, kw, r, vl);
    convdw_ra_int8_fma(q + 1, img, kw, i0, j, kr, kc, packn, vl, ss...);
}

template<typename... T>
static inline void convdw_ra_int8_compute(const Mat& img, const signed char* kbuf, int i0, int j, int packn, size_t vl, T&... sums)
{
    for (int kr = 0; kr < 3; kr++)
    {
        for (int kc = 0; kc < 3; kc++)
        {
            vint8m2_t kw8 = __riscv_vle8_v_i8m2(kbuf + (size_t)(kr * 3 + kc) * 2 * packn, vl);
            vint16m4_t kw = __riscv_vwadd_vx_i16m4(kw8, 0, vl);
            convdw_ra_int8_fma(0, img, kw, i0, j, kr, kc, packn, vl, sums...);
        }
    }
}

// vget requires a constant index, so the 4 int32 channel packs are emitted
// by template recursion (RVV sizeless types also forbid arrays)
#define CONVDW_RA_INT8_GET(C)                                                    \
    template<> struct convdw_ra_int8_get<C>                                      \
    {                                                                            \
        static inline vint32m1_t get(vint32m8_t s) { return __riscv_vget_v_i32m8_i32m1(s, C); } \
    }
template<int C> struct convdw_ra_int8_get;
CONVDW_RA_INT8_GET(0);
CONVDW_RA_INT8_GET(1);
CONVDW_RA_INT8_GET(2);
CONVDW_RA_INT8_GET(3);
CONVDW_RA_INT8_GET(4);
CONVDW_RA_INT8_GET(5);
CONVDW_RA_INT8_GET(6);
CONVDW_RA_INT8_GET(7);
#undef CONVDW_RA_INT8_GET

template<int C>
struct convdw_ra_int8_store
{
    static inline void run(int* const* outp, int i, int j, int outw, int out_elempack, vint32m8_t s, size_t vl32)
    {
        int* p = outp[C] + (size_t)i * outw * out_elempack + (size_t)j * out_elempack;
        __riscv_vse32_v_i32m1(p, convdw_ra_int8_get<C>::get(s), vl32);
        __riscv_vse32_v_i32m1(p + out_elempack, convdw_ra_int8_get<C + 4>::get(s), vl32);
        convdw_ra_int8_store<C - 1>::run(outp, i, j, outw, out_elempack, s, vl32);
    }
};

template<>
struct convdw_ra_int8_store<0>
{
    static inline void run(int* const* outp, int i, int j, int outw, int out_elempack, vint32m8_t s, size_t vl32)
    {
        int* p = outp[0] + (size_t)i * outw * out_elempack + (size_t)j * out_elempack;
        __riscv_vse32_v_i32m1(p, convdw_ra_int8_get<0>::get(s), vl32);
        __riscv_vse32_v_i32m1(p + out_elempack, convdw_ra_int8_get<4>::get(s), vl32);
    }
};

template<int N, typename... T>
struct convdw_ra_int8_block
{
    static inline void run(const Mat& img, int* const* outp, const signed char* kbuf, int i0, int j, int q, int outw, int out_elempack, int packn, size_t vl, size_t vl32, T&... sums)
    {
        vint32m8_t _sum = __riscv_vmv_v_x_i32m8(0, vl);
        convdw_ra_int8_block<N - 1, T..., vint32m8_t>::run(img, outp, kbuf, i0, j, q + 1, outw, out_elempack, packn, vl, vl32, sums..., _sum);
        convdw_ra_int8_store<3>::run(outp, i0 + q, j, outw, out_elempack, _sum, vl32);
    }
};

template<typename... T>
struct convdw_ra_int8_block<0, T...>
{
    static inline void run(const Mat& img, int* const*, const signed char* kbuf, int i0, int j, int, int, int, int packn, size_t vl, size_t, T&... sums)
    {
        convdw_ra_int8_compute(img, kbuf, i0, j, packn, vl, sums...);
    }
};

static inline void convdw_ra_int8_tail(const Mat& img, int* const* outp, const signed char* k0, int i, int j, int outw, int out_elempack, int packn, size_t vl8, size_t vl32)
{
    vint32m4_t _sum = __riscv_vmv_v_x_i32m4(0, vl8);
    for (int kr = 0; kr < 3; kr++)
    {
        const signed char* rp = img.row<const signed char>(i + kr) + (size_t)j * packn;
        for (int kc = 0; kc < 3; kc++)
        {
            vint16m2_t _k = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + (size_t)(kr * 3 + kc) * packn, vl8), 0, vl8);
            vint16m2_t _r = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(rp + (size_t)kc * packn, vl8), 0, vl8);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k, _r, vl8);
        }
    }
    __riscv_vse32_v_i32m1(outp[0] + (size_t)i * outw * out_elempack + (size_t)j * out_elempack, __riscv_vget_v_i32m4_i32m1(_sum, 0), vl32);
    __riscv_vse32_v_i32m1(outp[1] + (size_t)i * outw * out_elempack + (size_t)j * out_elempack, __riscv_vget_v_i32m4_i32m1(_sum, 1), vl32);
    __riscv_vse32_v_i32m1(outp[2] + (size_t)i * outw * out_elempack + (size_t)j * out_elempack, __riscv_vget_v_i32m4_i32m1(_sum, 2), vl32);
    __riscv_vse32_v_i32m1(outp[3] + (size_t)i * outw * out_elempack + (size_t)j * out_elempack, __riscv_vget_v_i32m4_i32m1(_sum, 3), vl32);
}

template<int NR>
static void convdw3x3s1_packn_int8_regaware(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Option& opt)
{
    const int packn = csrr_vlenb();
    const int out_elempack = top_blob.elempack;
    const size_t vl = __riscv_vsetvl_e8m2(packn * 2);
    const size_t vl8 = __riscv_vsetvl_e8m1(packn);
    const size_t vl32 = __riscv_vsetvl_e32m1(out_elempack);
    const int w = bottom_blob.w;
    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int group = bottom_blob.c;
    // two consecutive input columns are loaded starting at j+kc; the last
    // chunk must stay inside the bordered row
    const int jb = w - 3;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int g = 0; g < group; g++)
    {
        int* outp[4];
        for (int c = 0; c < 4; c++) outp[c] = top_blob.channel(g * 4 + c).row<int>(0);
        const Mat img = bottom_blob.channel(g);
        const signed char* k0 = kernel.row<const signed char>(g);

        signed char kbuf[9 * 2 * 64];
        for (int t = 0; t < 9; t++)
        {
            for (int gg = 0; gg < 2; gg++)
            {
                for (int ch = 0; ch < packn; ch++)
                    kbuf[(t * 2 + gg) * packn + ch] = k0[t * packn + ch];
            }
        }

        int i = 0;
        for (; i + NR <= outh; i += NR)
        {
            int j = 0;
            for (; j + 1 < jb && j + 1 < outw; j += 2)
            {
                convdw_ra_int8_block<NR>::run(img, outp, kbuf, i, j, 0, outw, out_elempack, packn, vl, vl32);
            }
            for (; j < outw; j++)
            {
                for (int q = 0; q < NR; q++)
                    convdw_ra_int8_tail(img, outp, k0, i + q, j, outw, out_elempack, packn, vl8, vl32);
            }
        }
        for (; i < outh; i++)
        {
            for (int j = 0; j < outw; j++)
                convdw_ra_int8_tail(img, outp, k0, i, j, outw, out_elempack, packn, vl8, vl32);
        }
    }
}

#else
#define NCNN_RVV_CONVDW_INT8_ENABLED 0
#endif
#else
#define NCNN_RVV_CONVDW_INT8_ENABLED 0
#endif

static void convdw3x3s1_packn_int8_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Option& opt)
{
#if NCNN_RVV_CONVDW_INT8_ENABLED
    convdw3x3s1_packn_int8_regaware<NCNN_RVV_CONVDW_INT8_NR>(bottom_blob, top_blob, kernel, opt);
    return;
#endif

    const int packn = csrr_vlenb();
    const int out_elempack = top_blob.elempack;
    const size_t vl = __riscv_vsetvl_e8m1(packn);
    const size_t vl32 = __riscv_vsetvl_e32m1(out_elempack);

    int outw = top_blob.w;
    int outh = top_blob.h;
    const int group = bottom_blob.c;

    // int8 packn accumulates into four int32 packs
    const int total_gi = group * outh;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int gi = 0; gi < total_gi; gi++)
    {
        int g = gi / outh;
        int i = gi % outh;

        int* outptr0 = top_blob.channel(g * 4).row<int>(i);
        int* outptr1 = top_blob.channel(g * 4 + 1).row<int>(i);
        int* outptr2 = top_blob.channel(g * 4 + 2).row<int>(i);
        int* outptr3 = top_blob.channel(g * 4 + 3).row<int>(i);

        const Mat img = bottom_blob.channel(g);
        const signed char* r0 = img.row<const signed char>(i);
        const signed char* r1 = img.row<const signed char>(i + 1);
        const signed char* r2 = img.row<const signed char>(i + 2);
        const signed char* k0 = kernel.row<const signed char>(g);

        vint16m2_t _k00 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0, vl), 0, vl);
        vint16m2_t _k01 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn, vl), 0, vl);
        vint16m2_t _k02 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 2, vl), 0, vl);
        vint16m2_t _k10 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 3, vl), 0, vl);
        vint16m2_t _k11 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 4, vl), 0, vl);
        vint16m2_t _k12 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 5, vl), 0, vl);
        vint16m2_t _k20 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 6, vl), 0, vl);
        vint16m2_t _k21 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 7, vl), 0, vl);
        vint16m2_t _k22 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 8, vl), 0, vl);

        int j = 0;
        for (; j + 1 < outw; j += 2)
        {
            vint32m4_t _sum0 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t _sum1 = __riscv_vmv_v_x_i32m4(0, vl);

            vint16m2_t _r00 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k00, _r00, vl);
            vint16m2_t _r01 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0 + packn, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k01, _r01, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k00, _r01, vl);
            vint16m2_t _r02 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0 + packn * 2, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k02, _r02, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k01, _r02, vl);
            vint16m2_t _r03 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0 + packn * 3, vl), 0, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k02, _r03, vl);

            vint16m2_t _r10 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k10, _r10, vl);
            vint16m2_t _r11 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1 + packn, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k11, _r11, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k10, _r11, vl);
            vint16m2_t _r12 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1 + packn * 2, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k12, _r12, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k11, _r12, vl);
            vint16m2_t _r13 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1 + packn * 3, vl), 0, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k12, _r13, vl);

            vint16m2_t _r20 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k20, _r20, vl);
            vint16m2_t _r21 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2 + packn, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k21, _r21, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k20, _r21, vl);
            vint16m2_t _r22 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2 + packn * 2, vl), 0, vl);
            _sum0 = __riscv_vwmacc_vv_i32m4(_sum0, _k22, _r22, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k21, _r22, vl);
            vint16m2_t _r23 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2 + packn * 3, vl), 0, vl);
            _sum1 = __riscv_vwmacc_vv_i32m4(_sum1, _k22, _r23, vl);

            __riscv_vse32_v_i32m1(outptr0, __riscv_vget_v_i32m4_i32m1(_sum0, 0), vl32);
            __riscv_vse32_v_i32m1(outptr0 + out_elempack, __riscv_vget_v_i32m4_i32m1(_sum1, 0), vl32);
            __riscv_vse32_v_i32m1(outptr1, __riscv_vget_v_i32m4_i32m1(_sum0, 1), vl32);
            __riscv_vse32_v_i32m1(outptr1 + out_elempack, __riscv_vget_v_i32m4_i32m1(_sum1, 1), vl32);
            __riscv_vse32_v_i32m1(outptr2, __riscv_vget_v_i32m4_i32m1(_sum0, 2), vl32);
            __riscv_vse32_v_i32m1(outptr2 + out_elempack, __riscv_vget_v_i32m4_i32m1(_sum1, 2), vl32);
            __riscv_vse32_v_i32m1(outptr3, __riscv_vget_v_i32m4_i32m1(_sum0, 3), vl32);
            __riscv_vse32_v_i32m1(outptr3 + out_elempack, __riscv_vget_v_i32m4_i32m1(_sum1, 3), vl32);

            outptr0 += out_elempack * 2;
            outptr1 += out_elempack * 2;
            outptr2 += out_elempack * 2;
            outptr3 += out_elempack * 2;
            r0 += packn * 2;
            r1 += packn * 2;
            r2 += packn * 2;
        }
        for (; j < outw; j++)
        {
            vint32m4_t _sum = __riscv_vmv_v_x_i32m4(0, vl);

            vint16m2_t _r00 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k00, _r00, vl);
            vint16m2_t _r01 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0 + packn, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k01, _r01, vl);
            vint16m2_t _r02 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0 + packn * 2, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k02, _r02, vl);

            vint16m2_t _r10 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k10, _r10, vl);
            vint16m2_t _r11 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1 + packn, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k11, _r11, vl);
            vint16m2_t _r12 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1 + packn * 2, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k12, _r12, vl);

            vint16m2_t _r20 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k20, _r20, vl);
            vint16m2_t _r21 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2 + packn, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k21, _r21, vl);
            vint16m2_t _r22 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2 + packn * 2, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k22, _r22, vl);

            __riscv_vse32_v_i32m1(outptr0, __riscv_vget_v_i32m4_i32m1(_sum, 0), vl32);
            __riscv_vse32_v_i32m1(outptr1, __riscv_vget_v_i32m4_i32m1(_sum, 1), vl32);
            __riscv_vse32_v_i32m1(outptr2, __riscv_vget_v_i32m4_i32m1(_sum, 2), vl32);
            __riscv_vse32_v_i32m1(outptr3, __riscv_vget_v_i32m4_i32m1(_sum, 3), vl32);

            outptr0 += out_elempack;
            outptr1 += out_elempack;
            outptr2 += out_elempack;
            outptr3 += out_elempack;
            r0 += packn;
            r1 += packn;
            r2 += packn;
        }
    }
}

static void convdw3x3s2_packn_int8_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Option& opt)
{
    const int packn = csrr_vlenb();
    const int out_elempack = top_blob.elempack;
    const size_t vl = __riscv_vsetvl_e8m1(packn);
    const size_t vl32 = __riscv_vsetvl_e32m1(out_elempack);

    int outw = top_blob.w;
    int outh = top_blob.h;
    const int group = bottom_blob.c;

    // int8 packn accumulates into four int32 packs
    const int total_gi = group * outh;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int gi = 0; gi < total_gi; gi++)
    {
        int g = gi / outh;
        int i = gi % outh;

        int* outptr0 = top_blob.channel(g * 4).row<int>(i);
        int* outptr1 = top_blob.channel(g * 4 + 1).row<int>(i);
        int* outptr2 = top_blob.channel(g * 4 + 2).row<int>(i);
        int* outptr3 = top_blob.channel(g * 4 + 3).row<int>(i);

        const Mat img = bottom_blob.channel(g);
        const signed char* r0 = img.row<const signed char>(i * 2);
        const signed char* r1 = img.row<const signed char>(i * 2 + 1);
        const signed char* r2 = img.row<const signed char>(i * 2 + 2);
        const signed char* k0 = kernel.row<const signed char>(g);

        vint16m2_t _k00 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0, vl), 0, vl);
        vint16m2_t _k01 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn, vl), 0, vl);
        vint16m2_t _k02 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 2, vl), 0, vl);
        vint16m2_t _k10 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 3, vl), 0, vl);
        vint16m2_t _k11 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 4, vl), 0, vl);
        vint16m2_t _k12 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 5, vl), 0, vl);
        vint16m2_t _k20 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 6, vl), 0, vl);
        vint16m2_t _k21 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 7, vl), 0, vl);
        vint16m2_t _k22 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(k0 + packn * 8, vl), 0, vl);

        int j = 0;
        for (; j < outw; j++)
        {
            vint32m4_t _sum = __riscv_vmv_v_x_i32m4(0, vl);

            vint16m2_t _r00 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k00, _r00, vl);
            vint16m2_t _r01 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0 + packn, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k01, _r01, vl);
            vint16m2_t _r02 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r0 + packn * 2, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k02, _r02, vl);

            vint16m2_t _r10 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k10, _r10, vl);
            vint16m2_t _r11 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1 + packn, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k11, _r11, vl);
            vint16m2_t _r12 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r1 + packn * 2, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k12, _r12, vl);

            vint16m2_t _r20 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k20, _r20, vl);
            vint16m2_t _r21 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2 + packn, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k21, _r21, vl);
            vint16m2_t _r22 = __riscv_vwadd_vx_i16m2(__riscv_vle8_v_i8m1(r2 + packn * 2, vl), 0, vl);
            _sum = __riscv_vwmacc_vv_i32m4(_sum, _k22, _r22, vl);

            __riscv_vse32_v_i32m1(outptr0, __riscv_vget_v_i32m4_i32m1(_sum, 0), vl32);
            __riscv_vse32_v_i32m1(outptr1, __riscv_vget_v_i32m4_i32m1(_sum, 1), vl32);
            __riscv_vse32_v_i32m1(outptr2, __riscv_vget_v_i32m4_i32m1(_sum, 2), vl32);
            __riscv_vse32_v_i32m1(outptr3, __riscv_vget_v_i32m4_i32m1(_sum, 3), vl32);

            outptr0 += out_elempack;
            outptr1 += out_elempack;
            outptr2 += out_elempack;
            outptr3 += out_elempack;
            r0 += packn * 2;
            r1 += packn * 2;
            r2 += packn * 2;
        }
    }
}
