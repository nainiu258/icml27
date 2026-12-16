// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// register-aware depthwise codegen, RVV 1.0 / 32 vregs
//
// baseline: 4 m1 accumulators (2x2 or 4 output rows), one packn vector per tap.
// register-aware: spend L*NR + R_op <= 32 vregs on L-wide accumulators, where
// L is the LMUL and NR the number of accumulators kept live by template
// recursion. The L lane groups are L consecutive *kernel columns*:
//   weight [kr][kc0][g0 packn]...[g(L-1) packn]   (k-step interleaved)
//   input  [row][j*stride+kc0 .. +kc0+L-1][packn] (contiguous wide load)
// one wide vfmacc covers L taps; a short cross-group reduction folds the L
// partial sums back into one packn vector. No gather / vslideup is needed.
//
// switch NCNN_RVV_CONVDW_REGAWARE: 1 = baseline, 2 = (m2, NR8),
// 4 = (m4, NR4), 7 = (m4, NR7); default from K230 A/B measurement.
#if __riscv_vector && !defined(__riscv_xtheadvector)
// default 1 (baseline): the K230 A/B sweep showed every register-aware
// budget point to be slower for this sliding-window operator family
#ifndef NCNN_RVV_CONVDW_REGAWARE
#define NCNN_RVV_CONVDW_REGAWARE 1
#endif
#if NCNN_RVV_CONVDW_REGAWARE != 1
#define NCNN_RVV_CONVDW_REGAWARE_ENABLED 1
// 2/4/7: kernel-column lane groups (k-chunk interleaving)
// 12/14/17: output-column lane groups ([k][g0..g(L-1) packn] weight layout)
#if NCNN_RVV_CONVDW_REGAWARE == 2 || NCNN_RVV_CONVDW_REGAWARE == 12
#define NCNN_RVV_CONVDW_L 2
#define NCNN_RVV_CONVDW_NR 8
#elif NCNN_RVV_CONVDW_REGAWARE == 7 || NCNN_RVV_CONVDW_REGAWARE == 17
#define NCNN_RVV_CONVDW_L 4
#define NCNN_RVV_CONVDW_NR 7
#else
#define NCNN_RVV_CONVDW_L 4
#define NCNN_RVV_CONVDW_NR 4
#endif
#if NCNN_RVV_CONVDW_REGAWARE >= 10
#define NCNN_RVV_CONVDW_COLGROUPS 1
#else
#define NCNN_RVV_CONVDW_COLGROUPS 0
#endif

template<int L> struct convdw_ra_f32;

template<> struct convdw_ra_f32<2>
{
    typedef vfloat32m2_t vec;
    static inline size_t setvl(int packn) { return __riscv_vsetvl_e32m2(packn * 2); }
    static inline vec zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.f, vl); }
    static inline vec load(const float* p, size_t vl) { return __riscv_vle32_v_f32m2(p, vl); }
    static inline vec macc(vec s, vec k, vec r, size_t vl) { return __riscv_vfmacc_vv_f32m2(s, k, r, vl); }
    static inline void store(float* p, vec s, size_t vl) { __riscv_vse32_v_f32m2(p, s, vl); }
    static inline vfloat32m1_t reduce(vec s, size_t vl1)
    {
        return __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(s, 0), __riscv_vget_v_f32m2_f32m1(s, 1), vl1);
    }
};

template<> struct convdw_ra_f32<4>
{
    typedef vfloat32m4_t vec;
    static inline size_t setvl(int packn) { return __riscv_vsetvl_e32m4(packn * 4); }
    static inline vec zero(size_t vl) { return __riscv_vfmv_v_f_f32m4(0.f, vl); }
    static inline vec load(const float* p, size_t vl) { return __riscv_vle32_v_f32m4(p, vl); }
    static inline vec macc(vec s, vec k, vec r, size_t vl) { return __riscv_vfmacc_vv_f32m4(s, k, r, vl); }
    static inline void store(float* p, vec s, size_t vl) { __riscv_vse32_v_f32m4(p, s, vl); }
    static inline vfloat32m1_t reduce(vec s, size_t vl1)
    {
        vfloat32m2_t a = __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(s, 0), __riscv_vget_v_f32m4_f32m2(s, 1), vl1 * 2);
        return __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(a, 0), __riscv_vget_v_f32m2_f32m1(a, 1), vl1);
    }
};

// scalar-m1 fallback for output positions that cannot use a full wide block
template<int K, int S>
static inline void convdw_ra_f32_tail(const Mat& img, Mat& out, const float* k0, vfloat32m1_t bias0, int i, int j, int packn, size_t vl1)
{
    vfloat32m1_t _sum = bias0;
    for (int kr = 0; kr < K; kr++)
    {
        const float* rp = img.row<const float>(i * S + kr) + (size_t)(j * S) * packn;
        for (int kc = 0; kc < K; kc++)
        {
            vfloat32m1_t _k = __riscv_vle32_v_f32m1(k0 + (size_t)(kr * K + kc) * packn, vl1);
            vfloat32m1_t _r = __riscv_vle32_v_f32m1(rp + (size_t)kc * packn, vl1);
            _sum = __riscv_vfmacc_vv_f32m1(_sum, _k, _r, vl1);
        }
    }
    __riscv_vse32_v_f32m1(out.row(i) + (size_t)j * packn, _sum, vl1);
}

// one wide FMA per live accumulator (variadic recursion over named vectors)
template<int L>
static inline void convdw_ra_f32_fma(int, const Mat&, typename convdw_ra_f32<L>::vec, int, int, int, int, int, int, size_t)
{
}

template<int L, typename... T>
static inline void convdw_ra_f32_fma(int q, const Mat& img, typename convdw_ra_f32<L>::vec kw, int i0, int j, int kr, int kc0, int stride, int packn, size_t vl, typename convdw_ra_f32<L>::vec& s0, T&... ss)
{
    typedef convdw_ra_f32<L> V;
    typename V::vec _r = V::load(img.row<const float>((i0 + q) * stride + kr) + (size_t)(j * stride + kc0) * packn, vl);
    s0 = V::macc(s0, kw, _r, vl);
    convdw_ra_f32_fma<L>(q + 1, img, kw, i0, j, kr, kc0, stride, packn, vl, ss...);
}

template<int K, int S, int L, typename... T>
static inline void convdw_ra_f32_compute(const Mat& img, const float* k0, const float* kpad, int i0, int j, int nchunk, int packn, size_t vl, T&... sums)
{
    typedef convdw_ra_f32<L> V;
    for (int kr = 0; kr < K; kr++)
    {
        for (int c = 0; c < nchunk; c++)
        {
            const int kc0 = c * L;
            typename V::vec kw = (K - kc0 < L)
                                 ? V::load(kpad + (size_t)kr * L * packn, vl)
                                 : V::load(k0 + (size_t)(kr * K + kc0) * packn, vl);
            convdw_ra_f32_fma<L>(0, img, kw, i0, j, kr, kc0, S, packn, vl, sums...);
        }
    }
}

template<int K, int S, int L, int N, typename... T>
struct convdw_ra_f32_block
{
    static inline void run(const Mat& img, Mat& out, const float* k0, const float* kpad, int i0, int j, int q, int nchunk, int packn, size_t vl, size_t vl1, vfloat32m1_t bias0, T&... sums)
    {
        typedef convdw_ra_f32<L> V;
        typename V::vec _sum = V::zero(vl);
        convdw_ra_f32_block<K, S, L, N - 1, T..., typename V::vec>::run(img, out, k0, kpad, i0, j, q + 1, nchunk, packn, vl, vl1, bias0, sums..., _sum);

        vfloat32m1_t res = __riscv_vfadd_vv_f32m1(V::reduce(_sum, vl1), bias0, vl1);
        __riscv_vse32_v_f32m1(out.row(i0 + q) + (size_t)j * packn, res, vl1);
    }
};

template<int K, int S, int L, typename... T>
struct convdw_ra_f32_block<K, S, L, 0, T...>
{
    static inline void run(const Mat& img, Mat&, const float* k0, const float* kpad, int i0, int j, int, int nchunk, int packn, size_t vl, size_t, vfloat32m1_t, T&... sums)
    {
        convdw_ra_f32_compute<K, S, L>(img, k0, kpad, i0, j, nchunk, packn, vl, sums...);
    }
};

template<int K, int S, int L, int NR>
static void convdw_packn_regaware(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    typedef convdw_ra_f32<L> V;
    const int packn = csrr_vlenb() / 4;
    const int w = bottom_blob.w;
    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int group = bottom_blob.c;
    const size_t vl = V::setvl(packn);
    const size_t vl1 = __riscv_vsetvl_e32m1(packn);
    const int nchunk = (K + L - 1) / L;
    // wide loads cover nchunk*L input columns; the last partial chunk is
    // zero-padded in the k-step interleaved weight buffer
    const int jb = (w - nchunk * L) / S;
    const float* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int g = 0; g < group; g++)
    {
        Mat out = top_blob.channel(g);
        const Mat img = bottom_blob.channel(g);
        const float* k0 = kernel.row(g);
        vfloat32m1_t _bias0 = bias ? __riscv_vle32_v_f32m1(bias + g * packn, vl1) : __riscv_vfmv_v_f_f32m1(0.f, vl1);

        // [kr][g0 packn]...[g(L-1) packn] for the partial last k-chunk
        float kpad[5 * 4 * 64];
        const int kc0 = (nchunk - 1) * L;
        const int remain = K - kc0;
        for (int t = 0; t < K * L * packn; t++) kpad[t] = 0.f;
        for (int kr = 0; kr < K; kr++)
        {
            for (int t = 0; t < remain; t++)
            {
                for (int ch = 0; ch < packn; ch++)
                    kpad[(kr * L + t) * packn + ch] = k0[(kr * K + kc0 + t) * packn + ch];
            }
        }

        int i = 0;
        for (; i + NR <= outh; i += NR)
        {
            int j = 0;
            for (; j < jb && j < outw; j++)
            {
                convdw_ra_f32_block<K, S, L, NR>::run(img, out, k0, kpad, i, j, 0, nchunk, packn, vl, vl1, _bias0);
            }
            for (; j < outw; j++)
            {
                for (int q = 0; q < NR; q++)
                    convdw_ra_f32_tail<K, S>(img, out, k0, _bias0, i + q, j, packn, vl1);
            }
        }
        for (; i < outh; i++)
        {
            for (int j = 0; j < outw; j++)
                convdw_ra_f32_tail<K, S>(img, out, k0, _bias0, i, j, packn, vl1);
        }
    }
}

// alternative mapping: L lane groups are L consecutive output columns.
// the weight is interleaved per k step as [k][g0 packn]...[g(L-1) packn],
// so both the weight and the input are contiguous wide loads and no
// cross-group reduction is needed at store time.
template<int L>
static inline void convdw_ra_f32_col_fma(int, const Mat&, typename convdw_ra_f32<L>::vec, int, int, int, int, int, size_t)
{
}

template<int L, typename... T>
static inline void convdw_ra_f32_col_fma(int q, const Mat& img, typename convdw_ra_f32<L>::vec kw, int i0, int j, int kr, int kc, int packn, size_t vl, typename convdw_ra_f32<L>::vec& s0, T&... ss)
{
    typedef convdw_ra_f32<L> V;
    typename V::vec _r = V::load(img.row<const float>(i0 + q + kr) + (size_t)(j + kc) * packn, vl);
    s0 = V::macc(s0, kw, _r, vl);
    convdw_ra_f32_col_fma<L>(q + 1, img, kw, i0, j, kr, kc, packn, vl, ss...);
}

template<int K, int L, typename... T>
static inline void convdw_ra_f32_col_compute(const Mat& img, const float* kwbuf, int i0, int j, int packn, size_t vl, T&... sums)
{
    typedef convdw_ra_f32<L> V;
    for (int kr = 0; kr < K; kr++)
    {
        for (int kc = 0; kc < K; kc++)
        {
            typename V::vec kw = V::load(kwbuf + (size_t)(kr * K + kc) * L * packn, vl);
            convdw_ra_f32_col_fma<L>(0, img, kw, i0, j, kr, kc, packn, vl, sums...);
        }
    }
}

template<int K, int L, int N, typename... T>
struct convdw_ra_f32_col_block
{
    static inline void run(const Mat& img, Mat& out, const float* kwbuf, int i0, int j, int q, int packn, size_t vl, typename convdw_ra_f32<L>::vec biasw, T&... sums)
    {
        typedef convdw_ra_f32<L> V;
        typename V::vec _sum = biasw;
        convdw_ra_f32_col_block<K, L, N - 1, T..., typename V::vec>::run(img, out, kwbuf, i0, j, q + 1, packn, vl, biasw, sums..., _sum);
        V::store(out.row(i0 + q) + (size_t)j * packn, _sum, vl);
    }
};

template<int K, int L, typename... T>
struct convdw_ra_f32_col_block<K, L, 0, T...>
{
    static inline void run(const Mat& img, Mat&, const float* kwbuf, int i0, int j, int, int packn, size_t vl, typename convdw_ra_f32<L>::vec, T&... sums)
    {
        convdw_ra_f32_col_compute<K, L>(img, kwbuf, i0, j, packn, vl, sums...);
    }
};

template<int K, int L, int NR>
static void convdw_packn_regaware_col(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    typedef convdw_ra_f32<L> V;
    const int packn = csrr_vlenb() / 4;
    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int group = bottom_blob.c;
    const size_t vl = V::setvl(packn);
    const size_t vl1 = __riscv_vsetvl_e32m1(packn);
    const int jb = outw - outw % L;
    const float* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int g = 0; g < group; g++)
    {
        Mat out = top_blob.channel(g);
        const Mat img = bottom_blob.channel(g);
        const float* k0 = kernel.row(g);
        vfloat32m1_t _bias0 = bias ? __riscv_vle32_v_f32m1(bias + g * packn, vl1) : __riscv_vfmv_v_f_f32m1(0.f, vl1);

        float kwbuf[25 * 4 * 64];
        for (int t = 0; t < K * K; t++)
        {
            for (int gg = 0; gg < L; gg++)
            {
                for (int ch = 0; ch < packn; ch++)
                    kwbuf[(t * L + gg) * packn + ch] = k0[t * packn + ch];
            }
        }
        float biasbuf[4 * 64];
        for (int gg = 0; gg < L; gg++)
        {
            for (int ch = 0; ch < packn; ch++)
                biasbuf[gg * packn + ch] = bias ? bias[g * packn + ch] : 0.f;
        }
        typename V::vec _biasw = V::load(biasbuf, vl);

        int i = 0;
        for (; i + NR <= outh; i += NR)
        {
            int j = 0;
            for (; j + L <= jb; j += L)
            {
                convdw_ra_f32_col_block<K, L, NR>::run(img, out, kwbuf, i, j, 0, packn, vl, _biasw);
            }
            for (; j < outw; j++)
            {
                for (int q = 0; q < NR; q++)
                    convdw_ra_f32_tail<K, 1>(img, out, k0, _bias0, i + q, j, packn, vl1);
            }
        }
        for (; i < outh; i++)
        {
            for (int j = 0; j < outw; j++)
                convdw_ra_f32_tail<K, 1>(img, out, k0, _bias0, i, j, packn, vl1);
        }
    }
}

#else  // NCNN_RVV_CONVDW_REGAWARE == 1
#define NCNN_RVV_CONVDW_REGAWARE_ENABLED 0
#endif // NCNN_RVV_CONVDW_REGAWARE != 1
#else
#define NCNN_RVV_CONVDW_REGAWARE_ENABLED 0
#endif // __riscv_vector && !defined(__riscv_xtheadvector)

static void convdw3x3s1_packn_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
#if NCNN_RVV_CONVDW_REGAWARE_ENABLED
#if NCNN_RVV_CONVDW_COLGROUPS
    convdw_packn_regaware_col<3, NCNN_RVV_CONVDW_L, NCNN_RVV_CONVDW_NR>(bottom_blob, top_blob, kernel, _bias, opt);
#else
    convdw_packn_regaware<3, 1, NCNN_RVV_CONVDW_L, NCNN_RVV_CONVDW_NR>(bottom_blob, top_blob, kernel, _bias, opt);
#endif
    return;
#endif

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

static void convdw3x3s2_packn_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
#if NCNN_RVV_CONVDW_REGAWARE_ENABLED && !NCNN_RVV_CONVDW_COLGROUPS
    convdw_packn_regaware<3, 2, NCNN_RVV_CONVDW_L, NCNN_RVV_CONVDW_NR>(bottom_blob, top_blob, kernel, _bias, opt);
    return;
#endif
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
