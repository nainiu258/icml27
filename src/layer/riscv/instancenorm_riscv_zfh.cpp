// Copyright 2024 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "riscv_usability.h"

// register-aware flattened fp16 packed reduction: 1 = upstream lane-wise
// baseline (m1/m2), 2/4/8 = LMUL of the f32 accumulator; folded back to f32m2
#ifndef NCNN_RVV_INZFH_LMUL
#define NCNN_RVV_INZFH_LMUL 8
#endif

#if __riscv_zvfh && !defined(__riscv_xtheadvector) && NCNN_RVV_INZFH_LMUL != 1
namespace {
template<int M>
struct nm2_inzfh_f32;

template<>
struct nm2_inzfh_f32<2>
{
    typedef vfloat32m2_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m1(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m1(p, __riscv_vfncvt_f_f_w_f16m1(v, vl), vl); }
    static inline V bcast(vfloat32m2_t s) { return s; }
    static inline vfloat32m2_t fold(V v) { return v; }
    static inline V acc(V a, V b, size_t vl) { return __riscv_vfadd_vv_f32m2_tu(a, a, b, vl); }
    static inline V mul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m2(a, b, vl); }
    static inline V sub(V a, V b, size_t vl) { return __riscv_vfsub_vv_f32m2(a, b, vl); }
    static inline V madd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m2(a, b, c, vl); }
    static inline V zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.f, vl); }
    static inline size_t vlmax() { return __riscv_vsetvlmax_e32m2(); }
};

template<>
struct nm2_inzfh_f32<4>
{
    typedef vfloat32m4_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m2(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m2(p, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl); }
    static inline V bcast(vfloat32m2_t s) { return __riscv_vcreate_v_f32m2_f32m4(s, s); }
    static inline vfloat32m2_t fold(V v) { return __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(v, 0), __riscv_vget_v_f32m4_f32m2(v, 1), __riscv_vsetvlmax_e32m2()); }
    static inline V acc(V a, V b, size_t vl) { return __riscv_vfadd_vv_f32m4_tu(a, a, b, vl); }
    static inline V mul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m4(a, b, vl); }
    static inline V sub(V a, V b, size_t vl) { return __riscv_vfsub_vv_f32m4(a, b, vl); }
    static inline V madd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m4(a, b, c, vl); }
    static inline V zero(size_t vl) { return __riscv_vfmv_v_f_f32m4(0.f, vl); }
    static inline size_t vlmax() { return __riscv_vsetvlmax_e32m4(); }
};

template<>
struct nm2_inzfh_f32<8>
{
    typedef vfloat32m8_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m4(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m4(p, __riscv_vfncvt_f_f_w_f16m4(v, vl), vl); }
    static inline V bcast(vfloat32m2_t s) { return __riscv_vcreate_v_f32m2_f32m8(s, s, s, s); }
    static inline vfloat32m2_t fold(V v)
    {
        vfloat32m4_t v4 = __riscv_vfadd_vv_f32m4(__riscv_vget_v_f32m8_f32m4(v, 0), __riscv_vget_v_f32m8_f32m4(v, 1), __riscv_vsetvlmax_e32m4());
        return __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(v4, 0), __riscv_vget_v_f32m4_f32m2(v4, 1), __riscv_vsetvlmax_e32m2());
    }
    static inline V acc(V a, V b, size_t vl) { return __riscv_vfadd_vv_f32m8_tu(a, a, b, vl); }
    static inline V mul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m8(a, b, vl); }
    static inline V sub(V a, V b, size_t vl) { return __riscv_vfsub_vv_f32m8(a, b, vl); }
    static inline V madd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m8(a, b, c, vl); }
    static inline V zero(size_t vl) { return __riscv_vfmv_v_f_f32m8(0.f, vl); }
    static inline size_t vlmax() { return __riscv_vsetvlmax_e32m8(); }
};
} // namespace
#endif

namespace ncnn {

#if NCNN_ZFH
int InstanceNorm_riscv::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    // x = (x - mean) / (sqrt(var + eps)) * gamma + beta

    int elempack = bottom_top_blob.elempack;

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int c = bottom_top_blob.c;
    int size = w * h * d;

    int dims = bottom_top_blob.dims;
    if (elempack == 1)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            __fp16* ptr = bottom_top_blob.channel(q);

            // mean and var
            float sum = 0.f;
            float sqsum = 0.f;
#if __riscv_zvfh && !defined(C906)
            vfloat32m1_t _sum = __riscv_vfmv_s_f_f32m1(0.f, __riscv_vsetvlmax_e32m1());
            vfloat32m1_t _sqsum = __riscv_vfmv_s_f_f32m1(0.f, __riscv_vsetvlmax_e32m1());
            {
                int n = size;
                __fp16* ptr_sum = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_sum, vl), vl);
                    _sum = __riscv_vfredusum_vs_f32m8_f32m1(_p, /* scalar */ _sum, vl);
                    // _sqsum = __riscv_vfredosum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(_p, _p, vl), /* scalar */ _sqsum, vl);
                    ptr_sum += vl;
                    n -= vl;
                }
            }
            sum = __riscv_vfmv_f_s_f32m1_f32(_sum);
#else
            for (int i = 0; i < size; i++)
            {
                sum += ptr[i];
                //sqsum += ptr[i] * ptr[i];
            }
#endif // __riscv_zvfh
            float mean = sum / size;
#if __riscv_zvfh && !defined(C906)
            {
                int n = size;
                __fp16* ptr_sqsum = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_sqsum, vl), vl);
                    _p = __riscv_vfsub_vf_f32m8(_p, mean, vl);
                    _sqsum = __riscv_vfredosum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(_p, _p, vl), /* scalar */ _sqsum, vl);
                    n -= vl;
                    ptr_sqsum += vl;
                }
            }
            sqsum = __riscv_vfmv_f_s_f32m1_f32(_sqsum);
#else
            float tmp = 0.f;
            for (int i = 0; i < size; i++)
            {
                tmp = ptr[i] - mean;
                sqsum += tmp * tmp;
            }
#endif // __riscv_zvfh
            float var = sqsum / size;
            // the var maybe minus due to accuracy
            //float var = sqsum / size - mean * mean;

            float a;
            float b;
            if (affine)
            {
                float gamma = gamma_data[q];
                float beta = beta_data[q];

                a = gamma / (sqrtf(var + eps));
                b = -mean * a + beta;
            }
            else
            {
                a = 1.f / (sqrtf(var + eps));
                b = -mean * a;
            }
#if __riscv_zvfh
            {
                int n = size;
                __fp16* ptr_store = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_store, vl), vl);
                    _p = __riscv_vfmul_vf_f32m8(_p, a, vl);
                    _p = __riscv_vfadd_vf_f32m8(_p, b, vl);
                    __riscv_vse16_v_f16m4(ptr_store, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);
                    n -= vl;
                    ptr_store += vl;
                }
            }
#else
            for (int i = 0; i < size; i++)
            {
                ptr[i] = ptr[i] * a + b;
            }
#endif // __riscv_zvfh
        }
        return 0;
    }

#if __riscv_zvfh
    const int packn = csrr_vlenb() / 2;
#if !defined(__riscv_xtheadvector) && NCNN_RVV_INZFH_LMUL != 1
    // data is [size][packn] interleaved: a flat wide reduction keeps only two
    // vectors live, so L register groups fit the budget and the loop count drops Lx
    if (elempack == packn)
    {
        typedef nm2_inzfh_f32<NCNN_RVV_INZFH_LMUL> L;
        const size_t vl2 = __riscv_vsetvl_e16m1(packn);
        const int total = size * packn;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            __fp16* ptr = bottom_top_blob.channel(q);

            typename L::V _sum = L::zero(L::vlmax());
            int n = total;
            while (n > 0)
            {
                size_t vl = L::setvl(n);
                _sum = L::acc(_sum, L::vle(ptr + total - n, vl), vl);
                n -= vl;
            }
            vfloat32m2_t _mean = __riscv_vfdiv_vf_f32m2(L::fold(_sum), size, vl2);
            typename L::V _meanv = L::bcast(_mean);

            typename L::V _sqsum = L::zero(L::vlmax());
            n = total;
            while (n > 0)
            {
                size_t vl = L::setvl(n);
                typename L::V _p = L::sub(L::vle(ptr + total - n, vl), _meanv, vl);
                _sqsum = L::acc(_sqsum, L::mul(_p, _p, vl), vl);
                n -= vl;
            }
            vfloat32m2_t _var = __riscv_vfdiv_vf_f32m2(L::fold(_sqsum), size, vl2);

            vfloat32m2_t _a;
            vfloat32m2_t _b;
            if (affine)
            {
                vfloat32m2_t _gamma = __riscv_vle32_v_f32m2((const float*)gamma_data + q * vl2, vl2);
                vfloat32m2_t _beta = __riscv_vle32_v_f32m2((const float*)beta_data + q * vl2, vl2);
                _a = __riscv_vfdiv_vv_f32m2(_gamma, __riscv_vfsqrt_v_f32m2(__riscv_vfadd_vf_f32m2(_var, eps, vl2), vl2), vl2);
                _b = __riscv_vfnmsub_vv_f32m2(_a, _mean, _beta, vl2);
            }
            else
            {
                _a = __riscv_vfrdiv_vf_f32m2(__riscv_vfsqrt_v_f32m2(__riscv_vfadd_vf_f32m2(_var, eps, vl2), vl2), 1.f, vl2);
                _b = __riscv_vfmul_vv_f32m2(_a, _mean, vl2);
                _b = __riscv_vfsgnjn_vv_f32m2(_b, _b, vl2);
            }
            typename L::V _av = L::bcast(_a);
            typename L::V _bv = L::bcast(_b);
            n = total;
            while (n > 0)
            {
                size_t vl = L::setvl(n);
                typename L::V _p = L::vle(ptr + total - n, vl);
                _p = L::madd(_p, _av, _bv, vl);
                L::vse(ptr + total - n, _p, vl);
                n -= vl;
            }
        }
        return 0;
    }
#else
    if (elempack == packn)
    {
        const size_t vl = __riscv_vsetvl_e16m1(packn);
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            __fp16* ptr = bottom_top_blob.channel(q);
            vfloat32m2_t _sum = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t _sqsum = __riscv_vfmv_v_f_f32m2(0.f, vl);

            for (int i = 0; i < size; i++)
            {
                vfloat32m2_t _p = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(ptr + vl * i, vl), vl);
                _sum = __riscv_vfadd_vv_f32m2(_p, _sum, vl);
                // _sqsum = __riscv_vfmadd_vv_f32m2(_p,_p,_sqsum,vl);
            }
            vfloat32m2_t _mean = __riscv_vfdiv_vf_f32m2(_sum, size, vl);
            for (int i = 0; i < size; i++)
            {
                vfloat32m2_t _p = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(ptr + vl * i, vl), vl);
                _p = __riscv_vfsub_vv_f32m2(_p, _mean, vl);
                _sqsum = __riscv_vfmadd_vv_f32m2(_p, _p, _sqsum, vl);
            }
            vfloat32m2_t _var = __riscv_vfdiv_vf_f32m2(_sqsum, size, vl);
            // the var maybe minus due to accuracy
            //float var = sqsum / size - mean * mean;

            vfloat32m2_t _a;
            vfloat32m2_t _b;
            if (affine)
            {
                vfloat32m2_t _gamma = __riscv_vle32_v_f32m2((const float*)gamma_data + q * vl, vl);
                vfloat32m2_t _beta = __riscv_vle32_v_f32m2((const float*)beta_data + q * vl, vl);
                _a = __riscv_vfdiv_vv_f32m2(_gamma, __riscv_vfsqrt_v_f32m2(__riscv_vfadd_vf_f32m2(_var, eps, vl), vl), vl);
                _b = __riscv_vfnmsub_vv_f32m2(_a, _mean, _beta, vl);
            }
            else
            {
                _a = __riscv_vfrdiv_vf_f32m2(__riscv_vfsqrt_v_f32m2(__riscv_vfadd_vf_f32m2(_var, eps, vl), vl), 1.f, vl);
                _b = __riscv_vfmul_vv_f32m2(_a, _mean, vl);
                _b = __riscv_vfsgnjn_vv_f32m2(_b, _b, vl);
            }
            for (int i = 0; i < size; i++)
            {
                vfloat32m2_t _p = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(ptr + i * vl, vl), vl);
                _p = __riscv_vfmadd_vv_f32m2(_p, _a, _b, vl);
                __riscv_vse16_v_f16m1(ptr + i * vl, __riscv_vfncvt_f_f_w_f16m1(_p, vl), vl);
            }
        }
        return 0;
    }
#endif // !__riscv_xtheadvector && NCNN_RVV_INZFH_LMUL != 1
#endif // __riscv_zvfh
    return 0;
}

int InstanceNorm_riscv::forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const
{
    // x = (x - mean) / (sqrt(var + eps)) * gamma + beta
    int elempack = bottom_top_blob.elempack;

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int c = bottom_top_blob.c;
    int size = w * h * d;

    int dims = bottom_top_blob.dims;
    if (elempack == 1)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            __fp16* ptr = bottom_top_blob.channel(q);

            // mean and var
            __fp16 sum = (__fp16)0.f;
            __fp16 sqsum = (__fp16)0.f;
#if __riscv_zvfh && !defined(C906)
            vfloat16m1_t _sum = __riscv_vfmv_s_f_f16m1((__fp16)0.f, __riscv_vsetvlmax_e32m1());
            vfloat16m1_t _sqsum = __riscv_vfmv_s_f_f16m1((__fp16)0.f, __riscv_vsetvlmax_e32m1());
            {
                int n = size;
                __fp16* ptr_sum = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m8(n);
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_sum, vl);
                    _sum = __riscv_vfredusum_vs_f16m8_f16m1(_p, /* scalar */ _sum, vl);
                    // _sqsum = __riscv_vfredosum_vs_f16m8_f16m1(__riscv_vfmul_vv_f16m8(_p, _p, vl), /* scalar */ _sqsum, vl);
                    ptr_sum += vl;
                    n -= vl;
                }
            }
            sum = __riscv_vfmv_f_s_f16m1_f16(_sum);
#else
            for (int i = 0; i < size; i++)
            {
                sum += ptr[i];
                //sqsum += ptr[i] * ptr[i];
            }
#endif // __riscv_zvfh
            __fp16 mean = sum / size;
#if __riscv_zvfh && !defined(C906)
            {
                int n = size;
                __fp16* ptr_sqsum = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m8(n);
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_sqsum, vl);
                    _p = __riscv_vfsub_vf_f16m8(_p, mean, vl);
                    _sqsum = __riscv_vfredosum_vs_f16m8_f16m1(__riscv_vfmul_vv_f16m8(_p, _p, vl), /* scalar */ _sqsum, vl);
                    n -= vl;
                    ptr_sqsum += vl;
                }
            }
            sqsum = __riscv_vfmv_f_s_f16m1_f16(_sqsum);
#else
            float tmp = 0.f;
            for (int i = 0; i < size; i++)
            {
                tmp = ptr[i] - mean;
                sqsum += tmp * tmp;
            }
#endif // __riscv_zvfh
            __fp16 var = sqsum / size;
            // the var maybe minus due to accuracy
            //float var = sqsum / size - mean * mean;

            __fp16 a;
            __fp16 b;
            if (affine)
            {
                float gamma = gamma_data[q];
                float beta = beta_data[q];

                a = static_cast<__fp16>(gamma / (sqrt(var + eps)));
                b = static_cast<__fp16>(-mean * a + beta);
            }
            else
            {
                a = static_cast<__fp16>(1.f / (sqrt(var + eps)));
                b = static_cast<__fp16>(-mean * a);
            }
#if __riscv_zvfh
            {
                int n = size;
                __fp16* ptr_store = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_store, vl);
                    _p = __riscv_vfmul_vf_f16m8(_p, a, vl);
                    _p = __riscv_vfadd_vf_f16m8(_p, b, vl);
                    __riscv_vse16_v_f16m8(ptr_store, _p, vl);
                    n -= vl;
                    ptr_store += vl;
                }
            }
#else
            for (int i = 0; i < size; i++)
            {
                ptr[i] = ptr[i] * a + b;
            }
#endif // __riscv_zvfh
        }
        return 0;
    }

#if __riscv_zvfh
    const int packn = csrr_vlenb() / 2;
    if (elempack == packn)
    {
        const size_t vl = __riscv_vsetvl_e16m1(packn);
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            __fp16* ptr = bottom_top_blob.channel(q);
            vfloat16m1_t _sum = __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
            vfloat16m1_t _sqsum = __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);

            for (int i = 0; i < size; i++)
            {
                vfloat16m1_t _p = __riscv_vle16_v_f16m1(ptr + vl * i, vl);
                _sum = __riscv_vfadd_vv_f16m1(_p, _sum, vl);
                // _sqsum = __riscv_vfmadd_vv_f16m1(_p,_p,_sqsum,vl);
            }
            vfloat16m1_t _mean = __riscv_vfdiv_vf_f16m1(_sum, size, vl);
            for (int i = 0; i < size; i++)
            {
                vfloat16m1_t _p = __riscv_vle16_v_f16m1(ptr + vl * i, vl);
                _p = __riscv_vfsub_vv_f16m1(_p, _mean, vl);
                _sqsum = __riscv_vfmadd_vv_f16m1(_p, _p, _sqsum, vl);
            }
            vfloat16m1_t _var = __riscv_vfdiv_vf_f16m1(_sqsum, size, vl);
            // the var maybe minus due to accuracy
            //float var = sqsum / size - mean * mean;

            vfloat16m1_t _a;
            vfloat16m1_t _b;
            if (affine)
            {
                vfloat16m1_t _gamma = __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2((const float*)gamma_data + q * vl, vl), vl);
                vfloat16m1_t _beta = __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2((const float*)beta_data + q * vl, vl), vl);
                _a = __riscv_vfdiv_vv_f16m1(_gamma, __riscv_vfsqrt_v_f16m1(__riscv_vfadd_vf_f16m1(_var, (__fp16)eps, vl), vl), vl);
                _b = __riscv_vfnmsub_vv_f16m1(_a, _mean, _beta, vl);
            }
            else
            {
                _a = __riscv_vfrdiv_vf_f16m1(__riscv_vfsqrt_v_f16m1(__riscv_vfadd_vf_f16m1(_var, (__fp16)eps, vl), vl), (__fp16)1.f, vl);
                _b = __riscv_vfmul_vv_f16m1(_a, _mean, vl);
                _b = __riscv_vfsgnjn_vv_f16m1(_b, _b, vl);
            }
            for (int i = 0; i < size; i++)
            {
                vfloat16m1_t _p = __riscv_vle16_v_f16m1(ptr + i * vl, vl);
                _p = __riscv_vfmadd_vv_f16m1(_p, _a, _b, vl);
                __riscv_vse16_v_f16m1(ptr + i * vl, _p, vl);
            }
        }
        return 0;
    }
#endif // __riscv_zvfh
    return 0;
}
#endif // NCNN_ZFH

} // namespace ncnn
