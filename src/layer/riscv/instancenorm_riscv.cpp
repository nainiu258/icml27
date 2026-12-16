// Copyright 2022 Xavier Hsinyuan <me@lstlx.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "riscv_usability.h"

#include "cpu.h"

// register-aware flattened fp32 packed reduction: 1 = upstream lane-wise
// baseline (m1), 2/4/8 = LMUL of the flat accumulator; folded back to f32m1
#ifndef NCNN_RVV_INRISCV_LMUL
#define NCNN_RVV_INRISCV_LMUL 8
#endif

#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_INRISCV_LMUL != 1
namespace {
template<int M>
struct nm2_inriscv_f32;

template<>
struct nm2_inriscv_f32<2>
{
    typedef vfloat32m2_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e32m2(n); }
    static inline V vle(const float* p, size_t vl) { return __riscv_vle32_v_f32m2(p, vl); }
    static inline void vse(float* p, V v, size_t vl) { __riscv_vse32_v_f32m2(p, v, vl); }
    static inline V bcast(vfloat32m1_t s) { return __riscv_vcreate_v_f32m1_f32m2(s, s); }
    static inline vfloat32m1_t fold(V v) { return __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(v, 0), __riscv_vget_v_f32m2_f32m1(v, 1), __riscv_vsetvlmax_e32m1()); }
    static inline V acc(V a, V b, size_t vl) { return __riscv_vfadd_vv_f32m2_tu(a, a, b, vl); }
    static inline V mul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m2(a, b, vl); }
    static inline V sub(V a, V b, size_t vl) { return __riscv_vfsub_vv_f32m2(a, b, vl); }
    static inline V madd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m2(a, b, c, vl); }
    static inline V zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.f, vl); }
    static inline size_t vlmax() { return __riscv_vsetvlmax_e32m2(); }
};

template<>
struct nm2_inriscv_f32<4>
{
    typedef vfloat32m4_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e32m4(n); }
    static inline V vle(const float* p, size_t vl) { return __riscv_vle32_v_f32m4(p, vl); }
    static inline void vse(float* p, V v, size_t vl) { __riscv_vse32_v_f32m4(p, v, vl); }
    static inline V bcast(vfloat32m1_t s) { return __riscv_vcreate_v_f32m1_f32m4(s, s, s, s); }
    static inline vfloat32m1_t fold(V v)
    {
        vfloat32m2_t v2 = __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(v, 0), __riscv_vget_v_f32m4_f32m2(v, 1), __riscv_vsetvlmax_e32m2());
        return __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(v2, 0), __riscv_vget_v_f32m2_f32m1(v2, 1), __riscv_vsetvlmax_e32m1());
    }
    static inline V acc(V a, V b, size_t vl) { return __riscv_vfadd_vv_f32m4_tu(a, a, b, vl); }
    static inline V mul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m4(a, b, vl); }
    static inline V sub(V a, V b, size_t vl) { return __riscv_vfsub_vv_f32m4(a, b, vl); }
    static inline V madd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m4(a, b, c, vl); }
    static inline V zero(size_t vl) { return __riscv_vfmv_v_f_f32m4(0.f, vl); }
    static inline size_t vlmax() { return __riscv_vsetvlmax_e32m4(); }
};

template<>
struct nm2_inriscv_f32<8>
{
    typedef vfloat32m8_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e32m8(n); }
    static inline V vle(const float* p, size_t vl) { return __riscv_vle32_v_f32m8(p, vl); }
    static inline void vse(float* p, V v, size_t vl) { __riscv_vse32_v_f32m8(p, v, vl); }
    static inline V bcast(vfloat32m1_t s) { return __riscv_vcreate_v_f32m1_f32m8(s, s, s, s, s, s, s, s); }
    static inline vfloat32m1_t fold(V v)
    {
        vfloat32m4_t v4 = __riscv_vfadd_vv_f32m4(__riscv_vget_v_f32m8_f32m4(v, 0), __riscv_vget_v_f32m8_f32m4(v, 1), __riscv_vsetvlmax_e32m4());
        vfloat32m2_t v2 = __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(v4, 0), __riscv_vget_v_f32m4_f32m2(v4, 1), __riscv_vsetvlmax_e32m2());
        return __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(v2, 0), __riscv_vget_v_f32m2_f32m1(v2, 1), __riscv_vsetvlmax_e32m1());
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
InstanceNorm_riscv::InstanceNorm_riscv()
{
#if __riscv_vector
    support_packing = true;
#endif // __riscv_vector
#if NCNN_ZFH
#if __riscv_vector
    support_fp16_storage = cpu_support_riscv_zvfh();
#else
    support_fp16_storage = cpu_support_riscv_zfh();
#endif
#endif
}

int InstanceNorm_riscv::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
#if NCNN_ZFH
    int elembits = bottom_top_blob.elembits();

    if (opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_inplace_fp16sa(bottom_top_blob, opt);
        else
            return forward_inplace_fp16s(bottom_top_blob, opt);
    }
#endif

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
            float* ptr = bottom_top_blob.channel(q);

            // mean and var
            float sum = 0.f;
            float sqsum = 0.f;
#if __riscv_vector && !defined(C906)
            vfloat32m1_t _sum = __riscv_vfmv_s_f_f32m1(0.f, __riscv_vsetvlmax_e32m1());
            vfloat32m1_t _sqsum = __riscv_vfmv_s_f_f32m1(0.f, __riscv_vsetvlmax_e32m1());
            {
                int n = size;
                float* ptr_sum = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr_sum, vl);
                    _sum = __riscv_vfredusum_vs_f32m8_f32m1(_p, _sum, vl);
                    // _sqsum = __riscv_vfredosum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(_p, _p, vl), _sqsum, vl);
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
#endif // __riscv_vector
            float mean = sum / size;
#if __riscv_vector && !defined(C906)
            {
                int n = size;
                float* ptr_sqsum = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr_sqsum, vl);
                    _p = __riscv_vfsub_vf_f32m8(_p, mean, vl);
                    _sqsum = __riscv_vfredosum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(_p, _p, vl), _sqsum, vl);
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
#endif // __riscv_vector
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
#if __riscv_vector
            {
                int n = size;
                float* ptr_store = ptr;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr_store, vl);
                    _p = __riscv_vfmul_vf_f32m8(_p, a, vl);
                    _p = __riscv_vfadd_vf_f32m8(_p, b, vl);
                    __riscv_vse32_v_f32m8(ptr_store, _p, vl);
                    n -= vl;
                    ptr_store += vl;
                }
            }
#else
            for (int i = 0; i < size; i++)
            {
                ptr[i] = ptr[i] * a + b;
            }
#endif // __riscv_vector
        }
        return 0;
    }

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#if !defined(__riscv_xtheadvector) && NCNN_RVV_INRISCV_LMUL != 1
    // [size][packn] interleaved data: only two vectors live in the reduction,
    // so L register groups fit the budget and the loop count drops Lx
    if (elempack == packn)
    {
        typedef nm2_inriscv_f32<NCNN_RVV_INRISCV_LMUL> L;
        const size_t vl1 = __riscv_vsetvl_e32m1(packn);
        const int total = size * packn;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            float* ptr = bottom_top_blob.channel(q);

            typename L::V _sum = L::zero(L::vlmax());
            int n = total;
            while (n > 0)
            {
                size_t vl = L::setvl(n);
                _sum = L::acc(_sum, L::vle(ptr + total - n, vl), vl);
                n -= vl;
            }
            vfloat32m1_t _mean = __riscv_vfdiv_vf_f32m1(L::fold(_sum), size, vl1);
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
            vfloat32m1_t _var = __riscv_vfdiv_vf_f32m1(L::fold(_sqsum), size, vl1);

            vfloat32m1_t _a;
            vfloat32m1_t _b;
            if (affine)
            {
                vfloat32m1_t _gamma = __riscv_vle32_v_f32m1((const float*)gamma_data + q * vl1, vl1);
                vfloat32m1_t _beta = __riscv_vle32_v_f32m1((const float*)beta_data + q * vl1, vl1);
                _a = __riscv_vfdiv_vv_f32m1(_gamma, __riscv_vfsqrt_v_f32m1(__riscv_vfadd_vf_f32m1(_var, eps, vl1), vl1), vl1);
                _b = __riscv_vfnmsub_vv_f32m1(_a, _mean, _beta, vl1);
            }
            else
            {
                _a = __riscv_vfrdiv_vf_f32m1(__riscv_vfsqrt_v_f32m1(__riscv_vfadd_vf_f32m1(_var, eps, vl1), vl1), 1.f, vl1);
                _b = __riscv_vfmul_vv_f32m1(_a, _mean, vl1);
                _b = __riscv_vfsgnjn_vv_f32m1(_b, _b, vl1);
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
        const size_t vl = __riscv_vsetvl_e32m1(packn);
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            float* ptr = bottom_top_blob.channel(q);
            vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);
            vfloat32m1_t _sqsum = __riscv_vfmv_v_f_f32m1(0.f, vl);

            for (int i = 0; i < size; i++)
            {
                vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr + vl * i, vl);
                _sum = __riscv_vfadd_vv_f32m1(_p, _sum, vl);
                // _sqsum = __riscv_vfmadd_vv_f32m1(_p,_p,_sqsum,vl);
            }
            vfloat32m1_t _mean = __riscv_vfdiv_vf_f32m1(_sum, size, vl);
            for (int i = 0; i < size; i++)
            {
                vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr + vl * i, vl);
                _p = __riscv_vfsub_vv_f32m1(_p, _mean, vl);
                _sqsum = __riscv_vfmadd_vv_f32m1(_p, _p, _sqsum, vl);
            }
            vfloat32m1_t _var = __riscv_vfdiv_vf_f32m1(_sqsum, size, vl);
            // the var maybe minus due to accuracy
            //float var = sqsum / size - mean * mean;

            vfloat32m1_t _a;
            vfloat32m1_t _b;
            if (affine)
            {
                vfloat32m1_t _gamma = __riscv_vle32_v_f32m1((const float*)gamma_data + q * vl, vl);
                vfloat32m1_t _beta = __riscv_vle32_v_f32m1((const float*)beta_data + q * vl, vl);
                _a = __riscv_vfdiv_vv_f32m1(_gamma, __riscv_vfsqrt_v_f32m1(__riscv_vfadd_vf_f32m1(_var, eps, vl), vl), vl);
                _b = __riscv_vfnmsub_vv_f32m1(_a, _mean, _beta, vl);
            }
            else
            {
                _a = __riscv_vfrdiv_vf_f32m1(__riscv_vfsqrt_v_f32m1(__riscv_vfadd_vf_f32m1(_var, eps, vl), vl), 1.f, vl);
                _b = __riscv_vfmul_vv_f32m1(_a, _mean, vl);
                _b = __riscv_vfsgnjn_vv_f32m1(_b, _b, vl);
            }
            for (int i = 0; i < size; i++)
            {
                vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr + i * vl, vl);
                _p = __riscv_vfmadd_vv_f32m1(_p, _a, _b, vl);
                __riscv_vse32_v_f32m1(ptr + i * vl, _p, vl);
            }
        }
        return 0;
    }
#endif // !__riscv_xtheadvector && NCNN_RVV_INRISCV_LMUL != 1
#endif // __riscv_vector
    return 0;
}

} // namespace ncnn
