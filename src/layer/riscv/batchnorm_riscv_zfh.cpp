// Copyright 2024 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "batchnorm_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#include "riscv_usability.h"
#endif // __riscv_vector

// register-aware flattened fp16 packed path: 1 = baseline (m1/m2), 2/4/8 = LMUL
// of the f32 compute vector (f16 load/store uses LMUL/2)
#ifndef NCNN_RVV_BNZFH_LMUL
#define NCNN_RVV_BNZFH_LMUL 8
#endif

#if __riscv_zvfh && !defined(__riscv_xtheadvector) && NCNN_RVV_BNZFH_LMUL != 1
namespace {
template<int M>
struct nm2_bnzfh_f32;

template<>
struct nm2_bnzfh_f32<2>
{
    typedef vfloat32m2_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m1(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m1(p, __riscv_vfncvt_f_f_w_f16m1(v, vl), vl); }
    static inline V vfmadd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m2(a, b, c, vl); }
    static inline V bcast(vfloat32m2_t s) { return s; }
};

template<>
struct nm2_bnzfh_f32<4>
{
    typedef vfloat32m4_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m2(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m2(p, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl); }
    static inline V vfmadd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m4(a, b, c, vl); }
    static inline V bcast(vfloat32m2_t s) { return __riscv_vcreate_v_f32m2_f32m4(s, s); }
};

template<>
struct nm2_bnzfh_f32<8>
{
    typedef vfloat32m8_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m4(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m4(p, __riscv_vfncvt_f_f_w_f16m4(v, vl), vl); }
    static inline V vfmadd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m8(a, b, c, vl); }
    static inline V bcast(vfloat32m2_t s) { return __riscv_vcreate_v_f32m2_f32m8(s, s, s, s); }
};
} // namespace
#endif

namespace ncnn {

#if NCNN_ZFH
int BatchNorm_riscv::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    int dims = bottom_top_blob.dims;
    int elempack = bottom_top_blob.elempack;
    if (dims == 1)
    {
        __fp16* ptr = bottom_top_blob;
#if __riscv_zvfh
        const float* ptr_a = a_data;
        const float* ptr_b = b_data;
        int n = bottom_top_blob.w * elempack;
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m4(n);

            vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
            vfloat32m8_t _a = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t _b = __riscv_vle32_v_f32m8(ptr_b, vl);

            _p = __riscv_vfmadd_vv_f32m8(_p, _b, _a, vl);

            __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

            ptr += vl;
            ptr_a += vl;
            ptr_b += vl;
            n -= vl;
        }
#else  // __riscv_zvfh
        int w = bottom_top_blob.w;
        for (int i = 0; i < w; i++)
        {
            ptr[i] = (__fp16)(b_data[i] * (float)ptr[i] + a_data[i]);
        }
#endif // __riscv_zvfh

        return 0;
    }

    if (elempack == 1)
    {
        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;
        if (dims == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                __fp16* ptr = bottom_top_blob.row<__fp16>(i);
                float a = a_data[i];
                float b = b_data[i];

#if __riscv_zvfh
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m4(n);
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
                    _p = __riscv_vfmul_vf_f32m8(_p, b, vl);
                    _p = __riscv_vfadd_vf_f32m8(_p, a, vl);
                    __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

                    ptr += vl;
                    n -= vl;
                }
#else  // __riscv_zvfh
                for (int j = 0; j < w; j++)
                {
                    ptr[j] = (__fp16)(b * (float)ptr[j] + a);
                }
#endif // __riscv_zvfh
            }
        }
        if (dims == 3 || dims == 4)
        {
            int d = bottom_top_blob.d;
            int c = bottom_top_blob.c;
            int size = w * h * d;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < c; q++)
            {
                __fp16* ptr = bottom_top_blob.channel(q);
                float a = a_data[q];
                float b = b_data[q];

#if __riscv_zvfh
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m4(n);
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
                    _p = __riscv_vfmul_vf_f32m8(_p, b, vl);
                    _p = __riscv_vfadd_vf_f32m8(_p, a, vl);
                    __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

                    ptr += vl;
                    n -= vl;
                }
#else  // __riscv_zvfh
                for (int i = 0; i < size; i++)
                {
                    ptr[i] = (__fp16)(b * (float)ptr[i] + a);
                }
#endif // __riscv_zvfh
            }
        }

        return 0;
    }

#if __riscv_zvfh
    const int packn = csrr_vlenb() / 2; // fp16
#if !defined(__riscv_xtheadvector) && NCNN_RVV_BNZFH_LMUL != 1
    // coefficients repeat every packn elements; replicate them into a wide vector
    // and flatten the channel so each iteration handles LMUL/4*packn elements
    if (elempack == packn)
    {
        typedef nm2_bnzfh_f32<NCNN_RVV_BNZFH_LMUL> L;
        const size_t vl2 = __riscv_vsetvl_e16m1(packn);
        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;
        if (dims == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                __fp16* ptr = bottom_top_blob.row<__fp16>(i);
                typename L::V _a = L::bcast(__riscv_vle32_v_f32m2((const float*)a_data + i * elempack, vl2));
                typename L::V _b = L::bcast(__riscv_vle32_v_f32m2((const float*)b_data + i * elempack, vl2));
                int n = w * elempack;
                while (n > 0)
                {
                    size_t vl = L::setvl(n);
                    typename L::V _p = L::vle(ptr, vl);
                    _p = L::vfmadd(_p, _b, _a, vl);
                    L::vse(ptr, _p, vl);
                    ptr += vl;
                    n -= vl;
                }
            }
        }
        if (dims == 3 || dims == 4)
        {
            int d = bottom_top_blob.d;
            int c = bottom_top_blob.c;
            int size = w * h * d * elempack;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < c; q++)
            {
                __fp16* ptr = bottom_top_blob.channel(q);
                typename L::V _a = L::bcast(__riscv_vle32_v_f32m2((const float*)a_data + q * elempack, vl2));
                typename L::V _b = L::bcast(__riscv_vle32_v_f32m2((const float*)b_data + q * elempack, vl2));
                int n = size;
                while (n > 0)
                {
                    size_t vl = L::setvl(n);
                    typename L::V _p = L::vle(ptr, vl);
                    _p = L::vfmadd(_p, _b, _a, vl);
                    L::vse(ptr, _p, vl);
                    ptr += vl;
                    n -= vl;
                }
            }
        }
        return 0;
    }
#else
    if (elempack == packn)
    {
        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;

        const size_t vl = __riscv_vsetvl_e16m1(packn);
        if (dims == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                __fp16* ptr = bottom_top_blob.row<__fp16>(i);
                const float* ptr_a = (const float*)a_data + i * elempack;
                const float* ptr_b = (const float*)b_data + i * elempack;
                int n = w * elempack;

                vfloat32m2_t _a = __riscv_vle32_v_f32m2(ptr_a, vl);
                vfloat32m2_t _b = __riscv_vle32_v_f32m2(ptr_b, vl);
                while (n > 0)
                {
                    vfloat32m2_t _p = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(ptr, vl), vl);
                    _p = __riscv_vfmadd_vv_f32m2(_p, _b, _a, vl);
                    __riscv_vse16_v_f16m1(ptr, __riscv_vfncvt_f_f_w_f16m1(_p, vl), vl);

                    ptr += vl;
                    n -= vl;
                }
            }
        }

        if (dims == 3 || dims == 4)
        {
            int d = bottom_top_blob.d;
            int c = bottom_top_blob.c;
            int size = w * h * d * elempack;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < c; q++)
            {
                __fp16* ptr = bottom_top_blob.channel(q);
                const float* ptr_a = (const float*)a_data + q * elempack;
                const float* ptr_b = (const float*)b_data + q * elempack;

                vfloat32m2_t _a = __riscv_vle32_v_f32m2(ptr_a, vl);
                vfloat32m2_t _b = __riscv_vle32_v_f32m2(ptr_b, vl);

                int n = size;
                while (n > 0)
                {
                    vfloat32m2_t _p = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(ptr, vl), vl);
                    _p = __riscv_vfmadd_vv_f32m2(_p, _b, _a, vl);
                    __riscv_vse16_v_f16m1(ptr, __riscv_vfncvt_f_f_w_f16m1(_p, vl), vl);

                    ptr += vl;
                    n -= vl;
                }
            }
        }
    }
#endif // !__riscv_xtheadvector && NCNN_RVV_BNZFH_LMUL != 1
#endif // __riscv_zvfh

    return 0;
}

int BatchNorm_riscv::forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const
{
    int dims = bottom_top_blob.dims;
    int elempack = bottom_top_blob.elempack;
    if (dims == 1)
    {
        __fp16* ptr = bottom_top_blob;
#if __riscv_zvfh
        const float* ptr_a = a_data;
        const float* ptr_b = b_data;
        int n = bottom_top_blob.w * elempack;
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m4(n);

            vfloat16m4_t _p = __riscv_vle16_v_f16m4(ptr, vl);
            vfloat16m4_t _a = __riscv_vfncvt_f_f_w_f16m4(__riscv_vle32_v_f32m8(ptr_a, vl), vl);
            vfloat16m4_t _b = __riscv_vfncvt_f_f_w_f16m4(__riscv_vle32_v_f32m8(ptr_b, vl), vl);

            _p = __riscv_vfmadd_vv_f16m4(_p, _b, _a, vl);

            __riscv_vse16_v_f16m4(ptr, _p, vl);

            ptr += vl;
            ptr_a += vl;
            ptr_b += vl;
            n -= vl;
        }
#else  // __riscv_zvfh
        int w = bottom_top_blob.w;
        for (int i = 0; i < w; i++)
        {
            ptr[i] = (__fp16)b_data[i] * ptr[i] + (__fp16)a_data[i];
        }
#endif // __riscv_zvfh

        return 0;
    }

    if (elempack == 1)
    {
        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;
        if (dims == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                __fp16* ptr = bottom_top_blob.row<__fp16>(i);
                __fp16 a = (__fp16)a_data[i];
                __fp16 b = (__fp16)b_data[i];

#if __riscv_zvfh
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m8(n);
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr, vl);
                    _p = __riscv_vfmul_vf_f16m8(_p, b, vl);
                    _p = __riscv_vfadd_vf_f16m8(_p, a, vl);
                    __riscv_vse16_v_f16m8(ptr, _p, vl);

                    ptr += vl;
                    n -= vl;
                }
#else  // __riscv_zvfh
                for (int j = 0; j < w; j++)
                {
                    ptr[j] = b * ptr[j] + a;
                }
#endif // __riscv_zvfh
            }
        }
        if (dims == 3 || dims == 4)
        {
            int d = bottom_top_blob.d;
            int c = bottom_top_blob.c;
            int size = w * h * d;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < c; q++)
            {
                __fp16* ptr = bottom_top_blob.channel(q);
                __fp16 a = (__fp16)a_data[q];
                __fp16 b = (__fp16)b_data[q];

#if __riscv_zvfh
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m8(n);
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr, vl);
                    _p = __riscv_vfmul_vf_f16m8(_p, b, vl);
                    _p = __riscv_vfadd_vf_f16m8(_p, a, vl);
                    __riscv_vse16_v_f16m8(ptr, _p, vl);

                    ptr += vl;
                    n -= vl;
                }
#else  // __riscv_zvfh
                for (int i = 0; i < size; i++)
                {
                    ptr[i] = b * ptr[i] + a;
                }
#endif // __riscv_zvfh
            }
        }

        return 0;
    }

#if __riscv_zvfh
    const int packn = csrr_vlenb() / 2; // fp16
    if (elempack == packn)
    {
        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;

        const size_t vl = __riscv_vsetvl_e16m1(packn);
        if (dims == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                __fp16* ptr = bottom_top_blob.row<__fp16>(i);
                const float* ptr_a = (const float*)a_data + i * elempack;
                const float* ptr_b = (const float*)b_data + i * elempack;
                int n = w * elempack;

                vfloat16m1_t _a = __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2(ptr_a, vl), vl);
                vfloat16m1_t _b = __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2(ptr_b, vl), vl);
                while (n > 0)
                {
                    vfloat16m1_t _p = __riscv_vle16_v_f16m1(ptr, vl);
                    _p = __riscv_vfmadd_vv_f16m1(_p, _b, _a, vl);
                    __riscv_vse16_v_f16m1(ptr, _p, vl);

                    ptr += vl;
                    n -= vl;
                }
            }
        }

        if (dims == 3 || dims == 4)
        {
            int d = bottom_top_blob.d;
            int c = bottom_top_blob.c;
            int size = w * h * d * elempack;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < c; q++)
            {
                __fp16* ptr = bottom_top_blob.channel(q);
                const float* ptr_a = (const float*)a_data + q * elempack;
                const float* ptr_b = (const float*)b_data + q * elempack;

                vfloat16m1_t _a = __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2(ptr_a, vl), vl);
                vfloat16m1_t _b = __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2(ptr_b, vl), vl);

                int n = size;
                while (n > 0)
                {
                    vfloat16m1_t _p = __riscv_vle16_v_f16m1(ptr, vl);
                    _p = __riscv_vfmadd_vv_f16m1(_p, _b, _a, vl);
                    __riscv_vse16_v_f16m1(ptr, _p, vl);

                    ptr += vl;
                    n -= vl;
                }
            }
        }
    }
#endif // __riscv_zvfh

    return 0;
}
#endif // NCNN_ZFH

} // namespace ncnn
