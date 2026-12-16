// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

// register-aware flattened fp16 packed path: 1 = baseline (m1/m2), 2/4/8 = LMUL
// of the f32 compute vector (f16 load/store uses LMUL/2)
#ifndef NCNN_RVV_SCALEZFH_LMUL
#define NCNN_RVV_SCALEZFH_LMUL 8
#endif

#if __riscv_zvfh && !defined(__riscv_xtheadvector) && NCNN_RVV_SCALEZFH_LMUL != 1
namespace {
template<int M>
struct nm2_sczfh_f32;

template<>
struct nm2_sczfh_f32<2>
{
    typedef vfloat32m2_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m1(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m1(p, __riscv_vfncvt_f_f_w_f16m1(v, vl), vl); }
    static inline V vfmadd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m2(a, b, c, vl); }
    static inline V vfmul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m2(a, b, vl); }
    static inline V bcast(vfloat32m2_t s) { return s; }
};

template<>
struct nm2_sczfh_f32<4>
{
    typedef vfloat32m4_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m2(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m2(p, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl); }
    static inline V vfmadd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m4(a, b, c, vl); }
    static inline V vfmul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m4(a, b, vl); }
    static inline V bcast(vfloat32m2_t s) { return __riscv_vcreate_v_f32m2_f32m4(s, s); }
};

template<>
struct nm2_sczfh_f32<8>
{
    typedef vfloat32m8_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e16m4(n); }
    static inline V vle(const __fp16* p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(p, vl), vl); }
    static inline void vse(__fp16* p, V v, size_t vl) { __riscv_vse16_v_f16m4(p, __riscv_vfncvt_f_f_w_f16m4(v, vl), vl); }
    static inline V vfmadd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m8(a, b, c, vl); }
    static inline V vfmul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m8(a, b, vl); }
    static inline V bcast(vfloat32m2_t s) { return __riscv_vcreate_v_f32m2_f32m8(s, s, s, s); }
};
} // namespace
#endif

namespace ncnn {

#if NCNN_ZFH
//fp16s
//hint: scale and bias are computed in fp32

int Scale_riscv::forward_inplace_fp16s(std::vector<Mat>& bottom_top_blobs, const Option& opt) const
{
    Mat& bottom_top_blob = bottom_top_blobs[0];
    const Mat& scale_blob = bottom_top_blobs[1];

    // scale_blob may be fp16 (from the second input) or fp32 (from scale_data weight)
    Mat scale_blob_fp32 = scale_blob;
    if (scale_blob.elembits() == 16)
    {
        cast_float16_to_float32(scale_blob, scale_blob_fp32, opt);
        if (scale_blob_fp32.empty())
            return -100;
    }

    const float* scale = scale_blob_fp32;
    const float* bias = bias_data;

    const int dims = bottom_top_blob.dims;
    const int elempack = bottom_top_blob.elempack;

    if (dims == 1)
    {
        __fp16* ptr = bottom_top_blob;
        const int size = bottom_top_blob.w * elempack;

#if __riscv_zvfh
        int n = size;
        if (bias_term)
        {
            while (n > 0)
            {
                size_t vl = __riscv_vsetvl_e16m4(n);

                vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
                vfloat32m8_t _s = __riscv_vle32_v_f32m8(scale, vl);
                vfloat32m8_t _bias = __riscv_vle32_v_f32m8(bias, vl);
                _p = __riscv_vfmadd_vv_f32m8(_p, _s, _bias, vl);
                __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

                ptr += vl;
                scale += vl;
                bias += vl;
                n -= vl;
            }
        }
        else
        {
            while (n > 0)
            {
                size_t vl = __riscv_vsetvl_e16m4(n);

                vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
                vfloat32m8_t _s = __riscv_vle32_v_f32m8(scale, vl);
                _p = __riscv_vfmul_vv_f32m8(_p, _s, vl);
                __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

                ptr += vl;
                scale += vl;
                n -= vl;
            }
        }
#else // __riscv_zvfh
        if (bias_term)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < size; i++)
            {
                ptr[i] = (__fp16)((float)ptr[i] * scale[i] + bias[i]);
            }
        }
        else
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < size; i++)
            {
                ptr[i] = (__fp16)((float)ptr[i] * scale[i]);
            }
        }
#endif // __riscv_zvfh

        return 0;
    }

    const int channels = dims == 2 ? bottom_top_blob.h : bottom_top_blob.c;
    const int size = dims == 2 ? bottom_top_blob.w : bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    if (elempack == 1)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : bottom_top_blob.channel(q);
            const float s = scale[q];

#if __riscv_zvfh
            int n = size;
            if (bias_term)
            {
                vfloat32m8_t _bias = __riscv_vfmv_v_f_f32m8(bias[q], __riscv_vsetvlmax_e32m8());
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m4(n);

                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
                    _p = __riscv_vfmadd_vf_f32m8(_p, s, _bias, vl);
                    __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

                    ptr += vl;
                    n -= vl;
                }
            }
            else
            {
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m4(n);

                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
                    _p = __riscv_vfmul_vf_f32m8(_p, s, vl);
                    __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

                    ptr += vl;
                    n -= vl;
                }
            }
#else  // __riscv_zvfh
            if (bias_term)
            {
                const float b = bias[q];
                for (int i = 0; i < size; i++)
                {
                    ptr[i] = (__fp16)((float)ptr[i] * s + b);
                }
            }
            else
            {
                for (int i = 0; i < size; i++)
                {
                    ptr[i] = (__fp16)((float)ptr[i] * s);
                }
            }
#endif // __riscv_zvfh
        }

        return 0;
    }

#if __riscv_zvfh
#if !defined(__riscv_xtheadvector) && NCNN_RVV_SCALEZFH_LMUL != 1
    // coefficients repeat every packn elements; replicate them into a wide vector
    // and flatten the channel so each iteration handles LMUL/4*packn elements
    {
        typedef nm2_sczfh_f32<NCNN_RVV_SCALEZFH_LMUL> L;
        const size_t vl2 = __riscv_vsetvl_e16m1(elempack);
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : bottom_top_blob.channel(q);
            typename L::V _s = L::bcast(__riscv_vle32_v_f32m2(scale + q * elempack, vl2));
            int n = size * elempack;
            if (bias_term)
            {
                typename L::V _bias = L::bcast(__riscv_vle32_v_f32m2(bias + q * elempack, vl2));
                while (n > 0)
                {
                    size_t vl = L::setvl(n);
                    typename L::V _p = L::vle(ptr, vl);
                    _p = L::vfmadd(_p, _s, _bias, vl);
                    L::vse(ptr, _p, vl);
                    ptr += vl;
                    n -= vl;
                }
            }
            else
            {
                while (n > 0)
                {
                    size_t vl = L::setvl(n);
                    typename L::V _p = L::vle(ptr, vl);
                    _p = L::vfmul(_p, _s, vl);
                    L::vse(ptr, _p, vl);
                    ptr += vl;
                    n -= vl;
                }
            }
        }
    }
#else
    // elempack == packn
    const size_t vl = __riscv_vsetvl_e16m1(elempack);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : bottom_top_blob.channel(q);

        vfloat32m2_t _s = __riscv_vle32_v_f32m2(scale + q * elempack, vl);

        if (bias_term)
        {
            vfloat32m2_t _bias = __riscv_vle32_v_f32m2(bias + q * elempack, vl);
            for (int i = 0; i < size; i++)
            {
                vfloat32m2_t _p = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(ptr, vl), vl);
                _p = __riscv_vfmadd_vv_f32m2(_p, _s, _bias, vl);
                __riscv_vse16_v_f16m1(ptr, __riscv_vfncvt_f_f_w_f16m1(_p, vl), vl);

                ptr += vl;
            }
        }
        else
        {
            for (int i = 0; i < size; i++)
            {
                vfloat32m2_t _p = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(ptr, vl), vl);
                _p = __riscv_vfmul_vv_f32m2(_p, _s, vl);
                __riscv_vse16_v_f16m1(ptr, __riscv_vfncvt_f_f_w_f16m1(_p, vl), vl);

                ptr += vl;
            }
        }
    }
#endif // !__riscv_xtheadvector && NCNN_RVV_SCALEZFH_LMUL != 1
#endif // __riscv_zvfh

    return 0;
}
#endif // NCNN_ZFH

} // namespace ncnn
