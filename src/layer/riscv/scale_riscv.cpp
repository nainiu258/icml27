// Copyright 2026 darkavatar23 <matteo.forzan95@gmail.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#include "riscv_usability.h"
#endif // __riscv_vector

#include "cpu.h"

// register-aware flattened packed path: 1 = baseline (m1), 4/8 = wide LMUL
#ifndef NCNN_RVV_ATTNNORM_LMUL
#define NCNN_RVV_ATTNNORM_LMUL 8
#endif

namespace ncnn {

#if __riscv_vector && !__riscv_xtheadvector && NCNN_RVV_ATTNNORM_LMUL != 1
namespace {
template<int M>
struct rvv_attnnorm_f32;

template<>
struct rvv_attnnorm_f32<4>
{
    typedef vfloat32m4_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e32m4(n); }
    static inline V vle(const float* p, size_t vl) { return __riscv_vle32_v_f32m4(p, vl); }
    static inline void vse(float* p, V v, size_t vl) { __riscv_vse32_v_f32m4(p, v, vl); }
    static inline V vfmadd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m4(a, b, c, vl); }
    static inline V vfmul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m4(a, b, vl); }
    static inline V zero() { return __riscv_vfmv_v_f_f32m4(0.f, 0); }
    static inline V bcast(vfloat32m1_t s)
    {
        V v = __riscv_vundefined_f32m4();
        v = __riscv_vset_v_f32m1_f32m4(v, 0, s);
        v = __riscv_vset_v_f32m1_f32m4(v, 1, s);
        v = __riscv_vset_v_f32m1_f32m4(v, 2, s);
        v = __riscv_vset_v_f32m1_f32m4(v, 3, s);
        return v;
    }
};

template<>
struct rvv_attnnorm_f32<8>
{
    typedef vfloat32m8_t V;
    static inline size_t setvl(int n) { return __riscv_vsetvl_e32m8(n); }
    static inline V vle(const float* p, size_t vl) { return __riscv_vle32_v_f32m8(p, vl); }
    static inline void vse(float* p, V v, size_t vl) { __riscv_vse32_v_f32m8(p, v, vl); }
    static inline V vfmadd(V a, V b, V c, size_t vl) { return __riscv_vfmadd_vv_f32m8(a, b, c, vl); }
    static inline V vfmul(V a, V b, size_t vl) { return __riscv_vfmul_vv_f32m8(a, b, vl); }
    static inline V zero() { return __riscv_vfmv_v_f_f32m8(0.f, 0); }
    static inline V bcast(vfloat32m1_t s)
    {
        V v = __riscv_vundefined_f32m8();
        v = __riscv_vset_v_f32m1_f32m8(v, 0, s);
        v = __riscv_vset_v_f32m1_f32m8(v, 1, s);
        v = __riscv_vset_v_f32m1_f32m8(v, 2, s);
        v = __riscv_vset_v_f32m1_f32m8(v, 3, s);
        v = __riscv_vset_v_f32m1_f32m8(v, 4, s);
        v = __riscv_vset_v_f32m1_f32m8(v, 5, s);
        v = __riscv_vset_v_f32m1_f32m8(v, 6, s);
        v = __riscv_vset_v_f32m1_f32m8(v, 7, s);
        return v;
    }
};
} // namespace
#endif

#if NCNN_BF16
#include "scale_bf16s.h"
#endif

Scale_riscv::Scale_riscv()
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
#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

int Scale_riscv::forward_inplace(std::vector<Mat>& bottom_top_blobs, const Option& opt) const
{
    Mat& bottom_top_blob = bottom_top_blobs[0];
    const Mat& scale_blob = bottom_top_blobs[1];

#if NCNN_ZFH || NCNN_BF16
    int elembits = bottom_top_blob.elembits();
#endif

#if NCNN_ZFH
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
        return forward_inplace_fp16s(bottom_top_blobs, opt);
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_inplace_bf16s(bottom_top_blobs, opt);
#endif

    int dims = bottom_top_blob.dims;
    int elempack = bottom_top_blob.elempack;

    if (dims == 1)
    {
        float* ptr = bottom_top_blob;
        const float* ptr_s = scale_blob;
#if __riscv_vector
        if (bias_term)
        {
            const float* ptr_b = bias_data;
            int n = bottom_top_blob.w * elempack;
            while (n > 0)
            {
                size_t vl = __riscv_vsetvl_e32m8(n);

                vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                vfloat32m8_t _s = __riscv_vle32_v_f32m8(ptr_s, vl);
                vfloat32m8_t _bias = __riscv_vle32_v_f32m8(ptr_b, vl);

                _p = __riscv_vfmadd_vv_f32m8(_p, _s, _bias, vl);

                __riscv_vse32_v_f32m8(ptr, _p, vl);

                ptr += vl;
                ptr_s += vl;
                ptr_b += vl;
                n -= vl;
            }
        }
        else
        {
            int n = bottom_top_blob.w * elempack;
            while (n > 0)
            {
                size_t vl = __riscv_vsetvl_e32m8(n);

                vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                vfloat32m8_t _s = __riscv_vle32_v_f32m8(ptr_s, vl);

                _p = __riscv_vfmul_vv_f32m8(_p, _s, vl);

                __riscv_vse32_v_f32m8(ptr, _p, vl);

                ptr += vl;
                ptr_s += vl;
                n -= vl;
            }
        }
#else // __riscv_vector
        int w = bottom_top_blob.w;
        if (bias_term)
        {
            const float* ptr_b = bias_data;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < w; i++)
            {
                ptr[i] = ptr[i] * ptr_s[i] + ptr_b[i];
            }
        }
        else
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < w; i++)
            {
                ptr[i] *= ptr_s[i];
            }
        }
#endif // __riscv_vector
        return 0;
    }

#if __riscv_vector
    if (elempack == 1)
#endif
    {
        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;

        if (dims == 2)
        {
            if (bias_term)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < h; i++)
                {
                    float* ptr = bottom_top_blob.row(i);
                    float s = scale_blob[i];
                    float bias = bias_data[i];

#if __riscv_vector
                    int n = w;
                    while (n > 0)
                    {
                        size_t vl = __riscv_vsetvl_e32m8(n);

                        vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                        _p = __riscv_vfmul_vf_f32m8(_p, s, vl);
                        _p = __riscv_vfadd_vf_f32m8(_p, bias, vl);
                        __riscv_vse32_v_f32m8(ptr, _p, vl);

                        ptr += vl;
                        n -= vl;
                    }
#else  // __riscv_vector
                    for (int j = 0; j < w; j++)
                    {
                        ptr[j] = ptr[j] * s + bias;
                    }
#endif // __riscv_vector
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < h; i++)
                {
                    float* ptr = bottom_top_blob.row(i);
                    float s = scale_blob[i];

#if __riscv_vector
                    int n = w;
                    while (n > 0)
                    {
                        size_t vl = __riscv_vsetvl_e32m8(n);

                        vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                        _p = __riscv_vfmul_vf_f32m8(_p, s, vl);
                        __riscv_vse32_v_f32m8(ptr, _p, vl);

                        ptr += vl;
                        n -= vl;
                    }
#else  // __riscv_vector
                    for (int j = 0; j < w; j++)
                    {
                        ptr[j] *= s;
                    }
#endif // __riscv_vector
                }
            }
        }

        if (dims == 3 || dims == 4)
        {
            int d = bottom_top_blob.d;
            int channels = bottom_top_blob.c;
            int size = w * h * d;

            if (bias_term)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    float* ptr = bottom_top_blob.channel(q);
                    float s = scale_blob[q];
                    float bias = bias_data[q];

#if __riscv_vector
                    int n = size;
                    while (n > 0)
                    {
                        size_t vl = __riscv_vsetvl_e32m8(n);

                        vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                        _p = __riscv_vfmul_vf_f32m8(_p, s, vl);
                        _p = __riscv_vfadd_vf_f32m8(_p, bias, vl);
                        __riscv_vse32_v_f32m8(ptr, _p, vl);

                        ptr += vl;
                        n -= vl;
                    }
#else  // __riscv_vector
                    for (int i = 0; i < size; i++)
                    {
                        ptr[i] = ptr[i] * s + bias;
                    }
#endif // __riscv_vector
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    float* ptr = bottom_top_blob.channel(q);
                    float s = scale_blob[q];

#if __riscv_vector
                    int n = size;
                    while (n > 0)
                    {
                        size_t vl = __riscv_vsetvl_e32m8(n);

                        vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                        _p = __riscv_vfmul_vf_f32m8(_p, s, vl);
                        __riscv_vse32_v_f32m8(ptr, _p, vl);

                        ptr += vl;
                        n -= vl;
                    }
#else  // __riscv_vector
                    for (int i = 0; i < size; i++)
                    {
                        ptr[i] *= s;
                    }
#endif // __riscv_vector
                }
            }
        }

        return 0;
    }

#if __riscv_vector && !__riscv_xtheadvector && NCNN_RVV_ATTNNORM_LMUL != 1
    // the packed coefficients repeat every packn elements; replicate them into a
    // wide vector and flatten the channel so each iteration handles LMUL*packn
    const int packn = csrr_vlenb() / 4;
    if (elempack == packn)
    {
        typedef rvv_attnnorm_f32<NCNN_RVV_ATTNNORM_LMUL> L;
        const size_t vl1 = __riscv_vsetvl_e32m1(packn);

        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;
        if (dims == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                float* ptr = bottom_top_blob.row(i);
                typename L::V _s = L::bcast(__riscv_vle32_v_f32m1((const float*)scale_blob + i * elempack, vl1));
                typename L::V _bias = bias_term ? L::bcast(__riscv_vle32_v_f32m1((const float*)bias_data + i * elempack, vl1)) : L::zero();
                int n = w * elempack;
                while (n > 0)
                {
                    size_t vl = L::setvl(n);
                    typename L::V _p = L::vle(ptr, vl);
                    _p = bias_term ? L::vfmadd(_p, _s, _bias, vl) : L::vfmul(_p, _s, vl);
                    L::vse(ptr, _p, vl);
                    ptr += vl;
                    n -= vl;
                }
            }
        }
        if (dims == 3 || dims == 4)
        {
            int d = bottom_top_blob.d;
            int channels = bottom_top_blob.c;
            int size = w * h * d * elempack;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                float* ptr = bottom_top_blob.channel(q);
                typename L::V _s = L::bcast(__riscv_vle32_v_f32m1((const float*)scale_blob + q * elempack, vl1));
                typename L::V _bias = bias_term ? L::bcast(__riscv_vle32_v_f32m1((const float*)bias_data + q * elempack, vl1)) : L::zero();
                int n = size;
                while (n > 0)
                {
                    size_t vl = L::setvl(n);
                    typename L::V _p = L::vle(ptr, vl);
                    _p = bias_term ? L::vfmadd(_p, _s, _bias, vl) : L::vfmul(_p, _s, vl);
                    L::vse(ptr, _p, vl);
                    ptr += vl;
                    n -= vl;
                }
            }
        }
        return 0;
    }
#else
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    if (elempack == packn)
    {
        const size_t vl = __riscv_vsetvl_e32m1(packn);

        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;

        if (dims == 2)
        {
            if (bias_term)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < h; i++)
                {
                    float* ptr = bottom_top_blob.row(i);
                    vfloat32m1_t _s = __riscv_vle32_v_f32m1((const float*)scale_blob + i * elempack, vl);
                    vfloat32m1_t _bias = __riscv_vle32_v_f32m1((const float*)bias_data + i * elempack, vl);

                    int n = w * elempack;
                    while (n > 0)
                    {
                        vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr, vl);
                        _p = __riscv_vfmadd_vv_f32m1(_p, _s, _bias, vl);
                        __riscv_vse32_v_f32m1(ptr, _p, vl);

                        ptr += vl;
                        n -= vl;
                    }
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < h; i++)
                {
                    float* ptr = bottom_top_blob.row(i);
                    vfloat32m1_t _s = __riscv_vle32_v_f32m1((const float*)scale_blob + i * elempack, vl);

                    int n = w * elempack;
                    while (n > 0)
                    {
                        vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr, vl);
                        _p = __riscv_vfmul_vv_f32m1(_p, _s, vl);
                        __riscv_vse32_v_f32m1(ptr, _p, vl);

                        ptr += vl;
                        n -= vl;
                    }
                }
            }
        }

        if (dims == 3 || dims == 4)
        {
            int d = bottom_top_blob.d;
            int channels = bottom_top_blob.c;
            int size = w * h * d * elempack;

            if (bias_term)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    float* ptr = bottom_top_blob.channel(q);
                    vfloat32m1_t _s = __riscv_vle32_v_f32m1((const float*)scale_blob + q * elempack, vl);
                    vfloat32m1_t _bias = __riscv_vle32_v_f32m1((const float*)bias_data + q * elempack, vl);

                    int n = size;
                    while (n > 0)
                    {
                        vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr, vl);
                        _p = __riscv_vfmadd_vv_f32m1(_p, _s, _bias, vl);
                        __riscv_vse32_v_f32m1(ptr, _p, vl);

                        ptr += vl;
                        n -= vl;
                    }
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    float* ptr = bottom_top_blob.channel(q);
                    vfloat32m1_t _s = __riscv_vle32_v_f32m1((const float*)scale_blob + q * elempack, vl);

                    int n = size;
                    while (n > 0)
                    {
                        vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr, vl);
                        _p = __riscv_vfmul_vv_f32m1(_p, _s, vl);
                        __riscv_vse32_v_f32m1(ptr, _p, vl);

                        ptr += vl;
                        n -= vl;
                    }
                }
            }
        }
    }
#endif // __riscv_vector
#endif // NCNN_RVV_ATTNNORM_LMUL

    return 0;
}

#if NCNN_BF16
int Scale_riscv::forward_inplace_bf16s(std::vector<Mat>& bottom_top_blobs, const Option& opt) const
{
    Mat& bottom_top_blob = bottom_top_blobs[0];
    const Mat& scale_blob = bottom_top_blobs[1];

    // scale_blob may be bf16 (from the second input) or fp32 (from scale_data weight)
    const float* scale = 0;
    Mat scale_fp32;
    if (scale_blob.elembits() == 16)
    {
        const int scale_data_size = scale_blob.w * scale_blob.elempack;
        scale_fp32.create(scale_data_size, 4u, 1, opt.workspace_allocator);
        if (scale_fp32.empty())
            return -100;

        const unsigned short* src = scale_blob;
        float* dst = scale_fp32;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < scale_data_size; i++)
        {
            dst[i] = bfloat16_to_float32(src[i]);
        }

        scale = scale_fp32;
    }
    else
    {
        scale = scale_blob;
    }

    const float* bias = bias_term ? (const float*)bias_data : 0;

    scale_bf16s(bottom_top_blob, scale, bias, bias_term, opt);

    return 0;
}
#endif // NCNN_BF16

} // namespace ncnn
