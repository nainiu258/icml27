// Copyright 2022 Xavier Hsinyuan <me@lstlx.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "batchnorm_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "cpu.h"
#include "riscv_usability.h"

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
#include "batchnorm_bf16s.h"
#endif

BatchNorm_riscv::BatchNorm_riscv()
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

int BatchNorm_riscv::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
#if NCNN_ZFH || NCNN_BF16
    int elembits = bottom_top_blob.elembits();
#endif

#if NCNN_ZFH
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_inplace_fp16sa(bottom_top_blob, opt);
        else
            return forward_inplace_fp16s(bottom_top_blob, opt);
    }
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_inplace_bf16s(bottom_top_blob, opt);
#endif

    int elempack = bottom_top_blob.elempack;

    int dims = bottom_top_blob.dims;
    if (dims == 1)
    {
        float* ptr = bottom_top_blob;
#if __riscv_vector
        const float* ptr_a = a_data;
        const float* ptr_b = b_data;
        int n = bottom_top_blob.w * elempack;
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e32m8(n);

            vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
            vfloat32m8_t _a = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t _b = __riscv_vle32_v_f32m8(ptr_b, vl);

            _p = __riscv_vfmadd_vv_f32m8(_p, _b, _a, vl);

            __riscv_vse32_v_f32m8(ptr, _p, vl);

            ptr += vl;
            ptr_a += vl;
            ptr_b += vl;
            n -= vl;
        }
#else
        int w = bottom_top_blob.w;
        for (int i = 0; i < w; i++)
        {
            ptr[i] = b_data[i] * ptr[i] + a_data[i];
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
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                float* ptr = bottom_top_blob.row(i);
                float a = a_data[i];
                float b = b_data[i];

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                    _p = __riscv_vfmul_vf_f32m8(_p, b, vl);
                    _p = __riscv_vfadd_vf_f32m8(_p, a, vl);
                    __riscv_vse32_v_f32m8(ptr, _p, vl);

                    ptr += vl;
                    n -= vl;
                }
#else
                for (int j = 0; j < w; j++)
                {
                    ptr[j] = b * ptr[j] + a;
                }
#endif // __riscv_vector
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
                float* ptr = bottom_top_blob.channel(q);
                float a = a_data[q];
                float b = b_data[q];

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                    _p = __riscv_vfmul_vf_f32m8(_p, b, vl);
                    _p = __riscv_vfadd_vf_f32m8(_p, a, vl);
                    __riscv_vse32_v_f32m8(ptr, _p, vl);

                    ptr += vl;
                    n -= vl;
                }
#else
                for (int i = 0; i < size; i++)
                {
                    ptr[i] = b * ptr[i] + a;
                }
#endif // __riscv_vector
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
                typename L::V _a = L::bcast(__riscv_vle32_v_f32m1((const float*)a_data + i * elempack, vl1));
                typename L::V _b = L::bcast(__riscv_vle32_v_f32m1((const float*)b_data + i * elempack, vl1));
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
                float* ptr = bottom_top_blob.channel(q);
                typename L::V _a = L::bcast(__riscv_vle32_v_f32m1((const float*)a_data + q * elempack, vl1));
                typename L::V _b = L::bcast(__riscv_vle32_v_f32m1((const float*)b_data + q * elempack, vl1));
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
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    if (elempack == packn)
    {
        int w = bottom_top_blob.w;
        int h = bottom_top_blob.h;

        const size_t vl = __riscv_vsetvl_e32m1(packn);
        if (dims == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                float* ptr = bottom_top_blob.row(i);
                const float* ptr_a = a_data;
                ptr_a += i * elempack;
                const float* ptr_b = b_data;
                ptr_b += i * elempack;
                int n = w * elempack;

                vfloat32m1_t _a = __riscv_vle32_v_f32m1(ptr_a, vl);
                vfloat32m1_t _b = __riscv_vle32_v_f32m1(ptr_b, vl);
                while (n > 0)
                {
                    vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr, vl);
                    _p = __riscv_vfmadd_vv_f32m1(_p, _b, _a, vl);
                    __riscv_vse32_v_f32m1(ptr, _p, vl);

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
                float* ptr = bottom_top_blob.channel(q);
                const float* ptr_a = (const float*)a_data + q * elempack;
                const float* ptr_b = (const float*)b_data + q * elempack;

                vfloat32m1_t _a = __riscv_vle32_v_f32m1(ptr_a, vl);
                vfloat32m1_t _b = __riscv_vle32_v_f32m1(ptr_b, vl);

                int n = size;
                while (n > 0)
                {
                    vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr, vl);
                    _p = __riscv_vfmadd_vv_f32m1(_p, _b, _a, vl);
                    __riscv_vse32_v_f32m1(ptr, _p, vl);

                    ptr += vl;
                    n -= vl;
                }
            }
        }
    }
#endif
#endif // NCNN_RVV_ATTNNORM_LMUL
    return 0;
}

#if NCNN_BF16
int BatchNorm_riscv::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
{
    batchnorm_bf16s(bottom_top_blob, a_data, b_data, opt);
    return 0;
}
#endif // NCNN_BF16

} // namespace ncnn
