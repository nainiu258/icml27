// Copyright 2024 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "riscv_usability.h"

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
#if NCNN_INSTANCENORM_RISCV_OPTIMIZED
            // Hoist the vsetvl out of the loop: only the tail needs one.
            const size_t vlmax_sum = __riscv_vsetvlmax_e32m8();
            {
                int n = size;
                __fp16* ptr_sum = ptr;
                while (n >= (int)vlmax_sum)
                {
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_sum, vlmax_sum), vlmax_sum);
                    _sum = __riscv_vfredusum_vs_f32m8_f32m1(_p, /* scalar */ _sum, vlmax_sum);
                    ptr_sum += vlmax_sum;
                    n -= (int)vlmax_sum;
                }
                if (n > 0)
                {
                    const size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_sum, vl), vl);
                    _sum = __riscv_vfredusum_vs_f32m8_f32m1(_p, /* scalar */ _sum, vl);
                }
            }
#else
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
#endif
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
#if NCNN_INSTANCENORM_RISCV_OPTIMIZED
            const size_t vlmax_sq = __riscv_vsetvlmax_e32m8();
            {
                int n = size;
                __fp16* ptr_sqsum = ptr;
                while (n >= (int)vlmax_sq)
                {
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_sqsum, vlmax_sq), vlmax_sq);
                    _p = __riscv_vfsub_vf_f32m8(_p, mean, vlmax_sq);
                    _sqsum = __riscv_vfredosum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(_p, _p, vlmax_sq), /* scalar */ _sqsum, vlmax_sq);
                    n -= (int)vlmax_sq;
                    ptr_sqsum += vlmax_sq;
                }
                if (n > 0)
                {
                    const size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_sqsum, vl), vl);
                    _p = __riscv_vfsub_vf_f32m8(_p, mean, vl);
                    _sqsum = __riscv_vfredosum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(_p, _p, vl), /* scalar */ _sqsum, vl);
                }
            }
#else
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
#endif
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
#if NCNN_INSTANCENORM_RISCV_OPTIMIZED
            const size_t vlmax_store = __riscv_vsetvlmax_e32m8();
            {
                int n = size;
                __fp16* ptr_store = ptr;
                while (n >= (int)vlmax_store)
                {
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_store, vlmax_store), vlmax_store);
                    _p = __riscv_vfmul_vf_f32m8(_p, a, vlmax_store);
                    _p = __riscv_vfadd_vf_f32m8(_p, b, vlmax_store);
                    __riscv_vse16_v_f16m4(ptr_store, __riscv_vfncvt_f_f_w_f16m4(_p, vlmax_store), vlmax_store);
                    n -= (int)vlmax_store;
                    ptr_store += vlmax_store;
                }
                if (n > 0)
                {
                    const size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr_store, vl), vl);
                    _p = __riscv_vfmul_vf_f32m8(_p, a, vl);
                    _p = __riscv_vfadd_vf_f32m8(_p, b, vl);
                    __riscv_vse16_v_f16m4(ptr_store, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);
                }
            }
#else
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
#endif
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
#if NCNN_INSTANCENORM_RISCV_OPTIMIZED
            const size_t vlmax_sum = __riscv_vsetvlmax_e16m8();
            {
                int n = size;
                __fp16* ptr_sum = ptr;
                while (n >= (int)vlmax_sum)
                {
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_sum, vlmax_sum);
                    _sum = __riscv_vfredusum_vs_f16m8_f16m1(_p, /* scalar */ _sum, vlmax_sum);
                    ptr_sum += vlmax_sum;
                    n -= (int)vlmax_sum;
                }
                if (n > 0)
                {
                    const size_t vl = __riscv_vsetvl_e16m8(n);
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_sum, vl);
                    _sum = __riscv_vfredusum_vs_f16m8_f16m1(_p, /* scalar */ _sum, vl);
                }
            }
#else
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
#endif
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
#if NCNN_INSTANCENORM_RISCV_OPTIMIZED
            const size_t vlmax_sq = __riscv_vsetvlmax_e16m8();
            {
                int n = size;
                __fp16* ptr_sqsum = ptr;
                while (n >= (int)vlmax_sq)
                {
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_sqsum, vlmax_sq);
                    _p = __riscv_vfsub_vf_f16m8(_p, mean, vlmax_sq);
                    _sqsum = __riscv_vfredosum_vs_f16m8_f16m1(__riscv_vfmul_vv_f16m8(_p, _p, vlmax_sq), /* scalar */ _sqsum, vlmax_sq);
                    n -= (int)vlmax_sq;
                    ptr_sqsum += vlmax_sq;
                }
                if (n > 0)
                {
                    const size_t vl = __riscv_vsetvl_e16m8(n);
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_sqsum, vl);
                    _p = __riscv_vfsub_vf_f16m8(_p, mean, vl);
                    _sqsum = __riscv_vfredosum_vs_f16m8_f16m1(__riscv_vfmul_vv_f16m8(_p, _p, vl), /* scalar */ _sqsum, vl);
                }
            }
#else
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
#endif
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
#if NCNN_INSTANCENORM_RISCV_OPTIMIZED
            // keep the baseline's e32m8 vl setting (half of the f16m8 group)
            const size_t vlmax_store = __riscv_vsetvlmax_e32m8();
            {
                int n = size;
                __fp16* ptr_store = ptr;
                while (n >= (int)vlmax_store)
                {
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_store, vlmax_store);
                    _p = __riscv_vfmul_vf_f16m8(_p, a, vlmax_store);
                    _p = __riscv_vfadd_vf_f16m8(_p, b, vlmax_store);
                    __riscv_vse16_v_f16m8(ptr_store, _p, vlmax_store);
                    n -= (int)vlmax_store;
                    ptr_store += vlmax_store;
                }
                if (n > 0)
                {
                    const size_t vl = __riscv_vsetvl_e32m8(n);
                    vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr_store, vl);
                    _p = __riscv_vfmul_vf_f16m8(_p, a, vl);
                    _p = __riscv_vfadd_vf_f16m8(_p, b, vl);
                    __riscv_vse16_v_f16m8(ptr_store, _p, vl);
                }
            }
#else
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
#endif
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
#if NCNN_INSTANCENORM_RISCV_OPTIMIZED
        // Widened loads: one continuous f16m4 load feeds 4 consecutive spatial
        // positions; vget is free (register-group alias) and the m1 arithmetic
        // keeps exactly the baseline order, so half-precision accumulation is
        // bit-identical. The affine loop is fully widened (elementwise, exact).
        // Budget: 4*1 + temps <= 32 vector registers, no spills.
        const size_t vl4 = __riscv_vsetvlmax_e16m4();
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < c; q++)
        {
            __fp16* ptr = bottom_top_blob.channel(q);
            vfloat16m1_t _sum = __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
            vfloat16m1_t _sqsum = __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);

            int i = 0;
            for (; i + 4 <= size; i += 4)
            {
                vfloat16m4_t _p4 = __riscv_vle16_v_f16m4(ptr + vl * i, vl4);
                vfloat16m1_t _p = __riscv_vget_v_f16m4_f16m1(_p4, 0);
                _sum = __riscv_vfadd_vv_f16m1(_p, _sum, vl);
                _p = __riscv_vget_v_f16m4_f16m1(_p4, 1);
                _sum = __riscv_vfadd_vv_f16m1(_p, _sum, vl);
                _p = __riscv_vget_v_f16m4_f16m1(_p4, 2);
                _sum = __riscv_vfadd_vv_f16m1(_p, _sum, vl);
                _p = __riscv_vget_v_f16m4_f16m1(_p4, 3);
                _sum = __riscv_vfadd_vv_f16m1(_p, _sum, vl);
            }
            for (; i < size; i++)
            {
                vfloat16m1_t _p = __riscv_vle16_v_f16m1(ptr + vl * i, vl);
                _sum = __riscv_vfadd_vv_f16m1(_p, _sum, vl);
            }
            vfloat16m1_t _mean = __riscv_vfdiv_vf_f16m1(_sum, size, vl);
            i = 0;
            for (; i + 4 <= size; i += 4)
            {
                vfloat16m4_t _p4 = __riscv_vle16_v_f16m4(ptr + vl * i, vl4);
                vfloat16m1_t _p = __riscv_vget_v_f16m4_f16m1(_p4, 0);
                _p = __riscv_vfsub_vv_f16m1(_p, _mean, vl);
                _sqsum = __riscv_vfmadd_vv_f16m1(_p, _p, _sqsum, vl);
                _p = __riscv_vget_v_f16m4_f16m1(_p4, 1);
                _p = __riscv_vfsub_vv_f16m1(_p, _mean, vl);
                _sqsum = __riscv_vfmadd_vv_f16m1(_p, _p, _sqsum, vl);
                _p = __riscv_vget_v_f16m4_f16m1(_p4, 2);
                _p = __riscv_vfsub_vv_f16m1(_p, _mean, vl);
                _sqsum = __riscv_vfmadd_vv_f16m1(_p, _p, _sqsum, vl);
                _p = __riscv_vget_v_f16m4_f16m1(_p4, 3);
                _p = __riscv_vfsub_vv_f16m1(_p, _mean, vl);
                _sqsum = __riscv_vfmadd_vv_f16m1(_p, _p, _sqsum, vl);
            }
            for (; i < size; i++)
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
            vfloat16m4_t _a4 = __riscv_vcreate_v_f16m1_f16m4(_a, _a, _a, _a);
            vfloat16m4_t _b4 = __riscv_vcreate_v_f16m1_f16m4(_b, _b, _b, _b);
            i = 0;
            for (; i + 4 <= size; i += 4)
            {
                vfloat16m4_t _p = __riscv_vle16_v_f16m4(ptr + i * vl, vl4);
                _p = __riscv_vfmadd_vv_f16m4(_p, _a4, _b4, vl4);
                __riscv_vse16_v_f16m4(ptr + i * vl, _p, vl4);
            }
            for (; i < size; i++)
            {
                vfloat16m1_t _p = __riscv_vle16_v_f16m1(ptr + i * vl, vl);
                _p = __riscv_vfmadd_vv_f16m1(_p, _a, _b, vl);
                __riscv_vse16_v_f16m1(ptr + i * vl, _p, vl);
            }
        }
        return 0;
#else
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
#endif // NCNN_INSTANCENORM_RISCV_OPTIMIZED
    }
#endif // __riscv_zvfh
    return 0;
}
#endif // NCNN_ZFH

} // namespace ncnn
