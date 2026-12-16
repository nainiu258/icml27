// Copyright 2026 ihb2032 <hebome@foxmail.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "softplus_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#include "rvv_mathfun.h"
#if __riscv_zvfh
#include "rvv_mathfun_fp16s.h"
#endif
#endif // __riscv_vector

// register-aware (LMUL, NR) trade for fp16-storage/fp32-arithmetic kernels:
// 8 = (L=8,NR=1) baseline, 4 = (L=4,NR=2), 2 = (L=2,NR=4).  1 = baseline.
#ifndef NCNN_RVV_EL2_FP16S_LMUL
#define NCNN_RVV_EL2_FP16S_LMUL 4
#endif

namespace ncnn {

#if NCNN_ZFH
int Softplus_riscv::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    const int w = bottom_top_blob.w;
    const int h = bottom_top_blob.h;
    const int d = bottom_top_blob.d;
    const int channels = bottom_top_blob.c;
    const int elempack = bottom_top_blob.elempack;
    const int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);

#if __riscv_zvfh
        int n = size;
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_EL2_FP16S_LMUL == 4
        // (L=4, NR=2): 2 interleaved chains over consecutive chunks
#define EL2_SOFTPLUS_F16_CHAIN(i, M, H)                                                      \
        vfloat32m##M##_t _p##i = __riscv_vfwcvt_f_f_v_f32m##M(__riscv_vle16_v_f16m##H(ptr + vl * i, vl), vl); \
        _p##i = exp_ps(_p##i, vl);                                                              \
        _p##i = __riscv_vfadd_vf_f32m##M(_p##i, 1.f, vl);                                       \
        _p##i = log_ps(_p##i, vl);                                                              \
        __riscv_vse16_v_f16m##H(ptr + vl * i, __riscv_vfncvt_f_f_w_f16m##H(_p##i, vl), vl);
        while (n >= 32)
        {
            size_t vl = __riscv_vsetvl_e32m4(n / 2);
            EL2_SOFTPLUS_F16_CHAIN(0, 4, 2)
            EL2_SOFTPLUS_F16_CHAIN(1, 4, 2)
            ptr += vl * 2;
            n -= vl * 2;
        }
#undef EL2_SOFTPLUS_F16_CHAIN
#elif __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_EL2_FP16S_LMUL == 2
#define EL2_SOFTPLUS_F16_CHAIN(i, M, H)                                                      \
        vfloat32m##M##_t _p##i = __riscv_vfwcvt_f_f_v_f32m##M(__riscv_vle16_v_f16m##H(ptr + vl * i, vl), vl); \
        _p##i = exp_ps(_p##i, vl);                                                              \
        _p##i = __riscv_vfadd_vf_f32m##M(_p##i, 1.f, vl);                                       \
        _p##i = log_ps(_p##i, vl);                                                              \
        __riscv_vse16_v_f16m##H(ptr + vl * i, __riscv_vfncvt_f_f_w_f16m##H(_p##i, vl), vl);
        while (n >= 32)
        {
            size_t vl = __riscv_vsetvl_e32m2(n / 4);
            EL2_SOFTPLUS_F16_CHAIN(0, 2, 1)
            EL2_SOFTPLUS_F16_CHAIN(1, 2, 1)
            EL2_SOFTPLUS_F16_CHAIN(2, 2, 1)
            EL2_SOFTPLUS_F16_CHAIN(3, 2, 1)
            ptr += vl * 4;
            n -= vl * 4;
        }
#undef EL2_SOFTPLUS_F16_CHAIN
#endif
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m4(n);

            vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
            _p = exp_ps(_p, vl);
            _p = __riscv_vfadd_vf_f32m8(_p, 1.f, vl);
            _p = log_ps(_p, vl);
            __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

            ptr += vl;
            n -= vl;
        }
#else  // __riscv_zvfh
        for (int i = 0; i < size; i++)
        {
            float v = (float)*ptr;
            *ptr = (__fp16)logf(expf(v) + 1.f);
            ptr++;
        }
#endif // __riscv_zvfh
    }

    return 0;
}

int Softplus_riscv::forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const
{
    const int w = bottom_top_blob.w;
    const int h = bottom_top_blob.h;
    const int d = bottom_top_blob.d;
    const int channels = bottom_top_blob.c;
    const int elempack = bottom_top_blob.elempack;
    const int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);

#if __riscv_zvfh
        int n = size;
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m8(n);

            vfloat16m8_t _p = __riscv_vle16_v_f16m8(ptr, vl);
            _p = exp_ps(_p, vl);
            _p = __riscv_vfadd_vf_f16m8(_p, (__fp16)1.f, vl);
            _p = log_ps(_p, vl);
            __riscv_vse16_v_f16m8(ptr, _p, vl);

            ptr += vl;
            n -= vl;
        }
#else  // __riscv_zvfh
        for (int i = 0; i < size; i++)
        {
            float v = (float)*ptr;
            *ptr = (__fp16)logf(expf(v) + 1.f);
            ptr++;
        }
#endif // __riscv_zvfh
    }

    return 0;
}
#endif // NCNN_ZFH

} // namespace ncnn
