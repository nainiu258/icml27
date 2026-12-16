// Copyright 2024 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "sigmoid_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#include "rvv_mathfun.h"
#if __riscv_zvfh
#include "rvv_mathfun_fp16s.h"
#endif
#endif // __riscv_vector

// register-aware (LMUL, NR) trade for fp16-storage/fp32-arithmetic kernels.
// 8 = (L=8,NR=1) baseline, 4 = (L=4,NR=2): two interleaved independent
// chains over contiguous chunks, same 8-register data budget.  1 = baseline.
#ifndef NCNN_RVV_EL2_FP16S_LMUL
#define NCNN_RVV_EL2_FP16S_LMUL 8
#endif

namespace ncnn {

#if NCNN_ZFH
int Sigmoid_riscv::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);

#if __riscv_zvfh
        int n = size;
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_EL2_FP16S_LMUL == 4
        // (L=4, NR=2): 2 x vfloat32m4_t = 8 data registers, no gather
        while (n >= 32)
        {
            size_t vl = __riscv_vsetvl_e32m4(n / 2);

            vfloat32m4_t _p0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(ptr, vl), vl);
            vfloat32m4_t _p1 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(ptr + vl, vl), vl);
            _p0 = sigmoid_ps(_p0, vl);
            _p1 = sigmoid_ps(_p1, vl);
            __riscv_vse16_v_f16m2(ptr, __riscv_vfncvt_f_f_w_f16m2(_p0, vl), vl);
            __riscv_vse16_v_f16m2(ptr + vl, __riscv_vfncvt_f_f_w_f16m2(_p1, vl), vl);

            ptr += vl * 2;
            n -= vl * 2;
        }
#endif
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m4(n);

            vfloat32m8_t _p = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(ptr, vl), vl);
            _p = sigmoid_ps(_p, vl);
            __riscv_vse16_v_f16m4(ptr, __riscv_vfncvt_f_f_w_f16m4(_p, vl), vl);

            ptr += vl;
            n -= vl;
        }
#else  // __riscv_zvfh
        for (int i = 0; i < size; i++)
        {
            *ptr = (__fp16)(1.f / (1.f + expf(-(float)*ptr)));

            ptr++;
        }
#endif // __riscv_zvfh
    }

    return 0;
}

int Sigmoid_riscv::forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const
{
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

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
            _p = sigmoid_ps(_p, vl);
            __riscv_vse16_v_f16m8(ptr, _p, vl);

            ptr += vl;
            n -= vl;
        }
#else  // __riscv_zvfh
        for (int i = 0; i < size; i++)
        {
            *ptr = (__fp16)1.f / ((__fp16)1.f + (__fp16)expf((float)-*ptr));

            ptr++;
        }
#endif // __riscv_zvfh
    }

    return 0;
}
#endif // NCNN_ZFH

} // namespace ncnn
