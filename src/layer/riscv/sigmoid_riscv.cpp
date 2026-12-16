// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "sigmoid_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#include "rvv_mathfun.h"
#endif // __riscv_vector

#include "cpu.h"
#include "riscv_usability.h"

// register-aware (LMUL, NR) trade for fp32 activation kernels, keeping the
// data budget at 8 registers: 8 = (L=8,NR=1) baseline, 4 = (L=4,NR=2),
// 2 = (L=2,NR=4).  1 = baseline fallback.
#ifndef NCNN_RVV_EL2_F32_LMUL
#define NCNN_RVV_EL2_F32_LMUL 4
#endif

namespace ncnn {

#if NCNN_BF16
#include "sigmoid_bf16s.h"
#endif

Sigmoid_riscv::Sigmoid_riscv()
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

int Sigmoid_riscv::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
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

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        float* ptr = bottom_top_blob.channel(q);

#if __riscv_vector
        int n = size;
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_EL2_F32_LMUL == 4
        // (L=4, NR=2): 2 interleaved chains over consecutive chunks
        while (n >= 32)
        {
            size_t vl = __riscv_vsetvl_e32m4(n / 2);
            vfloat32m4_t _p0 = __riscv_vle32_v_f32m4(ptr, vl);
            vfloat32m4_t _p1 = __riscv_vle32_v_f32m4(ptr + vl, vl);
            _p0 = sigmoid_ps(_p0, vl);
            _p1 = sigmoid_ps(_p1, vl);
            __riscv_vse32_v_f32m4(ptr, _p0, vl);
            __riscv_vse32_v_f32m4(ptr + vl, _p1, vl);
            ptr += vl * 2;
            n -= vl * 2;
        }
#elif __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_EL2_F32_LMUL == 2
        // (L=2, NR=4): 4 interleaved chains over consecutive chunks
        while (n >= 32)
        {
            size_t vl = __riscv_vsetvl_e32m2(n / 4);
            vfloat32m2_t _p0 = __riscv_vle32_v_f32m2(ptr, vl);
            vfloat32m2_t _p1 = __riscv_vle32_v_f32m2(ptr + vl, vl);
            vfloat32m2_t _p2 = __riscv_vle32_v_f32m2(ptr + vl * 2, vl);
            vfloat32m2_t _p3 = __riscv_vle32_v_f32m2(ptr + vl * 3, vl);
            _p0 = sigmoid_ps(_p0, vl);
            _p1 = sigmoid_ps(_p1, vl);
            _p2 = sigmoid_ps(_p2, vl);
            _p3 = sigmoid_ps(_p3, vl);
            __riscv_vse32_v_f32m2(ptr, _p0, vl);
            __riscv_vse32_v_f32m2(ptr + vl, _p1, vl);
            __riscv_vse32_v_f32m2(ptr + vl * 2, _p2, vl);
            __riscv_vse32_v_f32m2(ptr + vl * 3, _p3, vl);
            ptr += vl * 4;
            n -= vl * 4;
        }
#endif
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e32m8(n);

            vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
            _p = sigmoid_ps(_p, vl);
            __riscv_vse32_v_f32m8(ptr, _p, vl);

            ptr += vl;
            n -= vl;
        }
#else  // __riscv_vector
        for (int i = 0; i < size; i++)
        {
            *ptr = 1.f / (1.f + expf(-*ptr));

            ptr++;
        }
#endif // __riscv_vector
    }

    return 0;
}

#if NCNN_BF16
int Sigmoid_riscv::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
{
    sigmoid_bf16s(bottom_top_blob, opt);
    return 0;
}
#endif // NCNN_BF16

} // namespace ncnn
