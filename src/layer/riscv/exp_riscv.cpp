// Copyright 2026 ihb2032 <hebome@foxmail.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "exp_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#include "rvv_mathfun.h"
#endif // __riscv_vector

#include "cpu.h"
#include "riscv_usability.h"

namespace ncnn {

// register-aware fp32 elementwise budget point: K230/C908 has 32 vregs,
// VLEN=128.  exp_ps keeps many temporaries live, so LMUL=8 (8 vregs) spills;
// LMUL=4 (4 vregs) is a budget point but measured only 0.92~1.05x (no stable
// gain), so the default stays at the m8 baseline.  Set 4 to experiment.
#ifndef NCNN_RVV_EL1_EXP_LMUL
#define NCNN_RVV_EL1_EXP_LMUL 1
#endif
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_EL1_EXP_LMUL == 4
#define NCNN_RVV_EL1_L 4
#else
#define NCNN_RVV_EL1_L 8
#endif
#define NCNN_RVV_EL1_CAT2(a, b) a##b
#define NCNN_RVV_EL1_CAT(a, b) NCNN_RVV_EL1_CAT2(a, b)
#if NCNN_RVV_EL1_L == 4
#define NCNN_RVV_EL1_F32T vfloat32m4_t
#else
#define NCNN_RVV_EL1_F32T vfloat32m8_t
#endif
#define NCNN_RVV_EL1_SETVL(n) NCNN_RVV_EL1_CAT(__riscv_vsetvl_e32m, NCNN_RVV_EL1_L)(n)
#define NCNN_RVV_EL1_VLE(p, vl) NCNN_RVV_EL1_CAT(__riscv_vle32_v_f32m, NCNN_RVV_EL1_L)(p, vl)
#define NCNN_RVV_EL1_VSE(p, v, vl) NCNN_RVV_EL1_CAT(__riscv_vse32_v_f32m, NCNN_RVV_EL1_L)(p, v, vl)

#define NCNN_RVV_EL1_VFMUL(v, s, vl) NCNN_RVV_EL1_CAT(__riscv_vfmul_vf_f32m, NCNN_RVV_EL1_L)(v, s, vl)
#define NCNN_RVV_EL1_VFADD(v, s, vl) NCNN_RVV_EL1_CAT(__riscv_vfadd_vf_f32m, NCNN_RVV_EL1_L)(v, s, vl)
#define NCNN_RVV_EL1_VFMV(s, vl) NCNN_RVV_EL1_CAT(__riscv_vfmv_v_f_f32m, NCNN_RVV_EL1_L)(s, vl)


#if NCNN_BF16
#include "exp_bf16s.h"
#endif

Exp_riscv::Exp_riscv()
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

int Exp_riscv::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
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

    if (base == -1.f)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            float* ptr = bottom_top_blob.channel(q);

#if __riscv_vector
            int n = size;
            while (n > 0)
            {
                size_t vl = NCNN_RVV_EL1_SETVL(n);
                NCNN_RVV_EL1_F32T _p = NCNN_RVV_EL1_VLE(ptr, vl);
                _p = NCNN_RVV_EL1_VFMUL(_p, scale, vl);
                _p = NCNN_RVV_EL1_VFADD(_p, shift, vl);
                _p = exp_ps(_p, vl);
                NCNN_RVV_EL1_VSE(ptr, _p, vl);

                ptr += vl;
                n -= vl;
            }
#else  // __riscv_vector
            for (int i = 0; i < size; i++)
            {
                ptr[i] = expf(shift + ptr[i] * scale);
            }
#endif // __riscv_vector
        }

        return 0;
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        float* ptr = bottom_top_blob.channel(q);

#if __riscv_vector
        int n = size;
        while (n > 0)
        {
            size_t vl = NCNN_RVV_EL1_SETVL(n);
            NCNN_RVV_EL1_F32T _p = NCNN_RVV_EL1_VLE(ptr, vl);
            _p = NCNN_RVV_EL1_VFMUL(_p, scale, vl);
            _p = NCNN_RVV_EL1_VFADD(_p, shift, vl);
            _p = pow_ps(NCNN_RVV_EL1_VFMV(base, vl), _p, vl);
            NCNN_RVV_EL1_VSE(ptr, _p, vl);

            ptr += vl;
            n -= vl;
        }
#else  // __riscv_vector
        for (int i = 0; i < size; i++)
        {
            ptr[i] = powf(base, shift + ptr[i] * scale);
        }
#endif // __riscv_vector
    }

    return 0;
}

#if NCNN_BF16
int Exp_riscv::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
{
    exp_bf16s(bottom_top_blob, scale, shift, base, opt);
    return 0;
}
#endif // NCNN_BF16

} // namespace ncnn
