// Copyright 2026 <pchar.cn> futz12
// SPDX-License-Identifier: BSD-3-Clause

#include "regaware_bf16s.h"

#if NCNN_RUNTIME_CPU && NCNN_ZVFBFMIN && __riscv_vector && !__riscv_zvfbfmin
void celu_bf16s_zvfbfmin(Mat& bottom_top_blob, float alpha, const Option& opt);
#endif

static void celu_bf16s(Mat& bottom_top_blob, float alpha, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ZVFBFMIN && __riscv_vector && !__riscv_zvfbfmin
    if (cpu_support_riscv_zvfbfmin())
    {
        celu_bf16s_zvfbfmin(bottom_top_blob, alpha, opt);
        return;
    }
#endif

    const int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d * bottom_top_blob.elempack;
    const int channels = bottom_top_blob.c;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        unsigned short* ptr = bottom_top_blob.channel(q);
#if __riscv_vector
#if __riscv_xtheadvector && !(NCNN_ZVFBFMIN && __riscv_zvfbfmin)
        unsigned long old_fxcr = csrr_fxcr();
        old_fxcr = csrrw_fxcr((old_fxcr | (1ul << 31)) & ~(7ul << 24));
#endif
        int n = size;
#if NCNN_RVV_BF16S_M8 && NCNN_RVV_BF16S_M8_MATH
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m4(n);
            vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);
            vbool4_t _mask = __riscv_vmfgt_vf_f32m8_b4(_p, 0.f, vl);

            vfloat32m8_t _q = __riscv_vfdiv_vf_f32m8(_p, alpha, vl);
            _q = exp_ps(_q, vl);
            _q = __riscv_vfsub_vf_f32m8(_q, 1.f, vl);
            _q = __riscv_vfmul_vf_f32m8(_q, alpha, vl);

            vfloat32m8_t _res = __riscv_vmerge_vvm_f32m8(_q, _p, _mask, vl);
            __riscv_vse16_v_u16m4(ptr, float2bfloat_rvv(_res, vl), vl);

            ptr += vl;
            n -= vl;
        }
#else
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m2(n);
            vfloat32m4_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m2(ptr, vl), vl);
            vbool8_t _mask = __riscv_vmfgt_vf_f32m4_b8(_p, 0.f, vl);

            vfloat32m4_t _q = __riscv_vfdiv_vf_f32m4(_p, alpha, vl);
            _q = exp_ps(_q, vl);
            _q = __riscv_vfsub_vf_f32m4(_q, 1.f, vl);
            _q = __riscv_vfmul_vf_f32m4(_q, alpha, vl);

            vfloat32m4_t _res = __riscv_vmerge_vvm_f32m4(_q, _p, _mask, vl);
            __riscv_vse16_v_u16m2(ptr, float2bfloat_rvv(_res, vl), vl);

            ptr += vl;
            n -= vl;
        }
#endif // NCNN_RVV_BF16S_M8
#if __riscv_xtheadvector && !(NCNN_ZVFBFMIN && __riscv_zvfbfmin)
        csrrw_fxcr(old_fxcr | (csrr_fxcr() & 0x3f));
#endif
#else
        for (int i = 0; i < size; i++)
        {
            float v = bfloat16_to_float32(ptr[i]);
            if (v < 0.f)
                ptr[i] = float32_to_bfloat16(alpha * (expf(v / alpha) - 1.f));
        }
#endif
    }
}
