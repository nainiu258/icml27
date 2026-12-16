// Copyright 2026 <pchar.cn> futz12
// SPDX-License-Identifier: BSD-3-Clause

#include "regaware_bf16s.h"

#if NCNN_RUNTIME_CPU && NCNN_ZVFBFMIN && __riscv_vector && !__riscv_zvfbfmin
void threshold_bf16s_zvfbfmin(Mat& bottom_top_blob, float threshold, const Option& opt);
#endif

static void threshold_bf16s(Mat& bottom_top_blob, float threshold, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ZVFBFMIN && __riscv_vector && !__riscv_zvfbfmin
    if (cpu_support_riscv_zvfbfmin())
    {
        threshold_bf16s_zvfbfmin(bottom_top_blob, threshold, opt);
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
#if NCNN_RVV_BF16S_M8
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m4(n);
            vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);

            vbool4_t _mask = __riscv_vmfgt_vf_f32m8_b4(_p, threshold, vl);

            // 0x3f80 is bf16 1.0
            vuint16m4_t _out = __riscv_vmerge_vxm_u16m4(__riscv_vmv_v_x_u16m4(0, vl), 0x3f80, _mask, vl);

            __riscv_vse16_v_u16m4(ptr, _out, vl);
            ptr += vl;
            n -= vl;
        }
#else
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m2(n);
            vfloat32m4_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m2(ptr, vl), vl);

            vbool8_t _mask = __riscv_vmfgt_vf_f32m4_b8(_p, threshold, vl);

            // 0x3f80 is bf16 1.0
            vuint16m2_t _out = __riscv_vmerge_vxm_u16m2(__riscv_vmv_v_x_u16m2(0, vl), 0x3f80, _mask, vl);

            __riscv_vse16_v_u16m2(ptr, _out, vl);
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
            ptr[i] = bfloat16_to_float32(ptr[i]) > threshold ? 0x3f80 : 0;
        }
#endif
    }
}
