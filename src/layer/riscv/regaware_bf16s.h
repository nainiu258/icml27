// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_RVV_BF16S_REGAWARE_H
#define NCNN_RVV_BF16S_REGAWARE_H

// register-aware codegen for the bf16 storage kernels
//
// the bf16 -> fp32 widening conversion chain caps LMUL at 8:
//   vuint16m2_t -> vfloat32m4_t  (4 vregs, baseline)
//   vuint16m4_t -> vfloat32m8_t  (8 vregs, register-aware)
// vuint16m8_t -> vfloat32m16_t does not exist, so a single chain cannot use
// more than 8 registers on RVV 1.0. With 32 vregs, up to 4 such chains fit.
//
// NCNN_RVV_BF16S_REGS:
//   1  = baseline (vfloat32m4_t chain, 4 vregs)
//   8  = one vfloat32m8_t chain (8 vregs)
//   16 = two independent vfloat32m8_t chains (16 vregs), where implemented
#ifndef NCNN_RVV_BF16S_REGS
#define NCNN_RVV_BF16S_REGS 8
#endif

// widening/narrowing conversions with LMUL=8 are RVV 1.0 only
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_BF16S_REGS != 1
#define NCNN_RVV_BF16S_M8 1
#else
#define NCNN_RVV_BF16S_M8 0
#endif

// On C908 the wide transcendental kernels (exp_ps/log_ps/tanh_ps with m8
// temporaries) exceed the 32-vreg budget and spill, so they are slower than
// the m4 baseline. Only the low live-set kernels use m8 by default; set this
// to 1 to experiment with m8 for the heavy math kernels as well.
#ifndef NCNN_RVV_BF16S_M8_MATH
#define NCNN_RVV_BF16S_M8_MATH 0
#endif

#if NCNN_RVV_BF16S_M8 && NCNN_RVV_BF16S_REGS == 16
#define NCNN_RVV_BF16S_UNROLL2 1
#else
#define NCNN_RVV_BF16S_UNROLL2 0
#endif

#endif // NCNN_RVV_BF16S_REGAWARE_H
