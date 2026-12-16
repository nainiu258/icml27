// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// register-aware register budget for the contiguous layout kernels
// (crop / padding / concat). 32 vector registers are available on RVV 1.0.
// 1 = baseline m1, 4 = 4 vregs in flight, 8 = 8 vregs in flight
#ifndef NCNN_RVV_LAYOUT_LMUL
#define NCNN_RVV_LAYOUT_LMUL 8
#endif

#if __riscv_vector && !defined(__riscv_xtheadvector) && (NCNN_RVV_LAYOUT_LMUL == 4 || NCNN_RVV_LAYOUT_LMUL == 8)
#define NCNN_RVV_LAYOUT_LMULX 1
#else
#define NCNN_RVV_LAYOUT_LMULX 0
#endif
