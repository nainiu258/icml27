// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// Compile-time fallback switch for the wide (e32m8 by default) riscv_vector path.
// Set to 0 (edit here, or -DNCNN_INNERPRODUCT_RVV_WIDE=0) to fall back to the
// original e32m1 implementation without changing the default build flags.
#ifndef NCNN_INNERPRODUCT_RVV_WIDE
#define NCNN_INNERPRODUCT_RVV_WIDE 1
#endif

// Number of e32m1 register groups merged into one wide group (2/4/8).
// L*NR + R_op stays within the 32 vector registers (NR=1, R_op=L).
#ifndef NCNN_INNERPRODUCT_RVV_WIDE_LMUL
#define NCNN_INNERPRODUCT_RVV_WIDE_LMUL 8
#endif

// Number of independent wide accumulator groups (1 or 2).
#ifndef NCNN_INNERPRODUCT_RVV_WIDE_NR
#define NCNN_INNERPRODUCT_RVV_WIDE_NR 1
#endif

namespace ncnn {

class InnerProduct_riscv : public InnerProduct
{
public:
    InnerProduct_riscv();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;

protected:
#if NCNN_ZFH
    int create_pipeline_fp16s(const Option& opt);
    int forward_fp16s(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;
    int forward_fp16sa(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;
#endif

public:
    Layer* flatten;

    Mat weight_data_tm;

#if NCNN_INNERPRODUCT_RVV_WIDE
    // input-step interleaved weights for the wide riscv_vector group path
    Mat weight_data_tm_wide;
#endif

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
