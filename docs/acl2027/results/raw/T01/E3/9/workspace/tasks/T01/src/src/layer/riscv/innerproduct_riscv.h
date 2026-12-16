// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// Fallback switch for the widened (f32m2) GEMV reduction path.
// Define to 0 to restore the original f32m1 implementation without touching
// any build configuration. The xtheadvector / RVV guards in the .cpp are kept.
#ifndef NCNN_INNERPRODUCT_RISCV_WIDE_REDUCE
#define NCNN_INNERPRODUCT_RISCV_WIDE_REDUCE 1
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

    // Widened GEMV weights: 8 consecutive output channels per input channel,
    // so one contiguous f32m2 load feeds the whole accumulator group.
    // Empty when the wide path is not applicable (e.g. num_output % 8 != 0).
    Mat weight_data_wide;

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
