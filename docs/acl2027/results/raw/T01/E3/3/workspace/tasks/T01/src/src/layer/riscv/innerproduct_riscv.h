// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// Wide-accumulator innerproduct fast path.
// Only standard RVV is touched by the widened code; xtheadvector builds keep the
// original code path.  Define NCNN_RVV_IPP_WIDE_ACC=0 to fall back to the original
// implementation without changing the default build configuration.
#if defined(__riscv_vector) && !defined(__riscv_xtheadvector)
#ifndef NCNN_RVV_IPP_WIDE_ACC
#define NCNN_RVV_IPP_WIDE_ACC 1
#endif
#else
#undef NCNN_RVV_IPP_WIDE_ACC
#define NCNN_RVV_IPP_WIDE_ACC 0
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

    // step-major interleaved weights for the wide-accumulator path (NCNN_RVV_IPP_WIDE_ACC)
    Mat weight_data_tm_wide;

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
