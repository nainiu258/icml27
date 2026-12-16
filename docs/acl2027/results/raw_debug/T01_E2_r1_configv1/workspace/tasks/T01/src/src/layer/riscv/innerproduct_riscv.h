// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// Revert switch of the wide vector-register-group (LMUL=4) InnerProduct path.
// Define NCNN_INNERPRODUCT_RVV_WIDE=0 (e.g. -DNCNN_INNERPRODUCT_RVV_WIDE=0) to
// build the original implementation without changing anything else.
// The vector code always remains behind the __riscv_vector / xtheadvector guard.
#if !defined(NCNN_INNERPRODUCT_RVV_WIDE)
#define NCNN_INNERPRODUCT_RVV_WIDE 1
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
    // weights interleaved by input step for one contiguous load per wide group
    Mat weight_data_tm_wide;
#endif

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
