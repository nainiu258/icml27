// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// T01: LMUL=8 wide vector-group innerproduct path (RVV 1.0 only).
// Set to 0 (or compile with -DNCNN_IPP_RVV_WIDE_GROUPS=0) to fall back to the
// original m1 implementation without changing the default build flags.
// xtheadvector builds keep the original implementation as well.
#ifndef NCNN_IPP_RVV_WIDE_GROUPS
#define NCNN_IPP_RVV_WIDE_GROUPS 1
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

#if __riscv_vector && NCNN_IPP_RVV_WIDE_GROUPS && !__riscv_xtheadvector
    // pack8n-inch-outch/pack8n, interleaved by input step for one LMUL=8 group
    Mat weight_data_tm_wide;
#endif

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
