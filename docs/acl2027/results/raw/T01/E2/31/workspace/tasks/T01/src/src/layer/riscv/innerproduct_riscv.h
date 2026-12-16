// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

// Revertible wide-accumulator optimization for the packed-output InnerProduct
// reduction loops.  Define NCNN_INNERPRODUCT_RISCV_WIDE to 0 to compile the
// original narrow (vfloat32m1_t) loops and the original weight packing, with
// no changes to the build configuration or the public API.
#ifndef NCNN_INNERPRODUCT_RISCV_WIDE
#define NCNN_INNERPRODUCT_RISCV_WIDE 1
#endif

#include "innerproduct.h"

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

    // Interleaved weight copy for the wide (LMUL=4) accumulation loops.
    // Declared unconditionally so the class layout stays identical when the
    // NCNN_INNERPRODUCT_RISCV_WIDE switch is flipped.
    Mat weight_data_tm_wide;

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
