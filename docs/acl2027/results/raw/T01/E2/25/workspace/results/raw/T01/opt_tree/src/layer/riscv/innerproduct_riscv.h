// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// Widened InnerProduct accumulation (RVV only).
//
// The fp32 flattened path originally keeps one vfloat32m1_t accumulator per
// output group (packn lanes).  Widening the accumulator group to LMUL=4 lets a
// single vfmacc.vf cover 4 output groups (4*packn lanes), so the number of
// loop iterations, vector-length setups and loads per output drops.  The
// weights are re-packed once in create_pipeline so that one contiguous m4 load
// feeds one widened accumulator.
//
// Register budget: an m4 accumulator costs 4 vector registers and an m4 weight
// operand another 4.  With NR accumulators in flight the live set is roughly
// 4*NR + 4*NR <= 32, i.e. NR <= 4.  NR=2 keeps enough of the register file
// free for masks/temporaries so widening cannot be eaten by spills.
//
// NCNN_RVV_INNERPRODUCT_LMUL / NCNN_RVV_INNERPRODUCT_NR are the full fallback
// switch: define LMUL=1 (or an out-of-budget NR) to compile the original m1
// layout without changing the default build.
#ifndef NCNN_RVV_INNERPRODUCT_LMUL
#define NCNN_RVV_INNERPRODUCT_LMUL 4
#endif
#ifndef NCNN_RVV_INNERPRODUCT_NR
#define NCNN_RVV_INNERPRODUCT_NR 2
#endif
#if NCNN_RVV_INNERPRODUCT_LMUL == 4 && (NCNN_RVV_INNERPRODUCT_NR < 1 || NCNN_RVV_INNERPRODUCT_NR > 4)
#undef NCNN_RVV_INNERPRODUCT_LMUL
#define NCNN_RVV_INNERPRODUCT_LMUL 1
#endif
// xtheadvector is not RVV: keep the original implementation there.
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_INNERPRODUCT_LMUL == 4
#define NCNN_RVV_INNERPRODUCT_LMUL4 1
#else
#define NCNN_RVV_INNERPRODUCT_LMUL4 0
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

#if NCNN_RVV_INNERPRODUCT_LMUL4
    // [num_input][num_output/(4*NR*packn)] with 4*NR*packn interleaved weights
    Mat weight_data_tm_lmul4;
#endif

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
