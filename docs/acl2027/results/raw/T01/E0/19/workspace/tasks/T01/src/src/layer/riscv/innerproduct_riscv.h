// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// Register-aware RVV innerproduct (K230/C908: VLEN=128, packn=4, 32 vector regs).
// For the flat (GEMV) path the original code keeps one vfloat32m1_t accumulator
// per output group: num_input unit-stride loads + num_input broadcast FMAs for
// every group of packn outputs.  With LMUL=4 a single vfloat32m4_t accumulator
// holds 4 output groups (4*packn lanes), so the same number of MACs is issued
// with 4x fewer vector loads/FMAs and the input vector is re-read 4x less often.
// NCNN_RVV_INNERPRODUCT_NR is the number of m4 accumulators in flight; each
// costs 4 vector registers (plus a transient m4 weight vector), so NR<=4 fits
// the 32-register budget.
// NCNN_RVV_INNERPRODUCT_LMUL=1 (or NR outside 1..4) restores the original
// implementation without changing the default build.
#ifndef NCNN_RVV_INNERPRODUCT_LMUL
#define NCNN_RVV_INNERPRODUCT_LMUL 4
#endif
#ifndef NCNN_RVV_INNERPRODUCT_NR
#define NCNN_RVV_INNERPRODUCT_NR 4
#endif
// xtheadvector (C906) has a different LMUL/vlen model; never use the m4 path there.
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_INNERPRODUCT_LMUL == 4 && NCNN_RVV_INNERPRODUCT_NR >= 1 && NCNN_RVV_INNERPRODUCT_NR <= 4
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
    // register-aware layout: [num_input][num_block][NR*4*packn], zero padded
    Mat weight_data_tm_lmul4;
#endif

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
