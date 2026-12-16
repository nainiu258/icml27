// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// register-aware innerproduct: trade NR against LMUL under the real 32-vector-
// register budget (K230/C908: VLEN=128, packn=4).  LMUL=4 packs 4 output groups
// (4*packn lanes) into one accumulator and interleaves their weights per input
// element.  NCNN_RVV_INNERPRODUCT_NR is the number of m4 accumulators in flight;
// each costs 4 regs for the accumulator + 4 regs for the m4 weight vector, so
// the live set is L*NR + R_op = 4*NR + 4*NR <= 32, i.e. NR <= 4.
// NR=2 deliberately leaves half of the vector register file free for hidden
// operands / temporaries, so widening the accumulator groups cannot be eaten by
// spills, while still keeping two independent accumulator chains in flight and
// the same 4 output groups per instruction as any other NR.
// Set LMUL=1 to restore the baseline layout (full fallback switch).
#ifndef NCNN_RVV_INNERPRODUCT_LMUL
#define NCNN_RVV_INNERPRODUCT_LMUL 4
#endif
#ifndef NCNN_RVV_INNERPRODUCT_NR
#define NCNN_RVV_INNERPRODUCT_NR 2
#endif
// Out-of-budget NR (or any value the accumulator macros do not describe) closes
// the widened path and falls back to the original m1 layout, without changing
// the default build.  This is the knob to turn off the change path on regression.
#if NCNN_RVV_INNERPRODUCT_LMUL == 4 && (NCNN_RVV_INNERPRODUCT_NR < 1 || NCNN_RVV_INNERPRODUCT_NR > 4)
#undef NCNN_RVV_INNERPRODUCT_LMUL
#define NCNN_RVV_INNERPRODUCT_LMUL 1
#endif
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

#if NCNN_RVV_INNERPRODUCT_LMUL
    // register-aware layout: [num_input][num_output/(4*packn)][4*packn]
    Mat weight_data_tm_lmul4;
#endif

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
