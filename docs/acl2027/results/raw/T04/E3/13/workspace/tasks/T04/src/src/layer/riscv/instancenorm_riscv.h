// Copyright 2022 Xavier Hsinyuan <me@lstlx.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INSTANCENORM_RISCV_H
#define LAYER_INSTANCENORM_RISCV_H

#include "instancenorm.h"

// Vectorized fast path switch (default: enabled).
// Define NCNN_INSTANCENORM_RISCV_ORIGINAL (e.g. -DNCNN_INSTANCENORM_RISCV_ORIGINAL)
// to fall back to the original 71f73185 implementation without changing the
// default build flags. All vector paths below remain behind the existing
// __riscv_vector / __riscv_zvfh / !defined(C906) xtheadvector protections.
#if !defined(NCNN_INSTANCENORM_RISCV_ORIGINAL)
#define NCNN_INSTANCENORM_RISCV_OPTIMIZED 1
#else
#define NCNN_INSTANCENORM_RISCV_OPTIMIZED 0
#endif

namespace ncnn {
class InstanceNorm_riscv : public InstanceNorm
{
public:
    InstanceNorm_riscv();

    virtual int forward_inplace(Mat& bottom_top_blob, const Option& opt) const;

protected:
#if NCNN_ZFH
    int forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const;
    int forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const;
#endif
};
} // namespace ncnn

#endif // LAYER_INSTANCENORM_RISCV_H
