// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// InnerProduct_riscv 向量化优化开关（可回退）
// 置 0 即在不改变默认构建方式的前提下回退到 git 基线 71f73185 的原始实现。
// 优化路径仅在标准 RVV（__riscv_vector）且非 xtheadvector 时启用，
// 原有 __riscv_vector / __riscv_zvfh 保护与数据类型分支全部保留。
#ifndef NCNN_RISCV_INNERPRODUCT_OPT
#define NCNN_RISCV_INNERPRODUCT_OPT 1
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

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
