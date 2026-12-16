// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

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

    // 可回退开关：在 innerproduct_riscv.cpp 顶部把 NCNN_INNERPRODUCT_RVV_FALLBACK
    // 置 1（仅改白名单内源码，不改变默认构建方式）即可关闭宽向量组路径，回到原始实现。
    // 原有 weight_data_tm 的布局与所有数据类型分支保持不变；宽组路径使用独立的
    // 交错打包权重，仅在 __riscv_vector 且开关未启用回退时生效。
    Mat weight_data_tm_wide;

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
