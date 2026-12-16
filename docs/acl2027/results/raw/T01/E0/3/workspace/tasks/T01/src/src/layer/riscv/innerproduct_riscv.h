// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INNERPRODUCT_RISCV_H
#define LAYER_INNERPRODUCT_RISCV_H

#include "innerproduct.h"

// InnerProduct_riscv 向量化优化开关。
// 默认开启：用 LMUL=4 的宽向量一次处理 4 组输出通道，减少内层循环/标量载入/分支开销，
// 且每个 lane 的乘加顺序与原实现完全一致（数值结果按位一致）。
// 将该宏定义为 0（或在编译命令加 -DNCNN_INNERPRODUCT_RVV_WIDE=0）即可在不改变
// 默认构建方式的前提下回退到 git 基线 71f73185 的原始实现；
// 同时保留原有 __riscv_vector / __riscv_zvfh 保护，xtheadvector 目标自动走原始路径。
#ifndef NCNN_INNERPRODUCT_RVV_WIDE
#define NCNN_INNERPRODUCT_RVV_WIDE 1
#endif

#if NCNN_INNERPRODUCT_RVV_WIDE && defined(__riscv_vector) && !defined(__riscv_xtheadvector)
#define NCNN_INNERPRODUCT_RVV_WIDE_ENABLED 1
#else
#define NCNN_INNERPRODUCT_RVV_WIDE_ENABLED 0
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

#if NCNN_INNERPRODUCT_RVV_WIDE_ENABLED
    // [num_output/(4*packn)][num_input][4*packn] 连续排布，供 LMUL=4 宽向量路径使用
    Mat weight_data_tm_wide;
#endif

    // fp16
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_INNERPRODUCT_RISCV_H
