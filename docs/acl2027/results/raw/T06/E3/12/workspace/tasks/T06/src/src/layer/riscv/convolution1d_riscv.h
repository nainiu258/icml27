// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_CONVOLUTION1D_RISCV_H
#define LAYER_CONVOLUTION1D_RISCV_H

#include "convolution1d.h"

// Optional widened (LMUL=4) riscv vector path for the fp32 packed branches.
// Set NCNN_CONV1D_RVV_LMUL4 to 0 (or edit this line) to roll back to the
// original implementation without changing the default build.
// The path is additionally guarded by __riscv_vector, so xtheadvector/scalar
// builds keep exactly the original code.
#ifndef NCNN_CONV1D_RVV_LMUL4
#define NCNN_CONV1D_RVV_LMUL4 1
#endif

namespace ncnn {

class Convolution1D_riscv : public Convolution1D
{
public:
    Convolution1D_riscv();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

protected:
#if NCNN_ZFH
    int create_pipeline_fp16s(const Option& opt);
    int forward_fp16s(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;
    int forward_fp16sa(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;
#endif

public:
    // packn
    Mat weight_data_packed;

#if NCNN_CONV1D_RVV_LMUL4
    // packn * 4, weights of 4 adjacent out-channel groups interleaved per loop step
    // (only used by the optional LMUL=4 path)
    Mat weight_data_packed_w4;
#endif

    // fp16
    Mat weight_data_fp16;
    Mat bias_data_fp16;
};

} // namespace ncnn

#endif // LAYER_CONVOLUTION1D_RISCV_H
