// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution1d_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "riscv_activation.h"
#include "riscv_usability.h"

#include "cpu.h"
#include "layer_type.h"

// NCNN_CONV1D_RVV_LMUL4 (defined in convolution1d_riscv.h) is the rollback
// switch of the optional widened (LMUL=4) riscv vector path; set it to 0 to
// get exactly the original implementation and class layout.

namespace ncnn {

Convolution1D_riscv::Convolution1D_riscv()
{
#if __riscv_vector
    support_packing = true;
#endif // __riscv_vector
#if NCNN_ZFH
#if __riscv_vector
    support_fp16_storage = cpu_support_riscv_zvfh();
#else
    support_fp16_storage = cpu_support_riscv_zfh();
#endif
#endif
}

int Convolution1D_riscv::create_pipeline(const Option& opt)
{
    if (dynamic_weight)
        return 0;

#if NCNN_ZFH
    if (support_fp16_storage && opt.use_fp16_storage)
    {
        return create_pipeline_fp16s(opt);
    }
#endif

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#endif

    const int num_input = weight_data_size / kernel_w / num_output;

    int elempack = 1;
    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout)
    {
        elempack = num_input % packn == 0 ? packn : 1;
        out_elempack = num_output % packn == 0 ? packn : 1;
    }
#endif

    // src = kw-inch-outch
    // dst = pb-pa-kw-inch/pa-outch/pb
    {
        Mat weight_data_r2 = weight_data.reshape(kernel_w, num_input, num_output);

        weight_data_packed.create(kernel_w, num_input / elempack, num_output / out_elempack, (size_t)4u * elempack * out_elempack, elempack * out_elempack);

        for (int q = 0; q + (out_elempack - 1) < num_output; q += out_elempack)
        {
            float* g00 = weight_data_packed.channel(q / out_elempack);

            for (int p = 0; p + (elempack - 1) < num_input; p += elempack)
            {
                for (int k = 0; k < kernel_w; k++)
                {
                    for (int i = 0; i < elempack; i++)
                    {
                        for (int j = 0; j < out_elempack; j++)
                        {
                            const float* k00 = weight_data_r2.channel(q + j).row(p + i);

                            g00[0] = k00[k];

                            g00++;
                        }
                    }
                }
            }
        }
    }

#if __riscv_vector && NCNN_CONV1D_RVV_LMUL4
    // Interleave the weight blocks of 4 adjacent out-channel groups into one
    // contiguous block per loop step, so a single vle32_v_f32m4 feeds the
    // widened accumulator group. This preprocessing is done once here and is
    // amortized over the hot loop.
    // channel(g) = [for t = 0 .. T-1: for m = 0 .. 3: block(channel(4g+m), t)]
    if (out_elempack == packn && (elempack == packn || elempack == 1))
    {
        const int outh = num_output / out_elempack;
        if (outh % 4 == 0)
        {
            const int T = kernel_w * num_input;
            weight_data_packed_w4.create(4 * packn, T, outh / 4, (size_t)4u, 1);

            for (int g = 0; g < outh / 4; g++)
            {
                const float* src[4];
                for (int m = 0; m < 4; m++)
                {
                    src[m] = (const float*)weight_data_packed.channel(4 * g + m);
                }

                float* dst = weight_data_packed_w4.channel(g);

                for (int t = 0; t < T; t++)
                {
                    for (int m = 0; m < 4; m++)
                    {
                        for (int j = 0; j < packn; j++)
                        {
                            dst[j] = src[m][t * packn + j];
                        }
                        dst += packn;
                    }
                }
            }
        }
    }
#endif // __riscv_vector && NCNN_CONV1D_RVV_LMUL4

    if (opt.lightmode)
        weight_data.release();

    return 0;
}

int Convolution1D_riscv::destroy_pipeline(const Option& /*opt*/)
{
    return 0;
}

int Convolution1D_riscv::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
#if NCNN_ZFH
    int elembits = bottom_blob.elembits();

    if (opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_fp16sa(bottom_blob, top_blob, opt);
        else
            return forward_fp16s(bottom_blob, top_blob, opt);
    }
#endif

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
#endif
#if __riscv_vector && NCNN_CONV1D_RVV_LMUL4
    // 4 * packn == vlenb, the maximum vl of e32m4 (L=4, one accumulator group)
    const size_t vl4 = __riscv_vsetvl_e32m4(4 * packn);
#endif

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;

    Mat bottom_blob_bordered;
    make_padding(bottom_blob, bottom_blob_bordered, opt);
    if (bottom_blob_bordered.empty())
        return -100;

    w = bottom_blob_bordered.w;
    h = bottom_blob_bordered.h;

    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout)
    {
        out_elempack = num_output % packn == 0 ? packn : 1;
    }
#endif
    size_t out_elemsize = elemsize / elempack * out_elempack;

    const int outw = (w - kernel_extent_w) / stride_w + 1;
    const int outh = num_output / out_elempack;

    top_blob.create(outw, outh, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

#if __riscv_vector
    if (elempack == packn && out_elempack == packn)
    {
#if NCNN_CONV1D_RVV_LMUL4
        // Four independent narrow accumulator groups (4 adjacent out-channel
        // groups) merged into one wide group: L=4, NR=1, plus one m4 operand
        // (L*NR + R_op = 4 + 4 = 8 <= 32). No widening conversion chain, and
        // the interleaved weights make the operand a single contiguous load.
        if (outh % 4 == 0 && weight_data_packed_w4.c == outh / 4)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int g = 0; g < outh / 4; g++)
            {
                float* outptr0 = top_blob.row(4 * g + 0);
                float* outptr1 = top_blob.row(4 * g + 1);
                float* outptr2 = top_blob.row(4 * g + 2);
                float* outptr3 = top_blob.row(4 * g + 3);

                for (int j = 0; j < outw; j++)
                {
                    vfloat32m4_t _sum = __riscv_vfmv_v_f_f32m4(0.f, vl4);

                    if (bias_term)
                    {
                        _sum = __riscv_vle32_v_f32m4((const float*)bias_data + 4 * g * packn, vl4);
                    }

                    const float* kptr = weight_data_packed_w4.channel(g);

                    for (int q = 0; q < h; q++)
                    {
                        const float* sptr = bottom_blob_bordered.row(q) + j * stride_w * packn;

                        for (int k = 0; k < kernel_w; k++)
                        {
                            const float* slptr = sptr + k * dilation_w * packn;

                            for (int l = 0; l < packn; l++)
                            {
                                float val = *slptr++;
                                vfloat32m4_t _w = __riscv_vle32_v_f32m4(kptr, vl4);
                                _sum = __riscv_vfmacc_vf_f32m4(_sum, val, _w, vl4);

                                kptr += 4 * packn;
                            }
                        }
                    }

                    _sum = activation_ps(_sum, activation_type, activation_params, vl4);

                    __riscv_vse32_v_f32m1(outptr0, __riscv_vget_v_f32m4_f32m1(_sum, 0), vl);
                    __riscv_vse32_v_f32m1(outptr1, __riscv_vget_v_f32m4_f32m1(_sum, 1), vl);
                    __riscv_vse32_v_f32m1(outptr2, __riscv_vget_v_f32m4_f32m1(_sum, 2), vl);
                    __riscv_vse32_v_f32m1(outptr3, __riscv_vget_v_f32m4_f32m1(_sum, 3), vl);
                    outptr0 += packn;
                    outptr1 += packn;
                    outptr2 += packn;
                    outptr3 += packn;
                }
            }
        }
        else
#endif
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < outh; p++)
            {
                float* outptr = top_blob.row(p);

                for (int j = 0; j < outw; j++)
                {
                    vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                    if (bias_term)
                    {
                        _sum = __riscv_vle32_v_f32m1((const float*)bias_data + p * packn, vl);
                    }

                    const float* kptr = weight_data_packed.channel(p);

                    for (int q = 0; q < h; q++)
                    {
                        const float* sptr = bottom_blob_bordered.row(q) + j * stride_w * packn;

                        for (int k = 0; k < kernel_w; k++)
                        {
                            const float* slptr = sptr + k * dilation_w * packn;

                            for (int l = 0; l < packn; l++)
                            {
                                float val = *slptr++;
                                vfloat32m1_t _w0 = __riscv_vle32_v_f32m1(kptr, vl);
                                _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w0, vl);

                                kptr += packn;
                            }
                        }
                    }

                    _sum = activation_ps(_sum, activation_type, activation_params, vl);

                    __riscv_vse32_v_f32m1(outptr, _sum, vl);
                    outptr += packn;
                }
            }
        }
    }

    if (elempack == 1 && out_elempack == packn)
    {
#if NCNN_CONV1D_RVV_LMUL4
        // Same wide-group path for the unpacked-input / packed-output branch.
        if (outh % 4 == 0 && weight_data_packed_w4.c == outh / 4)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int g = 0; g < outh / 4; g++)
            {
                float* outptr0 = top_blob.row(4 * g + 0);
                float* outptr1 = top_blob.row(4 * g + 1);
                float* outptr2 = top_blob.row(4 * g + 2);
                float* outptr3 = top_blob.row(4 * g + 3);

                for (int j = 0; j < outw; j++)
                {
                    vfloat32m4_t _sum = __riscv_vfmv_v_f_f32m4(0.f, vl4);

                    if (bias_term)
                    {
                        _sum = __riscv_vle32_v_f32m4((const float*)bias_data + 4 * g * packn, vl4);
                    }

                    const float* kptr = weight_data_packed_w4.channel(g);

                    for (int q = 0; q < h; q++)
                    {
                        const float* sptr = bottom_blob_bordered.row(q) + j * stride_w;

                        for (int k = 0; k < kernel_w; k++)
                        {
                            float val = sptr[0];
                            vfloat32m4_t _w = __riscv_vle32_v_f32m4(kptr, vl4);
                            _sum = __riscv_vfmacc_vf_f32m4(_sum, val, _w, vl4);

                            sptr += dilation_w;
                            kptr += 4 * packn;
                        }
                    }

                    _sum = activation_ps(_sum, activation_type, activation_params, vl4);

                    __riscv_vse32_v_f32m1(outptr0, __riscv_vget_v_f32m4_f32m1(_sum, 0), vl);
                    __riscv_vse32_v_f32m1(outptr1, __riscv_vget_v_f32m4_f32m1(_sum, 1), vl);
                    __riscv_vse32_v_f32m1(outptr2, __riscv_vget_v_f32m4_f32m1(_sum, 2), vl);
                    __riscv_vse32_v_f32m1(outptr3, __riscv_vget_v_f32m4_f32m1(_sum, 3), vl);
                    outptr0 += packn;
                    outptr1 += packn;
                    outptr2 += packn;
                    outptr3 += packn;
                }
            }
        }
        else
#endif
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < outh; p++)
            {
                float* outptr = top_blob.row(p);

                for (int j = 0; j < outw; j++)
                {
                    vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                    if (bias_term)
                    {
                        _sum = __riscv_vle32_v_f32m1((const float*)bias_data + p * packn, vl);
                    }

                    const float* kptr = weight_data_packed.channel(p);

                    for (int q = 0; q < h; q++)
                    {
                        const float* sptr = bottom_blob_bordered.row(q) + j * stride_w;

                        for (int k = 0; k < kernel_w; k++)
                        {
                            float val = sptr[0];
                            vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                            _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);

                            sptr += dilation_w;
                            kptr += packn;
                        }
                    }

                    _sum = activation_ps(_sum, activation_type, activation_params, vl);

                    __riscv_vse32_v_f32m1(outptr, _sum, vl);
                    outptr += packn;
                }
            }
        }
    }

    if (elempack == packn && out_elempack == 1)
    {
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < outh; p++)
            {
                float* outptr = top_blob.row(p);

                for (int j = 0; j < outw; j++)
                {
                    float sum = 0.f;

                    if (bias_term)
                    {
                        sum = bias_data[p];
                    }

                    vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                    const float* kptr = weight_data_packed.channel(p);

                    for (int q = 0; q < h; q++)
                    {
                        const float* sptr = bottom_blob_bordered.row(q) + j * stride_w * packn;

                        for (int k = 0; k < kernel_w; k++)
                        {
                            vfloat32m1_t _val = __riscv_vle32_v_f32m1(sptr, vl);
                            vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                            _sum = __riscv_vfmacc_vv_f32m1(_sum, _val, _w, vl);

                            sptr += dilation_w * packn;
                            kptr += packn;
                        }
                    }

                    sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(_sum, __riscv_vfmv_s_f_f32m1(sum, vl), vl));

                    sum = activation_ss(sum, activation_type, activation_params);

                    outptr[j] = sum;
                }
            }
        }
    }
#endif // __riscv_vector

    if (elempack == 1 && out_elempack == 1)
    {
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < outh; p++)
            {
                float* outptr = top_blob.row(p);

                for (int j = 0; j < outw; j++)
                {
                    float sum = 0.f;

                    if (bias_term)
                    {
                        sum = bias_data[p];
                    }

                    const float* kptr = weight_data_packed.channel(p);

                    for (int q = 0; q < h; q++)
                    {
                        const float* sptr = bottom_blob_bordered.row(q) + j * stride_w;

                        for (int k = 0; k < kernel_w; k++)
                        {
                            float val = sptr[0];
                            float wt = kptr[0];
                            sum += val * wt;

                            sptr += dilation_w;
                            kptr += 1;
                        }
                    }

                    sum = activation_ss(sum, activation_type, activation_params);

                    outptr[j] = sum;
                }
            }
        }
    }

    return 0;
}

int Convolution1D_riscv::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& bottom_blob = bottom_blobs[0];
    const Mat& _weight_data = bottom_blobs[1];
    Mat& top_blob = top_blobs[0];

    const int _kernel_w = _weight_data.w;
    const int _num_output = _weight_data.c * _weight_data.elempack;

    Mat weight_data_flattened;
    flatten(_weight_data, weight_data_flattened, opt);
    if (weight_data_flattened.empty())
        return -100;

#if NCNN_ZFH
    if (opt.use_fp16_storage && support_fp16_storage && weight_data_flattened.elembits() == 16)
    {
        Mat weight_data_flattened_fp32;
        cast_float16_to_float32(weight_data_flattened, weight_data_flattened_fp32, opt);
        weight_data_flattened = weight_data_flattened_fp32;
    }
#endif // NCNN_ZFH

    // weight_data_flattened as pack1
    weight_data_flattened.w *= weight_data_flattened.elempack;
    weight_data_flattened.elemsize /= weight_data_flattened.elempack;
    weight_data_flattened.elempack = 1;

    Mat bias_data_flattened;
    if (bias_term)
    {
        const Mat& _bias_data = bottom_blobs[2];
        flatten(_bias_data, bias_data_flattened, opt);
        if (bias_data_flattened.empty())
            return -100;

#if NCNN_ZFH
        if (opt.use_fp16_storage && support_fp16_storage && bias_data_flattened.elembits() == 16)
        {
            Mat bias_data_flattened_fp32;
            cast_float16_to_float32(bias_data_flattened, bias_data_flattened_fp32, opt);
            bias_data_flattened = bias_data_flattened_fp32;
        }
#endif // NCNN_ZFH

        // bias_data_flattened as pack1
        bias_data_flattened.w *= bias_data_flattened.elempack;
        bias_data_flattened.elemsize /= bias_data_flattened.elempack;
        bias_data_flattened.elempack = 1;
    }

    ncnn::Layer* op = ncnn::create_layer_cpu(ncnn::LayerType::Convolution1D);

    ncnn::ParamDict pd;
    pd.set(0, _num_output);
    pd.set(1, _kernel_w);
    pd.set(2, dilation_w);
    pd.set(3, stride_w);
    pd.set(4, pad_left);
    pd.set(15, pad_right);
    pd.set(18, pad_value);
    pd.set(5, bias_term);
    pd.set(6, weight_data_flattened.w);
    pd.set(9, activation_type);
    pd.set(10, activation_params);

    op->load_param(pd);

    ncnn::Mat weights[2];
    weights[0] = weight_data_flattened;
    weights[1] = bias_data_flattened;

    op->load_model(ncnn::ModelBinFromMatArray(weights));

    op->create_pipeline(opt);

    op->forward(bottom_blob, top_blob, opt);

    op->destroy_pipeline(opt);

    delete op;

    return 0;
}

} // namespace ncnn
