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

// register-aware codegen for the packed 1d convolution
// baseline: 1 vfloat32m1_t accumulator, 1 weight load + 1 fma per k step
// ra: NR accumulators of LMUL L, weights interleaved per k step as
//     [q][k][i][g0 packn]..[g(G-1) packn] with G = L*NR
// budget: L*NR accumulator vregs + up to L*NR weight vregs <= 32
#ifndef NCNN_RVV_CONV1D_LMUL
#define NCNN_RVV_CONV1D_LMUL 4
#endif
#ifndef NCNN_RVV_CONV1D_NR
#if NCNN_RVV_CONV1D_LMUL == 2
#define NCNN_RVV_CONV1D_NR 8
#elif NCNN_RVV_CONV1D_LMUL == 4
#define NCNN_RVV_CONV1D_NR 4
#else
#define NCNN_RVV_CONV1D_NR 1
#endif
#endif
#if __riscv_vector && !defined(__riscv_xtheadvector) && (NCNN_RVV_CONV1D_LMUL == 2 || NCNN_RVV_CONV1D_LMUL == 4)
#define NCNN_RVV_CONV1D_RA 1
#else
#define NCNN_RVV_CONV1D_RA 0
#endif

#if NCNN_RVV_CONV1D_RA
#if NCNN_RVV_CONV1D_NR == 1
#define NCNN_C1_ACC(F) F(_s0, 0)
#elif NCNN_RVV_CONV1D_NR == 2
#define NCNN_C1_ACC(F) F(_s0, 0) F(_s1, 1)
#elif NCNN_RVV_CONV1D_NR == 3
#define NCNN_C1_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2)
#elif NCNN_RVV_CONV1D_NR == 4
#define NCNN_C1_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3)
#else
#define NCNN_C1_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7)
#endif
#if NCNN_RVV_CONV1D_LMUL == 2
#define NCNN_C1_T       vfloat32m2_t
#define NCNN_C1_VSETVL(n) __riscv_vsetvl_e32m2(n)
#define NCNN_C1_VLE(p, v) __riscv_vle32_v_f32m2(p, v)
#define NCNN_C1_FMACC(s, a, w, v) __riscv_vfmacc_vf_f32m2(s, a, w, v)
#define NCNN_C1_ZERO(v)   __riscv_vfmv_v_f_f32m2(0.f, v)
#define NCNN_C1_GET(s, i) __riscv_vget_v_f32m2_f32m1(s, i)
#else
#define NCNN_C1_T       vfloat32m4_t
#define NCNN_C1_VSETVL(n) __riscv_vsetvl_e32m4(n)
#define NCNN_C1_VLE(p, v) __riscv_vle32_v_f32m4(p, v)
#define NCNN_C1_FMACC(s, a, w, v) __riscv_vfmacc_vf_f32m4(s, a, w, v)
#define NCNN_C1_ZERO(v)   __riscv_vfmv_v_f_f32m4(0.f, v)
#define NCNN_C1_GET(s, i) __riscv_vget_v_f32m4_f32m1(s, i)
#endif
#endif // NCNN_RVV_CONV1D_RA

#if NCNN_RVV_CONV1D_RA
#define NCNN_C1_CH(p) ((p) + (num_output / packn + NCNN_RVV_CONV1D_LMUL * NCNN_RVV_CONV1D_NR - 1) / (NCNN_RVV_CONV1D_LMUL * NCNN_RVV_CONV1D_NR))
#else
#define NCNN_C1_CH(p) (p)
#endif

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
#if NCNN_RVV_CONV1D_RA
    {
        const int L = NCNN_RVV_CONV1D_LMUL;
        const int G = L * NCNN_RVV_CONV1D_NR;
        const int num_group = num_output / packn;
        const int num_block = (num_group + G - 1) / G;
        const int h_groups = num_input / elempack;
        const int row_step = kernel_w * elempack * G * packn;
        const int base_ch = num_block;

        // first num_block channels: interleaved [q][k][i][g packn]
        // following channels: baseline layout for unpacked output paths
        weight_data_packed.create(row_step, h_groups, num_block + num_output, (size_t)4u, 1);

        Mat weight_data_r2 = weight_data.reshape(kernel_w, num_input, num_output);

        for (int b = 0; b < num_block; b++)
        {
            float* gbase = weight_data_packed.channel(b);
            for (int q = 0; q < h_groups; q++)
            {
                float* g00 = gbase + (size_t)q * row_step;
                for (int k = 0; k < kernel_w; k++)
                {
                    for (int i = 0; i < elempack; i++)
                    {
                        for (int g = 0; g < G; g++)
                        {
                            const int out_base = b * G * packn + g * packn;
                            for (int j = 0; j < packn; j++)
                            {
                                const int out_ch = out_base + j;
                                g00[((k * elempack + i) * G + g) * packn + j] =
                                    out_ch < num_output ? weight_data_r2.channel(out_ch).row(q * elempack + i)[k] : 0.f;
                            }
                        }
                    }
                }
            }
        }

        // baseline channels for out_elempack == 1 paths
        for (int q = 0; q + (out_elempack - 1) < num_output; q += out_elempack)
        {
            float* g00 = weight_data_packed.channel(base_ch + q / out_elempack);
            for (int p = 0; p < h_groups; p++)
            {
                for (int k = 0; k < kernel_w; k++)
                {
                    for (int i = 0; i < elempack; i++)
                    {
                        for (int j = 0; j < out_elempack; j++)
                        {
                            g00[0] = weight_data_r2.channel(q + j).row(p * elempack + i)[k];
                            g00++;
                        }
                    }
                }
            }
        }
    }
#else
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
#endif // NCNN_RVV_CONV1D_RA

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

#if NCNN_RVV_CONV1D_RA
    // unpacked-input (elempack == 1) regresses on K230; below G output groups
    // most interleaved groups would be zero padding, keep baseline path there too
    if (out_elempack == packn && elempack == packn && num_output / packn >= NCNN_RVV_CONV1D_LMUL * NCNN_RVV_CONV1D_NR)
    {
        const int L = NCNN_RVV_CONV1D_LMUL;
        const int G = L * NCNN_RVV_CONV1D_NR;
        const int W = L * packn;
        const size_t vlW = NCNN_C1_VSETVL(W);
        const int num_group = num_output / packn;
        const int num_block = (num_group + G - 1) / G;
        const int row_step = kernel_w * elempack * G * packn;

#define NCNN_C1_BIAS(v, a) NCNN_C1_T _b##a = NCNN_C1_VLE(biasbuf.data() + (a) * W, vlW);
#define NCNN_C1_INIT(v, a) NCNN_C1_T v = bias_term ? _b##a : NCNN_C1_ZERO(vlW);
#define NCNN_C1_FMA(v, a)  v = NCNN_C1_FMACC(v, val, NCNN_C1_VLE(kptr + (a) * W, vlW), vlW);
#define NCNN_C1_STORE1(v, a, t)                                                                            \
        do {                                                                                               \
            const int gg = b * G + (a) * L + (t);                                                          \
            if (gg < num_group)                                                                             \
                __riscv_vse32_v_f32m1(top_blob.row(gg) + (size_t)j * packn, NCNN_C1_GET(v, (t)), vl);     \
        } while (0);
#if NCNN_RVV_CONV1D_LMUL == 2
#define NCNN_C1_STORE(v, a) NCNN_C1_STORE1(v, a, 0) NCNN_C1_STORE1(v, a, 1)
#else
#define NCNN_C1_STORE(v, a) NCNN_C1_STORE1(v, a, 0) NCNN_C1_STORE1(v, a, 1) NCNN_C1_STORE1(v, a, 2) NCNN_C1_STORE1(v, a, 3)
#endif
#define NCNN_C1_EPI(v, a)                                                          \
        do {                                                                        \
            NCNN_C1_T _act = activation_ps(v, activation_type, activation_params, vlW); \
            NCNN_C1_STORE(_act, a)                                                  \
        } while (0);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int b = 0; b < num_block; b++)
        {
            const int q0 = b * G * packn;
            std::vector<float> biasbuf(G * packn);
            for (int g = 0; g < G * packn; g++)
            {
                const int oc = q0 + g;
                biasbuf[g] = (bias_term && oc < num_output) ? ((const float*)bias_data)[oc] : 0.f;
            }
            NCNN_C1_ACC(NCNN_C1_BIAS);

            const float* wbase = weight_data_packed.channel(b);

            for (int j = 0; j < outw; j++)
            {
                NCNN_C1_ACC(NCNN_C1_INIT);

                for (int q = 0; q < h; q++)
                {
                    const float* kptr = wbase + (size_t)q * row_step;
                    const float* sptr = bottom_blob_bordered.row(q) + (size_t)j * stride_w * elempack;

                    for (int k = 0; k < kernel_w; k++)
                    {
                        for (int i = 0; i < elempack; i++)
                        {
                            float val = sptr[(size_t)k * dilation_w * elempack + i];
                            NCNN_C1_ACC(NCNN_C1_FMA);
                            kptr += G * packn;
                        }
                    }
                }

                NCNN_C1_ACC(NCNN_C1_EPI);
            }
        }

#undef NCNN_C1_BIAS
#undef NCNN_C1_INIT
#undef NCNN_C1_FMA
#undef NCNN_C1_STORE1
#undef NCNN_C1_STORE
#undef NCNN_C1_EPI
        return 0;
    }
#endif // NCNN_RVV_CONV1D_RA

#if __riscv_vector
    if (elempack == packn && out_elempack == packn)
    {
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

                    const float* kptr = weight_data_packed.channel(NCNN_C1_CH(p));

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

                    const float* kptr = weight_data_packed.channel(NCNN_C1_CH(p));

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

                    const float* kptr = weight_data_packed.channel(NCNN_C1_CH(p));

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

                    const float* kptr = weight_data_packed.channel(NCNN_C1_CH(p));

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
