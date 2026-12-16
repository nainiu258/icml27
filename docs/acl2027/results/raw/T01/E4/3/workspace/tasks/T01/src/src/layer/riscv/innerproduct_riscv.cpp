// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "innerproduct_riscv.h"

#include "layer_type.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector
#include "riscv_activation.h"
#include "riscv_usability.h"

#include "cpu.h"

// RVV 1.0 LMUL=4 widening for the fp32 packed innerproduct path.
// xtheadvector builds (__riscv_xtheadvector) always keep the original LMUL=1 code.
// Comment out / undef the following definition to fall back to the original
// implementation without changing the build configuration or compiler flags.
#if __riscv_vector && !defined(__riscv_xtheadvector)
#define NCNN_INNERPRODUCT_RVV_LMUL4 1
#endif

namespace ncnn {

InnerProduct_riscv::InnerProduct_riscv()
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

    flatten = 0;
}

int InnerProduct_riscv::create_pipeline(const Option& opt)
{
    {
        flatten = ncnn::create_layer_cpu(ncnn::LayerType::Flatten);

        ncnn::ParamDict pd;

        flatten->load_param(pd);

        flatten->create_pipeline(opt);
    }

#if NCNN_INT8
    if (opt.use_int8_inference && weight_data.elemsize == (size_t)1u)
    {
        // TODO implement int8
        return 0;
    }
#endif

#if NCNN_ZFH
    if (support_fp16_storage && opt.use_fp16_storage)
    {
        return create_pipeline_fp16s(opt);
    }
#endif

    int out_elempack = 1;

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;

    const int num_input = weight_data_size / num_output;

    if (opt.use_packing_layout)
    {
        out_elempack = num_output % packn == 0 ? packn : 1;
    }

    if (out_elempack == packn)
    {
#if defined(NCNN_INNERPRODUCT_RVV_LMUL4)
        // src = inch-outch
        // dst = pack4-inch-outch/pack4
        // interleave 4 groups of packn output channels per input step so that
        // one contiguous vle32_v_f32m4 feeds the widened accumulator group.
        // The last row is zero padded when num_output is not a multiple of pack4.
        const int pack4 = packn * 4;
        const int num_output_pack4 = num_output / pack4;
        const int num_output_tail = num_output - num_output_pack4 * pack4;
        const int num_rows = num_output_pack4 + (num_output_tail > 0 ? 1 : 0);
        {
            Mat weight_data_r2 = weight_data.reshape(num_input, num_output);

            weight_data_tm.create(num_input, num_rows, (size_t)4u * pack4, pack4);

            for (int q = 0; q < num_rows; q++)
            {
                float* g0 = weight_data_tm.row(q);

                for (int p = 0; p < num_input; p++)
                {
                    for (int j = 0; j < pack4; j++)
                    {
                        const int outch = q * pack4 + j;
                        *g0++ = outch < num_output ? weight_data_r2.row(outch)[p] : 0.f;
                    }
                }
            }
        }
#else
        // src = inch-outch
        // dst = packn-inch-outch/packn
        {
            Mat weight_data_r2 = weight_data.reshape(num_input, num_output);

            weight_data_tm.create(num_input, num_output / packn, (size_t)4u * packn, packn);

            for (int q = 0; q + (packn - 1) < num_output; q += packn)
            {
                float* g0 = weight_data_tm.row(q / packn);

                for (int p = 0; p < num_input; p++)
                {
                    for (int j = 0; j < packn; j++)
                    {
                        *g0++ = weight_data_r2.row(q + j)[p];
                    }
                }
            }
        }
#endif
    }
#endif // __riscv_vector

    if (out_elempack == 1)
    {
        weight_data_tm = weight_data;
    }

    if (opt.lightmode)
        weight_data.release();

    return 0;
}

int InnerProduct_riscv::destroy_pipeline(const Option& opt)
{
    if (flatten)
    {
        flatten->destroy_pipeline(opt);
        delete flatten;
        flatten = 0;
    }

    return 0;
}

int InnerProduct_riscv::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
#if NCNN_INT8
    if (opt.use_int8_inference && int8_scale_term)
    {
        Mat bottom_blob_unpacked = bottom_blob;
        if (bottom_blob.elempack != 1)
        {
            Option opt_pack1 = opt;
            opt_pack1.blob_allocator = opt.workspace_allocator;

            convert_packing(bottom_blob, bottom_blob_unpacked, 1, opt_pack1);
            if (bottom_blob_unpacked.empty())
                return -100;
        }

        Mat bottom_blob_unpacked_fp32 = bottom_blob_unpacked;
        if (bottom_blob_unpacked.elembits() == 16)
        {
            Option opt_pack1 = opt;
            opt_pack1.blob_allocator = opt.workspace_allocator;

            cast_float16_to_float32(bottom_blob_unpacked, bottom_blob_unpacked_fp32, opt_pack1);
            if (bottom_blob_unpacked_fp32.empty())
                return -100;
        }

        Option opt_unpacked = opt;
        opt_unpacked.use_packing_layout = false;
        return InnerProduct::forward_int8(bottom_blob_unpacked_fp32, top_blob, opt_unpacked);
    }
#endif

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
#endif
#if defined(NCNN_INNERPRODUCT_RVV_LMUL4)
    const int pack4 = packn * 4;
#endif

    const int num_input = weight_data_size / num_output;

    if (bottom_blob.dims == 2 && bottom_blob.w == num_input)
    {
        // gemm
        int h = bottom_blob.h;
        size_t elemsize = bottom_blob.elemsize;
        int elempack = bottom_blob.elempack;

        top_blob.create(num_output, h, elemsize, elempack, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        int num_output_elempack = 1;
#if __riscv_vector
        if (opt.use_packing_layout)
        {
            num_output_elempack = num_output % packn == 0 ? packn : 1;
        }
#endif

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int j = 0; j < h; j++)
        {
#if defined(NCNN_INNERPRODUCT_RVV_LMUL4)
            if (num_output_elempack == packn && weight_data_tm.elempack == pack4)
            {
                const int num_output_pack4 = num_output / pack4;
                const int num_output_tail = num_output - num_output_pack4 * pack4;

                if (elempack == packn)
                {
                    // weight_data_tm = pack4-inch-outch/pack4, one output channel
                    // at a time over the packn lanes of the packed input.
                    const size_t vl = __riscv_vsetvl_e32m1(packn);

                    float* outptr = top_blob.row(j);

                    for (int p = 0; p < num_output_pack4 + (num_output_tail > 0 ? 1 : 0); p++)
                    {
                        const int nn = p < num_output_pack4 ? pack4 : num_output_tail;

                        for (int l = 0; l < nn; l++)
                        {
                            const float* kptr = (const float*)weight_data_tm.row(p) + l;
                            const float* m = bottom_blob.row(j);

                            vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                            if (bias_term)
                            {
                                _sum = __riscv_vfmv_v_f_f32m1(bias_data[p * pack4 + l], vl);
                            }

                            int n = num_input;
                            while (n > 0)
                            {
                                vfloat32m1_t _val = __riscv_vle32_v_f32m1(m, vl);
                                _sum = __riscv_vfmacc_vf_f32m1(_sum, *kptr, _val, vl);

                                m += packn;
                                kptr += pack4;
                                n -= 1;
                            }

                            _sum = activation_ps(_sum, activation_type, activation_params, vl);

                            __riscv_vse32_v_f32m1(outptr, _sum, vl);
                            outptr += packn;
                        }
                    }
                }

                if (elempack == 1)
                {
                    // one vfloat32m4_t accumulator covers pack4 output channels;
                    // contiguous vle32_v_f32m4 feeds the whole widened group.
                    const size_t vl = __riscv_vsetvl_e32m4(pack4);

                    float* outptr = top_blob.row(j);

                    for (int p = 0; p < num_output_pack4; p++)
                    {
                        const float* kptr = weight_data_tm.row(p);
                        const float* m = bottom_blob.row(j);

                        vfloat32m4_t _sum = __riscv_vfmv_v_f_f32m4(0.f, vl);

                        if (bias_term)
                        {
                            _sum = __riscv_vle32_v_f32m4((const float*)bias_data + p * pack4, vl);
                        }

                        int n = num_input;
                        while (n > 0)
                        {
                            vfloat32m4_t _w = __riscv_vle32_v_f32m4(kptr, vl);
                            _sum = __riscv_vfmacc_vf_f32m4(_sum, *m, _w, vl);

                            m += 1;
                            kptr += pack4;
                            n -= 1;
                        }

                        _sum = activation_ps(_sum, activation_type, activation_params, vl);

                        __riscv_vse32_v_f32m4(outptr + p * pack4, _sum, vl);
                    }

                    // tail row is zero padded to pack4 lanes
                    if (num_output_tail > 0)
                    {
                        const size_t vl1 = __riscv_vsetvl_e32m1(packn);

                        const float* tailrow = (const float*)weight_data_tm.row(num_output_pack4);

                        for (int q = 0; q < num_output_tail / packn; q++)
                        {
                            const float* kptr = tailrow + q * packn;
                            const float* m = bottom_blob.row(j);

                            vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl1);

                            if (bias_term)
                            {
                                _sum = __riscv_vle32_v_f32m1((const float*)bias_data + num_output_pack4 * pack4 + q * packn, vl1);
                            }

                            int n = num_input;
                            while (n > 0)
                            {
                                vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl1);
                                _sum = __riscv_vfmacc_vf_f32m1(_sum, *m, _w, vl1);

                                m += 1;
                                kptr += pack4;
                                n -= 1;
                            }

                            _sum = activation_ps(_sum, activation_type, activation_params, vl1);

                            __riscv_vse32_v_f32m1(outptr + num_output_pack4 * pack4 + q * packn, _sum, vl1);
                        }
                    }
                }
            }
            else
#endif
            {
#if __riscv_vector
            if (elempack == packn && num_output_elempack == packn)
            {
                const size_t vl = __riscv_vsetvl_e32m1(packn);

                float* outptr = top_blob.row(j);

                for (int p = 0; p < num_output / num_output_elempack; p++)
                {
                    for (int l = 0; l < packn; l++)
                    {
                        const float* kptr = weight_data_tm.row(p) + l;
                        const float* m = bottom_blob.row(j);

                        vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                        if (bias_term)
                        {
                            _sum = __riscv_vfmv_v_f_f32m1(bias_data[p * packn + l], vl);
                        }

                        int n = num_input;
                        while (n > 0)
                        {
                            vfloat32m1_t _val = __riscv_vle32_v_f32m1(m, vl);
                            _sum = __riscv_vfmacc_vf_f32m1(_sum, *kptr, _val, vl);

                            m += packn;
                            kptr += packn;
                            n -= 1;
                        }

                        _sum = activation_ps(_sum, activation_type, activation_params, vl);

                        __riscv_vse32_v_f32m1(outptr, _sum, vl);
                        outptr += packn;
                    }
                }
            }

            if (elempack == 1 && num_output_elempack == packn)
            {
                const size_t vl = __riscv_vsetvl_e32m1(packn);

                float* outptr = top_blob.row(j);

                for (int p = 0; p < num_output / num_output_elempack; p++)
                {
                    const float* kptr = weight_data_tm.row(p);
                    const float* m = bottom_blob.row(j);

                    vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                    if (bias_term)
                    {
                        _sum = __riscv_vle32_v_f32m1((const float*)bias_data + p * packn, vl);
                    }

                    int n = num_input;
                    while (n > 0)
                    {
                        vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                        _sum = __riscv_vfmacc_vf_f32m1(_sum, *m, _w, vl);

                        m += 1;
                        kptr += packn;
                        n -= 1;
                    }

                    _sum = activation_ps(_sum, activation_type, activation_params, vl);

                    __riscv_vse32_v_f32m1(outptr, _sum, vl);
                    outptr += packn;
                }
            }

            if (elempack == packn && num_output_elempack == 1)
            {
                const size_t vl = __riscv_vsetvl_e32m1(packn);

                float* outptr = top_blob.row(j);

                for (int p = 0; p < num_output; p++)
                {
                    const float* kptr = (const float*)weight_data_tm + num_input * p;
                    const float* m = bottom_blob.row(j);

                    vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                    if (bias_term)
                    {
                        _sum = __riscv_vfmv_v_f_f32m1(bias_data[p], vl);
                    }

                    int n = num_input;
                    while (n > 0)
                    {
                        vfloat32m1_t _val = __riscv_vle32_v_f32m1(m, vl);
                        _sum = __riscv_vfmacc_vf_f32m1(_sum, *kptr, _val, vl);

                        m += packn;
                        kptr += 1;
                        n -= 1;
                    }

                    _sum = activation_ps(_sum, activation_type, activation_params, vl);

                    __riscv_vse32_v_f32m1(outptr, _sum, vl);
                    outptr += packn;
                }
            }
#endif // __riscv_vector
            }

            if (elempack == 1 && num_output_elempack == 1)
            {
                float* outptr = top_blob.row(j);

                for (int p = 0; p < num_output; p++)
                {
                    const float* kptr = (const float*)weight_data_tm + num_input * p;
                    const float* m = bottom_blob.row(j);

                    float sum = 0.f;

                    if (bias_term)
                    {
                        sum = bias_data[p];
                    }

                    for (int i = 0; i < num_input; i++)
                    {
                        sum += m[i] * kptr[i];
                    }

                    sum = activation_ss(sum, activation_type, activation_params);

                    outptr[0] = sum;
                    outptr += 1;
                }
            }
        }

        return 0;
    }

    // flatten
    Mat bottom_blob_flattened = bottom_blob;
    if (bottom_blob.dims != 1)
    {
        Option opt_flatten = opt;
        opt_flatten.blob_allocator = opt.workspace_allocator;

        flatten->forward(bottom_blob, bottom_blob_flattened, opt_flatten);
        if (bottom_blob_flattened.empty())
            return -100;
    }

    size_t elemsize = bottom_blob_flattened.elemsize;
    int elempack = bottom_blob_flattened.elempack;

    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout)
    {
        out_elempack = num_output % packn == 0 ? packn : 1;
    }
#endif
    size_t out_elemsize = elemsize / elempack * out_elempack;

    top_blob.create(num_output / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

#if __riscv_vector
#if defined(NCNN_INNERPRODUCT_RVV_LMUL4)
    if (out_elempack == packn && weight_data_tm.elempack == pack4)
    {
        // Widened accumulation: one vfloat32m4_t accumulator (L=4, NR=1)
        // covers pack4 = 4 * packn output channels. The weights were
        // interleaved by pack4 in create_pipeline, so a single contiguous
        // vle32_v_f32m4 feeds the whole group every input step.
        // live-set = _sum(4) + _w(4) + activation temporaries << 32.
        const int num_output_pack4 = num_output / pack4;
        const int num_output_tail = num_output - num_output_pack4 * pack4;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = 0; p < num_output_pack4; p++)
        {
            const size_t vl = __riscv_vsetvl_e32m4(pack4);
            vfloat32m4_t _sum = __riscv_vfmv_v_f_f32m4(0.f, vl);

            if (bias_term)
            {
                _sum = __riscv_vle32_v_f32m4((const float*)bias_data + p * pack4, vl);
            }

            const float* kptr = weight_data_tm.row(p);

            const float* sptr = bottom_blob_flattened;

            int n = num_input;
            while (n > 0)
            {
                vfloat32m4_t _w = __riscv_vle32_v_f32m4(kptr, vl);
                _sum = __riscv_vfmacc_vf_f32m4(_sum, *sptr, _w, vl);

                sptr += 1;
                kptr += pack4;
                n -= 1;
            }

            _sum = activation_ps(_sum, activation_type, activation_params, vl);

            float* outptr = top_blob;
            __riscv_vse32_v_f32m4(outptr + p * pack4, _sum, vl);
        }

        // tail row is a pack4-wide interleaved block, zero padded; handle it
        // with the original m1 accumulator over packn lanes at a time.
        if (num_output_tail > 0)
        {
            const size_t vl1 = __riscv_vsetvl_e32m1(packn);

            const float* tailrow = (const float*)weight_data_tm.row(num_output_pack4);

            for (int q = 0; q < num_output_tail / packn; q++)
            {
                vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl1);

                if (bias_term)
                {
                    _sum = __riscv_vle32_v_f32m1((const float*)bias_data + num_output_pack4 * pack4 + q * packn, vl1);
                }

                const float* kptr = tailrow + q * packn;
                const float* sptr = bottom_blob_flattened;

                int n = num_input;
                while (n > 0)
                {
                    vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl1);
                    _sum = __riscv_vfmacc_vf_f32m1(_sum, *sptr, _w, vl1);

                    sptr += 1;
                    kptr += pack4;
                    n -= 1;
                }

                _sum = activation_ps(_sum, activation_type, activation_params, vl1);

                float* outptr = top_blob;
                __riscv_vse32_v_f32m1(outptr + num_output_pack4 * pack4 + q * packn, _sum, vl1);
            }
        }
    }
    else
#endif
    if (out_elempack == packn)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = 0; p < num_output / out_elempack; p++)
        {
            const size_t vl = __riscv_vsetvl_e32m1(packn);
            vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

            if (bias_term)
            {
                _sum = __riscv_vle32_v_f32m1((const float*)bias_data + p * packn, vl);
            }

            const float* kptr = weight_data_tm.row(p);

            const float* sptr = bottom_blob_flattened;

            int n = num_input;
            while (n > 0)
            {
                vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                _sum = __riscv_vfmacc_vf_f32m1(_sum, *sptr, _w, vl);

                sptr += 1;
                kptr += packn;
                n -= 1;
            }

            _sum = activation_ps(_sum, activation_type, activation_params, vl);

            float* outptr = top_blob;
            __riscv_vse32_v_f32m1(outptr + p * packn, _sum, vl);
        }
    }
#endif // __riscv_vector

    if (out_elempack == 1)
    {
#if __riscv_vector
        int nn_num_output = num_output / packn;
        int remain_num_output_start = nn_num_output * packn;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int pp = 0; pp < nn_num_output; pp++)
        {
            int p = pp * packn;

            const size_t vl = __riscv_vsetvl_e32m1(packn);
            vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

            if (bias_term)
            {
                _sum = __riscv_vle32_v_f32m1((const float*)bias_data + p, vl);
            }

            const float* w = (const float*)weight_data_tm + num_input * p;

            const float* m = bottom_blob_flattened;

            int n = num_input;
            while (n > 0)
            {
                vfloat32m1_t _w = __riscv_vlse32_v_f32m1(w, num_input * sizeof(float), vl);

                _sum = __riscv_vfmacc_vf_f32m1(_sum, *m, _w, vl);

                m += 1;
                w += 1;
                n -= 1;
            }

            _sum = activation_ps(_sum, activation_type, activation_params, vl);

            __riscv_vse32_v_f32m1((float*)top_blob + p, _sum, vl);
        }
#else // __riscv_vector
        int nn_num_output = num_output / 4;
        int remain_num_output_start = nn_num_output * 4;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int pp = 0; pp < nn_num_output; pp++)
        {
            int p = pp * 4;

            float sum0 = 0.f;
            float sum1 = 0.f;
            float sum2 = 0.f;
            float sum3 = 0.f;

            if (bias_term)
            {
                sum0 = bias_data[p];
                sum1 = bias_data[p + 1];
                sum2 = bias_data[p + 2];
                sum3 = bias_data[p + 3];
            }

            const float* w0 = (const float*)weight_data_tm + num_input * p;
            const float* w1 = (const float*)weight_data_tm + num_input * (p + 1);
            const float* w2 = (const float*)weight_data_tm + num_input * (p + 2);
            const float* w3 = (const float*)weight_data_tm + num_input * (p + 3);

            const float* m = bottom_blob_flattened;

            for (int i = 0; i < num_input; i++)
            {
                sum0 += *m * *w0;
                sum1 += *m * *w1;
                sum2 += *m * *w2;
                sum3 += *m * *w3;

                m++;
                w0++;
                w1++;
                w2++;
                w3++;
            }

            sum0 = activation_ss(sum0, activation_type, activation_params);
            sum1 = activation_ss(sum1, activation_type, activation_params);
            sum2 = activation_ss(sum2, activation_type, activation_params);
            sum3 = activation_ss(sum3, activation_type, activation_params);

            top_blob[p] = sum0;
            top_blob[p + 1] = sum1;
            top_blob[p + 2] = sum2;
            top_blob[p + 3] = sum3;
        }
#endif // __riscv_vector

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = remain_num_output_start; p < num_output; p++)
        {
            float sum = 0.f;

            if (bias_term)
                sum = bias_data[p];

            const float* w = (const float*)weight_data_tm + num_input * p;

            const float* m = bottom_blob_flattened;

            for (int i = 0; i < num_input; i++)
            {
                sum += *m * *w;

                m++;
                w++;
            }

            sum = activation_ss(sum, activation_type, activation_params);

            top_blob[p] = sum;
        }
    }

    return 0;
}

} // namespace ncnn
