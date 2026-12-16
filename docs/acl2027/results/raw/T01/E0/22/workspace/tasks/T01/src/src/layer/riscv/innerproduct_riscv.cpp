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

// The alternative vector loops below are enabled by default. Defining
// NCNN_RISCV_INNERPRODUCT_NOOPT restores the original implementation
// bit-for-bit without changing the default build options. All of them stay
// inside the existing __riscv_vector / NCNN_ZFH protections.
//
// The alternative loops evaluate several packed output groups together so
// that multiple independent vfmacc chains are available to an in-order
// vector core, instead of one long dependency chain of num_input FMAs.
// Every output lane still sees exactly the same sequence of multiply-adds
// as the original loop, hence the numerical behaviour is unchanged.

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

#if !defined(NCNN_RISCV_INNERPRODUCT_NOOPT)
            // four packed output groups at a time, four independent accumulators
            if (elempack == 1 && num_output_elempack == packn)
            {
                const size_t vl = __riscv_vsetvl_e32m1(packn);

                float* outptr = top_blob.row(j);
                const float* m = bottom_blob.row(j);

                const int num_output_packed = num_output / num_output_elempack;

                int p = 0;
                for (; p + 3 < num_output_packed; p += 4)
                {
                    vfloat32m1_t _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    vfloat32m1_t _sum1 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    vfloat32m1_t _sum2 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    vfloat32m1_t _sum3 = __riscv_vfmv_v_f_f32m1(0.f, vl);

                    if (bias_term)
                    {
                        const float* bias = (const float*)bias_data;
                        _sum0 = __riscv_vle32_v_f32m1(bias + (p + 0) * packn, vl);
                        _sum1 = __riscv_vle32_v_f32m1(bias + (p + 1) * packn, vl);
                        _sum2 = __riscv_vle32_v_f32m1(bias + (p + 2) * packn, vl);
                        _sum3 = __riscv_vle32_v_f32m1(bias + (p + 3) * packn, vl);
                    }

                    const float* k0 = weight_data_tm.row(p + 0);
                    const float* k1 = weight_data_tm.row(p + 1);
                    const float* k2 = weight_data_tm.row(p + 2);
                    const float* k3 = weight_data_tm.row(p + 3);

                    const float* mm = m;

                    int n = num_input;
                    while (n > 0)
                    {
                        vfloat32m1_t _w0 = __riscv_vle32_v_f32m1(k0, vl);
                        vfloat32m1_t _w1 = __riscv_vle32_v_f32m1(k1, vl);
                        vfloat32m1_t _w2 = __riscv_vle32_v_f32m1(k2, vl);
                        vfloat32m1_t _w3 = __riscv_vle32_v_f32m1(k3, vl);

                        const float v = *mm;

                        _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, v, _w0, vl);
                        _sum1 = __riscv_vfmacc_vf_f32m1(_sum1, v, _w1, vl);
                        _sum2 = __riscv_vfmacc_vf_f32m1(_sum2, v, _w2, vl);
                        _sum3 = __riscv_vfmacc_vf_f32m1(_sum3, v, _w3, vl);

                        mm += 1;
                        k0 += packn;
                        k1 += packn;
                        k2 += packn;
                        k3 += packn;
                        n -= 1;
                    }

                    _sum0 = activation_ps(_sum0, activation_type, activation_params, vl);
                    _sum1 = activation_ps(_sum1, activation_type, activation_params, vl);
                    _sum2 = activation_ps(_sum2, activation_type, activation_params, vl);
                    _sum3 = activation_ps(_sum3, activation_type, activation_params, vl);

                    __riscv_vse32_v_f32m1(outptr + (p + 0) * packn, _sum0, vl);
                    __riscv_vse32_v_f32m1(outptr + (p + 1) * packn, _sum1, vl);
                    __riscv_vse32_v_f32m1(outptr + (p + 2) * packn, _sum2, vl);
                    __riscv_vse32_v_f32m1(outptr + (p + 3) * packn, _sum3, vl);
                }

                for (; p < num_output_packed; p++)
                {
                    const float* kptr = weight_data_tm.row(p);
                    const float* mm = m;

                    vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                    if (bias_term)
                    {
                        _sum = __riscv_vle32_v_f32m1((const float*)bias_data + p * packn, vl);
                    }

                    int n = num_input;
                    while (n > 0)
                    {
                        vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                        _sum = __riscv_vfmacc_vf_f32m1(_sum, *mm, _w, vl);

                        mm += 1;
                        kptr += packn;
                        n -= 1;
                    }

                    _sum = activation_ps(_sum, activation_type, activation_params, vl);

                    __riscv_vse32_v_f32m1(outptr + p * packn, _sum, vl);
                }
            }
            else
#endif // !defined(NCNN_RISCV_INNERPRODUCT_NOOPT)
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
#if !defined(NCNN_RISCV_INNERPRODUCT_NOOPT)
    // Four packed output groups are evaluated in one pass. The four vfmacc
    // chains are independent, while each output lane keeps the original
    // accumulation order over num_input.
    if (out_elempack == packn)
    {
        const int num_output_packed = num_output / out_elempack;
        const int nn_num_output_packed = num_output_packed / 4;
        const int remain_num_output_packed_start = nn_num_output_packed * 4;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int pp = 0; pp < nn_num_output_packed; pp++)
        {
            const int p = pp * 4;

            const size_t vl = __riscv_vsetvl_e32m1(packn);
            vfloat32m1_t _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
            vfloat32m1_t _sum1 = __riscv_vfmv_v_f_f32m1(0.f, vl);
            vfloat32m1_t _sum2 = __riscv_vfmv_v_f_f32m1(0.f, vl);
            vfloat32m1_t _sum3 = __riscv_vfmv_v_f_f32m1(0.f, vl);

            if (bias_term)
            {
                const float* bias = (const float*)bias_data;
                _sum0 = __riscv_vle32_v_f32m1(bias + (p + 0) * packn, vl);
                _sum1 = __riscv_vle32_v_f32m1(bias + (p + 1) * packn, vl);
                _sum2 = __riscv_vle32_v_f32m1(bias + (p + 2) * packn, vl);
                _sum3 = __riscv_vle32_v_f32m1(bias + (p + 3) * packn, vl);
            }

            const float* k0 = weight_data_tm.row(p + 0);
            const float* k1 = weight_data_tm.row(p + 1);
            const float* k2 = weight_data_tm.row(p + 2);
            const float* k3 = weight_data_tm.row(p + 3);

            const float* sptr = bottom_blob_flattened;

            int n = num_input;
            while (n > 0)
            {
                vfloat32m1_t _w0 = __riscv_vle32_v_f32m1(k0, vl);
                vfloat32m1_t _w1 = __riscv_vle32_v_f32m1(k1, vl);
                vfloat32m1_t _w2 = __riscv_vle32_v_f32m1(k2, vl);
                vfloat32m1_t _w3 = __riscv_vle32_v_f32m1(k3, vl);

                const float v = *sptr;

                _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, v, _w0, vl);
                _sum1 = __riscv_vfmacc_vf_f32m1(_sum1, v, _w1, vl);
                _sum2 = __riscv_vfmacc_vf_f32m1(_sum2, v, _w2, vl);
                _sum3 = __riscv_vfmacc_vf_f32m1(_sum3, v, _w3, vl);

                sptr += 1;
                k0 += packn;
                k1 += packn;
                k2 += packn;
                k3 += packn;
                n -= 1;
            }

            _sum0 = activation_ps(_sum0, activation_type, activation_params, vl);
            _sum1 = activation_ps(_sum1, activation_type, activation_params, vl);
            _sum2 = activation_ps(_sum2, activation_type, activation_params, vl);
            _sum3 = activation_ps(_sum3, activation_type, activation_params, vl);

            float* outptr = top_blob;
            __riscv_vse32_v_f32m1(outptr + (p + 0) * packn, _sum0, vl);
            __riscv_vse32_v_f32m1(outptr + (p + 1) * packn, _sum1, vl);
            __riscv_vse32_v_f32m1(outptr + (p + 2) * packn, _sum2, vl);
            __riscv_vse32_v_f32m1(outptr + (p + 3) * packn, _sum3, vl);
        }

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = remain_num_output_packed_start; p < num_output_packed; p++)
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

        return 0;
    }
#endif // !defined(NCNN_RISCV_INNERPRODUCT_NOOPT)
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

#if __riscv_vector
#if !defined(NCNN_RISCV_INNERPRODUCT_NOOPT)
    // Unpacked output layout: four groups of packn outputs at a time.
    if (out_elempack == 1)
    {
        int nn_num_output = num_output / packn;
        int remain_num_output_start = nn_num_output * packn;
        int nn_pp = nn_num_output / 4;
        int remain_pp_start = nn_pp * 4;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int pp = 0; pp < nn_pp; pp++)
        {
            const int pbase = pp * 4 * packn;

            const size_t vl = __riscv_vsetvl_e32m1(packn);
            vfloat32m1_t _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
            vfloat32m1_t _sum1 = __riscv_vfmv_v_f_f32m1(0.f, vl);
            vfloat32m1_t _sum2 = __riscv_vfmv_v_f_f32m1(0.f, vl);
            vfloat32m1_t _sum3 = __riscv_vfmv_v_f_f32m1(0.f, vl);

            if (bias_term)
            {
                _sum0 = __riscv_vle32_v_f32m1((const float*)bias_data + pbase + 0 * packn, vl);
                _sum1 = __riscv_vle32_v_f32m1((const float*)bias_data + pbase + 1 * packn, vl);
                _sum2 = __riscv_vle32_v_f32m1((const float*)bias_data + pbase + 2 * packn, vl);
                _sum3 = __riscv_vle32_v_f32m1((const float*)bias_data + pbase + 3 * packn, vl);
            }

            const float* w0 = (const float*)weight_data_tm + num_input * (pbase + 0 * packn);
            const float* w1 = (const float*)weight_data_tm + num_input * (pbase + 1 * packn);
            const float* w2 = (const float*)weight_data_tm + num_input * (pbase + 2 * packn);
            const float* w3 = (const float*)weight_data_tm + num_input * (pbase + 3 * packn);

            const float* m = bottom_blob_flattened;

            int n = num_input;
            while (n > 0)
            {
                vfloat32m1_t _w0 = __riscv_vlse32_v_f32m1(w0, num_input * sizeof(float), vl);
                vfloat32m1_t _w1 = __riscv_vlse32_v_f32m1(w1, num_input * sizeof(float), vl);
                vfloat32m1_t _w2 = __riscv_vlse32_v_f32m1(w2, num_input * sizeof(float), vl);
                vfloat32m1_t _w3 = __riscv_vlse32_v_f32m1(w3, num_input * sizeof(float), vl);

                const float v = *m;

                _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, v, _w0, vl);
                _sum1 = __riscv_vfmacc_vf_f32m1(_sum1, v, _w1, vl);
                _sum2 = __riscv_vfmacc_vf_f32m1(_sum2, v, _w2, vl);
                _sum3 = __riscv_vfmacc_vf_f32m1(_sum3, v, _w3, vl);

                m += 1;
                w0 += 1;
                w1 += 1;
                w2 += 1;
                w3 += 1;
                n -= 1;
            }

            _sum0 = activation_ps(_sum0, activation_type, activation_params, vl);
            _sum1 = activation_ps(_sum1, activation_type, activation_params, vl);
            _sum2 = activation_ps(_sum2, activation_type, activation_params, vl);
            _sum3 = activation_ps(_sum3, activation_type, activation_params, vl);

            __riscv_vse32_v_f32m1((float*)top_blob + pbase + 0 * packn, _sum0, vl);
            __riscv_vse32_v_f32m1((float*)top_blob + pbase + 1 * packn, _sum1, vl);
            __riscv_vse32_v_f32m1((float*)top_blob + pbase + 2 * packn, _sum2, vl);
            __riscv_vse32_v_f32m1((float*)top_blob + pbase + 3 * packn, _sum3, vl);
        }

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int pp = remain_pp_start; pp < nn_num_output; pp++)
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

        return 0;
    }
#endif // !defined(NCNN_RISCV_INNERPRODUCT_NOOPT)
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
