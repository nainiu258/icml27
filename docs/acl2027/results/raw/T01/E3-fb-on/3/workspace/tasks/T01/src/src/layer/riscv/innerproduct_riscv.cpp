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

// Fallback switch for the wide-vector-group packed path. Undefined means enabled;
// -DNCNN_RVV_INNERPRODUCT_WIDE=0 restores the original implementation verbatim.
// The whole path stays inside the __riscv_vector protection and is disabled for
// xtheadvector, whose intrinsic spelling differs from RVV 1.0.
#if !defined(NCNN_RVV_INNERPRODUCT_WIDE)
#define NCNN_RVV_INNERPRODUCT_WIDE 1
#endif
// LMUL=8 accumulator group, covering 8 of the original packn-wide output groups.
#define NCNN_RVV_INNERPRODUCT_WIDE_NB 8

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

#if NCNN_RVV_INNERPRODUCT_WIDE && !__riscv_xtheadvector
    if (out_elempack == packn && num_output >= packn * NCNN_RVV_INNERPRODUCT_WIDE_NB)
    {
        // src = inch-outch
        // dst = (packn*NB)-inch-outch/(packn*NB)
        // interleave the output groups by input step so that one contiguous
        // vle32 of an m8 group feeds all NB groups of accumulators
        const int wide_packn = packn * NCNN_RVV_INNERPRODUCT_WIDE_NB;

        Mat weight_data_r2 = weight_data.reshape(num_input, num_output);

        weight_data_tm_wide.create(num_input * wide_packn, num_output / wide_packn);

        for (int b = 0; b < num_output / wide_packn; b++)
        {
            float* g0 = weight_data_tm_wide.row(b);

            for (int p = 0; p < num_input; p++)
            {
                for (int j = 0; j < wide_packn; j++)
                {
                    *g0++ = weight_data_r2.row(b * wide_packn + j)[p];
                }
            }
        }
    }
#endif // NCNN_RVV_INNERPRODUCT_WIDE && !__riscv_xtheadvector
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
#if NCNN_RVV_INNERPRODUCT_WIDE && !__riscv_xtheadvector
    // one m8 accumulator group (L=8, NR=1) replaces 8 independent m1 groups;
    // 8 accumulators + 8 operand registers + activation temporaries stay well
    // inside the 32 vector register budget (L*NR+R_op<=32)
    if (out_elempack == packn && !weight_data_tm_wide.empty())
    {
        const int wide_packn = packn * NCNN_RVV_INNERPRODUCT_WIDE_NB;
        const int nb = num_output / wide_packn;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int b = 0; b < nb; b++)
        {
            const size_t vl = __riscv_vsetvl_e32m8(wide_packn);
            vfloat32m8_t _sum = __riscv_vfmv_v_f_f32m8(0.f, vl);

            if (bias_term)
            {
                _sum = __riscv_vle32_v_f32m8((const float*)bias_data + b * wide_packn, vl);
            }

            const float* kptr = weight_data_tm_wide.row(b);

            const float* sptr = bottom_blob_flattened;

            int n = num_input;
            while (n > 7)
            {
                for (int u = 0; u < 8; u += 2)
                {
                    vfloat32m8_t _w0 = __riscv_vle32_v_f32m8(kptr + u * wide_packn, vl);
                    vfloat32m8_t _w1 = __riscv_vle32_v_f32m8(kptr + (u + 1) * wide_packn, vl);

                    float s0 = sptr[u];
                    float s1 = sptr[u + 1];

                    _sum = __riscv_vfmacc_vf_f32m8(_sum, s0, _w0, vl);
                    _sum = __riscv_vfmacc_vf_f32m8(_sum, s1, _w1, vl);
                }

                sptr += 8;
                kptr += wide_packn * 8;
                n -= 8;
            }
            while (n > 3)
            {
                vfloat32m8_t _w0 = __riscv_vle32_v_f32m8(kptr, vl);
                vfloat32m8_t _w1 = __riscv_vle32_v_f32m8(kptr + wide_packn, vl);

                float s0 = sptr[0];
                float s1 = sptr[1];

                _sum = __riscv_vfmacc_vf_f32m8(_sum, s0, _w0, vl);
                _sum = __riscv_vfmacc_vf_f32m8(_sum, s1, _w1, vl);

                vfloat32m8_t _w2 = __riscv_vle32_v_f32m8(kptr + wide_packn * 2, vl);
                vfloat32m8_t _w3 = __riscv_vle32_v_f32m8(kptr + wide_packn * 3, vl);

                float s2 = sptr[2];
                float s3 = sptr[3];

                _sum = __riscv_vfmacc_vf_f32m8(_sum, s2, _w2, vl);
                _sum = __riscv_vfmacc_vf_f32m8(_sum, s3, _w3, vl);

                sptr += 4;
                kptr += wide_packn * 4;
                n -= 4;
            }
            while (n > 1)
            {
                vfloat32m8_t _w0 = __riscv_vle32_v_f32m8(kptr, vl);
                vfloat32m8_t _w1 = __riscv_vle32_v_f32m8(kptr + wide_packn, vl);

                float s0 = sptr[0];
                float s1 = sptr[1];

                _sum = __riscv_vfmacc_vf_f32m8(_sum, s0, _w0, vl);
                _sum = __riscv_vfmacc_vf_f32m8(_sum, s1, _w1, vl);

                sptr += 2;
                kptr += wide_packn * 2;
                n -= 2;
            }
            while (n > 0)
            {
                vfloat32m8_t _w = __riscv_vle32_v_f32m8(kptr, vl);
                _sum = __riscv_vfmacc_vf_f32m8(_sum, *sptr, _w, vl);

                sptr += 1;
                kptr += wide_packn;
                n -= 1;
            }

            _sum = activation_ps(_sum, activation_type, activation_params, vl);

            float* outptr = top_blob;
            __riscv_vse32_v_f32m8(outptr + b * wide_packn, _sum, vl);
        }
    }
#endif // NCNN_RVV_INNERPRODUCT_WIDE && !__riscv_xtheadvector

    if (out_elempack == packn)
    {
        int remain_p_start = 0;
#if NCNN_RVV_INNERPRODUCT_WIDE && !__riscv_xtheadvector
        if (!weight_data_tm_wide.empty())
            remain_p_start = (num_output / (packn * NCNN_RVV_INNERPRODUCT_WIDE_NB)) * NCNN_RVV_INNERPRODUCT_WIDE_NB;
#endif

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = remain_p_start; p < num_output / out_elempack; p++)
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
