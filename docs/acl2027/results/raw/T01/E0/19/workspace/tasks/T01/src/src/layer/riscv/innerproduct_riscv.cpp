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

namespace ncnn {

#if NCNN_RVV_INNERPRODUCT_LMUL4
// one m4 accumulator holds four consecutive output groups of packn lanes;
// load their biases (zero for the padded tail of the last block)
static inline vfloat32m4_t rvv_ip_bias_lmul4(const float* bias, int q0, int num_output, int packn, size_t vl)
{
    vfloat32m1_t b0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
    vfloat32m1_t b1 = b0;
    vfloat32m1_t b2 = b0;
    vfloat32m1_t b3 = b0;
    if (q0 < num_output)
        b0 = __riscv_vle32_v_f32m1(bias + q0, vl);
    if (q0 + packn < num_output)
        b1 = __riscv_vle32_v_f32m1(bias + q0 + packn, vl);
    if (q0 + packn * 2 < num_output)
        b2 = __riscv_vle32_v_f32m1(bias + q0 + packn * 2, vl);
    if (q0 + packn * 3 < num_output)
        b3 = __riscv_vle32_v_f32m1(bias + q0 + packn * 3, vl);
    return __riscv_vcreate_v_f32m1_f32m4(b0, b1, b2, b3);
}

// Keep the accumulation in a small dedicated function: the accumulators then
// stay in vector registers for the whole num_input loop, instead of being
// spilled by the register allocator of the large forward() body.
#if NCNN_RVV_INNERPRODUCT_NR == 1
#define NCNN_IPP_FOR_ACC(F) F(0)
#elif NCNN_RVV_INNERPRODUCT_NR == 2
#define NCNN_IPP_FOR_ACC(F) F(0) F(1)
#elif NCNN_RVV_INNERPRODUCT_NR == 3
#define NCNN_IPP_FOR_ACC(F) F(0) F(1) F(2)
#else
#define NCNN_IPP_FOR_ACC(F) F(0) F(1) F(2) F(3)
#endif
#define NCNN_IPP_INIT(a) vfloat32m4_t _s##a = bias_term ? rvv_ip_bias_lmul4(bias, q0 + (a)*4 * packn, num_output, packn, vl) : __riscv_vfmv_v_f_f32m4(0.f, vl4);
#define NCNN_IPP_FMA(a) _s##a = __riscv_vfmacc_vf_f32m4(_s##a, *sptr, __riscv_vle32_v_f32m4(kptr + (a)*4 * packn, vl4), vl4);
#define NCNN_IPP_EPI(a)                                                                                                        \
    do {                                                                                                                       \
        const int a0 = q0 + (a)*4 * packn;                                                                                     \
        vfloat32m1_t _r0 = activation_ps(__riscv_vget_v_f32m4_f32m1(_s##a, 0), activation_type, activation_params, vl);     \
        vfloat32m1_t _r1 = activation_ps(__riscv_vget_v_f32m4_f32m1(_s##a, 1), activation_type, activation_params, vl);     \
        vfloat32m1_t _r2 = activation_ps(__riscv_vget_v_f32m4_f32m1(_s##a, 2), activation_type, activation_params, vl);     \
        vfloat32m1_t _r3 = activation_ps(__riscv_vget_v_f32m4_f32m1(_s##a, 3), activation_type, activation_params, vl);     \
        if (a0 < num_output) __riscv_vse32_v_f32m1(outptr + a0, _r0, vl);                                                     \
        if (a0 + packn < num_output) __riscv_vse32_v_f32m1(outptr + a0 + packn, _r1, vl);                                    \
        if (a0 + packn * 2 < num_output) __riscv_vse32_v_f32m1(outptr + a0 + packn * 2, _r2, vl);                            \
        if (a0 + packn * 3 < num_output) __riscv_vse32_v_f32m1(outptr + a0 + packn * 3, _r3, vl);                            \
    } while (0);

static void rvv_ip_flat_lmul4(const float* sptr, const float* kptr, int num_input, int num_output,
                              int packn, int groups_per_block, int q0, int bias_term, const float* bias,
                              int activation_type, const Mat& activation_params, float* outptr)
{
    const size_t vl = __riscv_vsetvl_e32m1(packn);
    const size_t vl4 = __riscv_vsetvl_e32m4(4 * packn);

    NCNN_IPP_FOR_ACC(NCNN_IPP_INIT)

    int n = num_input;
    while (n > 0)
    {
        NCNN_IPP_FOR_ACC(NCNN_IPP_FMA)

        sptr += 1;
        kptr += groups_per_block * packn;
        n -= 1;
    }

    NCNN_IPP_FOR_ACC(NCNN_IPP_EPI)
}
#undef NCNN_IPP_FOR_ACC
#undef NCNN_IPP_INIT
#undef NCNN_IPP_FMA
#undef NCNN_IPP_EPI
#endif // NCNN_RVV_INNERPRODUCT_LMUL4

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

#if NCNN_RVV_INNERPRODUCT_LMUL4
    if (out_elempack == packn)
    {
        // [num_input][num_output/(4*NR*packn)][4*NR*packn], zero padded for tail
        const int NR = NCNN_RVV_INNERPRODUCT_NR;
        const int groups_per_block = 4 * NR;
        const int num_group = num_output / packn;
        const int num_block = (num_group + groups_per_block - 1) / groups_per_block;

        weight_data_tm_lmul4.create(num_input, num_block, (size_t)4u * groups_per_block * packn, groups_per_block * packn);

        Mat weight_data_r2 = weight_data.reshape(num_input, num_output);

        for (int b = 0; b < num_block; b++)
        {
            float* g0 = weight_data_tm_lmul4.row(b);

            for (int p = 0; p < num_input; p++)
            {
                for (int g = 0; g < groups_per_block; g++)
                {
                    const int q = (b * groups_per_block + g) * packn;
                    for (int j = 0; j < packn; j++)
                    {
                        *g0++ = q + j < num_output ? weight_data_r2.row(q + j)[p] : 0.f;
                    }
                }
            }
        }
    }
#endif // NCNN_RVV_INNERPRODUCT_LMUL4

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

#if NCNN_RVV_INNERPRODUCT_LMUL4
    if (out_elempack == packn)
    {
        // NR m4 accumulators, each covering 4 output groups; weights interleaved
        // per input element so one broadcast scalar feeds 4*packn output lanes.
        const int groups_per_block = 4 * NCNN_RVV_INNERPRODUCT_NR;
        const int num_group = num_output / packn;
        const int num_block = (num_group + groups_per_block - 1) / groups_per_block;
        float* outptr = top_blob;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int pp = 0; pp < num_block; pp++)
        {
            const int q0 = pp * groups_per_block * packn;

            rvv_ip_flat_lmul4((const float*)bottom_blob_flattened, weight_data_tm_lmul4.row(pp),
                              num_input, num_output, packn, groups_per_block, q0,
                              bias_term, (const float*)bias_data, activation_type, activation_params, outptr);
        }

        return 0;
    }
#endif // NCNN_RVV_INNERPRODUCT_LMUL4

#if __riscv_vector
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
