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

// Register-budgeted widening of the packed-output reduction loop.
//
// The original implementation keeps one m1 accumulator per packn output
// channels. With NCNN_RVV_INNERPRODUCT_LMUL=4 four of those independent narrow
// groups are fused into one m4 group; NCNN_RVV_INNERPRODUCT_NR such wide groups
// are kept in flight at once. The weights are interleaved at pipeline creation
// ([input step][group][output lanes]) so each group is fed by one contiguous
// vle32_v_f32m4, one vfmacc_vf_f32m4 and one vse32_v_f32m4; the scalar input
// value is loaded once per input step and broadcast to all groups.
//
// Budget: L*NR + R_op = 4*4 + 4 (one m4 weight vector live at a time) = 20
// vector registers, inside the 32 available, so no spill and no vset/vget
// join/split. There is no widening conversion chain and the operands are
// unit-stride, so the hot loop is freed from issue/loop overhead.
//
// Fallback switches (default build flags unchanged):
//   NCNN_RVV_INNERPRODUCT_LMUL=1  -> untouched original m1 implementation
//   NCNN_RVV_INNERPRODUCT_NR=1    -> only the single-m4 tier, no NR unrolling
//   xtheadvector / non-vector build -> untouched original implementation
#ifndef NCNN_RVV_INNERPRODUCT_LMUL
#define NCNN_RVV_INNERPRODUCT_LMUL 4
#endif
#ifndef NCNN_RVV_INNERPRODUCT_NR
#define NCNN_RVV_INNERPRODUCT_NR 4
#endif

#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_INNERPRODUCT_LMUL == 4
#define NCNN_RVV_INNERPRODUCT_WIDE 1
#if NCNN_RVV_INNERPRODUCT_NR == 4
#define NCNN_RVV_INNERPRODUCT_NR4 1
#endif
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
        // src = inch-outch
        // dst = packn-inch-outch/packn
        {
            Mat weight_data_r2 = weight_data.reshape(num_input, num_output);

#if defined(NCNN_RVV_INNERPRODUCT_WIDE)
            const int L = 4;
#if defined(NCNN_RVV_INNERPRODUCT_NR4)
            const int NR = 4;
#else
            const int NR = 1;
#endif
            const int num_group = num_output / packn;
            const int wide_group = num_group / L;
#if defined(NCNN_RVV_INNERPRODUCT_NR4)
            const int nn_group = wide_group / NR;
#else
            const int nn_group = 0;
#endif

            // rows [0, num_group) keep the original [p][n][j] layout used by the
            // gemm branches and by the remainder of the flatten reduction.
            // rows [num_group, num_group + L*wide_group) hold the interleaved
            // [gg][n][nr][pp][j] layout: NR contiguous wide loads per loop step.
            weight_data_tm.create(num_input, num_group + L * wide_group, (size_t)4u * packn, packn);
#else
            weight_data_tm.create(num_input, num_output / packn, (size_t)4u * packn, packn);
#endif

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

#if defined(NCNN_RVV_INNERPRODUCT_WIDE)
            float* gw = weight_data_tm.row(num_group);
            // super groups: [gg][n][nr][pp][j], NR*L*packn contiguous floats
            for (int gg = 0; gg < nn_group; gg++)
            {
                for (int n = 0; n < num_input; n++)
                {
                    for (int nr = 0; nr < NR; nr++)
                    {
                        for (int pp = 0; pp < L; pp++)
                        {
                            const int q = ((gg * NR + nr) * L + pp) * packn;
                            for (int j = 0; j < packn; j++)
                            {
                                *gw++ = weight_data_r2.row(q + j)[n];
                            }
                        }
                    }
                }
            }
            // remaining single wide groups: [g][n][pp][j]
            for (int g = nn_group * NR; g < wide_group; g++)
            {
                for (int n = 0; n < num_input; n++)
                {
                    for (int pp = 0; pp < L; pp++)
                    {
                        const int q = (g * L + pp) * packn;
                        for (int j = 0; j < packn; j++)
                        {
                            *gw++ = weight_data_r2.row(q + j)[n];
                        }
                    }
                }
            }
#endif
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
    if (out_elempack == packn)
    {
#if defined(NCNN_RVV_INNERPRODUCT_WIDE)
        const int L = 4;
#if defined(NCNN_RVV_INNERPRODUCT_NR4)
        const int NR = 4;
#else
        const int NR = 1;
#endif
        const int num_group = num_output / out_elempack;
        const int wide_group = num_group / L;
#if defined(NCNN_RVV_INNERPRODUCT_NR4)
        const int nn_group = wide_group / NR;
#else
        const int nn_group = 0;
#endif

        // Four m1 accumulation groups fused into one m4 group; NR such groups
        // share one scalar input load per input step. Weights are interleaved
        // so every group is fed by one unit-stride load. vfmacc_vf still
        // broadcasts the same scalar to the same lanes in the same order, so
        // the per-lane accumulation order and precision are unchanged.
        const size_t vl = __riscv_vsetvl_e32m4(packn * L);

#if defined(NCNN_RVV_INNERPRODUCT_NR4)
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int gg = 0; gg < nn_group; gg++)
        {
            vfloat32m4_t _sum0 = __riscv_vfmv_v_f_f32m4(0.f, vl);
            vfloat32m4_t _sum1 = __riscv_vfmv_v_f_f32m4(0.f, vl);
            vfloat32m4_t _sum2 = __riscv_vfmv_v_f_f32m4(0.f, vl);
            vfloat32m4_t _sum3 = __riscv_vfmv_v_f_f32m4(0.f, vl);

            if (bias_term)
            {
                const float* bptr = (const float*)bias_data + gg * NR * L * packn;
                _sum0 = __riscv_vle32_v_f32m4(bptr + 0 * L * packn, vl);
                _sum1 = __riscv_vle32_v_f32m4(bptr + 1 * L * packn, vl);
                _sum2 = __riscv_vle32_v_f32m4(bptr + 2 * L * packn, vl);
                _sum3 = __riscv_vle32_v_f32m4(bptr + 3 * L * packn, vl);
            }

            const float* kptr = weight_data_tm.row(num_group + gg * NR * L);

            const float* sptr = bottom_blob_flattened;

            int n = num_input;
            while (n > 0)
            {
                const float s = *sptr;

                // load and accumulate one group at a time so only one m4
                // operand vector is live: L*NR + R_op = 16 + 4 <= 32
                _sum0 = __riscv_vfmacc_vf_f32m4(_sum0, s, __riscv_vle32_v_f32m4(kptr + 0 * L * packn, vl), vl);
                _sum1 = __riscv_vfmacc_vf_f32m4(_sum1, s, __riscv_vle32_v_f32m4(kptr + 1 * L * packn, vl), vl);
                _sum2 = __riscv_vfmacc_vf_f32m4(_sum2, s, __riscv_vle32_v_f32m4(kptr + 2 * L * packn, vl), vl);
                _sum3 = __riscv_vfmacc_vf_f32m4(_sum3, s, __riscv_vle32_v_f32m4(kptr + 3 * L * packn, vl), vl);

                sptr += 1;
                kptr += NR * L * packn;
                n -= 1;
            }

            _sum0 = activation_ps(_sum0, activation_type, activation_params, vl);
            _sum1 = activation_ps(_sum1, activation_type, activation_params, vl);
            _sum2 = activation_ps(_sum2, activation_type, activation_params, vl);
            _sum3 = activation_ps(_sum3, activation_type, activation_params, vl);

            float* outptr = top_blob;
            outptr += gg * NR * L * packn;
            __riscv_vse32_v_f32m4(outptr + 0 * L * packn, _sum0, vl);
            __riscv_vse32_v_f32m4(outptr + 1 * L * packn, _sum1, vl);
            __riscv_vse32_v_f32m4(outptr + 2 * L * packn, _sum2, vl);
            __riscv_vse32_v_f32m4(outptr + 3 * L * packn, _sum3, vl);
        }
#endif // NCNN_RVV_INNERPRODUCT_NR4

        // remaining wide groups (fewer than NR) use a single m4 accumulator
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int g = nn_group * NR; g < wide_group; g++)
        {
            vfloat32m4_t _sum = __riscv_vfmv_v_f_f32m4(0.f, vl);

            if (bias_term)
            {
                _sum = __riscv_vle32_v_f32m4((const float*)bias_data + g * L * packn, vl);
            }

            const float* kptr = weight_data_tm.row(num_group + g * L);

            const float* sptr = bottom_blob_flattened;

            int n = num_input;
            while (n > 0)
            {
                _sum = __riscv_vfmacc_vf_f32m4(_sum, *sptr, __riscv_vle32_v_f32m4(kptr, vl), vl);

                sptr += 1;
                kptr += packn * L;
                n -= 1;
            }

            _sum = activation_ps(_sum, activation_type, activation_params, vl);

            float* outptr = top_blob;
            __riscv_vse32_v_f32m4(outptr + g * L * packn, _sum, vl);
        }
#endif // NCNN_RVV_INNERPRODUCT_WIDE

        // remaining output groups keep the original m1 reduction
        const int p_start =
#if defined(NCNN_RVV_INNERPRODUCT_WIDE)
            wide_group * L;
#else
            0;
#endif

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = p_start; p < num_output / out_elempack; p++)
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
