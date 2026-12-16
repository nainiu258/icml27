// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------
// LMUL widening for the packed-convolution hot loop (issue-bound inner loop).
//
// NCNN_CONVPACK_LMUL is the compile-time switch for this experiment:
//   1 (or any value other than 2/4) -> original f32m1 implementation, bit for
//                                      bit the same code as the baseline;
//   2 / 4                           -> merge 2/4 independent f32m1 accumulator
//                                      groups into one f32m2/f32m4 group and
//                                      interleave the packed weights so that a
//                                      single contiguous load feeds the group.
// The widened path is never enabled on xtheadvector (RVV 0.7.1) builds, which
// keeps the original xtheadvector protection / fallback intact.  Defining the
// switch to 1 falls back to the original implementation without changing the
// default build procedure.
#if __riscv_vector && !defined(__riscv_xtheadvector)
#ifndef NCNN_CONVPACK_LMUL
#define NCNN_CONVPACK_LMUL 4
#endif
#if NCNN_CONVPACK_LMUL == 2 || NCNN_CONVPACK_LMUL == 4
#define NCNN_CONVPACK_WIDE 1
#endif
#endif

#if NCNN_CONVPACK_WIDE
#if NCNN_CONVPACK_LMUL == 2
#define CPK_VT        vfloat32m2_t
#define CPK_VSETVL    __riscv_vsetvl_e32m2
#define CPK_VFMV_V_F  __riscv_vfmv_v_f_f32m2
#define CPK_VLE32     __riscv_vle32_v_f32m2
#define CPK_VFMACC_VF __riscv_vfmacc_vf_f32m2
#define CPK_VSSE32    __riscv_vsse32_v_f32m2
#define CPK_VGET      __riscv_vget_v_f32m2_f32m1
#define CPK_STORE_ALL(ptr, M, sum, vl)                     \
    __riscv_vse32_v_f32m1(ptr, CPK_VGET(sum, 0), vl);     \
    __riscv_vse32_v_f32m1(ptr + (M), CPK_VGET(sum, 1), vl)
#else
#define CPK_VT        vfloat32m4_t
#define CPK_VSETVL    __riscv_vsetvl_e32m4
#define CPK_VFMV_V_F  __riscv_vfmv_v_f_f32m4
#define CPK_VLE32     __riscv_vle32_v_f32m4
#define CPK_VFMACC_VF __riscv_vfmacc_vf_f32m4
#define CPK_VSSE32    __riscv_vsse32_v_f32m4
#define CPK_VGET      __riscv_vget_v_f32m4_f32m1
#define CPK_STORE_ALL(ptr, M, sum, vl)                         \
    __riscv_vse32_v_f32m1(ptr, CPK_VGET(sum, 0), vl);         \
    __riscv_vse32_v_f32m1(ptr + (M), CPK_VGET(sum, 1), vl);   \
    __riscv_vse32_v_f32m1(ptr + (M) * 2, CPK_VGET(sum, 2), vl); \
    __riscv_vse32_v_f32m1(ptr + (M) * 3, CPK_VGET(sum, 3), vl)
#endif

// Interleaved weight transform for the widened loop.
// Each wide plane holds NCNN_CONVPACK_LMUL consecutive packn-sized output
// groups interleaved per (input block, kernel tap, input lane), so one
// contiguous f32mN load replaces NCNN_CONVPACK_LMUL strided/subscript loads.
static void convolution_transform_kernel_packed_wide_rvv(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, int kernel_w, int kernel_h)
{
    const int packn = csrr_vlenb() / 4;
    const int outpack = packn * NCNN_CONVPACK_LMUL;
    const int maxk = kernel_w * kernel_h;

    // src = kw-kh-inch-outch
    // dst = pb-pa-kw-kh-inch/pa-outch/pb
    // clang-format off
    // *INDENT-OFF*
    if (num_output >= outpack)
    {
        if (num_input >= packn)
            weight_data_tm.create(packn * outpack * maxk, num_input / packn + num_input % packn, num_output / packn + num_output % packn);
        else
            weight_data_tm.create(outpack * maxk, num_input, num_output / packn + num_output % packn);
    }
    else if (num_output >= packn)
    {
        if (num_input >= packn)
            weight_data_tm.create(packn * packn * maxk, num_input / packn + num_input % packn, num_output / packn + num_output % packn);
        else
            weight_data_tm.create(packn * maxk, num_input, num_output / packn + num_output % packn);
    }
    else
    {
        if (num_input >= packn)
            weight_data_tm.create(packn * maxk, num_input / packn + num_input % packn, num_output);
        else
            weight_data_tm.create(maxk, num_input, num_output);
    }
    // *INDENT-ON*
    // clang-format on

    Mat weight_data_r2 = weight_data.reshape(maxk, num_input, num_output);

    const int nn_outch = num_output / outpack;

    // wide output groups: outpack interleaved output channels
    for (int pp = 0; pp < nn_outch; pp++)
    {
        const int q = pp * outpack;
        float* g00 = weight_data_tm.channel(pp);

        int p = 0;
        for (; p + (packn - 1) < num_input; p += packn)
        {
            for (int k = 0; k < maxk; k++)
            {
                for (int i = 0; i < packn; i++)
                {
                    for (int j = 0; j < outpack; j++)
                    {
                        const float* k00 = weight_data_r2.channel(q + j).row(p + i);
                        g00[0] = k00[k];
                        g00++;
                    }
                }
            }
        }
        for (; p < num_input; p++)
        {
            for (int k = 0; k < maxk; k++)
            {
                for (int j = 0; j < outpack; j++)
                {
                    const float* k00 = weight_data_r2.channel(q + j).row(p);
                    g00[0] = k00[k];
                    g00++;
                }
            }
        }
    }

    // remaining full packn output groups, original layout
    for (int q = nn_outch * outpack; q + (packn - 1) < num_output; q += packn)
    {
        float* g00 = weight_data_tm.channel(q / packn);

        int p = 0;
        for (; p + (packn - 1) < num_input; p += packn)
        {
            for (int k = 0; k < maxk; k++)
            {
                for (int i = 0; i < packn; i++)
                {
                    for (int j = 0; j < packn; j++)
                    {
                        const float* k00 = weight_data_r2.channel(q + j).row(p + i);
                        g00[0] = k00[k];
                        g00++;
                    }
                }
            }
        }
        for (; p < num_input; p++)
        {
            for (int k = 0; k < maxk; k++)
            {
                for (int j = 0; j < packn; j++)
                {
                    const float* k00 = weight_data_r2.channel(q + j).row(p);
                    g00[0] = k00[k];
                    g00++;
                }
            }
        }
    }

    // tail output channels, original layout
    for (int q = (num_output / packn) * packn; q < num_output; q++)
    {
        float* g00 = weight_data_tm.channel(q / packn + q % packn);

        int p = 0;
        for (; p + (packn - 1) < num_input; p += packn)
        {
            for (int k = 0; k < maxk; k++)
            {
                for (int i = 0; i < packn; i++)
                {
                    const float* k00 = weight_data_r2.channel(q).row(p + i);
                    g00[0] = k00[k];
                    g00++;
                }
            }
        }
        for (; p < num_input; p++)
        {
            const float* k00 = weight_data_r2.channel(q).row(p);

            for (int k = 0; k < maxk; k++)
            {
                g00[0] = k00[k];
                g00++;
            }
        }
    }
}

static void convolution_packed_wide_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int activation_type, const Mat& activation_params, const Option& opt)
{
    const int packn = csrr_vlenb() / 4;
    const int outpack = packn * NCNN_CONVPACK_LMUL;
    const size_t vlw = CPK_VSETVL(outpack);
    const size_t vl = __riscv_vsetvl_e32m1(packn);

    const int w = bottom_blob.w;
    const int elempack = bottom_blob.elempack;
    const int inch = bottom_blob.c * elempack;

    const size_t N = bottom_blob.cstep * elempack;

    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int out_elempack = top_blob.elempack;
    const int outch = top_blob.c * out_elempack;

    const int maxk = kernel_w * kernel_h;

    // kernel offsets
    std::vector<int> _space_ofs(maxk);
    int* space_ofs = &_space_ofs[0];
    {
        int p1 = 0;
        int p2 = 0;
        int gap = w * dilation_h - kernel_w * dilation_w;
        for (int i = 0; i < kernel_h; i++)
        {
            for (int j = 0; j < kernel_w; j++)
            {
                space_ofs[p1] = p2 * elempack;
                p1++;
                p2 += dilation_w;
            }
            p2 += gap;
        }
    }

    const float* bias_data_ptr = bias_data;

    const int nn_outch_wide = outch / outpack;
    const size_t M = top_blob.cstep * out_elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int pp = 0; pp < nn_outch_wide; pp++)
    {
        const int p = pp * outpack;

        float* outptr = top_blob.channel(p / out_elempack);

        for (int i = 0; i < outh; i++)
        {
            for (int j = 0; j < outw; j++)
            {
                CPK_VT _sum = CPK_VFMV_V_F(0.f, vlw);

                if (bias_data_ptr)
                {
                    _sum = CPK_VLE32(bias_data_ptr + p, vlw);
                }

                const float* kptr = weight_data_tm.channel(pp);

                int q = 0;
                if (elempack == packn)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q / elempack).row(i * stride_h) + j * stride_w * elempack;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];

                            for (int l = 0; l < packn; l++)
                            {
                                float val = r0[sok + l];
                                CPK_VT _w = CPK_VLE32(kptr, vlw);
                                _sum = CPK_VFMACC_VF(_sum, val, _w, vlw);

                                kptr += outpack;
                            }
                        }
                    }
                }
                else // if (elempack == 1)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];

                            for (int l = 0; l < packn; l++)
                            {
                                float val = r0[sok + N * l];
                                CPK_VT _w = CPK_VLE32(kptr, vlw);
                                _sum = CPK_VFMACC_VF(_sum, val, _w, vlw);

                                kptr += outpack;
                            }
                        }
                    }
                }
                for (; q < inch; q++)
                {
                    const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                    for (int k = 0; k < maxk; k++)
                    {
                        float val = r0[space_ofs[k]];
                        CPK_VT _w = CPK_VLE32(kptr, vlw);
                        _sum = CPK_VFMACC_VF(_sum, val, _w, vlw);

                        kptr += outpack;
                    }
                }

                _sum = activation_ps(_sum, activation_type, activation_params, vlw);

                if (out_elempack == packn)
                {
                    CPK_STORE_ALL(outptr, M, _sum, vl);
                    outptr += packn;
                }
                else // if (out_elempack == 1)
                {
                    CPK_VSSE32(outptr, top_blob.cstep * sizeof(float), _sum, vlw);
                    outptr += 1;
                }
            }
        }
    }

    int remain_outch_start = nn_outch_wide * outpack;

    // remaining full packn output groups, original f32m1 loop
    int nn_outch = outch / packn;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int pp = remain_outch_start / packn; pp < nn_outch; pp++)
    {
        const int p = pp * packn;

        float* outptr = top_blob.channel(p / out_elempack);

        for (int i = 0; i < outh; i++)
        {
            for (int j = 0; j < outw; j++)
            {
                vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                if (bias_data_ptr)
                {
                    _sum = __riscv_vle32_v_f32m1(bias_data_ptr + p, vl);
                }

                const float* kptr = weight_data_tm.channel(p / packn);

                int q = 0;
                if (elempack == packn)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q / elempack).row(i * stride_h) + j * stride_w * elempack;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];

                            for (int l = 0; l < packn; l++)
                            {
                                float val = r0[sok + l];
                                vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                                _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);

                                kptr += packn;
                            }
                        }
                    }
                }
                else // if (elempack == 1)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];

                            for (int l = 0; l < packn; l++)
                            {
                                float val = r0[sok + N * l];
                                vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                                _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);

                                kptr += packn;
                            }
                        }
                    }
                }
                for (; q < inch; q++)
                {
                    const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                    for (int k = 0; k < maxk; k++)
                    {
                        float val = r0[space_ofs[k]];
                        vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                        _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);

                        kptr += packn;
                    }
                }

                _sum = activation_ps(_sum, activation_type, activation_params, vl);

                if (out_elempack == packn)
                {
                    __riscv_vse32_v_f32m1(outptr, _sum, vl);
                    outptr += packn;
                }
                else // if (out_elempack == 1)
                {
                    __riscv_vsse32_v_f32m1(outptr, top_blob.cstep * sizeof(float), _sum, vl);
                    outptr += 1;
                }
            }
        }
    }
    remain_outch_start = nn_outch * packn;

    // remaining output channels, original scalar reduction loop
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int p = remain_outch_start; p < outch; p++)
    {
        float* outptr = top_blob.channel(p);

        for (int i = 0; i < outh; i++)
        {
            for (int j = 0; j < outw; j++)
            {
                float sum = 0.f;

                if (bias_data_ptr)
                {
                    sum = bias_data_ptr[p];
                }

                const float* kptr = weight_data_tm.channel(p / packn + p % packn);

                int q = 0;
                vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);
                if (elempack == packn)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q / elempack).row(i * stride_h) + j * stride_w * elempack;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];
                            vfloat32m1_t _val = __riscv_vle32_v_f32m1(r0 + sok, vl);
                            vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                            _sum = __riscv_vfmacc_vv_f32m1(_sum, _val, _w, vl);

                            kptr += packn;
                        }
                    }
                }
                else // if (elempack == 1)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];
                            vfloat32m1_t _val = __riscv_vlse32_v_f32m1(r0 + sok, N * sizeof(float), vl);
                            vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                            _sum = __riscv_vfmacc_vv_f32m1(_sum, _val, _w, vl);

                            kptr += packn;
                        }
                    }
                }
                sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(_sum, __riscv_vfmv_s_f_f32m1(sum, vl), vl));

                for (; q < inch; q++)
                {
                    const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                    for (int k = 0; k < maxk; k++)
                    {
                        float val = r0[space_ofs[k]];
                        float wt = kptr[0];
                        sum += val * wt;

                        kptr += 1;
                    }
                }

                sum = activation_ss(sum, activation_type, activation_params);

                outptr[j] = sum;
            }

            outptr += outw;
        }
    }
}

#undef CPK_VT
#undef CPK_VSETVL
#undef CPK_VFMV_V_F
#undef CPK_VLE32
#undef CPK_VFMACC_VF
#undef CPK_VSSE32
#undef CPK_VGET
#undef CPK_STORE_ALL
#endif // NCNN_CONVPACK_WIDE

static void convolution_transform_kernel_packed_simple_rvv(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, int kernel_w, int kernel_h, int elempack, int out_elempack)
{
    const int maxk = kernel_w * kernel_h;

    // src = kw-kh-inch-outch
    // dst = pb-pa-kw-kh-inch/pa-outch/pb
    {
        Mat weight_data_r2 = weight_data.reshape(maxk, num_input, num_output);

        weight_data_tm.create(maxk, num_input / elempack, num_output / out_elempack, (size_t)4u * elempack * out_elempack, elempack * out_elempack);

        for (int q = 0; q + (out_elempack - 1) < num_output; q += out_elempack)
        {
            float* g00 = weight_data_tm.channel(q / out_elempack);

            for (int p = 0; p + (elempack - 1) < num_input; p += elempack)
            {
                for (int k = 0; k < maxk; k++)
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
}

static void convolution_transform_kernel_packed_rvv(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, int kernel_w, int kernel_h)
{
#if NCNN_CONVPACK_WIDE
    convolution_transform_kernel_packed_wide_rvv(weight_data, weight_data_tm, num_input, num_output, kernel_w, kernel_h);
    return;
#endif

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#endif // __riscv_vector

    const int maxk = kernel_w * kernel_h;

    // src = kw-kh-inch-outch
    // dst = pb-pa-kw-kh-inch/pa-outch/pb
    // clang-format off
    // *INDENT-OFF*
#if __riscv_vector
    if (num_output >= packn)
    {
        if (num_input >= packn)
            weight_data_tm.create(packn * packn * maxk, num_input / packn + num_input % packn, num_output / packn + num_output % packn);
        else
            weight_data_tm.create(packn * maxk, num_input, num_output / packn + num_output % packn);
    }
    else
    {
        if (num_input >= packn)
            weight_data_tm.create(packn * maxk, num_input / packn + num_input % packn, num_output);
        else
            weight_data_tm.create(maxk, num_input, num_output);
    }
#else
    weight_data_tm.create(maxk, num_input, num_output);
#endif // __riscv_vector
    // *INDENT-ON*
    // clang-format on

    Mat weight_data_r2 = weight_data.reshape(maxk, num_input, num_output);

    int q = 0;
#if __riscv_vector
    for (; q + (packn - 1) < num_output; q += packn)
    {
        float* g00 = weight_data_tm.channel(q / packn);

        int p = 0;
        for (; p + (packn - 1) < num_input; p += packn)
        {
            for (int k = 0; k < maxk; k++)
            {
                for (int i = 0; i < packn; i++)
                {
                    for (int j = 0; j < packn; j++)
                    {
                        const float* k00 = weight_data_r2.channel(q + j).row(p + i);
                        g00[0] = k00[k];
                        g00++;
                    }
                }
            }
        }
        for (; p < num_input; p++)
        {
            for (int k = 0; k < maxk; k++)
            {
                for (int j = 0; j < packn; j++)
                {
                    const float* k00 = weight_data_r2.channel(q + j).row(p);
                    g00[0] = k00[k];
                    g00++;
                }
            }
        }
    }
#endif // __riscv_vector
    for (; q < num_output; q++)
    {
#if __riscv_vector
        float* g00 = weight_data_tm.channel(q / packn + q % packn);
#else
        float* g00 = weight_data_tm.channel(q);
#endif // __riscv_vector

        int p = 0;
#if __riscv_vector
        for (; p + (packn - 1) < num_input; p += packn)
        {
            for (int k = 0; k < maxk; k++)
            {
                for (int i = 0; i < packn; i++)
                {
                    const float* k00 = weight_data_r2.channel(q).row(p + i);
                    g00[0] = k00[k];
                    g00++;
                }
            }
        }
#endif // __riscv_vector
        for (; p < num_input; p++)
        {
            const float* k00 = weight_data_r2.channel(q).row(p);

            for (int k = 0; k < maxk; k++)
            {
                g00[0] = k00[k];
                g00++;
            }
        }
    }
}

static void convolution_packed_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int activation_type, const Mat& activation_params, const Option& opt)
{
#if NCNN_CONVPACK_WIDE
    convolution_packed_wide_rvv(bottom_blob, top_blob, weight_data_tm, bias_data, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
    return;
#endif

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
#endif // __riscv_vector

    const int w = bottom_blob.w;
    const int elempack = bottom_blob.elempack;
    const int inch = bottom_blob.c * elempack;

#if __riscv_vector
    const size_t N = bottom_blob.cstep * elempack;
#endif // __riscv_vector

    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int out_elempack = top_blob.elempack;
    const int outch = top_blob.c * out_elempack;

    const int maxk = kernel_w * kernel_h;

    // kernel offsets
    std::vector<int> _space_ofs(maxk);
    int* space_ofs = &_space_ofs[0];
    {
        int p1 = 0;
        int p2 = 0;
        int gap = w * dilation_h - kernel_w * dilation_w;
        for (int i = 0; i < kernel_h; i++)
        {
            for (int j = 0; j < kernel_w; j++)
            {
                space_ofs[p1] = p2 * elempack;
                p1++;
                p2 += dilation_w;
            }
            p2 += gap;
        }
    }

    const float* bias_data_ptr = bias_data;

    int remain_outch_start = 0;

#if __riscv_vector
    int nn_outch = outch / packn;
    remain_outch_start = nn_outch * packn;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int pp = 0; pp < nn_outch; pp++)
    {
        const int p = pp * packn;

        float* outptr = top_blob.channel(p / out_elempack);

        for (int i = 0; i < outh; i++)
        {
            for (int j = 0; j < outw; j++)
            {
                vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                if (bias_data_ptr)
                {
                    _sum = __riscv_vle32_v_f32m1(bias_data_ptr + p, vl);
                }

                const float* kptr = weight_data_tm.channel(p / packn);

                int q = 0;
                if (elempack == packn)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q / elempack).row(i * stride_h) + j * stride_w * elempack;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];

                            for (int l = 0; l < packn; l++)
                            {
                                float val = r0[sok + l];
                                vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                                _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);

                                kptr += packn;
                            }
                        }
                    }
                }
                else // if (elempack == 1)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];

                            for (int l = 0; l < packn; l++)
                            {
                                float val = r0[sok + N * l];
                                vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                                _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);

                                kptr += packn;
                            }
                        }
                    }
                }
                for (; q < inch; q++)
                {
                    const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                    for (int k = 0; k < maxk; k++)
                    {
                        float val = r0[space_ofs[k]];
                        vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                        _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);

                        kptr += packn;
                    }
                }

                _sum = activation_ps(_sum, activation_type, activation_params, vl);

                if (out_elempack == packn)
                {
                    __riscv_vse32_v_f32m1(outptr, _sum, vl);
                    outptr += packn;
                }
                else // if (out_elempack == 1)
                {
                    __riscv_vsse32_v_f32m1(outptr, top_blob.cstep * sizeof(float), _sum, vl);
                    outptr += 1;
                }
            }
        }
    }
#endif // __riscv_vector

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int p = remain_outch_start; p < outch; p++)
    {
        float* outptr = top_blob.channel(p);

        for (int i = 0; i < outh; i++)
        {
            for (int j = 0; j < outw; j++)
            {
                float sum = 0.f;

                if (bias_data_ptr)
                {
                    sum = bias_data_ptr[p];
                }

#if __riscv_vector
                const float* kptr = weight_data_tm.channel(p / packn + p % packn);
#else
                const float* kptr = weight_data_tm.channel(p);
#endif // __riscv_vector

                int q = 0;
#if __riscv_vector
                vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);
                if (elempack == packn)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q / elempack).row(i * stride_h) + j * stride_w * elempack;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];
                            vfloat32m1_t _val = __riscv_vle32_v_f32m1(r0 + sok, vl);
                            vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                            _sum = __riscv_vfmacc_vv_f32m1(_sum, _val, _w, vl);

                            kptr += packn;
                        }
                    }
                }
                else // if (elempack == 1)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];
                            vfloat32m1_t _val = __riscv_vlse32_v_f32m1(r0 + sok, N * sizeof(float), vl);
                            vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr, vl);
                            _sum = __riscv_vfmacc_vv_f32m1(_sum, _val, _w, vl);

                            kptr += packn;
                        }
                    }
                }
                sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(_sum, __riscv_vfmv_s_f_f32m1(sum, vl), vl));
#endif // __riscv_vector

                for (; q < inch; q++)
                {
                    const float* r0 = bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                    for (int k = 0; k < maxk; k++)
                    {
                        float val = r0[space_ofs[k]];
                        float wt = kptr[0];
                        sum += val * wt;

                        kptr += 1;
                    }
                }

                sum = activation_ss(sum, activation_type, activation_params);

                outptr[j] = sum;
            }

            outptr += outw;
        }
    }
}
