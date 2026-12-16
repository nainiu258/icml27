// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Wide vector-group deconvolution (fp32, RVV 1.0):
// Two adjacent packn-wide output-channel blocks are merged into one LMUL=2
// accumulator group; their packed weights are interleaved into contiguous
// blocks so that a single vlseg4e32_v_f32m2x4 feeds every input lane.
// Define NCNN_DECONVOLUTION_RVV_NO_WIDE_PAIR to build the original
// LMUL=1 implementation verbatim (fallback switch).
#if !defined(NCNN_DECONVOLUTION_RVV_NO_WIDE_PAIR)
#define NCNN_DECONVOLUTION_RVV_WIDE_PAIR 1
#endif

static void deconvolution_transform_kernel_packed_rvv(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, int kernel_w, int kernel_h)
{
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#if defined(NCNN_DECONVOLUTION_RVV_WIDE_PAIR)
    // nf=4 fields span exactly one packn=4 input-channel block; nf*LMUL=8 is
    // the architectural ceiling, and the live set (one m2 accumulator + one
    // m2x4 tuple + operands/temporaries) stays well inside 32 vector regs.
    const int nn_outch = num_output / packn;
    const int npair = nn_outch / 2;
    const bool use_wide_pair = (packn == 4 && npair > 0 && (nn_outch % 2 == 0) && num_input >= packn);
#endif
#endif // __riscv_vector

    const int maxk = kernel_w * kernel_h;

    Mat weight_data_transposed(weight_data.w);
    {
        float* pt = weight_data_transposed;
        const float* p = weight_data;

        for (int i = 0; i < num_input * num_output; i++)
        {
            for (int k = 0; k < maxk; k++)
            {
                pt[maxk - 1 - k] = p[k];
            }

            p += maxk;
            pt += maxk;
        }
    }

    // src = kw-kh-inch-outch
    // dst = pb-pa-kw-kh-inch/pa-outch/pb
    // clang-format off
    // *INDENT-OFF*
#if __riscv_vector
#if defined(NCNN_DECONVOLUTION_RVV_WIDE_PAIR)
    if (use_wide_pair)
    {
        // dst = pp-kw-kh-outch(2*packn)-inch/pa for the paired channels,
        //       followed by one channel per remaining output channel.
        weight_data_tm.create(2 * packn * packn * maxk, num_input / packn + num_input % packn, npair + (num_output - 2 * npair * packn));
    }
    else
#endif
    {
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
    }
#else
    weight_data_tm.create(maxk, num_input, num_output);
#endif // __riscv_vector
    // *INDENT-ON*
    // clang-format on

    Mat weight_data_r2 = weight_data_transposed.reshape(maxk, num_input, num_output);

    int q = 0;
#if __riscv_vector
#if defined(NCNN_DECONVOLUTION_RVV_WIDE_PAIR)
    if (use_wide_pair)
    {
        // Interleave two output-channel blocks by loop step: for each kernel
        // position the 2*packn*packn weights are stored [outch][inch], i.e.
        // one contiguous segment-load block feeding a m2x4 tuple.
        for (int pp = 0; pp < npair; pp++)
        {
            float* g00 = weight_data_tm.channel(pp);
            const int q0 = 2 * pp * packn;

            int p = 0;
            for (; p + (packn - 1) < num_input; p += packn)
            {
                for (int k = 0; k < maxk; k++)
                {
                    for (int j = 0; j < 2 * packn; j++)
                    {
                        for (int i = 0; i < packn; i++)
                        {
                            const float* k00 = weight_data_r2.channel(q0 + j).row(p + i);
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
                    for (int j = 0; j < 2 * packn; j++)
                    {
                        const float* k00 = weight_data_r2.channel(q0 + j).row(p);
                        g00[0] = k00[k];
                        g00++;
                    }
                }
            }
        }

        q = 2 * npair * packn;
    }
    else
#endif
    {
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
    }
#endif // __riscv_vector
    for (; q < num_output; q++)
    {
#if __riscv_vector
#if defined(NCNN_DECONVOLUTION_RVV_WIDE_PAIR)
        float* g00 = use_wide_pair ? weight_data_tm.channel(npair + q - 2 * npair * packn) : weight_data_tm.channel(q / packn + q % packn);
#else
        float* g00 = weight_data_tm.channel(q / packn + q % packn);
#endif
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

static void deconvolution_packed_rvv(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int activation_type, const Mat& activation_params, const Option& opt)
{
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
#endif // __riscv_vector

    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int elempack = bottom_blob.elempack;
    const int inch = bottom_blob.c * elempack;

#if __riscv_vector
    const size_t N = bottom_blob.cstep * elempack;
#endif // __riscv_vector

    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int out_elempack = top_blob.elempack;
    const int outch = top_blob.c * out_elempack;

    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;

    const int maxk = kernel_w * kernel_h;

    const float* bias_data_ptr = bias_data;

    int remain_outch_start = 0;

#if __riscv_vector
    int nn_outch = outch / packn;
    remain_outch_start = nn_outch * packn;

#if defined(NCNN_DECONVOLUTION_RVV_WIDE_PAIR)
    const int npair = nn_outch / 2;
    const bool use_wide_pair = (packn == 4 && npair > 0 && (nn_outch % 2 == 0) && inch >= packn);
    const size_t vl2 = 2 * packn;
    if (use_wide_pair)
    {
        // One m2 accumulator holds 2*packn output channels (two adjacent
        // narrow groups joined). Interleaved weights let one vlseg4e32 m2x4
        // replace 2*packn narrow loads; 4 wide FMAs replace 8 narrow ones.
        // L*NR + R_op = 2 + 8 + operands/temps << 32 vector registers.
        remain_outch_start = 2 * npair * packn;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int pp = 0; pp < npair; pp++)
        {
            const int p = pp * (2 * packn);

            float* outptr0 = top_blob.channel(p / out_elempack);
            float* outptr1 = out_elempack == packn ? top_blob.channel(p / out_elempack + 1) : 0;

            for (int i = 0; i < outh; i++)
            {
                for (int j = 0; j < outw; j++)
                {
                    vfloat32m2_t _sum = __riscv_vfmv_v_f_f32m2(0.f, vl2);

                    if (bias_data_ptr)
                    {
                        _sum = __riscv_vle32_v_f32m2(bias_data_ptr + p, vl2);
                    }

                    const float* kptr = weight_data_tm.channel(pp);

                    int q = 0;
                    if (elempack == packn)
                    {
                        for (; q + (packn - 1) < inch; q += packn)
                        {
                            const Mat m = bottom_blob.channel(q / elempack);
                            const float* kptr0 = kptr;

                            for (int y = 0; y < kernel_h; y++)
                            {
                                int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                                if (sys < 0 || sys % stride_h != 0)
                                    continue;

                                int sy = sys / stride_h;
                                if (sy >= h)
                                    continue;

                                for (int x = 0; x < kernel_w; x++)
                                {
                                    int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                    if (sxs < 0 || sxs % stride_w != 0)
                                        continue;

                                    int sx = sxs / stride_w;
                                    if (sx >= w)
                                        continue;

                                    const float* sptr = m.row(sy) + sx * elempack;
                                    int k = y * kernel_w + x;
                                    const float* kptr1 = kptr0 + k * 2 * packn * packn;

                                    vfloat32m2x4_t _w = __riscv_vlseg4e32_v_f32m2x4(kptr1, vl2);
                                    _sum = __riscv_vfmacc_vf_f32m2(_sum, sptr[0], __riscv_vget_v_f32m2x4_f32m2(_w, 0), vl2);
                                    _sum = __riscv_vfmacc_vf_f32m2(_sum, sptr[1], __riscv_vget_v_f32m2x4_f32m2(_w, 1), vl2);
                                    _sum = __riscv_vfmacc_vf_f32m2(_sum, sptr[2], __riscv_vget_v_f32m2x4_f32m2(_w, 2), vl2);
                                    _sum = __riscv_vfmacc_vf_f32m2(_sum, sptr[3], __riscv_vget_v_f32m2x4_f32m2(_w, 3), vl2);
                                }
                            }

                            kptr += maxk * 2 * packn * packn;
                        }
                    }
                    else // if (elempack == 1)
                    {
                        for (; q + (packn - 1) < inch; q += packn)
                        {
                            const Mat m = bottom_blob.channel(q);
                            const float* kptr0 = kptr;

                            for (int y = 0; y < kernel_h; y++)
                            {
                                int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                                if (sys < 0 || sys % stride_h != 0)
                                    continue;

                                int sy = sys / stride_h;
                                if (sy >= h)
                                    continue;

                                for (int x = 0; x < kernel_w; x++)
                                {
                                    int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                    if (sxs < 0 || sxs % stride_w != 0)
                                        continue;

                                    int sx = sxs / stride_w;
                                    if (sx >= w)
                                        continue;

                                    const float* sptr = m.row(sy) + sx;
                                    int k = y * kernel_w + x;
                                    const float* kptr1 = kptr0 + k * 2 * packn * packn;

                                    vfloat32m2x4_t _w = __riscv_vlseg4e32_v_f32m2x4(kptr1, vl2);
                                    _sum = __riscv_vfmacc_vf_f32m2(_sum, sptr[N * 0], __riscv_vget_v_f32m2x4_f32m2(_w, 0), vl2);
                                    _sum = __riscv_vfmacc_vf_f32m2(_sum, sptr[N * 1], __riscv_vget_v_f32m2x4_f32m2(_w, 1), vl2);
                                    _sum = __riscv_vfmacc_vf_f32m2(_sum, sptr[N * 2], __riscv_vget_v_f32m2x4_f32m2(_w, 2), vl2);
                                    _sum = __riscv_vfmacc_vf_f32m2(_sum, sptr[N * 3], __riscv_vget_v_f32m2x4_f32m2(_w, 3), vl2);
                                }
                            }

                            kptr += maxk * 2 * packn * packn;
                        }
                    }
                    for (; q < inch; q++)
                    {
                        const Mat m = bottom_blob.channel(q);
                        const float* kptr0 = kptr;

                        for (int y = 0; y < kernel_h; y++)
                        {
                            int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                            if (sys < 0 || sys % stride_h != 0)
                                continue;

                            int sy = sys / stride_h;
                            if (sy >= h)
                                continue;

                            const float* sptr = m.row(sy);

                            for (int x = 0; x < kernel_w; x++)
                            {
                                int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                if (sxs < 0 || sxs % stride_w != 0)
                                    continue;

                                int sx = sxs / stride_w;
                                if (sx >= w)
                                    continue;

                                float val = sptr[sx];
                                int k = y * kernel_w + x;
                                vfloat32m2_t _w = __riscv_vle32_v_f32m2(kptr0 + k * 2 * packn, vl2);
                                _sum = __riscv_vfmacc_vf_f32m2(_sum, val, _w, vl2);
                            }
                        }

                        kptr += maxk * 2 * packn;
                    }

                    _sum = activation_ps(_sum, activation_type, activation_params, vl2);

                    if (out_elempack == packn)
                    {
                        __riscv_vse32_v_f32m1(outptr0, __riscv_vget_v_f32m2_f32m1(_sum, 0), vl);
                        __riscv_vse32_v_f32m1(outptr1, __riscv_vget_v_f32m2_f32m1(_sum, 1), vl);
                        outptr0 += packn;
                        outptr1 += packn;
                    }
                    else // if (out_elempack == 1)
                    {
                        __riscv_vsse32_v_f32m2(outptr0, top_blob.cstep * sizeof(float), _sum, vl2);
                        outptr0 += 1;
                    }
                }
            }
        }
    }
    else
#endif
    {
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
                        const Mat m = bottom_blob.channel(q / elempack);
                        const float* kptr0 = kptr;

                        for (int y = 0; y < kernel_h; y++)
                        {
                            int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                            if (sys < 0 || sys % stride_h != 0)
                                continue;

                            int sy = sys / stride_h;
                            if (sy >= h)
                                continue;

                            for (int x = 0; x < kernel_w; x++)
                            {
                                int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                if (sxs < 0 || sxs % stride_w != 0)
                                    continue;

                                int sx = sxs / stride_w;
                                if (sx >= w)
                                    continue;

                                const float* sptr = m.row(sy) + sx * elempack;
                                int k = y * kernel_w + x;
                                const float* kptr1 = kptr0 + k * packn * packn;

                                for (int l = 0; l < packn; l++)
                                {
                                    float val = sptr[l];
                                    vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr1 + packn * l, vl);
                                    _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);
                                }
                            }
                        }

                        kptr += maxk * packn * packn;
                    }
                }
                else // if (elempack == 1)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const Mat m = bottom_blob.channel(q);
                        const float* kptr0 = kptr;

                        for (int y = 0; y < kernel_h; y++)
                        {
                            int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                            if (sys < 0 || sys % stride_h != 0)
                                continue;

                            int sy = sys / stride_h;
                            if (sy >= h)
                                continue;

                            for (int x = 0; x < kernel_w; x++)
                            {
                                int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                if (sxs < 0 || sxs % stride_w != 0)
                                    continue;

                                int sx = sxs / stride_w;
                                if (sx >= w)
                                    continue;

                                const float* sptr = m.row(sy) + sx;
                                int k = y * kernel_w + x;
                                const float* kptr1 = kptr0 + k * packn * packn;

                                for (int l = 0; l < packn; l++)
                                {
                                    float val = sptr[N * l];
                                    vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr1 + packn * l, vl);
                                    _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);
                                }
                            }
                        }

                        kptr += maxk * packn * packn;
                    }
                }
                for (; q < inch; q++)
                {
                    const Mat m = bottom_blob.channel(q);
                    const float* kptr0 = kptr;

                    for (int y = 0; y < kernel_h; y++)
                    {
                        int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                        if (sys < 0 || sys % stride_h != 0)
                            continue;

                        int sy = sys / stride_h;
                        if (sy >= h)
                            continue;

                        const float* sptr = m.row(sy);

                        for (int x = 0; x < kernel_w; x++)
                        {
                            int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                            if (sxs < 0 || sxs % stride_w != 0)
                                continue;

                            int sx = sxs / stride_w;
                            if (sx >= w)
                                continue;

                            float val = sptr[sx];
                            int k = y * kernel_w + x;
                            vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr0 + k * packn, vl);
                            _sum = __riscv_vfmacc_vf_f32m1(_sum, val, _w, vl);
                        }
                    }

                    kptr += maxk * packn;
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
#if defined(NCNN_DECONVOLUTION_RVV_WIDE_PAIR)
                const float* kptr = use_wide_pair ? weight_data_tm.channel(npair + p - 2 * npair * packn) : weight_data_tm.channel(p / packn + p % packn);
#else
                const float* kptr = weight_data_tm.channel(p / packn + p % packn);
#endif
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
                        const Mat m = bottom_blob.channel(q / elempack);
                        const float* kptr0 = kptr;

                        for (int y = 0; y < kernel_h; y++)
                        {
                            int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                            if (sys < 0 || sys % stride_h != 0)
                                continue;

                            int sy = sys / stride_h;
                            if (sy >= h)
                                continue;

                            for (int x = 0; x < kernel_w; x++)
                            {
                                int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                if (sxs < 0 || sxs % stride_w != 0)
                                    continue;

                                int sx = sxs / stride_w;
                                if (sx >= w)
                                    continue;

                                const float* sptr = m.row(sy) + sx * elempack;
                                int k = y * kernel_w + x;

                                vfloat32m1_t _val = __riscv_vle32_v_f32m1(sptr, vl);
                                vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr0 + k * packn, vl);
                                _sum = __riscv_vfmacc_vv_f32m1(_sum, _val, _w, vl);
                            }
                        }

                        kptr += maxk * packn;
                    }
                }
                else // if (elempack == 1)
                {
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const Mat m = bottom_blob.channel(q);
                        const float* kptr0 = kptr;

                        for (int y = 0; y < kernel_h; y++)
                        {
                            int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                            if (sys < 0 || sys % stride_h != 0)
                                continue;

                            int sy = sys / stride_h;
                            if (sy >= h)
                                continue;

                            for (int x = 0; x < kernel_w; x++)
                            {
                                int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                if (sxs < 0 || sxs % stride_w != 0)
                                    continue;

                                int sx = sxs / stride_w;
                                if (sx >= w)
                                    continue;

                                const float* sptr = m.row(sy) + sx;
                                int k = y * kernel_w + x;

                                vfloat32m1_t _val = __riscv_vlse32_v_f32m1(sptr, N * sizeof(float), vl);
                                vfloat32m1_t _w = __riscv_vle32_v_f32m1(kptr0 + k * packn, vl);
                                _sum = __riscv_vfmacc_vv_f32m1(_sum, _val, _w, vl);
                            }
                        }

                        kptr += maxk * packn;
                    }
                }
                sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(_sum, __riscv_vfmv_s_f_f32m1(sum, vl), vl));
#endif // __riscv_vector

                for (; q < inch; q++)
                {
                    const Mat m = bottom_blob.channel(q);
                    const float* kptr0 = kptr;

                    for (int y = 0; y < kernel_h; y++)
                    {
                        int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                        if (sys < 0 || sys % stride_h != 0)
                            continue;

                        int sy = sys / stride_h;
                        if (sy >= h)
                            continue;

                        const float* sptr = m.row(sy);

                        for (int x = 0; x < kernel_w; x++)
                        {
                            int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                            if (sxs < 0 || sxs % stride_w != 0)
                                continue;

                            int sx = sxs / stride_w;
                            if (sx >= w)
                                continue;

                            float val = sptr[sx];
                            int k = y * kernel_w + x;
                            float wt = kptr0[k];
                            sum += val * wt;
                        }
                    }

                    kptr += maxk;
                }

                sum = activation_ss(sum, activation_type, activation_params);

                outptr[j] = sum;
            }

            outptr += outw;
        }
    }
}
