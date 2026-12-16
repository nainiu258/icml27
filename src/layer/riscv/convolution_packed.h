// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// register-aware codegen for the packed direct-convolution kernel
//   baseline : 1 vfloat32m1_t accumulator, 1 weight vector load + 1 fma per k step
//   ra       : NR accumulators of LMUL L, each spanning L output-channel packs,
//              weights interleaved per k step as [k][g0 packn]..[g(G-1) packn]
//              with G = L * NR, so a wide vector load stays contiguous
// register budget: L*NR accumulator vregs + up to L*NR weight vregs <= 32
// supported NCNN_RVV_CONVPACK_LMUL: 1 (baseline), 2 (m2/NR8), 4 (m4/NR4)
#ifndef NCNN_RVV_CONVPACK_LMUL
#define NCNN_RVV_CONVPACK_LMUL 4
#endif
#ifndef NCNN_RVV_CONVPACK_NR
#if NCNN_RVV_CONVPACK_LMUL == 2
#define NCNN_RVV_CONVPACK_NR 8
#elif NCNN_RVV_CONVPACK_LMUL == 4
#define NCNN_RVV_CONVPACK_NR 4
#else
#define NCNN_RVV_CONVPACK_NR 1
#endif
#endif

#if __riscv_vector && !defined(__riscv_xtheadvector) && (NCNN_RVV_CONVPACK_LMUL == 2 || NCNN_RVV_CONVPACK_LMUL == 4)
#define NCNN_RVV_CONVPACK_RA 1
#else
#define NCNN_RVV_CONVPACK_RA 0
#endif

#if NCNN_RVV_CONVPACK_RA
// rvv sizeless types cannot form arrays; expand named accumulators with macros
#if NCNN_RVV_CONVPACK_NR == 1
#define NCNN_CV_ACC(F) F(_s0, 0)
#elif NCNN_RVV_CONVPACK_NR == 2
#define NCNN_CV_ACC(F) F(_s0, 0) F(_s1, 1)
#elif NCNN_RVV_CONVPACK_NR == 3
#define NCNN_CV_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2)
#elif NCNN_RVV_CONVPACK_NR == 4
#define NCNN_CV_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3)
#elif NCNN_RVV_CONVPACK_NR == 5
#define NCNN_CV_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4)
#elif NCNN_RVV_CONVPACK_NR == 6
#define NCNN_CV_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5)
#elif NCNN_RVV_CONVPACK_NR == 7
#define NCNN_CV_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6)
#else
#define NCNN_CV_ACC(F) F(_s0, 0) F(_s1, 1) F(_s2, 2) F(_s3, 3) F(_s4, 4) F(_s5, 5) F(_s6, 6) F(_s7, 7)
#endif

#if NCNN_RVV_CONVPACK_LMUL == 2
#define NCNN_CV_T      vfloat32m2_t
#define NCNN_CV_VSETVL(n) __riscv_vsetvl_e32m2(n)
#define NCNN_CV_VLE(p, v) __riscv_vle32_v_f32m2(p, v)
#define NCNN_CV_FMACC(s, a, w, v) __riscv_vfmacc_vf_f32m2(s, a, w, v)
#define NCNN_CV_ZERO(v)   __riscv_vfmv_v_f_f32m2(0.f, v)
#define NCNN_CV_GET(s, i) __riscv_vget_v_f32m2_f32m1(s, i)
#else
#define NCNN_CV_T      vfloat32m4_t
#define NCNN_CV_VSETVL(n) __riscv_vsetvl_e32m4(n)
#define NCNN_CV_VLE(p, v) __riscv_vle32_v_f32m4(p, v)
#define NCNN_CV_FMACC(s, a, w, v) __riscv_vfmacc_vf_f32m4(s, a, w, v)
#define NCNN_CV_ZERO(v)   __riscv_vfmv_v_f_f32m4(0.f, v)
#define NCNN_CV_GET(s, i) __riscv_vget_v_f32m4_f32m1(s, i)
#endif
#endif // NCNN_RVV_CONVPACK_RA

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
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#endif // __riscv_vector

    const int maxk = kernel_w * kernel_h;

#if NCNN_RVV_CONVPACK_RA
    const int ra_G = NCNN_RVV_CONVPACK_LMUL * NCNN_RVV_CONVPACK_NR;
    const int ra_num_group = num_output / packn;
    // below G full output groups most interleaved groups would be zero padding
    if (ra_num_group >= ra_G)
    {
        const int L = NCNN_RVV_CONVPACK_LMUL;
        const int G = ra_G;
        const int nin_full = num_input / packn;
        const int nin_group = nin_full + num_input % packn;
        const int num_group = ra_num_group;
        const int tail_out = num_output % packn;
        const int num_block = (num_group + G - 1) / G;
        const int row_step = packn * maxk * G * packn;

        // dst = num_block interleaved blocks + tail_out scalar channels
        // each block = [ig][k][l][g0 packn]..[g(G-1) packn]
        weight_data_tm.create(row_step, nin_group, num_block + tail_out, (size_t)4u, 1);

        Mat weight_data_r2 = weight_data.reshape(maxk, num_input, num_output);

        for (int b = 0; b < num_block; b++)
        {
            float* gbase = weight_data_tm.channel(b);

            for (int ig = 0; ig < nin_group; ig++)
            {
                float* g00 = gbase + (size_t)ig * row_step;
                const int ll = ig < nin_full ? packn : 1;
                const int q = ig < nin_full ? ig * packn : nin_full * packn + (ig - nin_full);

                for (int k = 0; k < maxk; k++)
                {
                    for (int l = 0; l < ll; l++)
                    {
                        const int in_ch = q + l;
                        for (int g = 0; g < G; g++)
                        {
                            const int out_base = b * G * packn + g * packn;
                            for (int j = 0; j < packn; j++)
                            {
                                const int out_ch = out_base + j;
                                g00[((k * ll + l) * G + g) * packn + j] =
                                    (out_ch < num_output && in_ch < num_input) ? weight_data_r2.channel(out_ch).row(in_ch)[k] : 0.f;
                            }
                        }
                    }
                }
            }
        }

        // scalar output tail keeps baseline linear [ig][k][i] layout
        for (int r = 0; r < tail_out; r++)
        {
            float* g00 = weight_data_tm.channel(num_block + r);
            const int out_ch = num_group * packn + r;
            int n = 0;
            for (int ig = 0; ig < nin_full; ig++)
            {
                for (int k = 0; k < maxk; k++)
                    for (int i = 0; i < packn; i++)
                        g00[n++] = weight_data_r2.channel(out_ch).row(ig * packn + i)[k];
            }
            for (int t = 0; t < num_input % packn; t++)
            {
                for (int k = 0; k < maxk; k++)
                    g00[n++] = weight_data_r2.channel(out_ch).row(nin_full * packn + t)[k];
            }
        }

        return;
    }
#endif // NCNN_RVV_CONVPACK_RA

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

#if NCNN_RVV_CONVPACK_RA
    const int cv_G = NCNN_RVV_CONVPACK_LMUL * NCNN_RVV_CONVPACK_NR;
    const bool cv_ra = outch / packn >= cv_G;
    const int ra_num_block = (outch / packn + cv_G - 1) / cv_G;
    if (cv_ra)
    {
        const int L = NCNN_RVV_CONVPACK_LMUL;
        const int NR = NCNN_RVV_CONVPACK_NR;
        const int G = L * NR;
        const int W = L * packn;
        const size_t vlW = NCNN_CV_VSETVL(W);
        const int num_group = outch / packn;
        remain_outch_start = num_group * packn;
        const int num_block = ra_num_block;
        const int nin_full = inch / packn;
        const int row_step = packn * maxk * G * packn;

#define NCNN_CV_BIAS(v, a) NCNN_CV_T _b##a = NCNN_CV_VLE(biasbuf.data() + (a) * W, vlW);
#define NCNN_CV_INIT(v, a) NCNN_CV_T v = bias_data_ptr ? _b##a : NCNN_CV_ZERO(vlW);
#define NCNN_CV_FMA(v, a)  v = NCNN_CV_FMACC(v, val, NCNN_CV_VLE(kptr + (a) * W, vlW), vlW);
#define NCNN_CV_STORE1(v, a, t)                                                                                                       \
        do {                                                                                                                          \
            const int gg = b * G + (a) * L + (t);                                                                                     \
            if (gg < num_group)                                                                                                        \
            {                                                                                                                          \
                const int p_out = gg * packn;                                                                                           \
                if (out_elempack == packn)                                                                                             \
                    __riscv_vse32_v_f32m1((float*)top_blob.channel(gg) + (size_t)(i * outw + j) * packn, NCNN_CV_GET(v, (t)), vl);      \
                else                                                                                                                   \
                    __riscv_vsse32_v_f32m1((float*)top_blob.channel(p_out) + (i * outw + j), top_blob.cstep * sizeof(float), NCNN_CV_GET(v, (t)), vl); \
            }                                                                                                                          \
        } while (0);
#if NCNN_RVV_CONVPACK_LMUL == 2
#define NCNN_CV_STORE(v, a) NCNN_CV_STORE1(v, a, 0) NCNN_CV_STORE1(v, a, 1)
#else
#define NCNN_CV_STORE(v, a) NCNN_CV_STORE1(v, a, 0) NCNN_CV_STORE1(v, a, 1) NCNN_CV_STORE1(v, a, 2) NCNN_CV_STORE1(v, a, 3)
#endif
#define NCNN_CV_EPI(v, a)                                                                     \
        do {                                                                                   \
            NCNN_CV_T _act = activation_ps(v, activation_type, activation_params, vlW);       \
            NCNN_CV_STORE(_act, a)                                                             \
        } while (0);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int b = 0; b < num_block; b++)
        {
            const int q0 = b * G * packn;
            std::vector<float> biasbuf(G * packn);
            for (int g = 0; g < G * packn; g++)
            {
                const int oc = q0 + g;
                biasbuf[g] = (bias_data_ptr && oc < num_group * packn) ? bias_data_ptr[oc] : 0.f;
            }
            NCNN_CV_ACC(NCNN_CV_BIAS);

            const float* wbase = weight_data_tm.channel(b);

            for (int i = 0; i < outh; i++)
            {
                for (int j = 0; j < outw; j++)
                {
                    NCNN_CV_ACC(NCNN_CV_INIT);

                    int q = 0;
                    for (; q + (packn - 1) < inch; q += packn)
                    {
                        const float* kptr = wbase + (size_t)(q / packn) * row_step;
                        const float* r0 = elempack == packn
                                          ? (const float*)bottom_blob.channel(q / elempack).row(i * stride_h) + j * stride_w * elempack
                                          : (const float*)bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                        for (int k = 0; k < maxk; k++)
                        {
                            const int sok = space_ofs[k];
                            for (int l = 0; l < packn; l++)
                            {
                                float val = elempack == packn ? r0[sok + l] : r0[sok + N * l];
                                NCNN_CV_ACC(NCNN_CV_FMA);
                                kptr += G * packn;
                            }
                        }
                    }
                    for (; q < inch; q++)
                    {
                        const int ig = nin_full + (q - nin_full * packn);
                        const float* kptr = wbase + (size_t)ig * row_step;
                        const float* r0 = (const float*)bottom_blob.channel(q).row(i * stride_h) + j * stride_w;

                        for (int k = 0; k < maxk; k++)
                        {
                            float val = r0[space_ofs[k]];
                            NCNN_CV_ACC(NCNN_CV_FMA);
                            kptr += G * packn;
                        }
                    }

                    NCNN_CV_ACC(NCNN_CV_EPI);
                }
            }
        }

#undef NCNN_CV_BIAS
#undef NCNN_CV_INIT
#undef NCNN_CV_FMA
#undef NCNN_CV_STORE1
#undef NCNN_CV_STORE
#undef NCNN_CV_EPI
        return;
    }
#else
    const bool cv_ra = false;
    const int ra_num_block = 0;
#endif // NCNN_RVV_CONVPACK_RA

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
                const float* kptr = cv_ra ? weight_data_tm.channel(ra_num_block + (p - remain_outch_start)) : weight_data_tm.channel(p / packn + p % packn);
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

#if NCNN_RVV_CONVPACK_RA
#undef NCNN_CV_ACC
#undef NCNN_CV_T
#undef NCNN_CV_VSETVL
#undef NCNN_CV_VLE
#undef NCNN_CV_FMACC
#undef NCNN_CV_ZERO
#undef NCNN_CV_GET
#endif
