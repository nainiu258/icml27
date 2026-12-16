// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "interp_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#include "riscv_usability.h"
#endif // __riscv_vector

#include "cpu.h"

// register-aware vresize: beta is constant across dx for one output row, so the
// rowsbuf [dx][packn] layout (k-step interleaved by dx) can be consumed by one
// wide LMUL vector covering L consecutive dx groups. Budget L*NR + R_op <= 32
// on the 32 vector registers of RVV 1.0: L=4 uses 8 vregs for bilinear and up
// to 16 for bicubic, L=8 uses 16/24. FMA beat count is unchanged; the front-end
// issue, loop and scalar work drop by a factor of L.
//   1 = baseline (m1), 2/4/8 = wide LMUL
// NR = number of independent wide accumulators kept live at once (each holds
// IT2_VR_N dx groups). Budget: LMUL*NR + LMUL <= 32 (extra LMUL for the row
// temp). m4/NR4 -> 20 vregs, m4/NR7 -> 32 vregs, m2/NR8 -> 18 vregs.
#ifndef NCNN_RVV_INTERP_VRESIZE_NR
#define NCNN_RVV_INTERP_VRESIZE_NR 1
#endif
#ifndef NCNN_RVV_INTERP_VRESIZE_LMUL
#define NCNN_RVV_INTERP_VRESIZE_LMUL 8
#endif
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_INTERP_VRESIZE_LMUL != 1
#define NCNN_RVV_INTERP_VRESIZE_WIDE 1
#else
#define NCNN_RVV_INTERP_VRESIZE_WIDE 0
#endif

#if NCNN_RVV_INTERP_VRESIZE_WIDE
#if NCNN_RVV_INTERP_VRESIZE_LMUL == 2
#define IT2_VR_N   2
#define IT2_VR_T   vfloat32m2_t
#define IT2_VR_VL(n) __riscv_vsetvl_e32m2(n)
#define IT2_VR_LE(p, vl) __riscv_vle32_v_f32m2(p, vl)
#define IT2_VR_SE(p, v, vl) __riscv_vse32_v_f32m2(p, v, vl)
#define IT2_VR_MUL(v, s, vl) __riscv_vfmul_vf_f32m2(v, s, vl)
#define IT2_VR_MACC(a, s, b, vl) __riscv_vfmacc_vf_f32m2(a, s, b, vl)
#elif NCNN_RVV_INTERP_VRESIZE_LMUL == 4
#define IT2_VR_N   4
#define IT2_VR_T   vfloat32m4_t
#define IT2_VR_VL(n) __riscv_vsetvl_e32m4(n)
#define IT2_VR_LE(p, vl) __riscv_vle32_v_f32m4(p, vl)
#define IT2_VR_SE(p, v, vl) __riscv_vse32_v_f32m4(p, v, vl)
#define IT2_VR_MUL(v, s, vl) __riscv_vfmul_vf_f32m4(v, s, vl)
#define IT2_VR_MACC(a, s, b, vl) __riscv_vfmacc_vf_f32m4(a, s, b, vl)
#elif NCNN_RVV_INTERP_VRESIZE_LMUL == 8
#define IT2_VR_N   8
#define IT2_VR_T   vfloat32m8_t
#define IT2_VR_VL(n) __riscv_vsetvl_e32m8(n)
#define IT2_VR_LE(p, vl) __riscv_vle32_v_f32m8(p, vl)
#define IT2_VR_SE(p, v, vl) __riscv_vse32_v_f32m8(p, v, vl)
#define IT2_VR_MUL(v, s, vl) __riscv_vfmul_vf_f32m8(v, s, vl)
#define IT2_VR_MACC(a, s, b, vl) __riscv_vfmacc_vf_f32m8(a, s, b, vl)
#else
#error "NCNN_RVV_INTERP_VRESIZE_LMUL must be 1, 2, 4 or 8"
#endif
// GCC forbids arrays of sizeless RVV types, so NR accumulators are expanded
// into named variables by the preprocessor.
#define IT2_VR_BODY(I)                                                                                                              \
    IT2_VR_T _a##I = IT2_VR_MUL(IT2_VR_LE(rows0p + (size_t)(I) * IT2_VR_N * packn, vlw), b0, vlw);                               \
    _a##I = IT2_VR_MACC(_a##I, b1, IT2_VR_LE(rows1p + (size_t)(I) * IT2_VR_N * packn, vlw), vlw);                               \
    IT2_VR_SE(Dp + (size_t)(I) * IT2_VR_N * packn, _a##I, vlw);
#define IT2_VR_BIC_BODY(I)                                                                                                          \
    IT2_VR_T _b##I = IT2_VR_MUL(IT2_VR_LE(rows0p + (size_t)(I) * IT2_VR_N * packn, vlw), b0, vlw);                               \
    _b##I = IT2_VR_MACC(_b##I, b1, IT2_VR_LE(rows1p + (size_t)(I) * IT2_VR_N * packn, vlw), vlw);                               \
    _b##I = IT2_VR_MACC(_b##I, b2, IT2_VR_LE(rows2p + (size_t)(I) * IT2_VR_N * packn, vlw), vlw);                               \
    _b##I = IT2_VR_MACC(_b##I, b3, IT2_VR_LE(rows3p + (size_t)(I) * IT2_VR_N * packn, vlw), vlw);                               \
    IT2_VR_SE(Dp + (size_t)(I) * IT2_VR_N * packn, _b##I, vlw);
#define IT2_VR_BODY_1 IT2_VR_BODY(0)
#define IT2_VR_BODY_2 IT2_VR_BODY_1 IT2_VR_BODY(1)
#define IT2_VR_BODY_3 IT2_VR_BODY_2 IT2_VR_BODY(2)
#define IT2_VR_BODY_4 IT2_VR_BODY_3 IT2_VR_BODY(3)
#define IT2_VR_BODY_5 IT2_VR_BODY_4 IT2_VR_BODY(4)
#define IT2_VR_BODY_6 IT2_VR_BODY_5 IT2_VR_BODY(5)
#define IT2_VR_BODY_7 IT2_VR_BODY_6 IT2_VR_BODY(6)
#define IT2_VR_BODY_8 IT2_VR_BODY_7 IT2_VR_BODY(7)
#define IT2_VR_BIC_BODY_1 IT2_VR_BIC_BODY(0)
#define IT2_VR_BIC_BODY_2 IT2_VR_BIC_BODY_1 IT2_VR_BIC_BODY(1)
#define IT2_VR_BIC_BODY_3 IT2_VR_BIC_BODY_2 IT2_VR_BIC_BODY(2)
#define IT2_VR_BIC_BODY_4 IT2_VR_BIC_BODY_3 IT2_VR_BIC_BODY(3)
#define IT2_VR_BIC_BODY_5 IT2_VR_BIC_BODY_4 IT2_VR_BIC_BODY(4)
#define IT2_VR_BIC_BODY_6 IT2_VR_BIC_BODY_5 IT2_VR_BIC_BODY(5)
#define IT2_VR_BIC_BODY_7 IT2_VR_BIC_BODY_6 IT2_VR_BIC_BODY(6)
#define IT2_VR_BIC_BODY_8 IT2_VR_BIC_BODY_7 IT2_VR_BIC_BODY(7)
#define IT2_CAT2(a, b) a##b
#define IT2_CAT(a, b) IT2_CAT2(a, b)
#define IT2_VR_BODYS IT2_CAT(IT2_VR_BODY_, NCNN_RVV_INTERP_VRESIZE_NR)
#define IT2_VR_BIC_BODYS IT2_CAT(IT2_VR_BIC_BODY_, NCNN_RVV_INTERP_VRESIZE_NR)
#if NCNN_RVV_INTERP_VRESIZE_LMUL * (NCNN_RVV_INTERP_VRESIZE_NR + 1) > 32
#error "NCNN_RVV_INTERP_VRESIZE_LMUL * (NR + 1) must not exceed 32 vregs"
#endif
#endif // NCNN_RVV_INTERP_VRESIZE_WIDE

// bicubic hresize is the classic NR16/m1 structure: 4 rows x 4 taps = 16 m1
// vectors per dx. With (LMUL=4, NR=4) each row's 4 taps are one contiguous m4
// load, weighted by a k-step interleaved alpha vector [dx][tap][packn], then
// folded back to packn lanes. 0 = baseline, 1 = m4 interleaved layout.
#ifndef NCNN_RVV_INTERP_HRESIZE_M4
#define NCNN_RVV_INTERP_HRESIZE_M4 0
#endif
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_INTERP_HRESIZE_M4 == 1
#define NCNN_RVV_INTERP_HRESIZE_LMUL4 1
#else
#define NCNN_RVV_INTERP_HRESIZE_LMUL4 0
#endif

namespace ncnn {

#include "interp_bicubic.h"
#include "interp_bilinear.h"

#if __riscv_vector
#include "interp_bicubic_packn.h"
#include "interp_bilinear_packn.h"
#endif

Interp_riscv::Interp_riscv()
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

int Interp_riscv::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& bottom_blob = bottom_blobs[0];
    const Mat& reference_blob = bottom_blobs[1];
    Mat& top_blob = top_blobs[0];

#if NCNN_ZFH
    int elembits = bottom_blob.elembits();

    if (opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_fp16sa(bottom_blobs, top_blobs, opt);
        else
            return forward_fp16s(bottom_blobs, top_blobs, opt);
    }
#endif

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#endif

    int h = bottom_blob.h;
    int w = bottom_blob.w;
    int channels = bottom_blob.c;
    int dims = bottom_blob.dims;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    int outw = reference_blob.w;
    int outh = reference_blob.h;

    if (!size_expr.empty())
    {
        std::vector<Mat> bottom_blob_shapes(bottom_blobs.size());
        for (size_t i = 0; i < bottom_blobs.size(); i++)
        {
            bottom_blob_shapes[i] = bottom_blobs[i].shape();
        }
        eval_size_expr(bottom_blob_shapes, outw, outh);
    }

    if ((dims == 2 || dims == 3)
            && ((resize_type == 2 && (w == 1 || (dims == 3 && h == 1)))
                || (resize_type == 3 && (w < 4 || (dims == 3 && h < 4)))))
        return forward_small_input(bottom_blob, top_blob, outw, outh, opt);

    if (dims == 1)
    {
        top_blob.create(outw, outh, w, elemsize, elempack, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

#if __riscv_vector
        if (elempack == packn)
        {
            const size_t vl = __riscv_vsetvl_e32m1(packn);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                Mat top_blob_c = top_blob.channel(q);
                vfloat32m1_t _v = __riscv_vle32_v_f32m1((const float*)bottom_blob + q * packn, vl);
                top_blob_c.fill(_v);
            }

            return 0;
        }
#endif // __riscv_vector

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < w; q++)
        {
            Mat top_blob_c = top_blob.channel(q);
            const float v = bottom_blob[q];
            top_blob_c.fill(v);
        }

        return 0;
    }

    if (dims == 2)
    {
        if (is_identity_resize(w, h, outw, outh, dims))
        {
            top_blob = bottom_blob;
            return 0;
        }

        top_blob.create(outw, h, elemsize, elempack, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

#if __riscv_vector
        if (elempack == packn)
        {
            if (resize_type == 1) // nearest
            {
                const size_t vl = __riscv_vsetvl_e32m1(packn);

                const float ws = (output_width || dynamic_target_size || !size_expr.empty()) ? w / (float)outw : 1.f / width_scale;

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const float* ptr = bottom_blob.row(y);
                    float* outptr = top_blob.row(y);
                    for (int x = 0; x < outw; x++)
                    {
                        int in_x = std::min((int)(x * ws), (w - 1));

                        vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr + in_x * packn, vl);
                        __riscv_vse32_v_f32m1(outptr, _p, vl);

                        outptr += packn;
                    }
                }
            }

            if (resize_type == 2) // bilinear
            {
                const size_t vl = __riscv_vsetvl_e32m1(packn);

                int* buf = new int[outw + outw * packn];

                int* xofs = buf;
                float* alpha = (float*)(buf + outw);

                const double ws = (output_width || dynamic_target_size || !size_expr.empty()) ? (double)w / outw : 1.0 / width_scale;
                linear_coeffs(w, outw, ws, xofs, alpha, align_corner);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const float* ptr = bottom_blob.row(y);
                    float* outptr = top_blob.row(y);
                    const float* alphap = alpha;

                    for (int x = 0; x < outw; x++)
                    {
                        int sx = xofs[x] * packn;
                        const float* Sp = ptr + sx;

                        vfloat32m1_t _S0 = __riscv_vle32_v_f32m1(Sp, vl);
                        vfloat32m1_t _S1 = __riscv_vle32_v_f32m1(Sp + packn, vl);
                        vfloat32m1_t _p = __riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S0, alphap[0], vl), alphap[1], _S1, vl);

                        __riscv_vse32_v_f32m1(outptr, _p, vl);

                        alphap += 2;
                        outptr += packn;
                    }
                }

                delete[] buf;
            }

            if (resize_type == 3) // bicubic
            {
                const size_t vl = __riscv_vsetvl_e32m1(packn);

                int* buf = new int[outw + outw * packn];

                int* xofs = buf;
                float* alpha = (float*)(buf + outw);

                const double ws = (output_width || dynamic_target_size || !size_expr.empty()) ? (double)w / outw : 1.0 / width_scale;
                cubic_coeffs(w, outw, ws, xofs, alpha, align_corner);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const float* ptr = bottom_blob.row(y);
                    float* outptr = top_blob.row(y);
                    const float* alphap = alpha;

                    for (int x = 0; x < outw; x++)
                    {
                        int sx = xofs[x] * packn;
                        const float* Sp = ptr + sx;

                        vfloat32m1_t _S0 = __riscv_vle32_v_f32m1(Sp - packn, vl);
                        vfloat32m1_t _S1 = __riscv_vle32_v_f32m1(Sp, vl);
                        vfloat32m1_t _S2 = __riscv_vle32_v_f32m1(Sp + packn, vl);
                        vfloat32m1_t _S3 = __riscv_vle32_v_f32m1(Sp + packn * 2, vl);
                        vfloat32m1_t _p = __riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(_S0, alphap[0], vl), alphap[1], _S1, vl), alphap[2], _S2, vl), alphap[3], _S3, vl);

                        __riscv_vse32_v_f32m1(outptr, _p, vl);

                        alphap += 4;
                        outptr += packn;
                    }
                }

                delete[] buf;
            }

            return 0;
        }
#endif // __riscv_vector

        if (resize_type == 1) // nearest
        {
            const float ws = (output_width || dynamic_target_size || !size_expr.empty()) ? w / (float)outw : 1.f / width_scale;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int y = 0; y < h; y++)
            {
                const float* ptr = bottom_blob.row(y);
                float* outptr = top_blob.row(y);
                for (int x = 0; x < outw; x++)
                {
                    int in_x = std::min((int)(x * ws), (w - 1));
                    *outptr++ = ptr[in_x];
                }
            }
        }

        if (resize_type == 2) // bilinear
        {
            int* buf = new int[outw + outw * 2];

            int* xofs = buf;
            float* alpha = (float*)(buf + outw);

            const double ws = (output_width || dynamic_target_size || !size_expr.empty()) ? (double)w / outw : 1.0 / width_scale;
            linear_coeffs(w, outw, ws, xofs, alpha, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int y = 0; y < h; y++)
            {
                const float* ptr = bottom_blob.row(y);
                float* outptr = top_blob.row(y);
                const float* alphap = alpha;

                for (int x = 0; x < outw; x++)
                {
                    int sx = xofs[x];
                    const float* Sp = ptr + sx;
                    float a0 = alphap[0];
                    float a1 = alphap[1];
                    *outptr++ = Sp[0] * a0 + Sp[1] * a1;
                    alphap += 2;
                }
            }

            delete[] buf;
        }

        if (resize_type == 3) // bicubic
        {
            int* buf = new int[outw + outw * 4];

            int* xofs = buf;
            float* alpha = (float*)(buf + outw);

            const double ws = (output_width || dynamic_target_size || !size_expr.empty()) ? (double)w / outw : 1.0 / width_scale;
            cubic_coeffs(w, outw, ws, xofs, alpha, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int y = 0; y < h; y++)
            {
                const float* ptr = bottom_blob.row(y);
                float* outptr = top_blob.row(y);
                const float* alphap = alpha;

                for (int x = 0; x < outw; x++)
                {
                    int sx = xofs[x];
                    const float* Sp = ptr + sx;
                    float a0 = alphap[0];
                    float a1 = alphap[1];
                    float a2 = alphap[2];
                    float a3 = alphap[3];
                    *outptr++ = Sp[-1] * a0 + Sp[0] * a1 + Sp[1] * a2 + Sp[2] * a3;
                    alphap += 4;
                }
            }

            delete[] buf;
        }

        return 0;
    }

    if (is_identity_resize(w, h, outw, outh, dims))
    {
        top_blob = bottom_blob;
        return 0;
    }

    top_blob.create(outw, outh, channels, elemsize, elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

#if __riscv_vector
    if (elempack == packn)
    {
        if (resize_type == 1) // nearest
        {
            const size_t vl = __riscv_vsetvl_e32m1(packn);

            const float hs = (output_height || dynamic_target_size || !size_expr.empty()) ? h / (float)outh : 1.f / height_scale;
            const float ws = (output_width || dynamic_target_size || !size_expr.empty()) ? w / (float)outw : 1.f / width_scale;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                for (int y = 0; y < outh; y++)
                {
                    int in_y = std::min((int)(y * hs), (h - 1));

                    const float* ptr = src.row(in_y);
                    float* outptr = dst.row(y);
                    for (int x = 0; x < outw; x++)
                    {
                        int in_x = std::min((int)(x * ws), (w - 1));

                        vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr + in_x * packn, vl);
                        __riscv_vse32_v_f32m1(outptr, _p, vl);

                        outptr += packn;
                    }
                }
            }
        }

        if (resize_type == 2) // bilinear
        {
            int* buf = new int[outw + outh + outw * 2 + outh * 2];

            int* xofs = buf;        //new int[outw];
            int* yofs = buf + outw; //new int[outh];

            float* alpha = (float*)(buf + outw + outh);           //new float[outw * 2];
            float* beta = (float*)(buf + outw + outh + outw * 2); //new float[outh * 2];

            const double ws = (output_width || dynamic_target_size || !size_expr.empty()) ? (double)w / outw : 1.0 / width_scale;
            linear_coeffs(w, outw, ws, xofs, alpha, align_corner);
            const double hs = (output_height || dynamic_target_size || !size_expr.empty()) ? (double)h / outh : 1.0 / height_scale;
            linear_coeffs(h, outh, hs, yofs, beta, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                resize_bilinear_image_packn(src, dst, alpha, xofs, beta, yofs);
            }

            delete[] buf;
        }

        if (resize_type == 3) // bicubic
        {
            int* buf = new int[outw + outh + outw * 4 + outh * 4];

            int* xofs = buf;        //new int[outw];
            int* yofs = buf + outw; //new int[outh];

            float* alpha = (float*)(buf + outw + outh);           //new float[outw * 4];
            float* beta = (float*)(buf + outw + outh + outw * 4); //new float[outh * 4];

            const double ws = (output_width || dynamic_target_size || !size_expr.empty()) ? (double)w / outw : 1.0 / width_scale;
            cubic_coeffs(w, outw, ws, xofs, alpha, align_corner);
            const double hs = (output_height || dynamic_target_size || !size_expr.empty()) ? (double)h / outh : 1.0 / height_scale;
            cubic_coeffs(h, outh, hs, yofs, beta, align_corner);

#if NCNN_RVV_INTERP_HRESIZE_LMUL4
            // k-step interleaved alpha: [dx][tap][packn], so the 4 taps of one
            // row are weighted by a single contiguous m4 coefficient vector
            float* alpha4 = new float[outw * 4 * packn];
            for (int x = 0; x < outw * 4; x++)
            {
                for (int j = 0; j < packn; j++)
                    alpha4[x * packn + j] = alpha[x];
            }
#endif

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

#if NCNN_RVV_INTERP_HRESIZE_LMUL4
                resize_bicubic_image_packn(src, dst, alpha, xofs, beta, yofs, alpha4);
#else
                resize_bicubic_image_packn(src, dst, alpha, xofs, beta, yofs);
#endif
            }

#if NCNN_RVV_INTERP_HRESIZE_LMUL4
            delete[] alpha4;
#endif
            delete[] buf;
        }

        return 0;
    }
#endif // __riscv_vector

    if (resize_type == 1) // nearest
    {
        const float hs = (output_height || dynamic_target_size || !size_expr.empty()) ? h / (float)outh : 1.f / height_scale;
        const float ws = (output_width || dynamic_target_size || !size_expr.empty()) ? w / (float)outw : 1.f / width_scale;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const Mat src = bottom_blob.channel(q);
            Mat dst = top_blob.channel(q);

            for (int y = 0; y < outh; y++)
            {
                int in_y = std::min((int)(y * hs), (h - 1));

                const float* ptr = src.row(in_y);
                float* outptr = dst.row(y);
                for (int x = 0; x < outw; x++)
                {
                    int in_x = std::min((int)(x * ws), (w - 1));
                    *outptr++ = ptr[in_x];
                }
            }
        }
    }

    if (resize_type == 2) // bilinear
    {
        int* buf = new int[outw + outh + outw * 2 + outh * 2];

        int* xofs = buf;        //new int[outw];
        int* yofs = buf + outw; //new int[outh];

        float* alpha = (float*)(buf + outw + outh);           //new float[outw * 2];
        float* beta = (float*)(buf + outw + outh + outw * 2); //new float[outh * 2];

        const double ws = (output_width || dynamic_target_size || !size_expr.empty()) ? (double)w / outw : 1.0 / width_scale;
        linear_coeffs(w, outw, ws, xofs, alpha, align_corner);
        const double hs = (output_height || dynamic_target_size || !size_expr.empty()) ? (double)h / outh : 1.0 / height_scale;
        linear_coeffs(h, outh, hs, yofs, beta, align_corner);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const Mat src = bottom_blob.channel(q);
            Mat dst = top_blob.channel(q);

            resize_bilinear_image(src, dst, alpha, xofs, beta, yofs);
        }

        delete[] buf;
    }

    if (resize_type == 3) // bicubic
    {
        int* buf = new int[outw + outh + outw * 4 + outh * 4];

        int* xofs = buf;        //new int[outw];
        int* yofs = buf + outw; //new int[outh];

        float* alpha = (float*)(buf + outw + outh);           //new float[outw * 4];
        float* beta = (float*)(buf + outw + outh + outw * 4); //new float[outh * 4];

        const double ws = (output_width || dynamic_target_size || !size_expr.empty()) ? (double)w / outw : 1.0 / width_scale;
        cubic_coeffs(w, outw, ws, xofs, alpha, align_corner);
        const double hs = (output_height || dynamic_target_size || !size_expr.empty()) ? (double)h / outh : 1.0 / height_scale;
        cubic_coeffs(h, outh, hs, yofs, beta, align_corner);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const Mat src = bottom_blob.channel(q);
            Mat dst = top_blob.channel(q);

            resize_bicubic_image(src, dst, alpha, xofs, beta, yofs);
        }

        delete[] buf;
    }

    return 0;
}

} // namespace ncnn
