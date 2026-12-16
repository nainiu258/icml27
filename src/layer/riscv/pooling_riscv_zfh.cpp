// Copyright 2024 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_riscv.h"

#include <float.h>

#if __riscv_vector
#include <riscv_vector.h>
#include "riscv_usability.h"
#endif // __riscv_vector

// register-aware flat reduction for fp16 global pooling
// 1 = upstream lane-wise baseline, 2/4/8 = LMUL of the flat-reduction accumulator
// (2/4/8 register groups; the fold back to one packn vector is m8->m4->m2->m1)
#ifndef NCNN_RVV_POOLZFH_LMUL
#define NCNN_RVV_POOLZFH_LMUL 8
#endif

#if __riscv_zvfh && !defined(__riscv_xtheadvector) && NCNN_RVV_POOLZFH_LMUL != 1
#define NM2_CAT_(a, b) a##b
#define NM2_CAT(a, b) NM2_CAT_(a, b)
#if NCNN_RVV_POOLZFH_LMUL == 8
#define NM2_M  m8
#define NM2_ML m4
#define NM2_FL m4
#elif NCNN_RVV_POOLZFH_LMUL == 4
#define NM2_M  m4
#define NM2_ML m2
#define NM2_FL m2
#elif NCNN_RVV_POOLZFH_LMUL == 2
#define NM2_M  m2
#define NM2_ML m1
#define NM2_FL m1
#endif
#define NM2_F16T(m)        NM2_CAT(vfloat16, NM2_CAT(m, _t))
#define NM2_F32T(m)        NM2_CAT(vfloat32, NM2_CAT(m, _t))
#define NM2_LE16(m)        NM2_CAT(__riscv_vle16_v_f16, m)
#define NM2_SETVL16(m)     NM2_CAT(__riscv_vsetvl_e16, m)
#define NM2_SETVLMAX16(m)  NM2_CAT(__riscv_vsetvlmax_e16, m)
#define NM2_SETVLMAX32(m)  NM2_CAT(__riscv_vsetvlmax_e32, m)
#define NM2_FMVF16(m)      NM2_CAT(__riscv_vfmv_v_f_f16, m)
#define NM2_FMVF32(m)      NM2_CAT(__riscv_vfmv_v_f_f32, m)
#define NM2_FMAX16(m)      NM2_CAT(NM2_CAT(__riscv_vfmax_vv_f16, m), _tu)
#define NM2_FADD32(m)      NM2_CAT(NM2_CAT(__riscv_vfadd_vv_f32, m), _tu)
#define NM2_FWCVT(m)       NM2_CAT(__riscv_vfwcvt_f_f_v_f32, m)
#define NM2_FREDMAX(m)     NM2_CAT(NM2_CAT(__riscv_vfredmax_vs_f16, m), _f16m1)
#define NM2_FREDUSUM(m)    NM2_CAT(NM2_CAT(__riscv_vfredusum_vs_f32, m), _f32m1)
#define NM2_VGET16(a, b)   NM2_CAT(__riscv_vget_v_f16, NM2_CAT(a, NM2_CAT(_f16, b)))
#define NM2_VGET32(a, b)   NM2_CAT(__riscv_vget_v_f32, NM2_CAT(a, NM2_CAT(_f32, b)))
#define NM2_FMAX_FOLD(m)   NM2_CAT(__riscv_vfmax_vv_f16, m)
#define NM2_FADD_FOLD(m)   NM2_CAT(__riscv_vfadd_vv_f32, m)
#endif // __riscv_zvfh && !__riscv_xtheadvector

namespace ncnn {

#if NCNN_ZFH
int Pooling_riscv::forward_fp16s(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    // max value in NxN window
    // avg value in NxN window

#if __riscv_zvfh
    const int packn = csrr_vlenb() / 2;
    const size_t vl = __riscv_vsetvl_e16m1(packn);
#endif // __riscv_zvfh

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    //     NCNN_LOGE("Pooling     input %d x %d  pad = %d %d %d %d  ksize=%d %d  stride=%d %d", w, h, pad_left, pad_right, pad_top, pad_bottom, kernel_w, kernel_h, stride_w, stride_h);

    if (global_pooling)
    {
        top_blob.create(channels, elemsize, elempack, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        int size = w * h;

        if (pooling_type == PoolMethod_MAX)
        {
#if __riscv_zvfh
#if !defined(__riscv_xtheadvector) && NCNN_RVV_POOLZFH_LMUL != 1
            // flat reduction over [size][packn] interleaved data: only two vectors
            // are live, so L register groups fit the budget and cut the loop count Lx
            if (elempack == packn)
            {
                const int total = size * packn;
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    NM2_F16T(NM2_M) _max = NM2_FMVF16(NM2_M)(( __fp16)-FLT_MAX, NM2_SETVLMAX16(NM2_M)());
                    int n = total;
                    while (n > 0)
                    {
                        size_t vln = NM2_SETVL16(NM2_M)(n);
                        NM2_F16T(NM2_M) _val = NM2_LE16(NM2_M)(ptr, vln);
                        _max = NM2_FMAX16(NM2_M)(_max, _max, _val, vln);
                        ptr += vln;
                        n -= vln;
                    }

                    // fold the L register groups back to one packn vector
                    NM2_F16T(NM2_ML) _m = NM2_FMAX_FOLD(NM2_ML)(NM2_VGET16(NM2_M, NM2_ML)(_max, 0), NM2_VGET16(NM2_M, NM2_ML)(_max, 1), NM2_SETVLMAX16(NM2_ML)());
#if NCNN_RVV_POOLZFH_LMUL == 8
                    vfloat16m2_t _m2 = __riscv_vfmax_vv_f16m2(__riscv_vget_v_f16m4_f16m2(_m, 0), __riscv_vget_v_f16m4_f16m2(_m, 1), __riscv_vsetvlmax_e16m2());
                    vfloat16m1_t _m1 = __riscv_vfmax_vv_f16m1(__riscv_vget_v_f16m2_f16m1(_m2, 0), __riscv_vget_v_f16m2_f16m1(_m2, 1), vl);
#elif NCNN_RVV_POOLZFH_LMUL == 4
                    vfloat16m1_t _m1 = __riscv_vfmax_vv_f16m1(__riscv_vget_v_f16m2_f16m1(_m, 0), __riscv_vget_v_f16m2_f16m1(_m, 1), vl);
#else
                    vfloat16m1_t _m1 = _m;
#endif

                    __fp16* outptr = top_blob;
                    __riscv_vse16_v_f16m1(outptr + q * packn, _m1, vl);
                }
            }
            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    NM2_F16T(NM2_M) _max = NM2_FMVF16(NM2_M)((__fp16)-FLT_MAX, NM2_SETVLMAX16(NM2_M)());
                    int n = size;
                    while (n > 0)
                    {
                        size_t vln = NM2_SETVL16(NM2_M)(n);
                        NM2_F16T(NM2_M) _val = NM2_LE16(NM2_M)(ptr, vln);
                        _max = NM2_FMAX16(NM2_M)(_max, _max, _val, vln);
                        ptr += vln;
                        n -= vln;
                    }

                    vfloat16m1_t _s = __riscv_vfmv_v_f_f16m1((__fp16)-FLT_MAX, __riscv_vsetvlmax_e16m1());
                    vfloat16m1_t _max1 = NM2_FREDMAX(NM2_M)(_max, _s, NM2_SETVLMAX16(NM2_M)());

                    __fp16* outptr = top_blob;
                    outptr[q] = __riscv_vfmv_f_s_f16m1_f16(_max1);
                }
            }
#else
            if (elempack == packn)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    vfloat16m1_t _max = __riscv_vfmv_v_f_f16m1((__fp16)-FLT_MAX, vl);
                    for (int i = 0; i < size; i++)
                    {
                        vfloat16m1_t _val = __riscv_vle16_v_f16m1(ptr, vl);
                        _max = __riscv_vfmax_vv_f16m1(_max, _val, vl);
                        ptr += packn;
                    }

                    __fp16* outptr = top_blob;
                    __riscv_vse16_v_f16m1(outptr + q * packn, _max, vl);
                }
            }

            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    __fp16 max = (__fp16)-FLT_MAX;
                    for (int i = 0; i < size; i++)
                    {
                        max = std::max(max, ptr[i]);
                    }

                    __fp16* outptr = top_blob;
                    outptr[q] = max;
                }
            }
#endif // !__riscv_xtheadvector
#else
            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    __fp16 max = (__fp16)-FLT_MAX;
                    for (int i = 0; i < size; i++)
                    {
                        max = std::max(max, ptr[i]);
                    }

                    __fp16* outptr = top_blob;
                    outptr[q] = max;
                }
            }
#endif // __riscv_zvfh
        }

        if (pooling_type == PoolMethod_AVE)
        {
#if __riscv_zvfh
#if !defined(__riscv_xtheadvector) && NCNN_RVV_POOLZFH_LMUL != 1
            // f32 accumulator keeps the baseline accumulation order/precision;
            // f16m(L/2) load widens to f32mL, the L groups fold back to f32m2 (8 lanes)
            if (elempack == packn)
            {
                const int total = size * packn;
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    NM2_F32T(NM2_M) _sum = NM2_FMVF32(NM2_M)(0.f, NM2_SETVLMAX32(NM2_M)());
                    int n = total;
                    while (n > 0)
                    {
                        size_t vln = NM2_SETVL16(NM2_FL)(n);
                        NM2_F16T(NM2_FL) _v = NM2_LE16(NM2_FL)(ptr, vln);
                        NM2_F32T(NM2_M) _p = NM2_FWCVT(NM2_M)(_v, vln);
                        _sum = NM2_FADD32(NM2_M)(_sum, _sum, _p, vln);
                        ptr += vln;
                        n -= vln;
                    }

#if NCNN_RVV_POOLZFH_LMUL == 8
                    vfloat32m4_t _s4 = __riscv_vfadd_vv_f32m4(__riscv_vget_v_f32m8_f32m4(_sum, 0), __riscv_vget_v_f32m8_f32m4(_sum, 1), __riscv_vsetvlmax_e32m4());
                    vfloat32m2_t _s1 = __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(_s4, 0), __riscv_vget_v_f32m4_f32m2(_s4, 1), __riscv_vsetvlmax_e32m2());
#elif NCNN_RVV_POOLZFH_LMUL == 4
                    vfloat32m2_t _s1 = __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(_sum, 0), __riscv_vget_v_f32m4_f32m2(_sum, 1), __riscv_vsetvlmax_e32m2());
#else
                    vfloat32m2_t _s1 = _sum;
#endif
                    vfloat32m2_t _avg = __riscv_vfmul_vf_f32m2(_s1, 1.f / size, vl);

                    __fp16* outptr = top_blob;
                    __riscv_vse16_v_f16m1(outptr + q * packn, __riscv_vfncvt_f_f_w_f16m1(_avg, vl), vl);
                }
            }
            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    NM2_F32T(NM2_M) _sum = NM2_FMVF32(NM2_M)(0.f, NM2_SETVLMAX32(NM2_M)());
                    int n = size;
                    while (n > 0)
                    {
                        size_t vln = NM2_SETVL16(NM2_FL)(n);
                        NM2_F16T(NM2_FL) _v = NM2_LE16(NM2_FL)(ptr, vln);
                        NM2_F32T(NM2_M) _p = NM2_FWCVT(NM2_M)(_v, vln);
                        _sum = NM2_FADD32(NM2_M)(_sum, _sum, _p, vln);
                        ptr += vln;
                        n -= vln;
                    }

                    vfloat32m1_t _s = __riscv_vfmv_v_f_f32m1(0.f, __riscv_vsetvlmax_e32m1());
                    vfloat32m1_t _sum1 = NM2_FREDUSUM(NM2_M)(_sum, _s, NM2_SETVLMAX32(NM2_M)());

                    __fp16* outptr = top_blob;
                    outptr[q] = (__fp16)(__riscv_vfmv_f_s_f32m1_f32(_sum1) / size);
                }
            }
#else
            if (elempack == packn)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    vfloat32m2_t _sum = __riscv_vfmv_v_f_f32m2(0.f, vl);
                    for (int i = 0; i < size; i++)
                    {
                        vfloat32m2_t _val = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(ptr, vl), vl);
                        _sum = __riscv_vfadd_vv_f32m2(_sum, _val, vl);
                        ptr += packn;
                    }

                    vfloat32m2_t _avg = __riscv_vfmul_vf_f32m2(_sum, 1.f / size, vl);

                    __fp16* outptr = top_blob;
                    __riscv_vse16_v_f16m1(outptr + q * packn, __riscv_vfncvt_f_f_w_f16m1(_avg, vl), vl);
                }
            }

            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    float sum = 0.f;
                    for (int i = 0; i < size; i++)
                    {
                        sum += (float)ptr[i];
                    }

                    __fp16* outptr = top_blob;
                    outptr[q] = (__fp16)(sum / size);
                }
            }
#endif // !__riscv_xtheadvector
#else
            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);

                    float sum = 0.f;
                    for (int i = 0; i < size; i++)
                    {
                        sum += (float)ptr[i];
                    }

                    __fp16* outptr = top_blob;
                    outptr[q] = (__fp16)(sum / size);
                }
            }
#endif // __riscv_zvfh
        }

        return 0;
    }

    Mat bottom_blob_bordered;
    make_padding(bottom_blob, bottom_blob_bordered, opt);
    if (bottom_blob_bordered.empty())
        return -100;

    w = bottom_blob_bordered.w;
    h = bottom_blob_bordered.h;

    int outw = (w - kernel_w) / stride_w + 1;
    int outh = (h - kernel_h) / stride_h + 1;

    top_blob.create(outw, outh, channels, elemsize, elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    const int maxk = kernel_w * kernel_h;

    // kernel offsets
    std::vector<int> _space_ofs(maxk);
    int* space_ofs = &_space_ofs[0];
    {
        int p1 = 0;
        int p2 = 0;
        int gap = w - kernel_w;
        for (int i = 0; i < kernel_h; i++)
        {
            for (int j = 0; j < kernel_w; j++)
            {
                space_ofs[p1] = p2;
                p1++;
                p2++;
            }
            p2 += gap;
        }
    }

    if (pooling_type == PoolMethod_MAX)
    {
#if __riscv_zvfh
        if (elempack == packn)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat m = bottom_blob_bordered.channel(q);
                __fp16* outptr = top_blob.channel(q);

                for (int i = 0; i < outh; i++)
                {
                    for (int j = 0; j < outw; j++)
                    {
                        const __fp16* sptr = m.row<const __fp16>(i * stride_h) + j * stride_w * packn;

                        vfloat16m1_t _max = __riscv_vfmv_v_f_f16m1((__fp16)-FLT_MAX, vl);

                        for (int k = 0; k < maxk; k++)
                        {
                            vfloat16m1_t _val = __riscv_vle16_v_f16m1(sptr + space_ofs[k] * packn, vl);
                            _max = __riscv_vfmax_vv_f16m1(_max, _val, vl);
                        }

                        __riscv_vse16_v_f16m1(outptr + j * packn, _max, vl);
                    }

                    outptr += outw * packn;
                }
            }
        }
#endif // __riscv_zvfh

        if (elempack == 1)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat m = bottom_blob_bordered.channel(q);
                __fp16* outptr = top_blob.channel(q);

                for (int i = 0; i < outh; i++)
                {
                    for (int j = 0; j < outw; j++)
                    {
                        const __fp16* sptr = m.row<const __fp16>(i * stride_h) + j * stride_w;

                        __fp16 max = (__fp16)-FLT_MAX;

                        for (int k = 0; k < maxk; k++)
                        {
                            __fp16 val = sptr[space_ofs[k]];
                            max = std::max(max, val);
                        }

                        outptr[j] = max;
                    }

                    outptr += outw;
                }
            }
        }
    }

    if (pooling_type == PoolMethod_AVE)
    {
        if (avgpool_count_include_pad == 0)
        {
            int wtailpad = 0;
            int htailpad = 0;

            if (pad_mode == 0) // full padding
            {
                wtailpad = bottom_blob_bordered.w - bottom_blob.w - pad_left - pad_right;
                htailpad = bottom_blob_bordered.h - bottom_blob.h - pad_top - pad_bottom;
            }

#if __riscv_zvfh
            if (elempack == packn)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    for (int i = 0; i < outh; i++)
                    {
                        int sy0 = i * stride_h;

                        for (int j = 0; j < outw; j++)
                        {
                            int sx0 = j * stride_w;

                            vfloat32m2_t _sum = __riscv_vfmv_v_f_f32m2(0.f, vl);
                            int area = 0;

                            for (int ki = 0; ki < kernel_h; ki++)
                            {
                                int sy = sy0 + ki;

                                if (sy < pad_top)
                                    continue;

                                if (sy >= h - pad_bottom - htailpad)
                                    break;

                                for (int kj = 0; kj < kernel_w; kj++)
                                {
                                    int sx = sx0 + kj;

                                    if (sx < pad_left)
                                        continue;

                                    if (sx >= w - pad_right - wtailpad)
                                        break;

                                    vfloat32m2_t _val = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(m.row<const __fp16>(sy) + sx * packn, vl), vl);
                                    _sum = __riscv_vfadd_vv_f32m2(_sum, _val, vl);
                                    area += 1;
                                }
                            }

                            vfloat32m2_t _avg = __riscv_vfmul_vf_f32m2(_sum, 1.f / area, vl);
                            __riscv_vse16_v_f16m1(outptr + j * packn, __riscv_vfncvt_f_f_w_f16m1(_avg, vl), vl);
                        }

                        outptr += outw * packn;
                    }
                }
            }
#endif // __riscv_zvfh

            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    for (int i = 0; i < outh; i++)
                    {
                        int sy0 = i * stride_h;

                        for (int j = 0; j < outw; j++)
                        {
                            int sx0 = j * stride_w;

                            float sum = 0.f;
                            int area = 0;

                            for (int ki = 0; ki < kernel_h; ki++)
                            {
                                int sy = sy0 + ki;

                                if (sy < pad_top)
                                    continue;

                                if (sy >= h - pad_bottom - htailpad)
                                    break;

                                for (int kj = 0; kj < kernel_w; kj++)
                                {
                                    int sx = sx0 + kj;

                                    if (sx < pad_left)
                                        continue;

                                    if (sx >= w - pad_right - wtailpad)
                                        break;

                                    float val = (float)(m.row<const __fp16>(sy)[sx]);
                                    sum += val;
                                    area += 1;
                                }
                            }

                            outptr[j] = (__fp16)(sum / area);
                        }

                        outptr += outw;
                    }
                }
            }
        }

        if (avgpool_count_include_pad == 1)
        {
#if __riscv_zvfh
            if (elempack == packn)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    const float inv_maxk = 1.f / maxk;

                    for (int i = 0; i < outh; i++)
                    {
                        for (int j = 0; j < outw; j++)
                        {
                            const __fp16* sptr = m.row<const __fp16>(i * stride_h) + j * stride_w * packn;

                            vfloat32m2_t _sum = __riscv_vfmv_v_f_f32m2(0.f, vl);

                            for (int k = 0; k < maxk; k++)
                            {
                                vfloat32m2_t _val = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(sptr + space_ofs[k] * packn, vl), vl);
                                _sum = __riscv_vfadd_vv_f32m2(_sum, _val, vl);
                            }

                            vfloat32m2_t _avg = __riscv_vfmul_vf_f32m2(_sum, inv_maxk, vl);
                            __riscv_vse16_v_f16m1(outptr + j * packn, __riscv_vfncvt_f_f_w_f16m1(_avg, vl), vl);
                        }

                        outptr += outw * packn;
                    }
                }
            }
#endif // __riscv_zvfh

            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    for (int i = 0; i < outh; i++)
                    {
                        for (int j = 0; j < outw; j++)
                        {
                            const __fp16* sptr = m.row<const __fp16>(i * stride_h) + j * stride_w;

                            float sum = 0.f;

                            for (int k = 0; k < maxk; k++)
                            {
                                float val = (float)(sptr[space_ofs[k]]);
                                sum += val;
                            }

                            outptr[j] = (__fp16)(sum / maxk);
                        }

                        outptr += outw;
                    }
                }
            }
        }
    }

    return 0;
}

int Pooling_riscv::forward_fp16sa(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    // max value in NxN window
    // avg value in NxN window

    if (pooling_type == PoolMethod_MAX || global_pooling)
    {
        return forward_fp16s(bottom_blob, top_blob, opt);
    }

#if __riscv_zvfh
    const int packn = csrr_vlenb() / 2;
    const size_t vl = __riscv_vsetvl_e16m1(packn);
#endif // __riscv_zvfh

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    //     NCNN_LOGE("Pooling     input %d x %d  pad = %d %d %d %d  ksize=%d %d  stride=%d %d", w, h, pad_left, pad_right, pad_top, pad_bottom, kernel_w, kernel_h, stride_w, stride_h);

    Mat bottom_blob_bordered;
    make_padding(bottom_blob, bottom_blob_bordered, opt);
    if (bottom_blob_bordered.empty())
        return -100;

    w = bottom_blob_bordered.w;
    h = bottom_blob_bordered.h;

    int outw = (w - kernel_w) / stride_w + 1;
    int outh = (h - kernel_h) / stride_h + 1;

    top_blob.create(outw, outh, channels, elemsize, elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    const int maxk = kernel_w * kernel_h;

    // kernel offsets
    std::vector<int> _space_ofs(maxk);
    int* space_ofs = &_space_ofs[0];
    {
        int p1 = 0;
        int p2 = 0;
        int gap = w - kernel_w;
        for (int i = 0; i < kernel_h; i++)
        {
            for (int j = 0; j < kernel_w; j++)
            {
                space_ofs[p1] = p2;
                p1++;
                p2++;
            }
            p2 += gap;
        }
    }

    if (pooling_type == PoolMethod_AVE)
    {
        if (avgpool_count_include_pad == 0)
        {
            int wtailpad = 0;
            int htailpad = 0;

            if (pad_mode == 0) // full padding
            {
                wtailpad = bottom_blob_bordered.w - bottom_blob.w - pad_left - pad_right;
                htailpad = bottom_blob_bordered.h - bottom_blob.h - pad_top - pad_bottom;
            }

#if __riscv_zvfh
            if (elempack == packn)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    for (int i = 0; i < outh; i++)
                    {
                        int sy0 = i * stride_h;

                        for (int j = 0; j < outw; j++)
                        {
                            int sx0 = j * stride_w;

                            vfloat16m1_t _sum = __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);
                            int area = 0;

                            for (int ki = 0; ki < kernel_h; ki++)
                            {
                                int sy = sy0 + ki;

                                if (sy < pad_top)
                                    continue;

                                if (sy >= h - pad_bottom - htailpad)
                                    break;

                                for (int kj = 0; kj < kernel_w; kj++)
                                {
                                    int sx = sx0 + kj;

                                    if (sx < pad_left)
                                        continue;

                                    if (sx >= w - pad_right - wtailpad)
                                        break;

                                    vfloat16m1_t _val = __riscv_vle16_v_f16m1(m.row<const __fp16>(sy) + sx * packn, vl);
                                    _sum = __riscv_vfadd_vv_f16m1(_sum, _val, vl);
                                    area += 1;
                                }
                            }

                            vfloat16m1_t _avg = __riscv_vfmul_vf_f16m1(_sum, (__fp16)(1.f / area), vl);
                            __riscv_vse16_v_f16m1(outptr + j * packn, _avg, vl);
                        }

                        outptr += outw * packn;
                    }
                }
            }
#endif // __riscv_zvfh

            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    for (int i = 0; i < outh; i++)
                    {
                        int sy0 = i * stride_h;

                        for (int j = 0; j < outw; j++)
                        {
                            int sx0 = j * stride_w;

                            __fp16 sum = (__fp16)0.f;
                            int area = 0;

                            for (int ki = 0; ki < kernel_h; ki++)
                            {
                                int sy = sy0 + ki;

                                if (sy < pad_top)
                                    continue;

                                if (sy >= h - pad_bottom - htailpad)
                                    break;

                                for (int kj = 0; kj < kernel_w; kj++)
                                {
                                    int sx = sx0 + kj;

                                    if (sx < pad_left)
                                        continue;

                                    if (sx >= w - pad_right - wtailpad)
                                        break;

                                    __fp16 val = m.row<const __fp16>(sy)[sx];
                                    sum += val;
                                    area += 1;
                                }
                            }

                            outptr[j] = sum / area;
                        }

                        outptr += outw;
                    }
                }
            }
        }

        if (avgpool_count_include_pad == 1)
        {
#if __riscv_zvfh
            if (elempack == packn)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    const __fp16 inv_maxk = (__fp16)(1.f / maxk);

                    for (int i = 0; i < outh; i++)
                    {
                        for (int j = 0; j < outw; j++)
                        {
                            const __fp16* sptr = m.row<const __fp16>(i * stride_h) + j * stride_w * packn;

                            vfloat16m1_t _sum = __riscv_vfmv_v_f_f16m1((__fp16)0.f, vl);

                            for (int k = 0; k < maxk; k++)
                            {
                                vfloat16m1_t _val = __riscv_vle16_v_f16m1(sptr + space_ofs[k] * packn, vl);
                                _sum = __riscv_vfadd_vv_f16m1(_sum, _val, vl);
                            }

                            vfloat16m1_t _avg = __riscv_vfmul_vf_f16m1(_sum, inv_maxk, vl);
                            __riscv_vse16_v_f16m1(outptr + j * packn, _avg, vl);
                        }

                        outptr += outw * packn;
                    }
                }
            }
#endif // __riscv_zvfh

            if (elempack == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    for (int i = 0; i < outh; i++)
                    {
                        for (int j = 0; j < outw; j++)
                        {
                            const __fp16* sptr = m.row<const __fp16>(i * stride_h) + j * stride_w;

                            __fp16 sum = (__fp16)0.f;

                            for (int k = 0; k < maxk; k++)
                            {
                                __fp16 val = sptr[space_ofs[k]];
                                sum += val;
                            }

                            outptr[j] = sum / maxk;
                        }

                        outptr += outw;
                    }
                }
            }
        }
    }

    return 0;
}
#endif // NCNN_ZFH

} // namespace ncnn
