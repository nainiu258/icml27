// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_riscv.h"

#include <float.h>

#if __riscv_vector
#include <riscv_vector.h>
#include "riscv_usability.h"
#endif // __riscv_vector

#include "cpu.h"

namespace ncnn {

Pooling_riscv::Pooling_riscv()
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

int Pooling_riscv::create_pipeline(const Option& /*opt*/)
{
    if (adaptive_pooling)
    {
        support_packing = false;

        support_bf16_storage = false;
        support_fp16_storage = false;
        support_int8_storage = false;
        support_tensor_storage = false;
    }
    return 0;
}

int Pooling_riscv::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    if (adaptive_pooling)
    {
        return Pooling::forward(bottom_blob, top_blob, opt);
    }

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

    // max value in NxN window
    // avg value in NxN window

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
#endif

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

#if __riscv_vector
    //     NCNN_LOGE("Pooling     input %d x %d  pad = %d %d %d %d  ksize=%d %d  stride=%d %d", w, h, pad_left, pad_right, pad_top, pad_bottom, kernel_w, kernel_h, stride_w, stride_h);

#if !__riscv_xtheadvector
    // unpacked global pooling used to fall back to the scalar reference path
    // a flat reduction only keeps two vectors live, so m8 fits and vectorizes it
    if (elempack == 1 && global_pooling)
    {
        top_blob.create(channels, elemsize, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        const int size = w * h;
        const size_t vlmax8 = __riscv_vsetvlmax_e32m8();

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const float* ptr = bottom_blob.channel(q);

            if (pooling_type == PoolMethod_MAX)
            {
                vfloat32m8_t _max = __riscv_vfmv_v_f_f32m8(-FLT_MAX, vlmax8);
                int n = size;
                while (n > 0)
                {
                    size_t vln = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _val = __riscv_vle32_v_f32m8(ptr, vln);
                    _max = __riscv_vfmax_vv_f32m8_tu(_max, _max, _val, vln);
                    ptr += vln;
                    n -= vln;
                }

                vfloat32m1_t _max1 = __riscv_vfredmax_vs_f32m8_f32m1(_max, __riscv_vfmv_v_f_f32m1(-FLT_MAX, __riscv_vsetvlmax_e32m1()), vlmax8);
                top_blob[q] = __riscv_vfmv_f_s_f32m1_f32(_max1);
            }
            else if (pooling_type == PoolMethod_AVE)
            {
                vfloat32m8_t _sum = __riscv_vfmv_v_f_f32m8(0.f, vlmax8);
                int n = size;
                while (n > 0)
                {
                    size_t vln = __riscv_vsetvl_e32m8(n);
                    vfloat32m8_t _val = __riscv_vle32_v_f32m8(ptr, vln);
                    _sum = __riscv_vfadd_vv_f32m8_tu(_sum, _sum, _val, vln);
                    ptr += vln;
                    n -= vln;
                }

                vfloat32m1_t _sum1 = __riscv_vfredusum_vs_f32m8_f32m1(_sum, __riscv_vfmv_v_f_f32m1(0.f, __riscv_vsetvlmax_e32m1()), vlmax8);
                top_blob[q] = __riscv_vfmv_f_s_f32m1_f32(_sum1) / size;
            }
        }

        return 0;
    }
#endif // !__riscv_xtheadvector

    if (elempack == packn)
    {
        if (global_pooling)
        {
            top_blob.create(channels, elemsize, elempack, opt.blob_allocator);
            if (top_blob.empty())
                return -100;

            int size = w * h;

#if !__riscv_xtheadvector
            // global pooling keeps only two vectors live (accumulator + input),
            // so the widest lmul fits the register budget and cuts the loop count 8x
            const int total = size * packn;
            const size_t vlmax8 = __riscv_vsetvlmax_e32m8();
            const size_t vlmax4 = __riscv_vsetvlmax_e32m4();
            const size_t vlmax2 = __riscv_vsetvlmax_e32m2();
            const size_t vlmax1 = __riscv_vsetvlmax_e32m1();

            if (pooling_type == PoolMethod_MAX)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const float* ptr = bottom_blob.channel(q);

                    vfloat32m8_t _max = __riscv_vfmv_v_f_f32m8(-FLT_MAX, vlmax8);
                    int n = total;
                    while (n > 0)
                    {
                        size_t vln = __riscv_vsetvl_e32m8(n);
                        vfloat32m8_t _val = __riscv_vle32_v_f32m8(ptr, vln);
                        // tail undisturbed keeps the maxima of earlier chunks
                        _max = __riscv_vfmax_vv_f32m8_tu(_max, _max, _val, vln);
                        ptr += vln;
                        n -= vln;
                    }

                    // fold the 8 register groups back to one packn vector
                    vfloat32m4_t _max4 = __riscv_vfmax_vv_f32m4(__riscv_vget_v_f32m8_f32m4(_max, 0), __riscv_vget_v_f32m8_f32m4(_max, 1), vlmax4);
                    vfloat32m2_t _max2 = __riscv_vfmax_vv_f32m2(__riscv_vget_v_f32m4_f32m2(_max4, 0), __riscv_vget_v_f32m4_f32m2(_max4, 1), vlmax2);
                    vfloat32m1_t _max1 = __riscv_vfmax_vv_f32m1(__riscv_vget_v_f32m2_f32m1(_max2, 0), __riscv_vget_v_f32m2_f32m1(_max2, 1), vlmax1);

                    float* outptr = top_blob;
                    __riscv_vse32_v_f32m1(outptr + q * packn, _max1, vlmax1);
                }
            }
            else if (pooling_type == PoolMethod_AVE)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const float* ptr = bottom_blob.channel(q);

                    vfloat32m8_t _sum = __riscv_vfmv_v_f_f32m8(0.f, vlmax8);
                    int n = total;
                    while (n > 0)
                    {
                        size_t vln = __riscv_vsetvl_e32m8(n);
                        vfloat32m8_t _val = __riscv_vle32_v_f32m8(ptr, vln);
                        // tail undisturbed keeps the partial sums of earlier chunks
                        _sum = __riscv_vfadd_vv_f32m8_tu(_sum, _sum, _val, vln);
                        ptr += vln;
                        n -= vln;
                    }

                    // fold the 8 register groups back to one packn vector
                    vfloat32m4_t _sum4 = __riscv_vfadd_vv_f32m4(__riscv_vget_v_f32m8_f32m4(_sum, 0), __riscv_vget_v_f32m8_f32m4(_sum, 1), vlmax4);
                    vfloat32m2_t _sum2 = __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(_sum4, 0), __riscv_vget_v_f32m4_f32m2(_sum4, 1), vlmax2);
                    vfloat32m1_t _sum1 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(_sum2, 0), __riscv_vget_v_f32m2_f32m1(_sum2, 1), vlmax1);
                    _sum1 = __riscv_vfmul_vf_f32m1(_sum1, 1.f / size, vlmax1);

                    float* outptr = top_blob;
                    __riscv_vse32_v_f32m1(outptr + q * packn, _sum1, vlmax1);
                }
            }
#else
            if (pooling_type == PoolMethod_MAX)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const float* ptr = bottom_blob.channel(q);

                    vfloat32m1_t _max = __riscv_vle32_v_f32m1(ptr, vl);
                    for (int i = 0; i < size; i++)
                    {
                        vfloat32m1_t _val = __riscv_vle32_v_f32m1(ptr, vl);
                        _max = __riscv_vfmax_vv_f32m1(_max, _val, vl);
                        ptr += packn;
                    }

                    float* outptr = top_blob;
                    __riscv_vse32_v_f32m1(outptr + q * packn, _max, vl);
                }
            }
            else if (pooling_type == PoolMethod_AVE)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const float* ptr = bottom_blob.channel(q);

                    vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    for (int i = 0; i < size; i++)
                    {
                        vfloat32m1_t _val = __riscv_vle32_v_f32m1(ptr, vl);
                        _sum = __riscv_vfadd_vv_f32m1(_sum, _val, vl);
                        ptr += packn;
                    }

                    vfloat32m1_t _avg = __riscv_vfmul_vf_f32m1(_sum, 1.f / size, vl);

                    float* outptr = top_blob;
                    __riscv_vse32_v_f32m1(outptr + q * packn, _avg, vl);
                }
            }
#endif // !__riscv_xtheadvector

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
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat m = bottom_blob_bordered.channel(q);
                float* outptr = top_blob.channel(q);

                for (int i = 0; i < outh; i++)
                {
                    for (int j = 0; j < outw; j++)
                    {
                        const float* sptr = m.row(i * stride_h) + j * stride_w * packn;

                        vfloat32m1_t _max = __riscv_vle32_v_f32m1(sptr, vl);

                        for (int k = 0; k < maxk; k++)
                        {
                            vfloat32m1_t _val = __riscv_vle32_v_f32m1(sptr + space_ofs[k] * packn, vl);
                            _max = __riscv_vfmax_vv_f32m1(_max, _val, vl);
                        }

                        __riscv_vse32_v_f32m1(outptr + j * packn, _max, vl);
                    }

                    outptr += outw * packn;
                }
            }
        }
        else if (pooling_type == PoolMethod_AVE)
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

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    float* outptr = top_blob.channel(q);

                    for (int i = 0; i < outh; i++)
                    {
                        int sy0 = i * stride_h;

                        for (int j = 0; j < outw; j++)
                        {
                            int sx0 = j * stride_w;

                            vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);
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

                                    vfloat32m1_t _val = __riscv_vle32_v_f32m1(m.row(sy) + sx * packn, vl);
                                    _sum = __riscv_vfadd_vv_f32m1(_sum, _val, vl);
                                    area += 1;
                                }
                            }

                            vfloat32m1_t _avg = __riscv_vfmul_vf_f32m1(_sum, 1.f / area, vl);
                            __riscv_vse32_v_f32m1(outptr + j * packn, _avg, vl);
                        }

                        outptr += outw * packn;
                    }
                }
            }
            else // if (avgpool_count_include_pad == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const Mat m = bottom_blob_bordered.channel(q);
                    float* outptr = top_blob.channel(q);

                    const float inv_maxk = 1.f / maxk;

                    for (int i = 0; i < outh; i++)
                    {
                        for (int j = 0; j < outw; j++)
                        {
                            const float* sptr = m.row(i * stride_h) + j * stride_w * packn;

                            vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);

                            for (int k = 0; k < maxk; k++)
                            {
                                vfloat32m1_t _val = __riscv_vle32_v_f32m1(sptr + space_ofs[k] * packn, vl);
                                _sum = __riscv_vfadd_vv_f32m1(_sum, _val, vl);
                            }

                            vfloat32m1_t _avg = __riscv_vfmul_vf_f32m1(_sum, inv_maxk, vl);
                            __riscv_vse32_v_f32m1(outptr + j * packn, _avg, vl);
                        }

                        outptr += outw * packn;
                    }
                }
            }
        }

        return 0;
    }
#endif // __riscv_vector

    return Pooling::forward(bottom_blob, top_blob, opt);
}

} // namespace ncnn
