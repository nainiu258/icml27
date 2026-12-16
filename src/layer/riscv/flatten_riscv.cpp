// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "flatten_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "riscv_usability.h"

#include "cpu.h"

namespace ncnn {

#if __riscv_vector && NCNN_RVV_MISC_LMULX
// register-aware flatten of a packed blob: [n][packn] -> [packn][n].
// A 4-field segment load de-interleaves the packn channels and the four
// stores become contiguous instead of strided (vsse32). nf * LMUL = L
// (4 for m1x4, 8 for m2x4) is capped at 8 by the RVV segment constraint,
// so L is also the register budget: L * NR + R_op = L <= 32.
#if NCNN_RVV_MISC_LMUL == 8
static void flatten_packn_to_1_rvv(const float* ptr, float* outptr, int n, int stride)
{
    int i = 0;
    while (i < n)
    {
        size_t vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2x4_t _p = __riscv_vlseg4e32_v_f32m2x4(ptr + i * 4, vl);
        __riscv_vse32_v_f32m2(outptr + i, __riscv_vget_v_f32m2x4_f32m2(_p, 0), vl);
        __riscv_vse32_v_f32m2(outptr + i + stride, __riscv_vget_v_f32m2x4_f32m2(_p, 1), vl);
        __riscv_vse32_v_f32m2(outptr + i + stride * 2, __riscv_vget_v_f32m2x4_f32m2(_p, 2), vl);
        __riscv_vse32_v_f32m2(outptr + i + stride * 3, __riscv_vget_v_f32m2x4_f32m2(_p, 3), vl);
        i += vl;
    }
}
#else  // NCNN_RVV_MISC_LMUL == 4
static void flatten_packn_to_1_rvv(const float* ptr, float* outptr, int n, int stride)
{
    int i = 0;
    while (i < n)
    {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1x4_t _p = __riscv_vlseg4e32_v_f32m1x4(ptr + i * 4, vl);
        __riscv_vse32_v_f32m1(outptr + i, __riscv_vget_v_f32m1x4_f32m1(_p, 0), vl);
        __riscv_vse32_v_f32m1(outptr + i + stride, __riscv_vget_v_f32m1x4_f32m1(_p, 1), vl);
        __riscv_vse32_v_f32m1(outptr + i + stride * 2, __riscv_vget_v_f32m1x4_f32m1(_p, 2), vl);
        __riscv_vse32_v_f32m1(outptr + i + stride * 3, __riscv_vget_v_f32m1x4_f32m1(_p, 3), vl);
        i += vl;
    }
}
#endif // NCNN_RVV_MISC_LMUL
#endif // __riscv_vector && NCNN_RVV_MISC_LMULX

Flatten_riscv::Flatten_riscv()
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

#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

int Flatten_riscv::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    int elembits = bottom_blob.elembits();

    if (elembits == 8)
        return forward_int8(bottom_blob, top_blob, opt);

#if NCNN_ZFH
    if (opt.use_fp16_storage && elembits == 16)
        return forward_bf16s_fp16s(bottom_blob, top_blob, opt);
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_bf16s_fp16s(bottom_blob, top_blob, opt);
#endif

    int dims = bottom_blob.dims;

    if (dims == 1)
    {
        top_blob = bottom_blob;
        return 0;
    }

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#endif

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;
    int size = w * h * d;

    int total = size * channels * elempack;

    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout)
    {
        out_elempack = total % packn == 0 ? packn : 1;
    }
#endif
    size_t out_elemsize = elemsize / elempack * out_elempack;

    if (out_elempack == 1)
    {
        return Flatten::forward(bottom_blob, top_blob, opt);
    }

    if (dims == 2 && elempack == 1) // out_elempack == packn
    {
        top_blob = bottom_blob;
        top_blob.dims = 1;
        top_blob.w = total / out_elempack;
        top_blob.h = 1;
        top_blob.cstep = bottom_blob.cstep / out_elempack;
        top_blob.elemsize = out_elemsize;
        top_blob.elempack = out_elempack;
        return 0;
    }

    top_blob.create(total / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    if (dims == 2)
    {
#if __riscv_vector
        if (elempack == packn) // out_elempack == packn
        {
#if NCNN_RVV_MISC_LMULX
            if (packn == 4)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < h; i++)
                {
                    const float* ptr = bottom_blob.row(i);
                    float* outptr = (float*)top_blob + w * i * packn;
                    flatten_packn_to_1_rvv(ptr, outptr, w, w);
                }
            }
            else
#endif
            {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                const float* ptr = bottom_blob.row(i);
                float* outptr = (float*)top_blob + w * i * packn;

                int n = w * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr, vl);
                    __riscv_vsse32_v_f32m1(outptr, w * sizeof(float), _p, vl);

                    ptr += vl;
                    outptr += 1;
                    n -= vl;
                }
            }
            }
        }
#endif // __riscv_vector
    }

    if (dims == 3 || dims == 4)
    {
#if __riscv_vector
        if (elempack == packn) // out_elempack == packn
        {
#if NCNN_RVV_MISC_LMULX
            if (packn == 4)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const float* ptr = bottom_blob.channel(q);
                    float* outptr = (float*)top_blob + size * q * packn;
                    flatten_packn_to_1_rvv(ptr, outptr, size, size);
                }
            }
            else
#endif
            {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const float* ptr = bottom_blob.channel(q);
                float* outptr = (float*)top_blob + size * q * packn;

                int n = size * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1_t _p = __riscv_vle32_v_f32m1(ptr, vl);
                    __riscv_vsse32_v_f32m1(outptr, size * sizeof(float), _p, vl);

                    ptr += vl;
                    outptr += 1;
                    n -= vl;
                }
            }
            }
        }
#endif // __riscv_vector

        if (elempack == 1) // out_elempack == packn
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const float* ptr = bottom_blob.channel(q);
                float* outptr = (float*)top_blob + size * q;

#if __riscv_vector
                int n = size * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m8(n);

                    vfloat32m8_t _p = __riscv_vle32_v_f32m8(ptr, vl);
                    __riscv_vse32_v_f32m8(outptr, _p, vl);

                    ptr += vl;
                    outptr += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    *outptr++ = *ptr++;
                }
#endif // __riscv_vector
            }
        }
    }

    return 0;
}

int Flatten_riscv::forward_bf16s_fp16s(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    int dims = bottom_blob.dims;

    if (dims == 1)
    {
        top_blob = bottom_blob;
        return 0;
    }

#if __riscv_vector
    const int packn = csrr_vlenb() / 2;
#endif

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;
    int size = w * h * d;

    int total = size * channels * elempack;

    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout)
    {
        out_elempack = total % packn == 0 ? packn : 1;
    }
#endif
    size_t out_elemsize = elemsize / elempack * out_elempack;

    if (out_elempack == 1)
    {
        return Flatten::forward(bottom_blob, top_blob, opt);
    }

    if (dims == 2 && elempack == 1) // out_elempack == packn
    {
        top_blob = bottom_blob;
        top_blob.dims = 1;
        top_blob.w = total / out_elempack;
        top_blob.h = 1;
        top_blob.cstep = bottom_blob.cstep / out_elempack;
        top_blob.elemsize = out_elemsize;
        top_blob.elempack = out_elempack;
        return 0;
    }

    top_blob.create(total / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    if (dims == 2)
    {
#if __riscv_vector
        if (elempack == packn) // out_elempack == packn
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                const unsigned short* ptr = bottom_blob.row<unsigned short>(i);
                unsigned short* outptr = (unsigned short*)top_blob + w * i * packn;

                int n = w * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1_t _p = __riscv_vle16_v_u16m1(ptr, vl);
                    __riscv_vsse16_v_u16m1(outptr, w * sizeof(unsigned short), _p, vl);

                    ptr += vl;
                    outptr += 1;
                    n -= vl;
                }
            }
        }
#endif // __riscv_vector
    }

    if (dims == 3 || dims == 4)
    {
#if __riscv_vector
        if (elempack == packn) // out_elempack == packn
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const unsigned short* ptr = bottom_blob.channel(q);
                unsigned short* outptr = (unsigned short*)top_blob + size * q * packn;

                int n = size * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1_t _p = __riscv_vle16_v_u16m1(ptr, vl);
                    __riscv_vsse16_v_u16m1(outptr, size * sizeof(unsigned short), _p, vl);

                    ptr += vl;
                    outptr += 1;
                    n -= vl;
                }
            }
        }
#endif // __riscv_vector

        if (elempack == 1) // out_elempack == packn
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const unsigned short* ptr = bottom_blob.channel(q);
                unsigned short* outptr = (unsigned short*)top_blob + size * q;

#if __riscv_vector
                int n = size * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m8(n);

                    vuint16m8_t _p = __riscv_vle16_v_u16m8(ptr, vl);
                    __riscv_vse16_v_u16m8(outptr, _p, vl);

                    ptr += vl;
                    outptr += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    *outptr++ = *ptr++;
                }
#endif // __riscv_vector
            }
        }
    }

    return 0;
}

int Flatten_riscv::forward_int8(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    int dims = bottom_blob.dims;

    if (dims == 1)
    {
        top_blob = bottom_blob;
        return 0;
    }

#if __riscv_vector
    const int packn = csrr_vlenb() / 1;
#endif

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;
    int size = w * h * d;

    int total = size * channels * elempack;

    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout)
    {
        out_elempack = total % packn == 0 ? packn : 1;
    }
#endif
    size_t out_elemsize = elemsize / elempack * out_elempack;

    if (out_elempack == 1)
    {
        return Flatten::forward(bottom_blob, top_blob, opt);
    }

    if (dims == 2 && elempack == 1) // out_elempack == packn
    {
        top_blob = bottom_blob;
        top_blob.dims = 1;
        top_blob.w = total / out_elempack;
        top_blob.h = 1;
        top_blob.cstep = bottom_blob.cstep / out_elempack;
        top_blob.elemsize = out_elemsize;
        top_blob.elempack = out_elempack;
        return 0;
    }

    top_blob.create(total / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    if (dims == 2)
    {
#if __riscv_vector
        if (elempack == packn) // out_elempack == packn
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                const signed char* ptr = bottom_blob.row<signed char>(i);
                signed char* outptr = (signed char*)top_blob + w * i * packn;

                int n = w * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e8m1(n);

                    vint8m1_t _p = __riscv_vle8_v_i8m1(ptr, vl);
                    __riscv_vsse8_v_i8m1(outptr, w * sizeof(unsigned char), _p, vl);

                    ptr += vl;
                    outptr += 1;
                    n -= vl;
                }
            }
        }
#endif // __riscv_vector
    }

    if (dims == 3 || dims == 4)
    {
#if __riscv_vector
        if (elempack == packn) // out_elempack == packn
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const signed char* ptr = bottom_blob.channel(q);
                signed char* outptr = (signed char*)top_blob + size * q * packn;

                int n = size * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e8m1(n);

                    vint8m1_t _p = __riscv_vle8_v_i8m1(ptr, vl);
                    __riscv_vsse8_v_i8m1(outptr, size * sizeof(signed char), _p, vl);

                    ptr += vl;
                    outptr += 1;
                    n -= vl;
                }
            }
        }
#endif // __riscv_vector

        if (elempack == 1) // out_elempack == packn
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const signed char* ptr = bottom_blob.channel(q);
                signed char* outptr = (signed char*)top_blob + size * q;

#if __riscv_vector
                int n = size * elempack;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e8m8(n);

                    vint8m8_t _p = __riscv_vle8_v_i8m8(ptr, vl);
                    __riscv_vse8_v_i8m8(outptr, _p, vl);

                    ptr += vl;
                    outptr += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    *outptr++ = *ptr++;
                }
#endif // __riscv_vector
            }
        }
    }

    return 0;
}

} // namespace ncnn
