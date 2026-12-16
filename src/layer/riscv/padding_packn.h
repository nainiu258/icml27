// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#define _PADDING_PACKN_RVV(SEW, TSEW, LMUL, T, VT)                                                                                          \
    static void padding_constant_packn_##VT##_rvv(const Mat& src, Mat& dst, int top, int bottom, int left, int right, v##VT##m##LMUL##_t v) \
    {                                                                                                                                       \
        const int packn = csrr_vlenb() / sizeof(T);                                                                                         \
        const size_t vl = __riscv_vsetvl_e##SEW##m##LMUL(packn);                                                                            \
                                                                                                                                            \
        const T* ptr = src;                                                                                                                 \
        T* outptr = dst;                                                                                                                    \
                                                                                                                                            \
        /* fill top */                                                                                                                      \
        for (int y = 0; y < top; y++)                                                                                                       \
        {                                                                                                                                   \
            for (int x = 0; x < dst.w; x++)                                                                                                 \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, v, vl);                                                                        \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
        }                                                                                                                                   \
        /* fill center */                                                                                                                   \
        for (int y = 0; y < src.h; y++)                                                                                                     \
        {                                                                                                                                   \
            for (int x = 0; x < left; x++)                                                                                                  \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, v, vl);                                                                        \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < src.w; x++)                                                                                                 \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr, vl);                                                      \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                ptr += packn;                                                                                                               \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < right; x++)                                                                                                 \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, v, vl);                                                                        \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
        }                                                                                                                                   \
        /* fill bottom */                                                                                                                   \
        for (int y = 0; y < bottom; y++)                                                                                                    \
        {                                                                                                                                   \
            for (int x = 0; x < dst.w; x++)                                                                                                 \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, v, vl);                                                                        \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
        }                                                                                                                                   \
    }                                                                                                                                       \
                                                                                                                                            \
    static void padding_replicate_packn_##VT##_rvv(const Mat& src, Mat& dst, int top, int bottom, int left, int right)                      \
    {                                                                                                                                       \
        const int packn = csrr_vlenb() / sizeof(T);                                                                                         \
        const size_t vl = __riscv_vsetvl_e##SEW##m##LMUL(packn);                                                                            \
                                                                                                                                            \
        const T* ptr = src;                                                                                                                 \
        T* outptr = dst;                                                                                                                    \
                                                                                                                                            \
        /* fill top */                                                                                                                      \
        for (int y = 0; y < top; y++)                                                                                                       \
        {                                                                                                                                   \
            const T* ptr0 = ptr;                                                                                                            \
            v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0, vl);                                                         \
            for (int x = 0; x < left; x++)                                                                                                  \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < src.w; x++)                                                                                                 \
            {                                                                                                                               \
                _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0, vl);                                                                        \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                ptr0 += packn;                                                                                                              \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < right; x++)                                                                                                 \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
        }                                                                                                                                   \
        /* fill center */                                                                                                                   \
        for (int y = 0; y < src.h; y++)                                                                                                     \
        {                                                                                                                                   \
            v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr, vl);                                                          \
            for (int x = 0; x < left; x++)                                                                                                  \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < src.w; x++)                                                                                                 \
            {                                                                                                                               \
                _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr, vl);                                                                         \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                ptr += packn;                                                                                                               \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < right; x++)                                                                                                 \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
        }                                                                                                                                   \
        /* fill bottom */                                                                                                                   \
        ptr -= src.w * packn;                                                                                                               \
        for (int y = 0; y < bottom; y++)                                                                                                    \
        {                                                                                                                                   \
            const T* ptr0 = ptr;                                                                                                            \
            v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0, vl);                                                         \
            for (int x = 0; x < left; x++)                                                                                                  \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < src.w; x++)                                                                                                 \
            {                                                                                                                               \
                _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0, vl);                                                                        \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                ptr0 += packn;                                                                                                              \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < right; x++)                                                                                                 \
            {                                                                                                                               \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
        }                                                                                                                                   \
    }                                                                                                                                       \
                                                                                                                                            \
    static void padding_reflect_packn_##VT##_rvv(const Mat& src, Mat& dst, int top, int bottom, int left, int right)                        \
    {                                                                                                                                       \
        const int packn = csrr_vlenb() / sizeof(T);                                                                                         \
        const size_t vl = __riscv_vsetvl_e##SEW##m##LMUL(packn);                                                                            \
                                                                                                                                            \
        const T* ptr = src;                                                                                                                 \
        T* outptr = dst;                                                                                                                    \
                                                                                                                                            \
        /* fill top */                                                                                                                      \
        ptr += top * src.w * packn;                                                                                                         \
        for (int y = 0; y < top; y++)                                                                                                       \
        {                                                                                                                                   \
            const T* ptr0 = ptr;                                                                                                            \
            for (int x = 0; x < left; x++)                                                                                                  \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0 + (left - x) * packn, vl);                                \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < src.w; x++)                                                                                                 \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0, vl);                                                     \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                ptr0 += packn;                                                                                                              \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < right; x++)                                                                                                 \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0 - packn * 2 - x * packn, vl);                             \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            ptr -= src.w * packn;                                                                                                           \
        }                                                                                                                                   \
        /* fill center */                                                                                                                   \
        for (int y = 0; y < src.h; y++)                                                                                                     \
        {                                                                                                                                   \
            for (int x = 0; x < left; x++)                                                                                                  \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr + (left - x) * packn, vl);                                 \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < src.w; x++)                                                                                                 \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr, vl);                                                      \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                ptr += packn;                                                                                                               \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < right; x++)                                                                                                 \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr - packn * 2 - x * packn, vl);                              \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
        }                                                                                                                                   \
        /* fill bottom */                                                                                                                   \
        ptr -= 2 * src.w * packn;                                                                                                           \
        for (int y = 0; y < bottom; y++)                                                                                                    \
        {                                                                                                                                   \
            const T* ptr0 = ptr;                                                                                                            \
            for (int x = 0; x < left; x++)                                                                                                  \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0 + (left - x) * packn, vl);                                \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < src.w; x++)                                                                                                 \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0, vl);                                                     \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                ptr0 += packn;                                                                                                              \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            for (int x = 0; x < right; x++)                                                                                                 \
            {                                                                                                                               \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr0 - packn * 2 - x * packn, vl);                             \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                                       \
                outptr += packn;                                                                                                            \
            }                                                                                                                               \
            ptr -= src.w * packn;                                                                                                           \
        }                                                                                                                                   \
    }

_PADDING_PACKN_RVV(32, f32, 1, float, float32)
_PADDING_PACKN_RVV(16, u16, 1, unsigned short, uint16)
_PADDING_PACKN_RVV(8, i8, 1, signed char, int8)

#if NCNN_RVV_LAYOUT_LMULX
// constant padding has a tiny live set (one pad vector + one copy vector), so
// widen it to the full register budget: LMUL groups of packn lanes per iteration.
// The m1 pad pattern (constant or per-channel) is replicated into every group.
#define _PADDING_REP4(TSEW, VT, LMUL, r, p)          \
    r = __riscv_vset_v_##TSEW##m1_##TSEW##m##LMUL(r, 0, p); \
    r = __riscv_vset_v_##TSEW##m1_##TSEW##m##LMUL(r, 1, p); \
    r = __riscv_vset_v_##TSEW##m1_##TSEW##m##LMUL(r, 2, p); \
    r = __riscv_vset_v_##TSEW##m1_##TSEW##m##LMUL(r, 3, p)

#define _PADDING_REP8(TSEW, VT, LMUL, r, p)          \
    _PADDING_REP4(TSEW, VT, LMUL, r, p);             \
    r = __riscv_vset_v_##TSEW##m1_##TSEW##m##LMUL(r, 4, p); \
    r = __riscv_vset_v_##TSEW##m1_##TSEW##m##LMUL(r, 5, p); \
    r = __riscv_vset_v_##TSEW##m1_##TSEW##m##LMUL(r, 6, p); \
    r = __riscv_vset_v_##TSEW##m1_##TSEW##m##LMUL(r, 7, p)

#define _PADDING_WIDE_RVV(SEW, TSEW, LMUL, T, VT, REP)                                                    \
    static void padding_constant_packn_##VT##_rvv_wide(const Mat& src, Mat& dst, int top, int bottom, int left, int right, v##VT##m1_t v) \
    {                                                                                                                   \
        const int packn = csrr_vlenb() / sizeof(T);                                                                     \
        v##VT##m##LMUL##_t rep = __riscv_vlmul_ext_v_##TSEW##m1_##TSEW##m##LMUL(v);                                    \
        REP(TSEW, VT, LMUL, rep, v);                                                                                    \
                                                                                                                        \
        const T* ptr = src;                                                                                             \
        T* outptr = dst;                                                                                                \
                                                                                                                        \
        /* fill top */                                                                                                  \
        for (int y = 0; y < top; y++)                                                                                   \
        {                                                                                                               \
            int n = dst.w * packn;                                                                                      \
            while (n > 0)                                                                                               \
            {                                                                                                           \
                const size_t vl = __riscv_vsetvl_e##SEW##m##LMUL(n);                                                    \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, rep, vl);                                                  \
                outptr += vl;                                                                                           \
                n -= vl;                                                                                                \
            }                                                                                                           \
        }                                                                                                               \
        /* fill center */                                                                                               \
        for (int y = 0; y < src.h; y++)                                                                                 \
        {                                                                                                               \
            int n = left * packn;                                                                                       \
            while (n > 0)                                                                                               \
            {                                                                                                           \
                const size_t vl = __riscv_vsetvl_e##SEW##m##LMUL(n);                                                    \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, rep, vl);                                                  \
                outptr += vl;                                                                                           \
                n -= vl;                                                                                                \
            }                                                                                                           \
            n = src.w * packn;                                                                                          \
            while (n > 0)                                                                                               \
            {                                                                                                           \
                const size_t vl = __riscv_vsetvl_e##SEW##m##LMUL(n);                                                    \
                v##VT##m##LMUL##_t _p = __riscv_vle##SEW##_v_##TSEW##m##LMUL(ptr, vl);                                  \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, _p, vl);                                                   \
                ptr += vl;                                                                                              \
                outptr += vl;                                                                                           \
                n -= vl;                                                                                                \
            }                                                                                                           \
            n = right * packn;                                                                                          \
            while (n > 0)                                                                                               \
            {                                                                                                           \
                const size_t vl = __riscv_vsetvl_e##SEW##m##LMUL(n);                                                    \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, rep, vl);                                                  \
                outptr += vl;                                                                                           \
                n -= vl;                                                                                                \
            }                                                                                                           \
        }                                                                                                               \
        /* fill bottom */                                                                                               \
        for (int y = 0; y < bottom; y++)                                                                                \
        {                                                                                                               \
            int n = dst.w * packn;                                                                                      \
            while (n > 0)                                                                                               \
            {                                                                                                           \
                const size_t vl = __riscv_vsetvl_e##SEW##m##LMUL(n);                                                    \
                __riscv_vse##SEW##_v_##TSEW##m##LMUL(outptr, rep, vl);                                                  \
                outptr += vl;                                                                                           \
                n -= vl;                                                                                                \
            }                                                                                                           \
        }                                                                                                               \
    }

#if NCNN_RVV_LAYOUT_LMUL == 8
_PADDING_WIDE_RVV(32, f32, 8, float, float32, _PADDING_REP8)
_PADDING_WIDE_RVV(16, u16, 8, unsigned short, uint16, _PADDING_REP8)
_PADDING_WIDE_RVV(8, i8, 8, signed char, int8, _PADDING_REP8)
#elif NCNN_RVV_LAYOUT_LMUL == 4
_PADDING_WIDE_RVV(32, f32, 4, float, float32, _PADDING_REP4)
_PADDING_WIDE_RVV(16, u16, 4, unsigned short, uint16, _PADDING_REP4)
_PADDING_WIDE_RVV(8, i8, 4, signed char, int8, _PADDING_REP4)
#endif

#endif // NCNN_RVV_LAYOUT_LMULX
