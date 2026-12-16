// Copyright 2026 <pchar.cn> futz12
// SPDX-License-Identifier: BSD-3-Clause

// register-aware bf16 binaryop: the packed coefficients repeat every elempack
// elements.  The baseline keeps them in a short vector and loops one packed
// vector at a time, leaving 24 of the 32 lanes of the f32m8 chain idle.  The
// register-aware variants replicate the coefficients inside the register file
// (vset, no gather/vslideup) and flatten the loop so wide loads stay contiguous.
//   NCNN_RVV_BINARYOP_BF16S_FLAT = 1 : baseline (set 1 to fall back)
//                               = 2 : L=8/NR=1, one f32m8 chain (8 vregs)
//                               = 3 : L=8/NR=2, two f32m8 chains (16 vregs)
// Budget: L*NR + R_op <= 32 (K230/C908: VLEN=128, 32 vregs).
#ifndef NCNN_RVV_BINARYOP_BF16S_FLAT
#define NCNN_RVV_BINARYOP_BF16S_FLAT 2
#endif
#if __riscv_vector && !defined(__riscv_xtheadvector) && NCNN_RVV_BINARYOP_BF16S_FLAT != 1
#define NCNN_RVV_BINARYOP_BF16S_FLAT_ON 1
#else
#define NCNN_RVV_BINARYOP_BF16S_FLAT_ON 0
#endif

#if NCNN_RVV_BINARYOP_BF16S_FLAT_ON
// replicate the elempack bf16 coefficients over all 32 lanes of a f32m8 vector
static inline vfloat32m8_t binaryop_bf16s_bcast_m8(const unsigned short* p, size_t vl16)
{
    vfloat32m2_t s = bfloat2float_rvv(__riscv_vle16_v_u16m1(p, vl16), vl16);
    vfloat32m1_t s0 = __riscv_vget_v_f32m2_f32m1(s, 0);
    vfloat32m1_t s1 = __riscv_vget_v_f32m2_f32m1(s, 1);
    vfloat32m8_t v = __riscv_vundefined_f32m8();
    v = __riscv_vset_v_f32m1_f32m8(v, 0, s0);
    v = __riscv_vset_v_f32m1_f32m8(v, 1, s1);
    v = __riscv_vset_v_f32m1_f32m8(v, 2, s0);
    v = __riscv_vset_v_f32m1_f32m8(v, 3, s1);
    v = __riscv_vset_v_f32m1_f32m8(v, 4, s0);
    v = __riscv_vset_v_f32m1_f32m8(v, 5, s1);
    v = __riscv_vset_v_f32m1_f32m8(v, 6, s0);
    v = __riscv_vset_v_f32m1_f32m8(v, 7, s1);
    return v;
}

// build [s0 s0 s1 s1 s2 s2 s3 s3] m1 groups for the pack1-b broadcast path
static inline vfloat32m8_t binaryop_bf16s_bcast4_m8(const unsigned short* p, int count, size_t vl16, int groups)
{
    const size_t vl1 = __riscv_vsetvl_e32m1(4);
    vfloat32m8_t v = __riscv_vundefined_f32m8();
    // vset requires a compile-time constant index: macro-expand the 8 groups
#define NCNN_RVV_BINOP_BF16S_SET(G, I)                                                       \
    {                                                                                         \
        const float b = (I < count) ? bfloat16_to_float32(p[I]) : 0.f;                        \
        const vfloat32m1_t s = __riscv_vfmv_v_f_f32m1(b, vl1);                                \
        v = __riscv_vset_v_f32m1_f32m8(v, G, s);                                              \
    }
    NCNN_RVV_BINOP_BF16S_SET(0, 0)
    NCNN_RVV_BINOP_BF16S_SET(1, 0)
    NCNN_RVV_BINOP_BF16S_SET(2, 1)
    NCNN_RVV_BINOP_BF16S_SET(3, 1)
    NCNN_RVV_BINOP_BF16S_SET(4, 2)
    NCNN_RVV_BINOP_BF16S_SET(5, 2)
    NCNN_RVV_BINOP_BF16S_SET(6, 3)
    NCNN_RVV_BINOP_BF16S_SET(7, 3)
#undef NCNN_RVV_BINOP_BF16S_SET
    (void)vl16;
    (void)groups;
    return v;
}
#endif // NCNN_RVV_BINARYOP_BF16S_FLAT_ON

#if NCNN_RUNTIME_CPU && NCNN_ZVFBFMIN && __riscv_vector && !__riscv_zvfbfmin
void binary_op_vector_bf16s_zvfbfmin(const unsigned short* ptr, const unsigned short* ptr1, unsigned short* outptr, int aw, int bw, int ap, int bp, int op_type);
void binary_op_vector_scalar_b_bf16s_zvfbfmin(const unsigned short* ptr, float b, unsigned short* outptr, int size, int op_type);
#endif

template<typename Op>
static void binary_op_vector_no_broadcast_bf16s(const unsigned short* ptr, const unsigned short* ptr1, unsigned short* outptr, int size)
{
    const Op op;

#if __riscv_vector
    int n = size;
    while (n > 0)
    {
        size_t vl = __riscv_vsetvl_e16m4(n);
        vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);
        vfloat32m8_t _p1 = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr1, vl), vl);
        vfloat32m8_t _outp = op(_p, _p1, vl);
        __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(_outp, vl), vl);
        n -= vl;
        ptr += vl;
        ptr1 += vl;
        outptr += vl;
    }
#else
    for (int i = 0; i < size; i++)
    {
        *outptr = float32_to_bfloat16(op(bfloat16_to_float32(*ptr), bfloat16_to_float32(*ptr1)));
        ptr += 1;
        ptr1 += 1;
        outptr += 1;
    }
#endif
}

template<typename Op>
static void binary_op_vector_scalar_b_bf16s(const unsigned short* ptr, float b, unsigned short* outptr, int size)
{
    const Op op;

#if __riscv_vector
    int n = size;
    while (n > 0)
    {
        size_t vl = __riscv_vsetvl_e16m4(n);
        vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);
        vfloat32m8_t _outp = op(_p, b, vl);
        __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(_outp, vl), vl);
        n -= vl;
        ptr += vl;
        outptr += vl;
    }
#else
    for (int i = 0; i < size; i++)
    {
        *outptr = float32_to_bfloat16(op(bfloat16_to_float32(*ptr), b));
        ptr += 1;
        outptr += 1;
    }
#endif
}

template<typename Op>
static void binary_op_vector_broadcast_b_bf16s(const unsigned short* ptr, const unsigned short* ptr1, unsigned short* outptr, int size, int elempack)
{
    if (elempack == 1)
    {
        // broadcast single b
        return binary_op_vector_scalar_b_bf16s<Op>(ptr, bfloat16_to_float32(*ptr1), outptr, size);
    }

#if __riscv_vector
    const Op op;

    // b holds one packed vector, repeated for every w position
#if !NCNN_RVV_BINARYOP_BF16S_FLAT_ON
    const size_t vl = __riscv_vsetvl_e16m4(elempack);
#endif
#if NCNN_RVV_BINARYOP_BF16S_FLAT_ON
    // layout co-design: replicate the elempack coefficients into a f32m8 and
    // flatten w*elempack into contiguous wide loads (32 bf16 per iteration)
    const size_t vl1 = __riscv_vsetvl_e16m1(elempack);
    vfloat32m8_t _bx = binaryop_bf16s_bcast_m8(ptr1, vl1);

    int n = size;
#if NCNN_RVV_BINARYOP_BF16S_FLAT == 3
    // L=8, NR=2: two independent flat chains, 16 vregs of live f32 data
    const size_t vl2 = __riscv_vsetvl_e16m4(32);
    while (n >= 64)
    {
        vfloat32m8_t _p0 = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl2), vl2);
        vfloat32m8_t _p1 = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr + 32, vl2), vl2);
        __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(op(_p0, _bx, vl2), vl2), vl2);
        __riscv_vse16_v_u16m4(outptr + 32, float2bfloat_rvv(op(_p1, _bx, vl2), vl2), vl2);
        ptr += 64;
        outptr += 64;
        n -= 64;
    }
#endif
    while (n > 0)
    {
        size_t vlw = __riscv_vsetvl_e16m4(n);
        vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vlw), vlw);
        __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(op(_p, _bx, vlw), vlw), vlw);
        ptr += vlw;
        outptr += vlw;
        n -= vlw;
    }
#else
    vfloat32m8_t _bx = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr1, vl), vl);

    int n = size;
    while (n > 0)
    {
        vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);
        vfloat32m8_t _outp = op(_p, _bx, vl);
        __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(_outp, vl), vl);
        n -= vl;
        ptr += vl;
        outptr += vl;
    }
#endif
#endif // __riscv_vector
}

template<typename Op>
static void binary_op_vector_broadcast_a_bf16s(const unsigned short* ptr, const unsigned short* ptr1, unsigned short* outptr, int size, int elempack)
{
    const Op op;

    const float a = bfloat16_to_float32(*ptr);

#if __riscv_vector
    if (elempack == 1)
    {
        // broadcast single a
        int n = size;
        while (n > 0)
        {
            size_t vl = __riscv_vsetvl_e16m4(n);
            vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr1, vl), vl);
            vfloat32m8_t _outp = op(a, _p, vl);
            __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(_outp, vl), vl);
            n -= vl;
            ptr1 += vl;
            outptr += vl;
        }
        return;
    }

    // a holds one packed vector, repeated for every w position
#if !NCNN_RVV_BINARYOP_BF16S_FLAT_ON
    const size_t vl = __riscv_vsetvl_e16m4(elempack);
#endif
#if NCNN_RVV_BINARYOP_BF16S_FLAT_ON
    const size_t vl1 = __riscv_vsetvl_e16m1(elempack);
    vfloat32m8_t _ax = binaryop_bf16s_bcast_m8(ptr, vl1);

    int n = size;
#if NCNN_RVV_BINARYOP_BF16S_FLAT == 3
    const size_t vl2 = __riscv_vsetvl_e16m4(32);
    while (n >= 64)
    {
        vfloat32m8_t _p0 = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr1, vl2), vl2);
        vfloat32m8_t _p1 = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr1 + 32, vl2), vl2);
        __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(op(_ax, _p0, vl2), vl2), vl2);
        __riscv_vse16_v_u16m4(outptr + 32, float2bfloat_rvv(op(_ax, _p1, vl2), vl2), vl2);
        ptr1 += 64;
        outptr += 64;
        n -= 64;
    }
#endif
    while (n > 0)
    {
        size_t vlw = __riscv_vsetvl_e16m4(n);
        vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr1, vlw), vlw);
        __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(op(_ax, _p, vlw), vlw), vlw);
        ptr1 += vlw;
        outptr += vlw;
        n -= vlw;
    }
#else
    vfloat32m8_t _ax = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);

    int n = size;
    while (n > 0)
    {
        vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr1, vl), vl);
        vfloat32m8_t _outp = op(_ax, _p, vl);
        __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(_outp, vl), vl);
        n -= vl;
        ptr1 += vl;
        outptr += vl;
    }
#endif
#else
    for (int i = 0; i < size; i++)
    {
        *outptr = float32_to_bfloat16(op(a, bfloat16_to_float32(*ptr1)));
        ptr1 += 1;
        outptr += 1;
    }
#endif
}

template<typename Op>
static void binary_op_vector_broadcast_pb_bf16s(const unsigned short* ptr, const unsigned short* ptr1, unsigned short* outptr, int w, int elempack)
{
    const Op op;

#if __riscv_vector
    // if (elempack == packn)
    {
#if NCNN_RVV_BINARYOP_BF16S_FLAT_ON
        // L=8/NR=4: four w positions in one flat wide iteration.  The 4 pack1
        // scalars are replicated inside the register file (no gather/vslideup),
        // so the 32-lane f32m8 chain covers contiguous bf16 loads.
        while (w > 0)
        {
            const int cnt = w > 4 ? 4 : w;
            vfloat32m8_t _bx = binaryop_bf16s_bcast4_m8(ptr1, cnt, 8, 8);
            const size_t vl = __riscv_vsetvl_e16m4(cnt * elempack);
            vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);
            __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(op(_p, _bx, vl), vl), vl);
            ptr += cnt * elempack;
            ptr1 += cnt;
            outptr += cnt * elempack;
            w -= cnt;
        }
#else
        const size_t vl = __riscv_vsetvl_e16m4(elempack);
        for (int i = 0; i < w; i++)
        {
            vfloat32m8_t _p = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);
            vfloat32m8_t _outp = op(_p, bfloat16_to_float32(*ptr1), vl);
            __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(_outp, vl), vl);
            ptr += vl;
            ptr1 += 1;
            outptr += vl;
        }
#endif
    }
#endif // __riscv_vector
}

template<typename Op>
static void binary_op_vector_broadcast_pb_b_bf16s(const unsigned short* ptr, const unsigned short* ptr1, unsigned short* outptr, int w, int elempack)
{
    binary_op_vector_scalar_b_bf16s<Op>(ptr, bfloat16_to_float32(*ptr1), outptr, w * elempack);
}

template<typename Op>
static void binary_op_vector_broadcast_pb_a_bf16s(const unsigned short* ptr, const unsigned short* ptr1, unsigned short* outptr, int w, int elempack)
{
    const Op op;

#if __riscv_vector
    // if (elempack == packn)
    {
#if NCNN_RVV_BINARYOP_BF16S_FLAT_ON
        // L=8/NR=4: replicate the packed a vector and 4 pack1 b scalars, then
        // store 4 w positions with one contiguous wide store.
        const size_t vl1 = __riscv_vsetvl_e16m1(elempack);
        vfloat32m8_t _ax = binaryop_bf16s_bcast_m8(ptr, vl1);
        while (w > 0)
        {
            const int cnt = w > 4 ? 4 : w;
            vfloat32m8_t _bs = binaryop_bf16s_bcast4_m8(ptr1, cnt, 8, 8);
            const size_t vl = __riscv_vsetvl_e16m4(cnt * elempack);
            __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(op(_ax, _bs, vl), vl), vl);
            ptr1 += cnt;
            outptr += cnt * elempack;
            w -= cnt;
        }
#else
        const size_t vl = __riscv_vsetvl_e16m4(elempack);
        vfloat32m8_t _ax = bfloat2float_rvv(__riscv_vle16_v_u16m4(ptr, vl), vl);
        for (int i = 0; i < w; i++)
        {
            vfloat32m8_t _outp = op(_ax, bfloat16_to_float32(*ptr1), vl);
            __riscv_vse16_v_u16m4(outptr, float2bfloat_rvv(_outp, vl), vl);
            ptr1 += 1;
            outptr += vl;
        }
#endif
    }
#endif // __riscv_vector
}

template<typename Op>
static void binary_op_vector_bf16s(const unsigned short* ptr, const unsigned short* ptr1, unsigned short* outptr, int aw, int bw, int ap, int bp)
{
    const int w = std::max(aw, bw);
    const int elempack = std::max(ap, bp);
    const int size = w * elempack;

    if (ap == bp)
    {
        if (aw == bw)
        {
            // no broadcast
            return binary_op_vector_no_broadcast_bf16s<Op>(ptr, ptr1, outptr, size);
        }

        if (bw == 1)
        {
            // broadcast single b
            return binary_op_vector_broadcast_b_bf16s<Op>(ptr, ptr1, outptr, size, elempack);
        }

        if (aw == 1)
        {
            // broadcast single a
            return binary_op_vector_broadcast_a_bf16s<Op>(ptr, ptr1, outptr, size, elempack);
        }
    }

    if (bp == 1)
    {
        if (aw == bw)
        {
            // broadcast pack1 b
            return binary_op_vector_broadcast_pb_bf16s<Op>(ptr, ptr1, outptr, w, elempack);
        }

        if (bw == 1)
        {
            // broadcast pack1 single b
            return binary_op_vector_broadcast_pb_b_bf16s<Op>(ptr, ptr1, outptr, w, elempack);
        }

        if (aw == 1)
        {
            // broadcast single a and pack1 b
            return binary_op_vector_broadcast_pb_a_bf16s<Op>(ptr, ptr1, outptr, w, elempack);
        }
    }

    // shall never reach here
}
