# Register-Aware LMUL/NR Co-Design for RISC-V Vector Kernels: A Measurement Study on K230

**Draft, December 2026 — working paper**

> Scope note: this manuscript reports a computer-architecture / compiler-optimization
> study. It is *not* an NLP contribution and should not be submitted to ACL (see
> §10 for suitable venues). All numbers come from physical measurements on a K230
> board; no simulated results are used as performance evidence.

---

## Abstract

RISC-V Vector (RVV) exposes a fixed 32-entry vector register file whose width can be
traded against the number of live vectors through the LMUL grouping factor. Choosing
`(LMUL, NR)` — the grouping factor and the number of accumulator columns — therefore
amounts to register allocation at the source level, and the choice is only profitable
when the data layout is co-designed with it. We present a systematic, measurement-driven
study of this *register-aware* transformation on the ncnn inference framework: we first
probe the target hardware to establish the real register budget (32 vector registers,
VLEN = 128 bits), derive the feasible `(LMUL, NR)` envelope, and then sweep **all 198
vectorized kernel files** in two rounds with per-family compile-time switches, validating
every variant by on-board correctness tests and A/B timing. Across 150 operator families
and 190 test binaries, **15 kernel families** yield **53 distinct measured speedups**
above 1.0x, from 1.01x to **5.25x**. Representative wins: deconvolution (5.03x), bf16
binary-op flattening (3.91x), convolution (2.46x), Conv1D (2.11x), instancenorm/pooling
(1.89–1.94x), Winograd (+31.6–45.8% with 7 m4 accumulators), InnerProduct (1.63x by
saturating all 32 registers), and interp (1.42x). Equally important are the negative
results: wider LMUL is *not* monotonically better. Two whole families (depthwise packn,
GEMM main loop) were implemented with the *same* method and regressed at every budget
point, so their switches default back to baseline; m8 causes spills in transcendental
fp32/bf16 kernels (0.86–0.93x), strided kernels regress (crop 0.66–0.78x), and
instruction-count reductions of 60–70% translate into only ~9–11% cycle gain under a
dual-issue model. An ablation isolates the mechanism: coefficient replication alone gives
0.97–1.02x, while adding the co-designed flattened layout gives 3.91x. We distill these
observations into a decision rule: widen LMUL only when the live set fits the probed
budget, the operand stream is contiguous or can be interleaved, and the kernel is
issue-bound rather than bandwidth- or throughput-bound.

**Keywords:** RISC-V Vector, LMUL, register allocation, kernel optimization, ncnn,
measurement study

---

## 1. Introduction

Hand-written intrinsic kernels remain the dominant way neural-network inference
frameworks exploit SIMD extensions. Unlike autovectorization, intrinsics give the
programmer direct control over the vector register file — but that control is usually
exercised informally: a kernel author picks one LMUL for a whole loop and keeps it for
the lifetime of the code. RVV makes this choice unusually consequential, because LMUL
determines how many physical registers one vector value occupies (m1 = 1, m2 = 2,
m4 = 4, m8 = 8) out of a *fixed* 32-entry register file [1]. Doubling LMUL halves the
number of vectors that can be live simultaneously.

This paper studies the resulting allocation problem at source level. We call a kernel
*register-aware* when `(LMUL, NR)` is chosen against an explicit register budget and the
data layout is arranged so that the wider vector load stays contiguous — avoiding
runtime gathers or register shuffles. The central claim is that **the register budget is
a hardware fact that must be probed, not a design parameter to be guessed**, and that
**widening LMUL only pays off when the layout is co-designed and the kernel is
issue-bound**.

Our initial experiments assumed a 16-accumulator budget (leaving half the register file
for operands). A direct probe of the target showed 32 registers and VLEN = 128 bits;
under the corrected budget the same transformation on InnerProduct improves from 1.16x
to 1.63x over the original baseline, and Winograd convolution reaches +31.6–45.8% with
7 m4 accumulators plus 4 registers for the wide A operand. We therefore treat the
budget correction and the negative results with the same weight as the speedups.

Contributions:

1. A hardware-probed register budget and the derived `(LMUL, NR)` feasibility envelope
   for RVV 1.0, replacing the common "reserve half the file" heuristic (§2, §3).
2. A practical transformation pattern — compile-time LMUL/NR switches plus
   `[k][g0..gL-1]` operand interleaving — with an explicit fallback to baseline (§3).
3. An exhaustive corpus-wide sweep: all 198 vectorized kernel files audited against the
   budget, 89 files modified across two rounds (11 + 9 parallel family sweeps), 15
   families with positive speedups, 190/190 on-board correctness tests passing, and A/B
   timing for every reported number (§5, §6).
4. An analytical model explaining why large instruction-count reductions yield small
   cycle gains, and a decision rule derived from positive and negative results — including
   two families where the same method regressed at every budget point (§4, §7).

---

## 2. Background and Motivation

### 2.1 RVV register grouping

RVV 1.0 provides `v0`–`v31`. LMUL groups consecutive registers so that one vector
value spans `LMUL` registers; group start addresses must be LMUL-aligned. With
`VLEN = 128` bits and fp32 (`SEW = 32`), a m1 vector holds `packn = VLEN/32 = 4`
elements, and a m4 value holds 16 elements. The number of simultaneously addressable
register groups is `32/LMUL`, e.g. 8 groups at m4, 4 groups at m8.

### 2.2 Why the budget must be probed

We measure the target directly rather than assuming the architectural maximum is
usable:

| Quantity | Measured | Method |
|---|---|---|
| Vector registers | 32 (`v0`–`v31`) | per-register `vmv.v.i vN` / `vmv.x.s` probes; `v0,v1,v15,v16,v24,v31` all succeed |
| VLEN | 128 bits | `csrr vlenb` = 16; `vsetvl_e32m1` = 4 |
| LMUL occupancy | 1/2/4/8 registers | RVV 1.0 |

A platform quirk worth recording: on the C908 core, `vsetvli zero, zero, e32, m1, ta, ma`
raises an illegal-instruction exception, while `vsetivli` works; all probes use the
latter. `/proc/cpuinfo` reports `rv64imafdcvxthead`, yet standard RVV 1.0 static
binaries execute correctly, which is why we cross-compile with `-march=rv64gcv`.

### 2.3 The naive heuristic and its cost

A natural heuristic is to reserve half the file for operands and temporaries, giving a
16-accumulator budget. Our first im2col GEMM implementation followed it: `(LMUL=1,
NR=16) -> (LMUL=4, NR=4)` with 4-group interleaving, which reduced dynamic instruction
count by ~70% but delivered only +8–16% on the board. Under the probed 32-register
budget, the same kernel family can hold up to 7 m4 accumulators (28 registers) plus one
m4 operand (4 registers). The InnerProduct experiment in §6.2 quantifies the difference:
1.16x under the conservative configuration versus 1.63x when the budget is saturated.

---

## 3. The Register-Aware Method

### 3.1 Budget model

Let `B = 32` be the number of vector registers, `L` the LMUL of accumulator values,
`NR` the number of live accumulator columns, and `R_op` the registers reserved for
operands and temporaries (typically one m4-wide operand vector, `R_op = 4`). Feasibility
requires

```
L * NR + R_op <= B        (1)
```

With `R_op = 4` this gives `NR <= 28, 14, 7, 3` for `L = 1, 2, 4, 8`; when the operand
is a scalar broadcast (`R_op = 0`) the limits become `32, 16, 8, 4`. The inner-product
case has an additional constraint because *each* accumulator needs its own m4 weight
vector per k-step, giving `8 * NR <= 32`, i.e. `NR <= 4`.

### 3.2 Layout co-design

Widening LMUL alone is insufficient. If the wider vector must be assembled from
non-contiguous values, `vslideup`/`vrgather` shuffles or strided loads consume the
issue savings. We therefore interleave `L` channel groups per k-step in the operand
packing stage:

```
[k][g0 packn][g1 packn]...[g(L-1) packn]
```

so the inner loop issues one contiguous `vle32_v_f32mL` and `NR` `vfmacc_vf_f32mL`
instructions per k-step. In im2col GEMM this changed 4 m1 loads + 16 m1 FMAs into
1 m4 load + 4 m4 FMAs. The ablation in the original experiment is decisive: m4 with a
`vslideup` gather gave 375,971 dynamic instructions (only 4% better than m2), while m4
with 4-group interleaving gave 176,145 (−70%).

### 3.3 Implementation discipline

Every transformation is guarded by a compile-time switch with a baseline fallback
(`NCNN_RVV_*` set to 1), and by `!defined(__riscv_xtheadvector)` so the C906
xtheadvector path is untouched. RVV sizeless types cannot be array elements in GCC, so
multi-accumulator variants use compile-time macro expansion with named variables
(`_s0.._s3`) or template recursion rather than `vfloat32m4_t _sum[N]`. Each variant is
validated with the framework's `test_*` binary on the board before timing; any failure is
fixed or the variant is reverted. Eight switch families are used in this study:
`NCNN_RVV_INNERPRODUCT_NR`, `NCNN_RVV_WINOGRAD_GEMM_LMUL/NR`, `NCNN_RVV_BF16S_REGS`,
`NCNN_RVV_LAYOUT_LMUL`, `NCNN_RVV_GEMM_WQ_INT8_PANEL`, `NCNN_RVV_IM2COL_GEMM_LMUL`,
`NCNN_RVV_ATTNNORM_LMUL`, and `NCNN_RVV_ELEMWISE_LMUL`.

### 3.4 Sweep methodology

To cover the kernel corpus systematically, the 198 vectorized files were partitioned
into disjoint families by ownership, with each family assigned an independent build
directory, a distinct on-board binary prefix, and the same protocol: audit live-set and
LMUL usage, implement candidates with fallback switches, validate with `test_*` on the
board, then measure at least 2–3 budget points in alternating A/B rounds. Round 1 ran 11
such family sweeps in parallel over 274 RVV source files and identified 8 profitable
families; Round 2 ran 9 further sweeps covering all 157 previously-unmodified files,
including the 11 pure-m1 compute hot spots that Round 1 had judged "not applicable".
The shared source tree was kept buildable throughout, and a second "all switches off"
library (`build-baseline`) was built to verify the fallback path. All default values are
chosen from measurements, not from the model in §4; the full per-file static budget audit
is available as `docs/budget-audit.tsv`.

---

## 4. Analytical Model: Why Instruction Count Is Not Cycle Count

Assume a 128-bit vector datapath, one vector ALU pipeline, one load port, vector
instruction cost = `LMUL` beats (m1 = 1, m2 = 2, m4 = 4), and scalar cost = 1 slot.
Three bounds: throughput-limited (loads/ALU fully overlap), dual-issue (2 IPC in-order,
central estimate), and single-issue (1 IPC, optimistic upper bound).

Comparable configurations have identical FMA beat counts: baseline 64, m2 64, m4 64.
Thus widening LMUL does not reduce arithmetic work; it reduces *front-end issue*, scalar
loads, and loop overhead. Under the dual-issue model the predicted GEMM-kernel gain is
~+11% despite a −70% instruction-count reduction; under the throughput-limited model it
can be zero. With Amdahl's law and `f = 0.87` for the GEMM inner loop's share of a
convolution forward, `S = 1/((1-f) + f/S_kernel)` gives ~+9% end-to-end, matching the
+8–16% measured on the board (§6) [3].

This model is used only to *interpret* results and generate hypotheses (e.g. "padding is
bandwidth-bound, expect ~1.0x"). All reported speedups are wall-clock A/B measurements
on the physical board.

---

## 5. Experimental Setup

**Platform.** K230 with a C908 core, Ubuntu 23.10, kernel 5.10.4, glibc 2.38, 480 MB
RAM, one CPU online (`nproc = 1`). `/proc/cpuinfo` reports `rv64imafdcvxthead`.

**Toolchain.** `riscv64-unknown-linux-gnu` GCC 15.1.0, `-march=rv64gcv -mabi=lp64d
-static`; static linking avoids sysroot/glibc mismatch. CMake options:
`NCNN_RUNTIME_CPU=OFF`, `NCNN_RVV=ON`, `NCNN_XTHEADVECTOR=OFF`, `NCNN_ZFH=ON`,
`NCNN_ZVFH=ON`, `NCNN_OPENMP=OFF`, `NCNN_SIMPLEOCV=ON`, `NCNN_BUILD_TESTS=ON`.

**Measurement.** Benchmarks call `sched_setaffinity` to bind CPU0, warm up, then time
`iters` forward calls with `CLOCK_MONOTONIC`, reporting the mean per forward and a
checksum of the output. Baseline and optimized variants are *compactly alternated* (base
and opt adjacent, then next round) for at least three rounds; some families used 5–10
rounds. Because up to 11 sweeps ran concurrently on a single-CPU board, absolute timings
are occasionally contaminated; we therefore report same-round adjacent-pair ratios and
never compare absolute values across rounds. Rounds whose baseline/opt fluctuation
exceeded 10% were re-measured. A/B checksums are compared either bit-exactly or within
test tolerance.

**Correctness.** All 190 `test_*` binaries from the final build were uploaded and
executed on the board: 190/190 exit code 0. Both the default optimized build and the
"all switches off" baseline build compile cleanly, so every transformation is verifiably
revertible. `test_squeezenet` initially returned 139 because the model files
(`squeezenet_v1.1.param`, `.param.bin`, `.bin`) were absent at the relative path
`../../examples/`; supplying them fixed it — not a code defect.

**On the use of QEMU.** An early stage used QEMU (`-one-insn-per-tb -d exec`) only to
count dynamic guest instructions for the ablation in §3.2. QEMU wall-clock time and
`rdinstret` were found unusable for vector code (m4 simulation cost distorts timing;
TCG expansion inflates counters), so **no performance claim in this paper relies on
simulation**. The instruction-count ablation is reported as a mechanistic explanation,
not a speedup.

---

## 6. Results

### 6.1 Overview

Table 1 summarizes the positive results; all are physical-board A/B measurements.

**Table 1. Measured speedups on K230 (RVV 1.0, VLEN=128, CPU0-bound, >=3 alternating rounds).**

| Kernel family | Switch (default) | Budget points | Measured speedup | Correctness |
|---|---|---|---|---|
| InnerProduct | `NR=4` | NR=1/2/3/4 m4 accumulators (`8*NR<=32`) | 1024x256: 277->210 us (NR1->4, +32%); vs HEAD 342->210 us = **1.63x**; 512x100 67->49 us (+37%) | 4 NR variants, all pass |
| Winograd conv | `LMUL=4, NR=7` | NR=4/6/7 (`4*NR+4<=32`) | +31.6% (28x28x64->64), +44.9% (14x14x128->128), +45.8% (16x16x32->32); NR=4 +17.8–38.4%, NR=6 worst | 6 tests pass, 0 spill |
| bf16 elementwise (8 kernels) | `REGS=8` | 4 vs 8 vregs | sigmoid 1.14x, clip 1.18–1.20x, relu 1.18–1.19x, hardswish 1.19x | 35 tests pass |
| batchnorm / scale | `LMUL=8` | L=1/4/8 | batchnorm 32x32x64 1.41x, 64x64x128 1.18x; scale 32x32x64 1.36x (1.24x no bias), 64x64x128 1.17x; L=4 1.12–1.27x | covered by 190-test sweep |
| layout (concat, padding) | `LMUL=8` | m1/m4/m8 | concat 64x64x64 1.24x, 32x32x8 **2.41x**; padding 1.01–1.05x | 11 tests x 2 variants pass |
| int8 GEMM | `PANEL=8` | 4-col (~12 vreg) vs 8-col (~20 vreg) | 1.041–1.105x (large-K +10.5%) | 20 gemm*/conv tests pass |
| im2col GEMM | `LMUL=4` | m1/NR16 vs m4/NR4 | conv 8x8x64->64 11.2->10.0 ms = 1.12x (packed shapes +8–16%) | `test_convolution` |
| Global pooling | m8 | m1/scalar vs m8 | packed 1.26–1.30x, unpacked 2.34–5.25x | `test_pooling` |

**Table 2. Round-2 corpus-wide sweep: families with positive speedups** (K230, CPU0-bound,
compact alternating A/B, >=3 rounds; every switch has a `=1` baseline fallback and an
`!defined(__riscv_xtheadvector)` guard).

| Kernel family | Switch (default) | Budget instances | Measured speedup | Correctness |
|---|---|---|---|---|
| conv packed / Conv1D / deconv packed | `CONVPACK_L=4,NR=4`; `CONV1D_L=4,NR=4`; `DECONVPACK_L=2,NR=8` | `L*NR + 16 weight vregs <= 32` | deconv 16x16x32->128 **5.03x**, 8x8x64->64 4.46x; conv 14x14x64->64 k3 **2.46x**, 9x7x65->64 k5 2.37x; Conv1D 256x64->64 **2.11x**, 64x64->128 1.94x | 6 tests pass |
| bf16 binary-op flatten | `BINARYOP_BF16S_FLAT=2` | `L=8,NR=1` (8 vregs) vs `NR=2` (16 vregs) | broadcast b **3.88x**, a 3.91x, pb_a 3.36x, pb_b 2.28x; 4096 shape 3.90x | 19 tests pass |
| instancenorm fp32 / zfh reductions | `INRISCV_LMUL=8`; `{POOLZFH,BNZFH,SCALEZFH,INZFH}_LMUL=8` | L=2/4/8 (`L*NR+R_op<=32`, NR=1) | instancenorm fp32 packed **1.89x** (large 1.56x); pooling zfh unpacked 1.94x, ave packed 1.40x; batchnorm zfh 1.31x, scale zfh 1.30x, instancenorm zfh 1.32x | 10 tests pass |
| interp | `INTERP_VRESIZE_LMUL=8`, `NR=1`, `HRESIZE_M4=0` | L=1/2/4/8, NR=1/3/4/7/8 | bicubic 64x64x16->128x128 **1.423x**, 32x32x64->64x64 1.422x, 28x28x32->56x56 1.399x; bilinear 1.344x | 12 variants pass |
| conv pack1ton | `PACK1TON_LMUL=2, NR=14` | `L*NR+L<=32` | 7x7s2 28x28x3->16 **1.349x**; 3x3s1 1.057x, 7x7s2 1.059x | 5 budget points + default pass |
| layout / cast | `MISC_LMUL=8` | L=1/4/8 | flatten 1.24x, reshape 1.19x, cast fp32->bf16 1.19x, narrow crop 1.03x | 9 tests pass |
| fp32 elementwise P-Z | `EL2_F32_LMUL=4`, `EL2_F32_NR=3` (relu) | `(L=4,NR=2)` optimal; L=2,8 and NR=1..4 tested | SELU 1.107x, ReLU 1.077x, Softplus 1.057x, Power 1.053x, Sigmoid 1.028x, TanH 1.011x | 13 tests pass |

Across both rounds, 53 distinct speedup values above 1.005x are aggregated in the
experiment log: 2 above 5x, 5 in 3–5x, 5 in 2–3x, 5 in 1.5–2x, 12 in 1.3–1.5x,
15 in 1.1–1.3x, and 9 in 1.005–1.1x. Two Round-2 families (depthwise packn, GEMM main
loop) produced only regressions and are discussed in §6.4.

### 6.2 Budget ablation: InnerProduct

Table 3 isolates the effect of the register budget. Each m4 accumulator costs 4
registers and each k-step also needs 4 registers for its m4 weight vector, so `NR <= 4`.

**Table 3. InnerProduct per-forward time (us), 3 alternating rounds, K230.**

| Shape | NR=1 | NR=2 | NR=3 | NR=4 |
|---|---|---|---|---|
| 1024x256 | 277 | 227 | 261 | **210** |
| 512x100 (tail) | 67 | 58 | 66 | **49** |
| 256x128 | 34–41 | 33–80 | 33–39 | **27–39** (noise) |

NR=4 gives +32% / +37% over NR=1, and 1.63x over the original HEAD baseline, whereas
the initial single-accumulator (16-register-assumption) variant gave only +16%. This is
the clearest evidence that the probed budget, not a heuristic reserve, should drive the
choice.

### 6.3 Budget ablation: Winograd convolution

With `TILE_M` raised to `4*packn` (otherwise the m4 block is unreachable), and against a
same-`TILE_M` ablation baseline (ms/forward, 10 forwards averaged):

| Shape | baseline | NR=4 | NR=6 | NR=7 |
|---|---|---|---|---|
| 28x28x64->64 | 7.54 | 6.40 (+17.8%) | 7.11 (+6.0%) | **5.73 (+31.6%)** |
| 14x14x128->128 | 7.38 | 6.19 (+19.1%) | 7.37 (+0.1%) | **5.09 (+44.9%)** |
| 16x16x32->32 | 0.88 | 0.64 (+38.4%) | 0.72 (+22.2%) | **0.61 (+45.8%)** |

NR=7 uses 28 registers for accumulators plus 4 for the wide A operand — exactly the
probed budget — and shows 0 spills in disassembly. NR=6 is consistently the weakest,
showing that the best point is not monotone in NR; empirical sweep is necessary.

### 6.4 Negative results (equally important)

- **Register spills in transcendental kernels.** fp32 m8 is slower: Erf 0.926x, GELU
  (tanh) 0.915x, GELU (erfc) 0.861x; disassembly shows spills (Erf: 7 stores/11 loads;
  GELU erfc: 39/52). bf16 transcendentals behave similarly: GELU 55.1->66.7 ms,
  ELU 8.0->11.5 ms. Only 8 low-live-set bf16 kernels keep m8 enabled by default; the
  other 18 are gated off.
- **Non-contiguous access.** `crop` widened to m4/m8 regressed to 0.66x/0.78x on
  32x32x32; reverted. `concat` only benefits after changing from strided stores to
  `vlseg4e32` segment loads plus contiguous stores (1.24x/2.41x).
- **Bandwidth-bound kernels.** padding stays at 1.01–1.05x; global pooling on large
  packed shapes converges to 1.10–1.30x, consistent with the model's bandwidth-limited
  lower bound.
- **Structurally inapplicable families.** 15 gemm fp16/bf16/int8 variants are locked to
  m2 by widening-conversion chains (`vfwmacc`/`vfwmaccbf16`); gru/bias already use
  m8+vfred; rotaryembed uses 8 live groups (exactly 32 registers); MHA/SDPA are dispatch
  shells; DeformableConv2D measures 1.000x (gather/strided, no interleavable layout).
  These were left at baseline.
- **Two whole families implemented with the same method and fully regressed.** Round 2
  applied `[k][g0..gL-1]` interleaving, `L*NR+R_op<=32` budgeting and template-recursive
  named accumulators to depthwise packn (5 files) and the GEMM main loop (13-file family).
  *Every* budget point regressed: depthwise 0.32–0.85x (28x28x64 k3s1 baseline 13,000 us
  -> m4/NR7 35,200 us); GEMM 0.37–0.99x (128x128x256 baseline 0.002354 s -> m4/NR4
  0.002570, m4/NR7 0.003939, m2/NR14 0.005896). Disassembly confirms the mechanism:
  depthwise m4/NR4 goes from 1,068 instructions / 0 spills to 1,462 instructions with 23
  `vs4r.v` + 37 `vl4re32.v` spills; GEMM spills grow 244 -> 340 (NR4) -> 446 (NR7) ->
  946 (m2/NR14) and `vsetvli` 1048 -> 1553. Both switches were set back to `=1`
  (baseline) while the code is retained for reproduction. This is the strongest evidence
  that the 53 positive results are selected by the decision rule rather than cherry-picked.
- **Over-budget points within winning families.** `m4/NR7` (28+28>32) regresses
  0.82–1.00x in conv packed, 0.72–0.94x in pack1ton; `(L=2,NR=4)` regresses 0.77–0.87x
  in fp32 elementwise because `R_op` grows with NR; L=2 regresses 0.90–1.00x in zfh
  reductions (insufficient budget); `m2/NR8` bicubic interp regresses 0.737–0.909x;
  `HRESIZE_M4` is 0.956–1.059x with a 1e-4 checksum drift; small-shape flatten regresses
  0.84–0.89x. All are default-disabled.
- **Already-optimal controls.** packing 1.00x, quantize 0.99x, requantize 0.99x,
  shufflechannel 1.00x, dequantize 1.00x, layernorm 1.000x, rmsnorm 1.003x, softmax
  0.992x, no-broadcast binary-op 1.00x, AbsVal/Eltwise/Bias 1.00x — the method correctly
  identifies "no change needed".
- **End-to-end network.** `benchncnn` squeezenet (227x227, empty weights, loop=10):
  81.92 ms optimized vs 82.20 ms HEAD (+0.3%, within noise), because winograd is enabled
  by default and the im2col GEMM kernel has a small share. Kernel-level wins do not
  automatically translate to whole-network wins.

### 6.5 Coverage

| Item | Count |
|---|---|
| RVV source files (`.cpp`/`.h`) | 274 (198 with intrinsics) |
| Files statically audited against `L*NR+R_op<=32` | **198 (100%)**, per-file table in `docs/budget-audit.tsv` |
| LMUL budget classes before Round 2 | m8: 113, m4: 15, m2: 17, pure-m1 hot: 11, pure-m1 light: 42 |
| On-board test binaries / passed | 190 / 190 |
| Operator families covered | 150 |
| Modified files (final) | **89** (87 tracked files, +7387/-134 lines, plus 2 new headers) |
| Parallel family sweeps | 11 (Round 1) + 9 (Round 2) |
| Families with positive speedups | **15** |
| Distinct measured speedups > 1.005x | **53** |
| Compile-time switch families (all with `=1` fallback) | ~22 main switches, 2 default-disabled after regression |
| Builds verified | optimized (`build-k230`) and all-switches-off (`build-baseline`), both clean |

**Table 4. Speedup distribution across the 53 aggregated values.**

| Range | Count | Examples |
|---|---|---|
| > 5x | 2 | 5.25x (global pooling unpacked), 5.03x (deconv) |
| 3–5x | 5 | 4.46x, 3.91x, 3.90x, 3.88x, 3.36x |
| 2–3x | 5 | 2.46x, 2.41x, 2.37x, 2.28x, 2.11x |
| 1.5–2x | 5 | 1.94x (x2), 1.89x, 1.63x, 1.56x |
| 1.3–1.5x | 12 | 1.423x, 1.422x, 1.41x, 1.40x, 1.349x, 1.344x … |
| 1.1–1.3x | 15 | 1.27x, 1.24x, 1.19x, 1.14x, 1.12x … |
| 1.005–1.1x | 9 | 1.077x, 1.057x, 1.053x, 1.028x … |

The 11 pure-m1 compute hot spots before Round 2 (e.g. 7x7 pack1ton: 161 m1 declarations
/ 637 FMAs; 5x5 depthwise: 292 / 250) were all implemented and measured in Round 2.
Five of their families produced speedups from 1.35x to 3.91x once a structure-specific
interleaving was designed, while depthwise and the GEMM main loop remained regressions —
confirming that the limiting factor is layout co-design, not the register count alone.

---

## 7. Discussion: A Decision Rule

Combining the model and the measurements, widening LMUL is profitable when **all** of:

1. **Budget fits.** `L*NR + R_op <= B` with `B` probed on the target, and disassembly
   confirms no spills (Winograd NR=7: 0 spills; Erf m8: spills).
2. **Operand stream is contiguous or can be interleaved.** Otherwise gather/shuffle
   costs eat the issue savings (crop vs. concat; the m4-gather ablation).
3. **The kernel is issue/front-end bound, not bandwidth- or throughput-bound.** FMA beat
   count is invariant under `(L, NR)` at fixed `L*NR`; gains come from fewer issued
   instructions. Memory-bound kernels converge to ~1.0x (padding, large pooling).
4. **The point is chosen by measurement.** NR=6 < NR=4 < NR=7 in Winograd; m8 loses to
   m4 for transcendentals. No closed-form optimum survived the sweep.
5. **Layout is co-designed with LMUL.** The `[k][g0..gL-1]` interleaving is what converts
   the theoretical issue reduction into a real reduction (176,145 vs 375,971 instructions).
   An ablation isolates this: replicating the bf16 binary-op coefficients inside the
   register file (`vset`, no gather) alone gives 0.97–1.02x, while adding the flattened
   contiguous layout gives 3.91x. Likewise `concat` needs `vlseg4e32` + contiguous stores
   (1.24–2.41x) rather than merely a wider LMUL.

**Three instantiations of the same method.** The 15 winning families are not 15 different
tricks; they are one budget/layout discipline applied to three structural regimes:

| Regime | Decision variable | Representative families |
|---|---|---|
| Full `(L, NR)` trade-off + k-step interleaving | both L and NR | im2col GEMM, Winograd, InnerProduct, conv packed/1d/deconv, pack1ton, interp, fp32 elementwise, bf16 elementwise, batchnorm/scale |
| Widen L only (`NR=1`) + flattened/contiguous layout | L=2/4/8 | global pooling, instancenorm fp32, zfh reductions, flatten/reshape/cast |
| Fix L, grow NR (accumulator columns) | NR | int8 GEMM 4-column -> 8-column panels (~12 -> ~20 vregs) |

All three obey `L*NR + R_op <= 32` and all chose their default from a measured sweep of at
least two budget points. Low-live-set reduction and data-movement kernels have no NR
trade-off to make, so they exercise the second regime; this is a simplification of the
method, not a different method.

**Predictive value of the budget.** The rule correctly predicts failures: `m4/NR7` with
28 accumulator + 28 weight registers exceeds 32 and regresses in conv packed (0.82–1.00x)
and pack1ton (0.72–0.94x); `(L=2,NR=4)` regresses in fp32 elementwise because `R_op`
grows with NR; L=2 regresses in zfh reductions from insufficient budget; the GEMM main
loop regresses at every point with spills growing 244 -> 946. Budget saturation is not
monotonically beneficial.

Practical corollary: expose the choice as a fall-back compile-time switch and choose the
default from an on-board A/B sweep, since cross-core portability is not guaranteed — the
C908's datapath width, issue width, load ports, and wide-LMUL splitting behavior all
determine the outcome. Two families ending with their switch set back to baseline is a
feature of this discipline, not a failure of it.

---

## 8. Threats to Validity and Limitations

- **Single core.** All results are from one C908 core with VLEN=128. Cores with different
  VLEN, issue width, or wide-LMUL splitting (e.g. K1/X60, C906) need separate sweeps; the
  theoretical model predicts different optima there.
- **Single CPU online.** With up to 11 concurrent sweeps, absolute timings were sometimes
  contaminated (one agent reported a 728% excursion in its first three rounds); we use
  compact adjacent alternating A/B, re-measure rounds with >10% fluctuation, and report
  same-round ratios. Two independent harnesses for batchnorm/scale give different absolute
  values but the same `m8 > m4 > m1` ordering. Absolute values must not be compared across
  rounds or harnesses.
- **Numerical equivalence.** Floating-point accumulation order changes with NR; checksums
  are bit-exact or within ncnn's test tolerance (convolution microbench ~1e-5, zfh
  instancenorm <2e-3, interp `HRESIZE_M4` 1e-4 — the last variant was therefore disabled).
- **Manual transformation.** This is a study of hand-written intrinsic rewrites guided by a
  budget model, *not* an automatic code generator. All 198 files were audited and 89
  modified, but each interleaving scheme was designed by hand. Automating layout
  co-design remains future work (§11).
- **Conversion-chain constraints.** int8/bf16/fp16 widening chains (`vfwmacc`,
  `vfwmaccbf16`, `u16m4 -> f32m8`) lock several families to m2 or cap the chain at 8
  vregs; these were largely left at baseline, with the exception of the int8 GEMM panel
  and bf16 binary-op/reduction paths.
- **Network-level impact unproven.** The squeezenet result is within noise; downstream
  evaluation on winograd-disabled configurations and real models remains open.
- **One known regression.** The "input packed, output unpacked" strided-store path of
  im2col GEMM (9x7x64->65) regresses by 9.3%; a narrow fallback condition or an
  optimized unpacked store is still needed.

---

## 9. Related Work

RVV LMUL grouping and the 32-register file are defined by the RISC-V "V" Vector Extension
specification [1]; ncnn provides the kernel corpus and the packing-layout conventions
used throughout [2]. Amdahl's law provides the end-to-end scaling argument [3]. Beyond
these, our work sits at the intersection of three areas we discuss only qualitatively to
avoid unsupported citations: (i) register allocation in compilers, which solves an
analogous live-range/pressure problem automatically but operates on a different IR and
cannot restructure data layouts; (ii) autotuning/auto-scheduling of tensor kernels, which
typically searches tile sizes rather than the LMUL/NR trade-off; and (iii) hand-tuned SIMD
intrinsic libraries, which commonly fix LMUL per kernel. To our knowledge, a
measurement-driven, corpus-wide study of the LMUL/NR trade-off with layout co-design on a
physical RVV core has not been reported.

---

## 10. Conclusion and Suitable Venues

We probed the register budget of a physical RVV core, derived the `L*NR+R_op<=32`
envelope, and in two rounds swept **all 198 vectorized ncnn kernels** with layout
co-design and on-board validation (89 files modified, 190/190 tests passing, both the
optimized and all-switches-off builds clean). **Fifteen kernel families** improve, giving
**53 distinct measured speedups** from 1.01x to 5.25x; the largest wins come from
structure-specific interleaving rather than from saturating the register file alone
(deconv 5.03x, bf16 binary-op 3.91x, conv 2.46x, Conv1D 2.11x, instancenorm 1.89x,
interp 1.42x, Winograd +31.6–45.8%, InnerProduct 1.63x). We also show where the method
fails: two whole families implemented with the identical method regress at every budget
point and default back to baseline, and spills, strided access, bandwidth limits and
conversion-chain constraints bound the rest. The transferable results are the decision
rule in §7, the three-instantiation view of the method, and the observation that
instruction-count reduction is a poor proxy for cycle reduction on wide-LMUL RVV.

**Venue.** This is a computer-architecture / compiler / embedded-systems result. ACL is a
computational-linguistics venue and is flatly unsuitable (no NLP contribution). ICML is
closer — neural-network inference kernels and the "ML for systems" theme are in scope —
but the main conference still expects an ML *method* contribution, whereas this study is
a measurement-driven manual optimization with compile-time switches. Submitting the
present results as-is would likely be rejected as "not an ML contribution". The natural
homes are CGO, PACT, MICRO/ISCA (with a stronger microarchitectural analysis), ASPLOS,
DATE/DAC, IPDPS/HPCC, MLSys, RISC-V Summit, and the CARRV workshop. See §11 for the
concrete additional work needed to make this a credible ICML submission.

---

## 11. What an ICML Submission Would Require

This section is a **research plan, not a result**. Everything described below is
*not yet done*; §1–§9 stand on their own as a measurement study.

The gap is methodological. ICML would ask: given a kernel and a target core, can a
*learned or search-based* component select `(LMUL, NR)` and the associated layout,
generalizing to unseen shapes and cores, rather than having a human sweep and hard-code a
default? Turning §3 into such a method requires:

1. **A labeled dataset.** The sweep already produces substantial raw material: 53
   aggregated speedups, 15 winning families, 2 fully-regressing families, and per-file
   static features in `docs/budget-audit.tsv` (m1/m2/m4/m8 declaration counts, FMA
   counts, budget class). What is missing is a systematic collection over a shape grid
   (rather than 2–3 budget points per family), plus features for access
   contiguity/stride, conversion-chain LMUL lock, and probed `B`/`VLEN`. The Round-2
   per-round A/B logs on the board (`*_ab*_result.txt`) are a starting point but are not
   yet normalized into one schema.
2. **A predictor or search policy.** Train a cost model (e.g. regression on static
   features + budget point) or a bandit/Bayesian search that proposes a budget point,
   and evaluate against two baselines: the human-chosen default and exhaustive sweep.
   The honest target is *sample efficiency*: reaching the exhaustive optimum with far
   fewer board measurements.
3. **Generalization experiments.** Leave-one-shape-out and leave-one-kernel-family-out
   splits; ideally a second core with a different VLEN / issue width (K1/X60, C906),
   which the current single-C908 study cannot provide.
4. **Layout synthesis.** The `[k][g0..gL-1]` interleaving is currently hand-written per
   family. An ICML-quality contribution would generate or at least automatically
   validate the packing transformation, since §3.2 shows the layout is where the gain
   comes from.
5. **End-to-end evidence.** The squeezenet result (§6.4) is within noise; a
   winograd-disabled or real-model end-to-end evaluation would be needed to show that
   kernel-level gains matter at the application level.

With (1)–(3) in place, the framing becomes "learning to allocate vector registers for
RVV kernels", and §1–§9 become the measurement study and oracle that ground it. Without
them, the honest venue remains a systems/architecture conference or an ICML *workshop*
on ML for systems / compiler optimization.

**Format notes for a future ICML submission.** English LaTeX, double-blind (anonymize
the `ncnn` repository path, board host names, and author-identifying paths in the
appendix), main paper within the page limit with reproducibility and broader-impact
statements, and the official ICML style file for the target year. The present Markdown
draft is deliberately not disguised as a camera-ready ICML paper: doing so before the
methodological gap is closed would misrepresent the contribution.

---

## References

[1] RISC-V International. *RISC-V "V" Vector Extension, Version 1.0.* 2021.
[2] Tencent. *ncnn: high-performance neural network inference framework.*
    https://github.com/Tencent/ncnn.
[3] G. M. Amdahl. "Validity of the single processor approach to achieving large scale
    computing capabilities." *AFIPS Spring Joint Computer Conference*, 1967.

## Appendix A. Reproducibility

- Source tree and final builds: `build-k230` (optimized defaults) and `build-baseline`
  (all switches `=1`), Release, GCC 15.1.0, `-march=rv64gcv -static`, plus per-family
  `build-agent-*` directories.
- Experiment log with full tables, per-family ablations and negative results:
  `docs/rvv-register-aware-codegen.md` (Sections 1–10; Round-2 summary in §10).
- Static budget audit of all 198 intrinsic-bearing files: `docs/budget-audit.tsv` and
  `docs/budget-audit.md`.
- Benchmark sources, the 190-test runner (`run_all_tests.sh`), the final verification
  script (`sweep_final.sh`), the all-switches-off build script (`build_baseline.sh`), and
  raw A/B logs: `/tmp/k230bench/`; on-board binaries, `*_ab*.sh` scripts and
  `*_result.txt` logs under `~/k230test/`; squeezenet model files under `~/examples/`.
- The ICML-direction dataset seed (45 raw per-round measurements) is in
  `docs/icml-dataset-seed.csv` with its limitations documented in
  `docs/icml-dataset-seed.md`.
- Board access is via SSH through a jump host; all benchmarks bind CPU0 with
  `sched_setaffinity` and alternate baseline/optimized for at least 3 rounds.
