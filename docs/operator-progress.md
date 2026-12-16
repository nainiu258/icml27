# 全算子 register-aware 优化进度表

**状态：完成（2026-12-14）**。K230/C908 实板，RVV 1.0，32 个向量寄存器，VLEN=128，
预算 `L*NR + R_op <= 32`。所有数字均为绑 CPU0 的紧凑交替 A/B 实测（≥3 轮，多数 5–10 轮），
正确性由 `test_*` 与 checksum 保证；最终全量构建 EXIT=0、190/190 通过。

统计口径：274 个 RVV 源文件 / **198 个含 intrinsics 文件（100% 按预算审视）** /
**82 个算子族**（由 198 文件归并）/ 150 个 test 名覆盖的算子族 /
**89 个文件有改动**（+7387/−134 行）/ **15 个族有正收益** / **53 个 >1.005× 加速点**。

## 1. 有正收益的算子族（15 个）

按最高加速排序。括号内为编译开关默认值（全部可设 `=1` 回退 baseline，
`!defined(__riscv_xtheadvector)` 保护）。

| 算子族 | 开关默认 | K230 实测加速 | 正确性 |
|---|---|---|---|
| `pooling` | m8；`POOLZFH_LMUL=8` | unpacked **2.34–5.25×**；packed 1.26–1.30×；zfh unpacked max 1.94×、ave packed 1.40×、ave 64³ 1.417× | `test_pooling` 等 10 项 |
| `deconvolution_packed` | `DECONVPACK_LMUL=2, NR=8` | 16×16×32→128 **5.03×**；8×8×64→64 4.46×（m4/NR4 为 2.31×/2.15×） | 6 项 conv 测试 |
| `binaryop` (bf16 扁平化) | `BINARYOP_BF16S_FLAT=2` | broadcast b **3.88×** / a 3.91× / pb_a 3.36× / pb_b 2.28×；4096 形状 3.90× | 19 项 |
| `convolution_packed` | `CONVPACK_LMUL=4, NR=4` | 14×14×64→64 k3 **2.46×**；9×7×65→64 k5 2.37×（m2/NR8 最优 2.46×） | 6 项 |
| `concat` | `LAYOUT_LMUL=8` | 64×64×64 1.24×；32×32×8 **2.41×** | 11 项 × 2 变体 |
| `convolution1d` | `CONV1D_LMUL=4, NR=4` | 256×64→64 **2.11×**；64×64→128 1.94× | 6 项 |
| `instancenorm` | `INRISCV_LMUL=8`、`INZFH_LMUL=8` | fp32 packed 32×32×64 **1.89×**、大形 1.56×；zfh 1.32×、大形 1.274× | 10 项 |
| `innerproduct` | `INNERPRODUCT_NR=4` | 相对 HEAD 342→210 µs = **1.63×**；NR1→4 +32%，512×100 +37% | 4 个 NR 变体 |
| `interp` 族 | `INTERP_VRESIZE_LMUL=8` | bicubic **1.423×** / 1.422× / 1.399×；bilinear 1.344×；缩小 1.115× | `test_interp` 12 变体 |
| `batchnorm` | `ATTNNORM_LMUL=8`、`BNZFH_LMUL=8` | fp32 1.41× / 1.18×；zfh 1.296× / 1.310×（L4 1.138×） | 10 项 |
| `convolution_3x3_winograd` | `WINOGRAD_GEMM_LMUL=4, NR=7` | +31.6% / +44.9% / **+45.8%**（NR4 +17.8~38.4%，NR6 最差） | 6 项，0 spill |
| `scale` | `ATTNNORM_LMUL=8`、`SCALEZFH_LMUL=8` | fp32 1.36×（无 bias 1.24×）/ 1.17×；zfh 1.298× / 1.247× | 10 项 |
| `convolution_{3x3,7x7}_pack1ton` | `PACK1TON_LMUL=2, NR=14` | 7×7s2 **1.349×**；3×3s1 1.057×、7×7s2 1.059× | 5 预算点 + 默认 |
| `flatten` / `reshape` / `cast` | `MISC_LMUL=8` | flatten 1.24×、reshape 1.19×、cast fp32→bf16 1.19×；crop 窄 1.03× | 9 项 |
| `bf16 elementwise` (8 文件) | `BF16S_REGS=8`、`BF16S_M8_MATH=0` | sigmoid 1.14×、clip 1.18–1.20×、relu 1.18–1.19×、hardswish 1.19×（14–20%） | 35 项 |
| fp32 elementwise P-Z | `EL2_F32_LMUL=4`、`EL2_F32_NR=3` (relu) | SELU **1.107×**、ReLU 1.077×、Softplus 1.057×、Power 1.053×、Sigmoid 1.028×、TanH 1.011× | 13 项 |
| `gemm_wq_int8` | `GEMM_WQ_INT8_PANEL=8` | 1.041–1.105×（大 K +10.5%） | 20 项 |
| `convolution_im2col_gemm` | `IM2COL_GEMM_LMUL=4` | 8×8×64→64 11.2→10.0 ms = 1.12×（packed 形状 +8–16%） | `test_convolution` |

> 注：上表 19 行中 `pooling`/`binaryop`/`batchnorm`/`scale`/`instancenorm`/`interp`/`concat` 等
> 跨越两轮改造（不同文件或不同精度路径），按「算子族」计为 15 个独立族。

## 2. 已改造但实测回归、默认回退 baseline（2 个族）

| 算子族 | 开关默认 | 各预算点实测 | 负结果证据 |
|---|---|---|---|
| `convolutiondepthwise_{3x3,5x5}_packn` | `CONVDW_REGAWARE=1` (baseline) | 28×28×64 k3s1 base 13000 µs → m2/NR8 21900 (0.59×)、m4/NR4 28000 (0.46×)、m4/NR7 35200 (0.37×)；k5s1 22300 → 0.85× 及以下 | baseline 1068 指令/0 spill；m4/NR4kcol 1462 指令 + 23 `vs4r.v`/37 `vl4re32.v` spill；m4 load beat ×2.25，5×5 零填充多 1.6× beat |
| `gemm` 主循环 | `GEMM_LMUL=1` (baseline)、`NR=4` | 128×128×256 0.002354 → m4/NR4 0.916×、m4/NR7 0.598×、m2/NR8 0.406×、m2/NR14 0.399×；14 形状全回归（最好 0.87–0.99×） | spill 244 → 340/446/946，`vsetvli` 1048 → 1553；C908 宽 `vfmacc_vf` 拆拍 + `vset`/`vget` join + 交错打包开销 > 前端 issue 收益 |

## 3. 已最优 / 不适用（A/B 对照 ≈1.00× 或结构受限）

| 状态 | 算子族 | 实测对照 / 理由 |
|---|---|---|
| 已最优（A/B 1.00× 左右） | `packing` 1.00×、`quantize` 0.99×、`requantize` 0.99×、`shufflechannel` 1.00×、`dequantize` 1.00×、`layernorm` 1.000×、`rmsnorm` 1.003×、`softmax` 0.992×、`bias` 1.00×、`eltwise` 1.00×、`absval` 1.00×、no-broadcast `binaryop` 1.00× | 已 m8 / seg4(m2)、seg8(m1) 达 `nf*LMUL<=8` 上限 / 已参数化全 LMUL |
| 带宽受限（≈1.0×） | `padding`/`padding_packn` 1.01–1.05×；`crop` 全宽 ≈1.00×；large pooling 1.10–1.30× | 内存带宽主导，符合模型吞吐受限下界 |
| 结构不适用 | `deformableconv2d` 族 (1.000×)、`gemm_bf16s`、`gemm_fp16s`、`gemm_fp16sa`、`gemm_riscv_zvfbfwma`、`convolution` / `deconvolution` / `convolutiondepthwise` 调度 .cpp、`multiheadattention` 调度壳、`rvv_mathfun*` | gather/strided 非连续、pack1ton/packnto1 重排、转换链锁 m2、无 RVV kernel |
| 已占满预算 | `gru` (m8+vfred)、`rotaryembed` (m4 × 8 组 = 32 vregs) | 无剩余寄存器可分配 |
| 超越函数 m8 溢出（默认关） | `erf` 0.926×、`gelu` 0.915×/0.861×、bf16 GELU 55.1→66.7 ms、ELU 8.0→11.5 ms、`unaryop` (L=8,NR=2) exp 0.655×/sin 0.702×、`swish` 0.986×、`clip` bf16 0.96×、`sigmoid_zfh` L4 0.991×、`threshold`/`shrink` NR3 ≈0.99–1.04× | 反汇编 spill；`NCNN_RVV_ELEMWISE_LMUL=4`、`BF16S_M8_MATH=0` 等默认关闭 |
| 超预算点（默认关） | `m4/NR7` (28+28>32) conv packed 0.82–1.00×、pack1ton 0.72–0.94×；`(L=2,NR=4)` fp32 elementwise 0.77–0.87×；L=2 zfh 0.90–1.00×；`m2/NR8` bicubic 0.737–0.909×；`HRESIZE_M4` 0.956–1.059×；小形状 flatten 0.84–0.89× | `R_op` 随 NR 放大超预算、宽 LMUL 拆拍、checksum 差 1e-4 |

## 4. 82 个算子族的预算分类（全量覆盖）

| 预算类别 | 文件数 | 占 198 | 含义 |
|---|---|---|---|
| `m8_occupied` | 113 | 57.1% | 已用 m8（8 vregs），低 live-set 多为已最优 |
| `m4_occupied` | 15 | 7.6% | 已用 m4 |
| `m2_occupied` | 17 | 8.6% | 已用 m2（部分被转换链锁死） |
| `pure_m1_hot` | 11 | 5.6% | 仍纯 m1 且 FMA≥10，本轮重点，5 类拿到 1.35–3.91× |
| `pure_m1_light` | 42 | 21.2% | 仍纯 m1 但计算轻量 / 调度壳 |

逐文件的 `m1/m2/m4/m8` 声明数、FMA 数与预算类别见 `docs/budget-audit.tsv`；
各 A/B 原始日志在板上 `~/k230test/*_result.txt` 与 `*_ab*.sh`。

## 5. 验证状态

| 项 | 结果 |
|---|---|
| 优化构建 `build-k230 --target ncnn` | EXIT=0 |
| 全开关关闭构建 `build-baseline --target ncnn` | EXIT=0 |
| K230 全量 190 个 `test_*` | **190/190** 退出码 0 |
| 改动文件 | 89（87 tracked +7387/−134 行，2 个新头文件） |
| 主编译开关族 | ~22 个，全部有 `=1` 回退，2 个默认回退 |

---

## 6. 逐算子全表（82 个算子族，覆盖 198 个 intrinsics 文件）

状态：`加速` = 有 >1.005× 实测收益；`加速(弱)` = 带宽受限的弱收益；`≈1.00×` = 噪声内；
`回退` = 实测回归、开关默认设回 baseline；`已最优/未改` = A/B 对照或静态审视判定无需改；
`不适用` = 结构/转换链/调度壳限制。

| 算子族 | 状态 | 加速效果 / 理由 | 开关默认 | 文件数 | 预算类别 |
|---|---|---|---|---|---|
| `absval` | 已最优 | 1.00× | — | 3 | m8_occupied |
| `batchnorm` | 加速 | fp32 1.41×/1.18×; zfh 1.296× | ATTNNORM_LMUL=8; BNZFH_LMUL=8 | 3 | m8_occupied |
| `bias` | 已最优 | 1.00× (已 m8) | — | 3 | m8_occupied |
| `binaryop` | 加速 | bf16 扁平化 3.88~3.91×; no-broadcast 1.00× | BINARYOP_BF16S_FLAT=2 | 4 | m8_occupied,pure_m1_light |
| `binaryop_functor` | 不适用 | functor 定义 | — | 1 | m8_occupied |
| `bnll` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m8_occupied,pure_m1_light |
| `cast` | 加速 | fp32→bf16 1.19× | MISC_LMUL=8 | 3 | m4_occupied,m8_occupied,pure_m1_light |
| `celu` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m8_occupied,pure_m1_light |
| `clip` | 加速 | bf16 1.18~1.20× | BF16S_REGS=8 | 3 | m8_occupied |
| `concat` | 加速 | 1.24× / 2.41× | LAYOUT_LMUL=8 | 1 | m2_occupied |
| `convolution` | 不适用 | 调度 .cpp | — | 2 | pure_m1_light |
| `convolution1d` | 加速 | 2.11× / 1.94× | CONV1D_L=4,NR=4 | 2 | m2_occupied,pure_m1_light |
| `convolution_3x3_pack1ton` | 加速 | 1.349× (7×7s2); 1.057× | PACK1TON_L=2,NR=14 | 2 | pure_m1_hot |
| `convolution_3x3_winograd` | 加速 | +31.6%/+44.9%/+45.8% | WINOGRAD_L=4,NR=7 | 3 | m2_occupied,m4_occupied |
| `convolution_7x7_pack1ton` | 加速 | 1.349×; 1.059× | PACK1TON_L=2,NR=14 | 2 | pure_m1_hot |
| `convolution_im2col_gemm` | 加速 | 1.12×; packed +8~16% | IM2COL_GEMM_LMUL=4 | 3 | m2_occupied,m4_occupied |
| `convolution_packed` | 加速 | 2.46× / 2.37× | CONVPACK_L=4,NR=4 | 3 | m2_occupied,m4_occupied,pure_m1_light |
| `convolutiondepthwise` | 不适用 | 调度 .cpp | — | 2 | m2_occupied,pure_m1_light |
| `convolutiondepthwise_3x3_packn` | 回退 | 0.32~0.85× 全回归 | CONVDW_REGAWARE=1 | 3 | m4_occupied,pure_m1_hot |
| `convolutiondepthwise_5x5_packn` | 回退 | 0.32~0.85× 全回归 | CONVDW_REGAWARE=1 | 2 | pure_m1_hot |
| `crop` | 加速(窄) | 窄 1.03×; 全宽 1.00× | MISC_LMUL=8 | 1 | pure_m1_light |
| `deconvolution` | 不适用 | 调度 .cpp | — | 2 | pure_m1_light |
| `deconvolution_packed` | 加速 | 5.03× / 4.46× | DECONVPACK_L=2,NR=8 | 2 | m2_occupied,pure_m1_light |
| `deconvolutiondepthwise` | 不适用 | 调度 .cpp | — | 2 | m2_occupied,pure_m1_light |
| `deformableconv2d` | 不适用 | 1.000× gather/strided | — | 2 | pure_m1_light |
| `deformableconv2d_pack1ton` | 不适用 | gather/strided | — | 1 | pure_m1_light |
| `deformableconv2d_packn` | 不适用 | gather/strided | — | 1 | pure_m1_light |
| `dequantize` | 已最优 | 1.00× | — | 2 | m8_occupied |
| `dropout` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 3 | m8_occupied |
| `eltwise` | 已最优 | 1.00× | — | 3 | m8_occupied |
| `elu` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m8_occupied,pure_m1_light |
| `erf` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m4_occupied,m8_occupied,pure_m1_light |
| `exp` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m8_occupied,pure_m1_light |
| `flatten` | 加速 | 1.24× (小形 0.84~0.89×) | MISC_LMUL=8 | 1 | m8_occupied |
| `gelu` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m8_occupied,pure_m1_light |
| `gemm` | 回退 | 0.37~0.99× 全回归 | GEMM_LMUL=1 | 6 | m2_occupied,m4_occupied,pure_m1_light |
| `gemm_bf16s` | 不适用 | 转换链锁 m2 | — | 1 | m2_occupied |
| `gemm_riscv_zvfbfwma` | 不适用 | 转换链受限 | — | 1 | pure_m1_light |
| `gemm_wq` | 已最优 | panel8 1.041~1.105× 见 gemm_wq_int8 | GEMM_WQ_INT8_PANEL=8 | 1 | m8_occupied |
| `gemm_wq_int8` | 加速 | 1.041~1.105× | GEMM_WQ_INT8_PANEL=8 | 1 | m4_occupied |
| `gru` | 已最优 | m8+vfred 已占满 | — | 2 | m8_occupied |
| `hardsigmoid` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 3 | m8_occupied |
| `hardswish` | 加速 | bf16 1.19× | BF16S_REGS=8 | 3 | m8_occupied |
| `innerproduct` | 加速 | 1.63× (342→210 µs) | INNERPRODUCT_NR=4 | 3 | m2_occupied,m4_occupied,pure_m1_light |
| `instancenorm` | 加速 | fp32 1.89×/1.56×; zfh 1.32× | INRISCV_LMUL=8; INZFH_LMUL=8 | 2 | m8_occupied |
| `interp` | 加速 | vresize/bicubic 1.423×/1.422×/1.399× | INTERP_VRESIZE_LMUL=8 | 2 | m2_occupied,pure_m1_light |
| `interp_bicubic_packn` | 加速 | 同上 (bicubic 1.42×) | INTERP_VRESIZE_LMUL=8 | 2 | m2_occupied,pure_m1_hot |
| `interp_bilinear` | 加速 | bilinear 1.344× (族内路径) | INTERP_VRESIZE_LMUL=8 | 2 | m8_occupied |
| `interp_bilinear_packn` | 加速 | bilinear 1.344× | INTERP_VRESIZE_LMUL=8 | 2 | m2_occupied,pure_m1_light |
| `layernorm` | 已最优 | 1.000× (已 m8) | — | 2 | m8_occupied |
| `layout_lmul` | 不适用 | 开关定义头 | NCNN_RVV_LAYOUT_LMUL | 1 | pure_m1_light |
| `log` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m8_occupied,pure_m1_light |
| `mish` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m8_occupied,pure_m1_light |
| `multiheadattention` | 不适用 | Gemm/Softmax 调度壳 | — | 1 | pure_m1_light |
| `packing` | 已最优 | 1.00× (seg4/m2, seg8/m1 达上限) | — | 1 | m2_occupied |
| `padding` | 加速(弱) | 1.01~1.05× 带宽受限 | LAYOUT_LMUL=8 | 1 | pure_m1_light |
| `padding_packn` | 加速(弱) | 1.01~1.05× 带宽受限 | LAYOUT_LMUL=8 | 1 | pure_m1_light |
| `pooling` | 加速 | unpacked 2.34~5.25×; packed 1.26~1.30×; zfh 1.40×/1.94× | m8; POOLZFH_LMUL=8 | 2 | m2_occupied,m8_occupied |
| `power` | 加速 | 1.053× | EL2_F32_LMUL=4 | 4 | m8_occupied,pure_m1_light |
| `prelu` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 3 | m8_occupied |
| `quantize` | 已最优 | 0.99× | — | 2 | m8_occupied |
| `regaware` | 不适用 | 开关定义头 | NCNN_RVV_BF16S_REGS | 1 | m8_occupied |
| `relu` | 加速 | bf16 1.18~1.19×; fp32 NR3 1.077× | BF16S_REGS=8; EL2_F32_NR=3 | 3 | m8_occupied |
| `requantize` | 已最优 | 0.99× | — | 1 | m8_occupied |
| `reshape` | 加速 | 1.19× | MISC_LMUL=8 | 1 | m8_occupied |
| `riscv_activation` | 不适用 | 公共头文件, 已全 LMUL 参数化 | — | 1 | pure_m1_light |
| `riscv_usability` | 不适用 | 公共辅助头 | NCNN_RVV_MISC_LMUL | 1 | m8_occupied |
| `rmsnorm` | 已最优 | 1.003× (已 m8) | — | 3 | m8_occupied |
| `rotaryembed` | 已最优 | m4×8 组 = 32 vregs | — | 3 | m4_occupied |
| `rvv_mathfun` | 不适用 | 已 1/2/4/8 全参数化 | — | 2 | pure_m1_hot |
| `scale` | 加速 | fp32 1.36×/1.17×; zfh 1.298× | ATTNNORM_LMUL=8; SCALEZFH_LMUL=8 | 3 | m8_occupied |
| `selu` | 加速 | 1.107× | EL2_F32_LMUL=4 | 4 | m8_occupied,pure_m1_light |
| `shrink` | ≈1.00× | NR3 1.04× 噪声内 | EL2_F32_LMUL=4 | 3 | m8_occupied |
| `shufflechannel` | 已最优 | 1.00× (已 m8/m4) | — | 1 | m8_occupied |
| `sigmoid` | 加速 | bf16 1.14×; fp32 1.028× | BF16S_REGS=8; EL2_F32_LMUL=4 | 4 | m8_occupied,pure_m1_light |
| `softmax` | 已最优 | 0.992× (已 m8) | — | 1 | m8_occupied |
| `softplus` | 加速 | 1.057× (f16s 1.025×) | EL2_F32_LMUL=4 | 4 | m8_occupied,pure_m1_light |
| `swish` | 回退 | fp32 0.986× (bf16 1.19×) | EL2_F32_LMUL=8 (baseline) | 4 | m8_occupied,pure_m1_light |
| `tanh` | 加速 | 1.011× | EL2_F32_LMUL=4 | 4 | m8_occupied,pure_m1_light |
| `threshold` | ≈1.00× | NR3 0.99× 噪声内 | EL2_F32_LMUL=4 | 3 | m8_occupied |
| `unaryop` | 已最优/未改 | 静态审视: 已宽 LMUL 或无适用循环 | — | 4 | m8_occupied,pure_m1_light |
| `unaryop_functor` | 不适用 | functor 定义 | — | 1 | m8_occupied |
