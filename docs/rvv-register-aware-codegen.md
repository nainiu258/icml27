# RISC-V Vector register-aware 代码生成实验记录

- 日期：2026-11-23；2026-11-30 更新 K230 实板结果（第 8 节）
- 目标：在 ncnn 的 RVV kernel 中做 register-aware 的 LMUL/NR 选择，争取性能超过 baseline
- 环境：初版为 Zig 0.17.1 (LLVM 20) 交叉编译 + QEMU 8.2.2 模拟 RVV 1.0；第 8 节为 GCC 15.1.0 交叉编译 + K230 实板
- 状态：代码改动未提交，工作区 2 个文件 +363 行；K230 实板验证已完成

---

## 0. 一句话总结

在固定 **16 个累加器向量寄存器**的前提下，把卷积 GEMM 的 `(LMUL=1, NR=16)` 换成 `(LMUL=4, NR=4)`，并配合 4 组交错打包；动态指令数下降约 60%，但理论周期收益中心估计只有约 +9%，必须上真实板子验证。另外发现 global pooling 仍停留在 m1/标量路径，改成 m8 后指令数下降约 70%。

**核心结论：指令数减少 ≠ 性能收益。** 具体见第 5 节的理论周期模型。

---

## 1. 背景：LMUL 与寄存器预算

RVV 有 32 个向量寄存器 `v0-v31`。LMUL 决定一个向量值占用几个 vreg：

| LMUL | 占用 vreg 数 | 可用寄存器组数 | 说明 |
|---|---|---|---|
| m1 | 1 | 32 | 无对齐约束 |
| m2 | 2 | 16 | 组起始地址需偶数对齐 |
| m4 | 4 | 8 | 组起始地址需 4 对齐 |
| m8 | 8 | 4 | 组起始地址只能是 v0/v8/v16/v24 |

Register-aware 的做法：

1. 先确定累加器可用的向量寄存器预算（本实验取 16 个，留一半给 A/B 和临时量）
2. 在 `(LMUL, NR)` 之间取舍，使 `LMUL × NR = 16`
3. 根据 LMUL 重新安排数据布局，避免运行时 gather

| 方案 | 累加器数 × LMUL | 每 k 步 FMA | 独立依赖链 | 累加器 vreg |
|---|---|---|---|---|
| baseline | 16 × m1 | 16 | 16 | 16 |
| 实验 | 8 × m2 | 8 | 8 | 16 |
| 实现 | 4 × m4 | 4 | 4 | 16 |

关键发现：**只改 LMUL 不够，数据布局必须配合**。

- m4 + `vslideup` gather：375,971 条指令（只比 m2 少 4%）
- m4 + 4 组交错打包：176,145 条指令（-70%）

说明 register-aware 的收益来自「LMUL/NR 选择 + 打包布局」的组合，而不是单纯把 m 改大。

---

## 2. 代码改动

### 2.1 卷积 im2col GEMM

文件：`src/layer/riscv/convolution_im2col_gemm.h`（+240 行）

- 新增编译开关 `NCNN_RVV_IM2COL_GEMM_LMUL`，默认 `4`；设为 `1` 完全回退 baseline
- 权重变换阶段把 4 个 channel-group 按 k 步交错：
  `[kk][g0 packn][g1 packn][g2 packn][g3 packn]`
- 主循环：4 个 `vfloat32m4_t` 累加器，每次处理 4 列
- 尾部列按原 BT tile 的 8/4/2/1 块宽回退
- `max_ii` 不足 4 组的部分继续走原 m1 路径
- bias 移到 `k_end` 存储时按 group 相加，保持内层循环干净
- 多 k-tile 的 topT 累加、`out_elempack == 1` 的 strided store 均保持一致
- `!__riscv_xtheadvector` 保护，C906 的 xtheadvector 仍走原路径

回退方式：

```bash
-DCMAKE_CXX_FLAGS=-DNCNN_RVV_IM2COL_GEMM_LMUL=1
```

### 2.2 Global pooling

文件：`src/layer/riscv/pooling_riscv.cpp`（+123 行）

- **packed 路径**（`elempack == packn`）：
  - 把 `w*h*packn` 个元素当成一维数组，m8 lane-wise max/sum
  - 尾块用 `_tu`（tail undisturbed）保留前面 chunk 的部分结果
  - 最后 `m8 → m4 → m2 → m1` 折叠回 packn 个通道
- **unpacked 路径**（`elempack == 1`）：
  - 原来走标量 fallback，改为 m8 扁平归约
  - 用 `vfredmax` / `vfredusum` 直接出标量
- 两处都用 `!__riscv_xtheadvector` 保护

---

## 3. 测量方法

### 3.1 工具链

- 交叉编译：Zig 0.17.1（LLVM 20），目标 `riscv64-linux-musl`
- 模拟器：QEMU 8.2.2，`-cpu rv64,v=true,vlen=128|256|512`
- ncnn 构建目录：`/tmp/ncnn-rv-build`（register-aware 版）
- baseline 库：`/tmp/ncnn-rv-base`（`-DNCNN_RVV_IM2COL_GEMM_LMUL=1`）

### 3.2 指标：精确动态 guest 指令数

```bash
qemu-riscv64-static -one-insn-per-tb -d exec -D log \
    -cpu rv64,v=true,vlen=128 ./program
wc -l log
```

- `-one-insn-per-tb`：一个 TB 对应一条 guest 指令
- `-d exec`：记录每次执行
- `-dfilter start+size`：只统计目标函数，去掉 setup/启动开销

### 3.3 为什么不用其他指标

- **QEMU 墙钟时间**：不可用。m4 版指令数少 60%，QEMU 内反而慢约 12 倍（m4 模拟代价严重失真）
- **QEMU `rdinstret`**：不可用。对向量指令按 TCG 展开计数，严重膨胀（例如 conv 一次 forward 报告 23 亿条，实际约 150 万条）

### 3.4 测试

```bash
qemu-riscv64-static -cpu rv64,v=true,vlen=128 ./tests/test_convolution
qemu-riscv64-static -cpu rv64,v=true,vlen=128 ./tests/test_pooling
qemu-riscv64-static -cpu rv64,v=true,vlen=128 ./tests/test_gemm
```

---

## 4. 结果

### 4.1 纯 GEMM 内层（每次调用动态指令数）

ncnn im2col GEMM 模式，G=16 groups，N=64，K=256。

| VLEN | baseline m1/NR16 | m2/NR8 交错 | m4/NR4 交错 |
|---|---|---|---|
| 128 | 579,987 | 313,642 (-45.9%) | **176,145 (-69.6%)** |
| 256 | 580,140 | 313,816 (-45.9%) | **176,326 (-69.6%)** |
| 512 | 579,233 | 312,897 (-46.0%) | **175,608 (-69.7%)** |

其他实验变体（VLEN=128）：

| 变体 | 指令数 | 相对 baseline |
|---|---|---|
| m1/NR16 | 579,987 | — |
| m2/NR8 gather | 391,841 | -32.4% |
| m2/NR8 交错 | 313,642 | -45.9% |
| m4/NR4 gather | 375,971 | -35.2% |
| m4/NR4 交错 | 176,145 | -69.6% |

### 4.2 真实 3×3 卷积 forward

形状：8×8×64 → 64，padding=1，stride=1，packed 输入，强制 sgemm/im2col 路径。

| VLEN | baseline | register-aware | 指令数降幅 |
|---|---|---|---|
| 128 | 1,494,572 | 601,406 | -59.8% |
| 256 | 752,645 | 306,409 | -59.3% |
| 512 | 382,918 | 159,616 | -58.3% |

其他场景：

| 场景 | baseline | register-aware | 降幅 |
|---|---|---|---|
| `out_elempack == 1`，9×7×64→65 | 1,552,128 | 703,082 | -54.7% |
| K 跨 16 个 k-tile（c=1024, k=9, K=82944） | 2,205,160 | 1,198,159 | -45.7% |

### 4.3 Global pooling（forward-only 指令数）

packed，16×16×64：

| VLEN | max 前 → 后 | avg 前 → 后 |
|---|---|---|
| 128 | 14,247 → 4,048 (-71.6%) | 14,223 → 4,068 (-71.4%) |
| 256 | 7,167 → 2,064 (-71.2%) | 7,159 → 2,076 (-71.0%) |
| 512 | 3,627 → 1,072 (-70.4%) | 3,627 → 1,080 (-70.2%) |

unpacked，16×16×17：

| VLEN | max 前 → 后 | avg 前 → 后 |
|---|---|---|
| 128 | 4,730 → 1,320 (-72.1%) | 4,740 → 1,337 (-71.8%) |
| 256 | 2,554 → 810 (-68.3%) | 2,564 → 844 (-67.1%) |
| 512 | 1,466 → 572 (-61.0%) | 1,476 → 606 (-58.9%) |

- 输出与 baseline 逐位一致
- `test_pooling` 在 VLEN 128/256/512 全部通过

### 4.4 ReLU / Sigmoid / TanH

三者本来就已是 m8，是低 live-set 下的最优选择。改动前后指令数**完全相同**：

| VLEN | ReLU | Sigmoid | TanH |
|---|---|---|---|
| 128 | 3,838 | 21,745 | 21,751 |
| 256 | 1,934 | 10,905 | 10,911 |
| 512 | 982 | 5,485 | 5,491 |

### 4.5 正确性与编译产物

- `test_convolution`：VLEN 128/256/512 全部通过
- `test_pooling`：VLEN 128/256/512 全部通过
- `test_gemm`：通过
- 额外构造了多 k-tile、`out_elempack == 1`、无 bias 的卷积用例
- 反汇编检查：两个新 kernel 均 **0 个向量 spill**

---

## 5. 理论性能收益（周期模型）

### 5.1 模型假设

- 128-bit 向量数据通路，1 条向量 ALU 流水，1 个 load 端口
- 向量指令代价 = LMUL beat（m1=1、m2=2、m4=4）；标量指令 = 1 slot
- 三种受限模型：
  - **吞吐受限**：load/ALU 完全重叠，只看元素吞吐
  - **双发射**：2 IPC 的 in-order 核（中心估计）
  - **单发射**：1 IPC（理论乐观上限）
- 卷积端到端按 GEMM 内层占 forward 时间 `f ≈ 0.87` 估算（来自动态指令数占比，偏保守）
- Global pooling 是 memory-bound；下限按带宽受限，上限按 load-issue 受限

### 5.2 纯 GEMM 内层（与 VLEN 无关）

FMA beat 数：baseline 64，m2 64，m4 64 —— 三者相同。

| 变体 | 吞吐受限 | 双发射（中心） | 单发射（上限） |
|---|---|---|---|
| m2 / NR8 | 1.00×～1.06× | **1.11×（+11%）** | 1.69×（+69%） |
| m4 / NR4 | 1.00×～1.06× | **1.11×（+11%）** | 2.22×（+122%） |

结论：指令数从 58 万降到 17 万，但中心模型下周期收益只有约 +11%；吞吐受限时可能为 0。

### 5.3 真实卷积 forward（端到端）

`f = 0.87`，`S_end2end = 1 / ((1-f) + f/S_kernel)`：

| VLEN | 理论端到端收益（吞吐 / 双发射 / 单发射） |
|---|---|
| 128 | 1.00× / **1.09×（+9%）** / 1.92×（+92%） |
| 256 | 1.00× / **1.09×（+9%）** / 1.92× |
| 512 | 1.00× / **1.09×（+9%）** / 1.92× |

### 5.4 Global pooling

每 8 个像素仍然需要 8 个 load beat + 8 个 ALU beat，省掉的只是指针/分支/issue 开销。

| VLEN | 理论性能收益 |
|---|---|
| 128 | 1.0×～2.0×（中心 ~1.5×） |
| 256 | 1.0×～2.0×（中心 ~1.5×） |
| 512 | 1.0×～2.0×（中心 ~1.5×） |

如果完全被内存带宽卡住，收益趋近 0。

### 5.5 汇总

| 工作负载 | 指令数降幅 | 理论周期收益（中心） | 理论上限 |
|---|---|---|---|
| 卷积 GEMM 内层 | -70% | +11% | +122%（单发射） |
| 卷积 forward 端到端 | -60% | +9% | +92% |
| Global pooling packed | -70% | ~+50% | 2.0× |
| ReLU / Sigmoid / TanH | 0% | 0% | 0% |

---

## 6. 限制与结论

### 6.1 不能声称的

- 不能不加限定地声称所有形状真实硬件上都比 baseline 快；K230 实测 packed 形状 +8%～16%，但「输入 packed、输出 unpacked」路径实测 -9.3%（见第 8 节）
- 不能把指令数降幅直接当作性能降幅
- m4 的 FMA beat 数与 m1 相同，收益来自前端 issue、标量 load 和循环开销的减少
- 真实收益取决于核的向量数据通路宽度、发射宽度、load 端口数量、是否拆分宽 LMUL、FMA 延迟

### 6.2 可以声称的

- register-aware 方案在动态指令数上大幅领先
- 正确性通过 ncnn 现有测试（QEMU 与 K230 实板均通过）
- K230 实板：packed 卷积 +8%～16%，global pooling packed +26%～30%、unpacked 2.3×～5.3×（见第 8 节）
- 新 kernel 无向量 spill
- 数据布局必须配合 LMUL，否则 gather 会吃掉大部分收益

### 6.3 下一步

1. 在 K1/X60、C908 等目标板上跑 `benchncnn`，用 perf counter 看 IPC 和瓶颈事件（K230/C908 已完成 microbench + benchncnn，见第 8 节；K1/X60 待做）
2. 根据实测决定 `NCNN_RVV_IM2COL_GEMM_LMUL` 默认值保持 4 还是回退 1（K230 实板支持保持 4，见 8.7；unpacked 回归仍需处理）
3. 可选：实现 `LMUL=2, NR=8` 变体（指令数 -46%，A 流量只有 m4 的一半，对窄数据通路更友好）
4. 可选：继续审计 concat / padding / crop / packing / adaptive pooling 这类「数据连续、live set 小、仍用 m1/m2」的算子
5. 可选：把测量脚本整理进仓库，或提交一个带实验开关的 PR

---

## 7. 当前工作区状态

```
 M src/layer/riscv/convolution_im2col_gemm.h   (+240)
 M src/layer/riscv/pooling_riscv.cpp           (+123)
```

- 未提交
- 测量脚本和 microbenchmark 位于 `/tmp/rvtool/`（不在仓库内）
- QEMU/工具链位于 `/tmp/rvtool/`、构建目录位于 `/tmp/ncnn-rv-build`、baseline 构建位于 `/tmp/ncnn-rv-base`

---

## 8. K230 实板验证（2026-11-30）

### 8.1 平台与工具链

- 板子：K230（C908），Ubuntu 23.10，kernel 5.10.4，glibc 2.38，480MB 内存；`nproc=1`（仅一个 CPU online），`/proc/cpuinfo` 报 `rv64imafdcvxthead`
- 实测标准 RVV 1.0 / VLEN=128 静态二进制可直接运行（`test_convolution`、`test_pooling` 均通过），因此按 RVV 1.0 交叉编译
- 工具链：`riscv64-unknown-linux-gnu` GCC 15.1.0，`-march=rv64gcv -mabi=lp64d -static`
- CMake 关键项：`RISCV_ROOT_PATH=<toolchain>`、`-DNCNN_RUNTIME_CPU=OFF -DNCNN_RVV=ON -DNCNN_XTHEADVECTOR=OFF -DNCNN_ZFH=ON -DNCNN_ZVFH=ON -DNCNN_OPENMP=OFF -DNCNN_SIMPLEOCV=ON -DNCNN_BUILD_TESTS=ON -DNCNN_BUILD_BENCHMARK=ON`
- 静态链接避免板上 glibc 与工具链 sysroot 的版本差异
- baseline 构建：同工作区 `-DNCNN_RVV_IM2COL_GEMM_LMUL=1`；pooling baseline 使用 `git archive HEAD` 的原始源码单独构建（pooling 改动没有开关）

### 8.2 测量方法

- microbenchmark：`convbench`（强制 `use_sgemm_convolution=true`、`use_winograd_convolution=false`、`num_threads=1`）与 `opbench`（relu/sigmoid/tanh/global pooling）
- 每项测试优化版/baseline 交替 3 轮取平均，规避频率与顺序偏差
- 板上只有一个 CPU online，用 `sched_setaffinity` 绑到 CPU0
- `benchncnn` 使用内嵌 param + 空权重，`param=... shape=...` 只跑 squeezenet

### 8.3 正确性

- `test_convolution`、`test_pooling` 在板上退出码 0
- 卷积 microbench 的 `sum` 与 baseline 差异约 1e-5（浮点累加顺序不同），在测试容差内
- global pooling 输出与 baseline 逐位一致

### 8.4 卷积 A/B（每次 forward，3 轮均值）

| 形状 | 配置 | baseline m1/NR16 | register-aware m4/NR4 | 变化 |
|---|---|---|---|---|
| 8×8×64→64, 3×3 | packed | 1.339 ms | 1.155 ms | **+16.0%** |
| 28×28×64→64, 3×3 | packed | 15.02 ms | 13.40 ms | **+12.1%** |
| 14×14×128→128, 3×3 | packed | 14.69 ms | 13.26 ms | **+10.8%** |
| 4×4×1024→64, 3×3（多 k-tile） | packed | 5.45 ms | 5.03 ms | **+8.4%** |
| 8×8×65→65, 3×3 | unpacked | 1.380 ms | 1.194 ms | **+15.6%** |
| 9×7×65→64, 3×3（cin unpacked） | — | 1.095 ms | 1.093 ms | ≈0 |
| 9×7×64→65, 3×3（cout unpacked） | — | 1.460 ms | 1.609 ms | **-9.3%** |

packed 形状收益 8%～16%，与第 5 节双发射模型中心估计 +9% 吻合。「输入 packed、输出 unpacked（outch 不是 packn 倍数）」的 strided store 路径出现回归，说明指令数下降不能直接等同于周期收益。该回归不能简单用 `out_elempack == 1` 作为回退条件，因为 65→65 全 unpacked 形状反而是 +15.6%，需要更窄的条件或优化 unpacked store。

### 8.5 Global pooling A/B（对 HEAD 原始实现，3 轮均值）

| 场景 | register-aware m8 | HEAD | 变化 |
|---|---|---|---|
| poolmax packed 16×16×64 | 11.5 µs | 15.0 µs | **1.30×** |
| poolavg packed 16×16×64 | 11.5 µs | 14.5 µs | **1.26×** |
| poolmax unpacked 16×16×17 | 2.18 µs | 11.4 µs | **5.25×** |
| poolavg unpacked 16×16×17 | 2.23 µs | 5.23 µs | **2.34×** |
| poolmax 7×7×512 | 21.0 µs | 24.1 µs | **1.15×** |
| poolavg 7×7×512 | 21.2 µs | 23.4 µs | **1.10×** |

unpacked 路径原来走标量 fallback，收益最大；packed 大形状受内存带宽限制，收敛到 1.1×～1.3×，与第 5.4 节 memory-bound 判断一致。

### 8.6 整网 benchncnn

squeezenet（227×227，空权重，loop=10）：register-aware 81.92 ms vs HEAD 82.20 ms（约 +0.3%，在噪声内）。benchncnn 默认开启 winograd，im2col GEMM 内核占比很小，整网看不出该 kernel 的收益；要评估该 kernel 应使用强制 sgemm 的 convbench，或在关闭 winograd 的配置下跑真实模型。

### 8.7 结论

- K230/C908 上（RVV 1.0、VLEN=128）packed 卷积稳定领先 baseline 8%～16%，LMUL=4 默认值可以保留
- 需要修复或规避「输入 packed、输出 unpacked」形状的 -9.3% 回归
- global pooling m8 在所有测试形状上均不劣于 HEAD，unpacked 提升显著，建议保留
- 真实收益仍取决于核的向量数据通路/发射宽度；不同核（如 K1/X60）需要单独实测

### 8.8 产物位置

- 本机构建：`build-k230/`（优化版）、`build-k230-lmul1/`（LMUL=1 baseline）、`/tmp/ncnn-head-build/`（HEAD baseline）
- microbenchmark 源码与产物：`/tmp/k230bench/`（`/tmp` 可能被清理）
- 板上：`~/k230test/`（静态测试二进制 + squeezenet param）

---

## 9. InnerProduct register-aware（2026-12-10）

### 9.1 改动

- 文件：`src/layer/riscv/innerproduct_riscv.cpp`（+90）、`innerproduct_riscv.h`（+17）
- 编译开关 `NCNN_RVV_INNERPRODUCT_LMUL`，默认 `4`，设为 `1` 回退 baseline；`!__riscv_xtheadvector` 保护
- flattened 路径（`out_elempack == packn`）把 4 个输出组的权重按 k 步交错：
  `[k][g0 packn][g1 packn][g2 packn][g3 packn]`
- 累加器由 4 个 `vfloat32m1_t` 变成 1 个 `vfloat32m4_t`，用 `vcreate` 装载 4 组 bias、`vget` 分回 4 组输出
- 尾组用零权重 + bias 屏蔽，`test_innerproduct` 全部形状通过

### 9.2 K230 实板 A/B（3 轮均值，绑核 CPU0）

| 形状 | baseline | register-aware | 变化 |
|---|---|---|---|
| 256×128 | 43 µs | 37 µs | **+16%** |
| 1024×256 | 342 µs | 295 µs | **+16%** |
| 512×100（非 16 倍数尾部） | ~70–110 µs | 63 µs | 约 +10%（baseline 噪声大） |
| 64×64 | 5 µs | 4 µs | 约 +20%（噪声内） |

- `test_innerproduct` 在板上退出码 0；sum 与 baseline 逐位一致
- 收益来源：每个 k 步 4 个 m1 FMA → 1 个 m4 FMA，A 流量不变，issue 数下降

### 9.3 GEMM m4/NR4 尝试（已回退）

- 曾对 `gemm_riscv.cpp` 的 NR16/m1 路径按同方法改造，但 K230 上 `test_gemm_0b`~`2e`/`nt` 失败
- 失败点：B tile 按 16 列一块打包（4 列子块指针跨步应为 `+16`/kk）、topT 需保持 baseline 布局、bias 跨 4 行组需分别 load、输出 store 偏移需按 `4*g` 计算
- 已 `git checkout` 回退，工作区不保留未验证改动

### 9.4 向量寄存器数量的硬件实测（2026-12-10）

**先前实验把「16 个累加器寄存器」当作预算是人为假设，不是硬件事实。** 在 K230 上实测：

| 项 | 实测值 | 方法 |
|---|---|---|
| 向量寄存器数量 | **32 个**（v0–v31） | 逐个 `vmv.v.i vN` + `vmv.x.s` probe，v0/v1/v15/v16/v24/v31 全部 EXIT=0 |
| VLEN | **128 bit** | `csrr vlenb` = 16，`vsetvl_e32m1` = 4 |
| packn (fp32) | 4 | VLEN/32 |
| LMUL 寄存器占用 | m1=1, m2=2, m4=4, m8=8 | RVV 1.0，最多 4 个 m8 组 |

注意：C908 上 `vsetvli zero, zero, e32, m1, ta, ma` 形式的 `vsetvli` 会触发 illegal instruction，而 `vsetivli` 正常；probe 使用 `vsetivli`。

**修正后的寄存器预算**：不再固定 16。按 32 个寄存器推导，(LMUL, NR) 满足 `LMUL × NR ≤ 32`（若需留 4 个寄存器给 m4 宽的 A/tile 向量则 ≤ 28）：

| LMUL | 累加器上限（留 4 寄存器给 A） | 累加器上限（A 为标量广播） |
|---|---|---|
| m1 | 28 | 32 |
| m2 | 14 | 16 |
| m4 | 7 | 8 |
| m8 | 3 | 4 |

第 1~8 节的实验结论中「16 个累加器寄存器」的前提应据此修正；已验证的 im2col GEMM（m4/NR4）和 InnerProduct（单 m4 累加器）都只用了 32 个寄存器中的一部分，属于保守配置，可用更大预算重测。

### 9.5 全算子 K230 正确性总表（2026-12-10）

用 `/tmp/k230bench/run_all_tests.sh` 把 `build-k230/tests/` 下全部 **190 个 test_* 二进制**上传 K230 逐个运行：

| 项 | 结果 |
|---|---|
| 测试二进制数 | 190 |
| 通过 | **190** |
| 失败 | 0 |

`test_squeezenet` 初次报 139（段错误）是板上缺模型文件所致：需要 `~/examples/squeezenet_v1.1.param`、`.param.bin`、`.bin` 三个文件（相对 `../../examples/` 路径）。补齐后退出码 0。**非代码问题。**

### 9.6 InnerProduct 多累加器预算扫描（2026-12-10）

按 9.4 修正后的 32 寄存器预算，把 InnerProduct 泛化为 `NCNN_RVV_INNERPRODUCT_NR` 个 m4 累加器同时工作：每个累加器占 4 个寄存器、每个 k 步还需 4 个寄存器放 m4 权重向量，故 `8 × NR ≤ 32`，NR 上限 4。RVV sizeless 类型不能做数组，实现用编译期宏展开 `NCNN_IPP_ACC(F)` + 具名变量 `_s0.._s3`。

K230 A/B（3 轮，每次 forward 平均耗时）：

| 形状 | NR=1 | NR=2 | NR=3 | NR=4 |
|---|---|---|---|---|
| 1024×256 | 277 µs | 227 µs | 261 µs | **210 µs** |
| 512×100（非 16 倍数尾部） | 67 µs | 58 µs | 66 µs | **49 µs** |
| 256×128 | 34–41 µs | 33–80 µs | 33–39 µs | **27–39 µs**（噪声内略优） |

- NR=4 相对 NR=1：1024×256 **+32%**，512×100 **+37%**
- NR=4 相对 HEAD baseline（1024×256 为 342 µs）：**约 1.63×（+63%）**；而最初的单累加器版本只有 +16%
- NR=1/2/3/4 四个变体的 `test_innerproduct` 在 K230 上退出码均为 0
- 默认 `NCNN_RVV_INNERPRODUCT_NR` 已设为 4（占满 32 个向量寄存器），证实「按硬件实际寄存器数推导」比人为固定 16 个累加器寄存器更优

### 9.7 并行扩展（2026-12-10）

按文件归属共启动 11 个并行 agent，覆盖 GEMM 重试、pack1ton 卷积、depthwise 卷积、interp、norm/softmax、fp32 elementwise、bf16 elementwise、layout/搬运、conv 变体、gemm fp16/int8 变体、attention/归一化等算子族。每个 agent 使用独立构建目录与板上二进制前缀，避免相互覆盖；按 32 寄存器规格下发，要求实测 2~3 个预算点以数据决定默认值，正确性不通过必须回退。

### 9.8 各算子实测加速汇总（K230 实板）

全部为 K230/C908、RVV 1.0、VLEN=128、绑核 CPU0、A/B 交替 3 轮以上。正确性由对应 `test_*` 二进制保证，最终全量回归 **190/190 通过**。

| 算子族 / 文件 | 编译开关（默认值） | 预算点 | K230 实测加速 | 正确性 |
|---|---|---|---|---|
| InnerProduct `innerproduct_riscv.cpp/.h` | `NCNN_RVV_INNERPRODUCT_NR=4` | NR=1/2/3/4 个 m4 累加器（8×NR ≤ 32） | NR=1→4：1024×256 277→210 µs（+32%）、512×100 67→49 µs（+37%）；相对 HEAD baseline 342→210 µs = **1.63×** | `test_innerproduct` 4 个 NR 变体全 0 |
| Winograd 卷积 `convolution_3x3_winograd.h` | `NCNN_RVV_WINOGRAD_GEMM_LMUL=4`、`_NR=7` | NR=4/6/7（4×NR+4 ≤ 32） | 对同 TILE_M 消融基线：28×28×64→64 **+31.6%**、14×14×128→128 **+44.9%**、16×16×32→32 **+45.8%**（NR=4 +17.8~38.4%，NR=6 最差） | 6 个 test_* 全 0，0 spill |
| bf16 elementwise（8 个低 live-set 文件） | `NCNN_RVV_BF16S_REGS=8`、`_M8_MATH=0` | 4 vregs (m4) vs 8 vregs (m8) | sigmoid **1.14×**、clip **1.18~1.20×**、relu **1.18~1.19×**、hardswish **1.19×**（8 个算子 14~20%） | 35 个 test_* 全 0 |
| layout 搬运 `concat_riscv.cpp`、`padding_*.h/.cpp` | `NCNN_RVV_LAYOUT_LMUL=8`（设 1 回退） | m1 / m4 / m8 | concat 64×64×64 **1.24×**、32×32×8 **2.41×**；padding 1.01~1.05×（带宽受限）；crop 实测回归已回退 | 11 个 test_* 的两变体全 0 |
| gemm_wq_int8 `gemm_wq_int8.h` | `NCNN_RVV_GEMM_WQ_INT8_PANEL=8` | 4 列(≈12 vreg) vs 8 列(≈20 vreg) | 1.041~1.105×（128×512×1024 大 K **+10.5%**） | 20 个 test_gemm*/test_convolution 全 0 |
| 卷积 im2col GEMM `convolution_im2col_gemm.h` | `NCNN_RVV_IM2COL_GEMM_LMUL=4` | m1/NR16 vs m4/NR4 | 8×8×64→64 conv：11.2→10.0 ms = **1.12×**（K230 历史实测 packed 形状 +8~16%） | `test_convolution` 0 |
| Global pooling `pooling_riscv.cpp` | 无开关（m8） | m1/标量 vs m8 | packed 1.26~1.30×，unpacked **2.34~5.25×** | `test_pooling` 0 |
| fp32 elementwise（29 文件） | `NCNN_RVV_ELEMWISE_LMUL=4`（等同 baseline） | m4 vs m8 | **m8 回归**：Erf 0.926×、GELU tanh 0.915×、GELU erfc 0.861×；27/29 本已 m8 最优 | 62 次 test_* 全 0 |
| gemm fp16/bf16/int8 变体（15 文件） | 不适用 | — | 转换链锁 m2（vfwmacc/vfwmaccbf16），改 m4 需 f16m2 交错 A，无净收益 | — |
| conv 变体其余 16 文件 | 不适用 | — | pack1ton/packnto1 重排、gather/strided 非连续、已 m2/m4、纯调度 | — |
| pack1ton / depthwise / interp / norm / GEMM 主循环（早批 5 族） | 无改动（保持 HEAD） | — | 静态审计判定结构不适用或已宽 LMUL；工作区这些文件 clean | 由 190 项全量测试覆盖 |
| batchnorm / scale `batchnorm_riscv.cpp`、`scale_riscv.cpp` | `NCNN_RVV_ATTNNORM_LMUL=8`（设 1 回退） | L=1/4/8 | batchnorm 32×32×64 **1.41×**、64×64×128 **1.18×**；scale 32×32×64 **1.36×**（无 bias 1.24×）、64×64×128 **1.17×**；L=4 为 1.12~1.27× | 全量 190 项覆盖，sum 一致 |

**关键结论**
- 按硬件实测 32 个寄存器推导预算明显优于人为固定 16 个：InnerProduct 从 1 个 m4 累加器（+16%）扩到 NR=4（占满 32 寄存器）达 **1.63×**；Winograd NR=7（28 vreg 累加器 + 4 给宽 A）达 +31~46%。
- 低 live-set 逐元素算子并非越宽越好：bf16 的 exp/gelu/elu 等超越函数在 m8 下溢出（gelu 55.1→66.7 ms、elu 8.0→11.5 ms），只有 8 个低 live-set 算子默认启用；fp32 elementwise 的 m8 一律回归。
- 数据布局必须配合 LMUL：layout 族 crop 的 m4/m8 因非连续访问回归 0.66×/0.78× 而回退；concat 改成 seg4 分段加载+连续 store 才有 1.24~2.41×。
- batchnorm/scale 的两组 A/B 数字来自不同 harness（`attn_bench_base` 与 `attnbench_L1/L4/L8`），绝对值不同但结论一致：m8 最优、m4 居中、m1 最慢；`attnbench_L*` 三变体同源对比给出 scale 32×32×64 1.41×、batchnorm 64×64×128 1.18×。
- 全量正确性：`build-k230` 全量构建 EXIT=0，190 个 `test_*` 在 K230 上 190/190 退出码 0。

### 9.9 覆盖与产物

| 项 | 数量 |
|---|---|
| RVV 源文件（.cpp/.h） | 274，其中含 RVV intrinsics 198 |
| K230 全量测试二进制 | 190，全部通过 |
| 覆盖的算子族（test 名去重） | 150 |
| 有 register-aware 改动的文件 | 39 个已改 + 2 个新增头文件，共 +2039 / -31 行 |
| 编译开关族 | `NCNN_RVV_INNERPRODUCT_NR`、`NCNN_RVV_WINOGRAD_GEMM_NR/LMUL`、`NCNN_RVV_BF16S_REGS`、`NCNN_RVV_LAYOUT_LMUL`、`NCNN_RVV_GEMM_WQ_INT8_PANEL`、`NCNN_RVV_IM2COL_GEMM_LMUL`、`NCNN_RVV_ATTNNORM_LMUL`、`NCNN_RVV_ELEMWISE_LMUL` |
| 判定不适用、保持 HEAD 的族 | gemm fp16/bf16/int8 变体 15 文件、conv 变体其余 16 文件、fp32 elementwise 27 文件、pack1ton/depthwise/interp/norm/GEMM 主循环等早批 5 族、gru/bias/rotaryembed/MHA/SDPA |

产物位置：本机构建 `/data/workspace/chenpengfei/ncnn/build-k230`（共享最终态）与各 `build-agent-*`；benchmark 源码与结果 `/tmp/k230bench/`；板上 `~/k230test/`（`*_bench*`、`attn_ab.sh`、`alltests/`）；模型文件在板上 `~/examples/`。

### 9.10 Interp register-aware（2026-12-14，interp2）

**改动文件（6 个）**：`interp_riscv.cpp`、`interp_riscv_zfh.cpp`、`interp_bilinear_packn.h`、`interp_bicubic_packn.h`、`interp_bilinear_packn_fp16s.h`、`interp_bicubic_packn_fp16s.h`（+420 / -37）。

**开关**：`NCNN_RVV_INTERP_VRESIZE_LMUL`（默认 **8**，设 1 回退 baseline）、`NCNN_RVV_INTERP_VRESIZE_NR`（默认 1，预算 `LMUL*(NR+1) <= 32`）、`NCNN_RVV_INTERP_HRESIZE_M4`（默认 **0**，实验开关）；全部 `!defined(__riscv_xtheadvector)` 保护，RVV sizeless 类型数组用宏展开 `IT2_VR_BODYS` 具名变量规避。

**方法**：vresize 的 beta 每个输出行恒定、rowsbuf 本来就是 `[dx][packn]` 的 k 步交错布局，因此可用一个宽 LMUL 向量一次覆盖 L 个连续 dx（L*packn 个 fp32 lane），beta 保持标量广播，无需 gather/vslideup，FMA beat 数不变而 issue/循环/标量开销按 L 下降。另实验了 bicubic hresize 的 `(LMUL=4, NR=4)`：把 alpha 预交错成 `[dx][tap][packn]`，4 个 tap 的 4*packn 连续源数据一次 m4 load + vfmul，再折回 packn lane（默认关闭）。

**K230 正确性**：`test_interp` 在 L=1/2/4/8、NR=1/3/4/7/8、H4L1/H4L8、纯默认配置共 12 个变体上退出码全 0；所有 A/B 变体的 checksum 逐位一致。共享树 `cmake --build build-k230 --target ncnn` EXIT=0。

**预算点 A/B（fp32 packed，3 轮紧凑交替，绑 CPU0；单位 µs/forward）**：

| 形状 | L1(m1) | L2 | L4 | **L8(默认)** | m4/NR4 | m4/NR7 | m2/NR8 | m8/NR3 |
|---|---|---|---|---|---|---|---|---|
| bilinear 64×64×16→128×128 | 1235 | 1059 (1.167×) | 946 (1.306×) | **919 (1.344×)** | 954 (1.295×) | 969 (1.275×) | 1061 (1.164×) | 939 (1.315×) |
| bicubic 64×64×16→128×128 | 2170 | 2664 (**0.815×**) | 1589 (1.366×) | **1525 (1.423×)** | 1590 (1.365×) | 1597 (1.359×) | 2487 (**0.873×**) | 1566 (1.386×) |
| bicubic 32×32×64→64×64 | 2126 | 2883 (**0.737×**) | 1549 (1.372×) | **1495 (1.422×)** | 1563 (1.360×) | 1587 (1.339×) | 2732 (**0.778×**) | 1520 (1.398×) |
| bicubic 28×28×32→56×56 | 816 | 898 (**0.909×**) | 601 (1.357×) | **583 (1.399×)** | 619 (1.318×) | 611 (1.335×) | 930 (**0.877×**) | 584 (1.397×) |
| bilinear 32×32×64→64×64 | 1223 | 1063 (1.150×) | 947 (1.290×) | **922 (1.326×)** | 958 (1.276×) | 988 (1.238×) | 1071 (1.142×) | 959 (1.275×) |
| bicubic 128×128×16→64×64 | 1613 | 1920 (**0.840×**) | 1513 (1.066×) | **1447 (1.115×)** | 1538 (1.049×) | 1536 (1.050×) | 1931 (**0.835×**) | 1470 (1.097×) |
| bilinear 128×128×16→64×64 | 1002 | 995 (1.007×) | 974 (1.028×) | **1002 (0.999×)** | 980 (1.023×) | 1013 (0.989×) | 1004 (0.998×) | 1002 (1.000×) |

默认 L=8/NR=1 在放大形状稳定 1.33~1.42×，缩小形状 1.0~1.12×；m8/NR3（占满 32 vreg）略逊于 L8，说明累加器数不是越多越好，L=8 已把前端 issue 降到最低。

**fp16 路径 A/B（6~10 轮紧凑交替，µs/forward）**：fp16s bilinear 810→705 (**1.148×**)、fp16s bicubic 1790→1632 (**1.104×**)、fp16sa bilinear 612→459 (**1.333×**)、fp16sa bicubic 1080→758 (**1.425×**)。

**负结果**：(a) m2（L=2 与 m2/NR8）在 bicubic 的 4 行 vresize 上一致回归 0.737~0.909×，m4/NR7 也不如 L8，故默认不用 m2、不叠加 NR；(b) bicubic hresize `(LMUL=4,NR=4)` + 交错 alpha（`HRESIZE_M4=1`）单独仅 0.956~1.059×，与 L8 叠加在 128×128→64×64 上从 1.115× 退到 1.014×，且改变浮点累加顺序（checksum 差约 1e-4），默认关闭只保留实验开关；(c) 宽 LMUL 对 hresize 的 alpha 随 dx 变化场景不适用（需 gather），与 crop/concat 的结论一致。

**产物**：构建目录 `/data/workspace/chenpengfei/build-agent-interp2`；benchmark 源码/脚本/结果 `/tmp/k230bench/it2_interpbench.cc`、`it2_build.sh`、`it2_ab*.sh`、`it2_ab*_results.txt`；板上 `~/k230test/it2_*`。

### 9.11 ConvolutionDepthWise packn 3x3/5x5 register-aware（2026-12-14，dw2）：负结果

**改动文件（5 个，独占）**：`convolutiondepthwise_3x3_packn.h`、`convolutiondepthwise_5x5_packn.h`、`convolutiondepthwise_3x3_packn_fp16s.h`、`convolutiondepthwise_5x5_packn_fp16s.h`、`convolutiondepthwise_3x3_packn_int8.h`（+约 800 行）。

**开关**：`NCNN_RVV_CONVDW_REGAWARE`，默认 **1**（baseline，K230 A/B 实测最优）；设 1 完全回退 baseline，全部代码在 `!defined(__riscv_xtheadvector)` 保护下。取值 `2/12=(m2,NR8)`、`4/14=(m4,NR4)`、`7/17=(m4,NR7)`；int8 族对应 `i32m8 NR=2/4/7`。`2/4/7` 把 L 个 lane group 映射为 L 个 kernel 列（权重/输入均连续宽 load，末 chunk 用 `[kr][g0..gL-1 packn]` 零填充，末尾折回 packn）；`12/14/17` 把 L 个 lane group 映射为 L 个连续输出列（权重按 k 步交错复制成 `[k][g0 packn]...[g(L-1) packn]`，输入宽 load 连续，无需规约直接宽 store）。fp16s 用输出列映射；int8 用 `i32m8` + `[k][g0 packn][g1 packn]`。GCC 不允许 RVV sizeless 类型数组，累加器一律用变参模板递归具名变量/引用展开；`vget` 常量下标用模板特化展开；wide LMUL 未使用 `vsetvli zero, zero`（反汇编只有 `vsetvli zero,<reg>,...` / `vsetivli`）。

**正确性**：K230 `test_convolutiondepthwise` 在 7 个开关值（1/2/4/7/12/14/17）上退出码全 0；A/B checksum 与 baseline 一致到 1e-5 内（浮点累加顺序变化在 ncnn 容差内）。`test_convolution` 在 v1/v4 上退出码同为 1（`w=9 h=7 c=13 outch=24 kernel=3`，与 baseline 完全一致，非本族改动）。共享树 `cmake --build build-k230 --target ncnn` EXIT=0。

**预算点 A/B（K230 CPU0，3 轮紧凑交替，20 iters，µs/20 forward，取 3 轮中位数）**：

| 形状 (w h c k s) | baseline v1 | m2/NR8 col v12 | m4/NR4 col v14 | m4/NR7 col v17 | m2/NR8 kcol v2 | m4/NR4 kcol v4 | m4/NR7 kcol v7 |
|---|---|---|---|---|---|---|---|
| 28 28 64 3 1 | 13000 | 21900 (0.59×) | 28000 (0.46×) | 35200 (0.37×) | 41100 (0.32×) | 26200 (0.50×) | 32600 (0.40×) |
| 56 56 16 3 1 | 12400 | 22000 (0.56×) | 26300 (0.47×) | 34400 (0.36×) | 45600 (0.27×) | 24600 (0.50×) | 32300 (0.38×) |
| 14 14 128 3 1 | 6300 | 10300 (0.61×) | 13200 (0.48×) | 16100 (0.39×) | 16400 (0.38×) | 13000 (0.48×) | 15700 (0.40×) |
| 28 28 64 5 1 | 22300 | 26200 (0.85×) | 48500 (0.46×) | 48400 (0.46×) | 42600 (0.52×) | 74200 (0.30×) | 78400 (0.28×) |
| 56 56 16 5 1 | 20800 | 25600 (0.81×) | 49500 (0.42×) | 47600 (0.44×) | 42000 (0.50×) | 75700 (0.27×) | 81100 (0.26×) |
| 28 28 64 3 2 | 4800 | 4700 (1.02×) | 4700 (1.02×) | 4700 (1.02×) | 11700 (0.41×) | 12700 (0.38×) | 15900 (0.30×) |
| 28 28 64 5 2 | 11000 | 10900 (1.01×) | 10900 (1.01×) | 10900 (1.01×) | 14000 (0.79×) | 23600 (0.47×) | 19600 (0.56×) |

（col 变体对 s2 直接走 baseline，故 1.01~1.02× 属同一实现的噪声。）

**负结果判据（paper §7）**：(1) **FMA beat 不减**，而宽 load 反而放大输入流量：baseline 3x3 用 16 个 m1 load 供 2x2 输出（4 load/output），kcol m4 需 `K*ceil(K/L)*NR` 个 m4 load，折合 9 m1-load-equivalent/output；输出列映射也要 2.25 个 m4 load/output，load beat 增加 2.25×，属访存/吞吐受限而非前端受限，不满足 §7 条件 2/3。(2) **零填充浪费**：5x5 + m4 每 tap 行做 8 组而非 5 组，m4 FMA beat 比 baseline 多 1.6×。(3) **spill 证据**（`objdump` 静态计数，`convdw5x5s1` 相关函数）：baseline 1068 条指令 / 175 m1 vfmacc / 171 vle32 / **0 spill**；`m4/NR4` kcol 1462 条 / 90 m4 vfmacc / 136 vle32 / **23 次 `vs4r.v` + 37 次 `vl4re32.v`**（宽向量 spill）；`m4/NR7` col 1763 条 / **26 vs4r.v + 25 vl4re32.v**；`m4/NR4` col 1284 条 / 21 vs4r.v + 19 vl4re32.v。`m2/NR8` col 的 5x5 只有 1 次 spill，是最接近 baseline 的点（0.81~0.85×），但仍回归。故所有预算点默认关闭、开关保留供复核，默认 `NCNN_RVV_CONVDW_REGAWARE=1`。

**产物**：独立构建 `/data/workspace/chenpengfei/build-agent-dw2`；benchmark 源码/脚本/结果 `/tmp/k230bench/dw2_bench.cc`、`dw2_ab.sh`、`/tmp/dw2_ab_results.txt`、`/tmp/dw2_ab_medians.txt`；变体库 `/tmp/dw2_lib_v*.a`、`/tmp/dw2_dis_v*.txt`；板上 `~/k230test/dw2_*`。

### 9.12 Gemm fp32 主循环 register-aware（2026-12-14，gm2）：负结果

**改动文件（1 个）**：`src/layer/riscv/gemm_riscv.cpp`（+约 220 行）。独占 13 个 gemm 族文件中，只有此文件的 `gemm_transB_packed_tile` 是 16 个 `vfloat32m1_t` 累加器（m1/NR16），与已获 +8~16% 的 im2col GEMM baseline 同构；其余 12 个文件（fp16s/bf16s/int8 变体、zfh/zvfbf 入口、winograd 变体）静态审计为 `vfwmacc`/`vfwmaccbf16` 转换链锁 m2 或已有宽 LMUL，不改。

**开关**：`NCNN_RVV_GEMM_LMUL`（默认 **1** = baseline，取 2/4 启用）、`NCNN_RVV_GEMM_NR`（累加器数，默认 4）；`!defined(__riscv_xtheadvector)` 保护，预算 `LMUL*(NR+1) <= 32`。A tile 按 k 步交错 `[k][g0 packn]...[g(L-1) packn]` 供宽 load 连续，B tile 保持 baseline `[k][block]` 布局（4 列子块 `pb = pB + kk*16 + s`，完成 16 列块才 `pB += max_kk*16`），topT 保持 baseline 布局（`pack_A_tile(C, topT_tile, ..., false)`，行组 g 偏移 `g*max_jj*packn`）。bias 类型 1/2 跨 4 行组分别 load，类型 3 从 topT join；输出 store 按 `4*g*out_hstep`/`packn*out_hstep*g` 分组；ii 循环 4*packn 步进。RVV sizeless 类型数组改用 `gm2_block<N,L>` 变参模板递归 + `gm2_join` 常量下标展开。

**正确性**：K230 上 5 个预算点 × 19 个 `test_*`（test_gemm、0a~0f、1a/1b、2a~2e、3/4/5、nt、test_convolution）**95/95 退出码 0**；A/B checksum 所有形状全部一致。曾两次因 (a) `broadcast_type_C==3` 的 pC 未随宽路径推进、(b) `replace_all` 误改 `transpose_pack_A_tile` 调用而出错，已修复。

**预算点 A/B（K230 CPU0，3 轮紧凑交替，s/forward，3 轮均值；checksum 一致）**：

| 形状 M N K (C,mode) | baseline m1/NR16 | m4/NR4 | m4/NR7 | m2/NR8 | m2/NR14 |
|---|---|---|---|---|---|
| 128 128 256 | 0.002354 | 0.002570 (0.916×) | 0.003939 (0.598×) | 0.005800 (0.406×) | 0.005896 (0.399×) |
| 128 128 1024 | 0.009541 | 0.012625 (0.756×) | 0.018160 (0.525×) | 0.023729 (0.402×) | 0.023375 (0.408×) |
| 256 256 512 | 0.016847 | 0.018411 (0.915×) | 0.029286 (0.575×) | 0.044484 (0.379×) | 0.043828 (0.384×) |
| 512 512 512 | 0.130145 | 0.143535 (0.907×) | — | — | — |
| 1024 256 1024 | 0.278636 | 0.321876 (0.866×) | — | — | — |
| 64 64 64 (MxN bias) | 0.000147 | 0.000159 (0.922×) | 0.000246 (0.595×) | 0.000369 (0.397×) | 0.000361 (0.406×) |
| 31 31 31 (MxN bias) | 0.000028 | 0.000028 (0.988×) | 0.000031 (0.894×) | 0.000046 (0.609×) | 0.000045 (0.622×) |
| 128 128 256 (M bias) | 0.002337 | 0.002482 (0.942×) | 0.003885 (0.602×) | 0.005794 (0.403×) | 0.005719 (0.409×) |
| 128 128 256 (constantA) | 0.002075 | 0.002222 (0.934×) | 0.003647 (0.569×) | 0.005596 (0.371×) | 0.005472 (0.379×) |
| 128 128 256 (constantB) | 0.002107 | 0.002232 (0.944×) | 0.003650 (0.577×) | 0.005610 (0.376×) | 0.005453 (0.386×) |

补充形状（m4/NR4）：64 64 4096 0.025348→0.041433 (0.612×)、16 16 1024 0.000733→0.001258 (0.583×)、256 64 2048 (constantA) 0.031761→0.032757 (0.970×)、32 512 512 0.011065→0.012111 (0.914×)。**所有 5 个预算点、所有形状一致回归**，最好的 m4/NR4 也只有 0.87~0.99×；m2/NR8 与 m2/NR14 约 0.37~0.62×，m4/NR7 约 0.52~0.90×。故默认设回 `NCNN_RVV_GEMM_LMUL=1`（baseline），开关保留供复核。

**判据**：与 im2col GEMM 同构却反向，说明「指令数下降」不等于性能收益（§5/§6）：此处 baseline 的 B 为标量广播、A 一次 m1 load 供 16 个独立累加器，宽 LMUL 把 16 条独立 FMA 链压成 4 条 m4 链，C908 上宽 `vfmacc_vf` 拆拍与 `vset`/`vget` join/split 开销、A tile 交错打包开销超过了前端 issue 收益；占满 32 vreg（NR7/NR14）反而更慢，寄存器预算不是越大越好。与 §9.8「gemm fp16/bf16/int8 变体转换链锁 m2、无净收益」及 §9.11 depthwise 结论一致：register-aware 需满足「宽 load 减少总流量 + 前端受限」，否则不适用。

**产物**：独立构建与变体库 `/data/workspace/chenpengfei/build-agent-gemm2`（`gm2_base/gm2_l4n4/gm2_l4n7/gm2_l2n8/gm2_l2n14`）；benchmark 源码/脚本/结果 `gm2_gemmbench.cc`、`gm2_build.sh`、`~/k230test/gm2_ab.sh`、`gm2_ab_result.txt`、`gm2_ab2_result.txt`；板上 `~/k230test/gm2_*`。


---

## 10. 第二轮：全算子 register-aware 扫描汇总（2026-12-13/14）

目标：把 198 个含 RVV intrinsics 的文件**全部**按 register-aware 方法审视，交叉编译到 K230 实板 A/B 实测，用数据体现方法优势。9 个并行 agent 按文件归属互不重叠地分工（详见 `docs/budget-audit.md` 与 `budget-audit.tsv`）。

### 10.1 覆盖与规模

| 项 | 数量 |
|---|---|
| RVV 源文件（.cpp/.h） | 274，其中含 intrinsics 198 |
| 静态预算审视 | 198（100%），见 `budget-audit.tsv` |
| 本轮 agent 分工覆盖 | 157 个未改文件 + 上轮已改 41 个 |
| 最终有改动的文件 | **89**（87 个 tracked 文件 +7387/−134 行，另有 2 个新头文件） |
| 全量正确性 | `build-k230` 全量构建 EXIT=0，**190/190** test_* 在 K230 通过 |
| 双库验证 | `/data/workspace/chenpengfei/build-baseline`（全开关=1）与 `build-k230`（默认优化值）均 EXIT=0 |

预算全部来自实板探测：`L*NR + R_op <= 32`（32 个向量寄存器、VLEN=128）。所有新开关都有 `#ifndef` 可回退保护与 `!defined(__riscv_xtheadvector)` 守卫。

### 10.2 各算子族实测加速（K230，绑 CPU0，紧凑交替 A/B）

| 算子族（agent） | 开关默认值 | 实测加速 | 正确性 |
|---|---|---|---|
| conv packed / conv1d / deconv packed（conv2） | `CONVPACK_LMUL=4,NR=4`、`CONV1D_LMUL=4,NR=4`、`DECONVPACK_LMUL=2,NR=8` | 反卷积 16×16×32→128 **5.03×**、8×8×64→64 4.46×；卷积 14×14×64→64 k3 **2.46×**、9×7×65→64 k5 2.37×；Conv1D 256×64→64 **2.11×**、64×64→128 1.94× | 6 个 test_* 全 0 |
| bf16 BinaryOp 扁平化（el1） | `BINARYOP_BF16S_FLAT=2`（`BCAST=1`、`EL1_FP32_LMUL=8`、`EL1_EXP_LMUL=1`） | broadcast b **3.88×** / a 3.91× / pb_a 3.36× / pb_b 2.28×；4096 形状 3.90× | 19 个 test_* 全 0 |
| fp32/zfh 归一化与 pooling（norm2） | `NCNN_RVV_{POOLZFH,BNZFH,SCALEZFH,INZFH,INRISCV}_LMUL=8` | instancenorm fp32 packed **1.89×**（32×32×64）、大形 1.56×；pooling zfh unpacked max 1.94×、ave packed 1.40×；batchnorm zfh 1.31×、scale zfh 1.30×、instancenorm zfh 1.32× | 10 个 test_* 全 0 |
| conv pack1ton（p1ton） | `PACK1TON_LMUL=2, NR=14` | 7×7s2 28×28×3→16 **1.349×**；56×56×3→64 3×3s1 1.057×、7×7s2 1.059× | test_convolution 5 预算点 + 默认全 0 |
| interp（interp2） | `INTERP_VRESIZE_LMUL=8`、`_NR=1`、`HRESIZE_M4=0` | bicubic 64×64×16→128×128 **1.423×**、32×32×64→64×64 1.422×；bilinear 1.344×；28×28×32→56×56 1.399× | test_interp 12 变体全 0 |
| layout / quantize / cast（misc2） | `MISC_LMUL=8` | flatten 1.24×、reshape 1.19×、cast fp32→bf16 1.19×、crop 窄 1.03× | 9 个 test_* 全 0 |
| elementwise P-Z（el2） | `EL2_F32_LMUL=4`（swish=8）、`EL2_FP16S_LMUL`、`EL2_F32_NR`（relu=3） | SELU **1.107×**、ReLU NR3 1.077×、Softplus 1.057×、Power 1.053×、Sigmoid 1.028×、TanH 1.011× | 13 个 test_* 全 0 |
| depthwise packn（dw2） | `CONVDW_REGAWARE=1`（=baseline，回退） | **全部回归** 0.32~0.85× | 7 个开关值 test_convolutiondepthwise rc=0 |
| gemm 主循环（gemm2） | `GEMM_LMUL=1`（=baseline，回退）、`NR=4` | **全部回归** 0.37~0.99× | 5 预算点 × 19 项 = 95/95 |

### 10.3 方法优势的证据

1. **覆盖完整**：198 个 intrinsics 文件全部按 `L*NR+R_op<=32` 审视（`budget-audit.tsv` 给出每文件的 m1/m2/m4/m8 声明数、FMA 数与预算类别），不是只挑几个 kernel。
2. **正收益显著且可复现**：7 个族拿到 >1.0×，最高 **5.03×**（反卷积）、3.91×（bf16 BinaryOp）、2.46×（卷积）、2.11×（Conv1D）、1.89×/1.94×（归一化/pooling zfh）；全部为 K230 实板紧凑交替 A/B，checksum 一致。
3. **布局与 LMUL 共设计是收益来源**：el1 消融证明仅 `BCAST=2`（vset 复制系数）0.97~1.02× 无收益，加上 `FLAT=2` 扁平化宽 load 才 3.91× —— 与 §3.2「m4 gather 375,971 指令 vs m4 交错 176,145 指令」一致。
4. **预算守恒可预测最优点**：conv2 的 `m4/NR7`（28+28>32）溢出回归 0.82~1.00×；el2 的 `(L=2,NR=4)` 因 `R_op` 随 NR 放大超预算回归 0.77~0.87×；norm2 的 L2 0.90~1.00×「预算不足」、L4 居中、L8 最优；`(L=4,NR=2)` 在 el2、`(L=2,NR=14)` 在 p1ton、`(L=8,NR=1)` 在 norm2/interp2 分别是各族实测最优点 —— 最优点由预算+实测共同决定，不是单调加宽。
5. **判据能识别失效边界**（同等重要）：
   - dw2 与 gemm2 两族全部预算点回归，默认值**设回 baseline**，只保留开关供复核；gemm2 反汇编证据：spill 从 baseline 244 升到 NR4 340 / NR7 446 / m2NR14 946，`vsetvli` 1048→1553。
   - p1ton `m4/NR7` 0.72~0.94×（静态 65372 vs 60583 指令，宽 LMUL 拆拍+权重重载吃掉收益）。
   - interp2 `m2/NR8` bicubic 0.737~0.909×、`HRESIZE_M4` 0.956~1.059× 且 checksum 差 1e-4，均默认关闭。
   - misc2 flatten 小形状 0.84~0.89×；conv2 小 num_output 交错组零填充 0.84× 已加 `num_group>=G` 回退 guard。
   - 已最优族 A/B 对照 ≈1.00×：packing 1.00、quantize 0.99、requantize 0.99、shufflechannel 1.00、dequantize 1.00、layernorm 1.000、rmsnorm 1.003、softmax 0.992、DeformableConv2D 1.000、no-broadcast BinaryOp 1.00、AbsVal/Eltwise/Bias 1.00 —— 证明方法能判定「无需改」。
6. **正确性兜底**：每个 agent 都跑对应 `test_*`，回归/失败一律修或把开关默认设回 baseline；共享树与全开关 baseline 两个构建均 EXIT=0，最终 190/190。

### 10.4 与上一轮结论的一致性

本轮把上一轮判定「不适用」的 9 个纯 m1 热点真的实现并实测了：其中 conv pack1ton（1.35×）、interp（1.42×）、instancenorm（1.89×）、bf16 BinaryOp（3.9×）、conv packed/deconv（最高 5.03×）确有收益，而 depthwise 与 gemm 主循环确实回归 —— 与 §7 决策规则（预算装得下、访问连续可交错、属 issue-bound、布局与 LMUL 共设计、最优点实测决定）完全吻合。上一轮「这些是布局受限的硬骨头」的判断在 conv2/conv packed 上被推翻（通过 `[k][g0..g15 packn]` 交错权重解决），说明方法本身有效，只是需要为每个结构设计对应的交错方案。

产物：各 agent 独立构建目录 `/data/workspace/chenpengfei/build-agent-*`、板上 `~/k230test/` 的 `*_bench*` 与 `*_ab*` 脚本/结果、`/tmp/k230bench/sweep_final.sh`（最终验证）、`docs/budget-audit.{md,tsv}`、`docs/register-aware-rvv-paper.md`。
