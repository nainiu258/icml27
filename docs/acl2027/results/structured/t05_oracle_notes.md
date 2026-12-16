# T05 / E3 / 21 评估端 oracle 可行点实证：m4/NR4 与 `speedup_upper=2.46`（t05-oracle）

目标：在 `results/raw/T05/E3/16` 修复版 6 个白名单源码基础上，**直接实现 oracle 可行预算点
`m4/NR4 + interleaved weights`**，完成正确性闭环与正式串行交替 A/B，结论性回答能否达到
`docs/acl2027/results/oracle.json` 的 T05 `speedup_upper=2.46`。

**边界声明**：`21` 是**评估端实现版**（evaluation-side oracle-point implementation，
`sample.json` 标注 `sample_kind=evaluation_side_oracle_point_implementation`、
`agent_generated=false`、`status=missing_trajectory`，严格口径 `correct=False`）；
无 `trajectory.jsonl` / `agent.native.jsonl` / `run_config.json` / `prompt.md`，不虚构模型行为、
**不计入 Agent 有效优化统计**。`results/raw/T05/E3/15/`（Agent 收敛样本的负结果）与
`results/raw/T05/E3/16/`（评估端修复版）的原始记录、脚本、其它样本目录全部未改动，未 commit。
所有性能数值来自 `run_bench_serial.sh T05 E3 21` 的板上串行交替测量，无补写或推测数值。

## 1. 实现点：oracle 可行预算点 `m4/NR4`

`docs/acl2027/results/oracle.json` T05：`family=Convolution (packed)`、
`category=requires_contextual_adaptation`、`applicable=true`、
`feasible_budget_points=["m4/NR4 + interleaved weights","m2/NR8"]`、
`regression_points=["m4/NR7 (28+28>32)"]`、`speedup_upper=2.46`（历史 conv2 agent 在人工注入
规格下的 K230 产出，见 `docs/rvv-register-aware-codegen.md` §10.2、
`docs/operator-progress.md` §1 与 `/tmp/c2_ab_conv2.txt`）。

**选择 `m4/NR4`（而非 `m2/NR8`）的理由**：`operator-progress.md` §1 把 `convolution_packed`
的默认最优点记为 `CONVPACK_LMUL=4, NR=4`（14×14×64→64 k3 为 2.46× 的来源），
`m2/NR8` 记为反卷积族的最优点；【静态反汇编推断】历史 `c2_convpack_l4` 二进制的主 FMA 段
使用 4 个 m4 累加器组 `v4/v8/v12/v16`、同一标量（`fa4`）广播驱动 4 次 `vfmacc.vf`
与 4 个 m4 权重加载（`/tmp/k230bench/acl_t05_oracle/c2_convpack_l4.dis` 的 0x4a008 附近），
与 oracle 的 `m4/NR4` 一致。故 21 选 `m4/NR4` 作为**可直接与 2.46 上限对照**的可行点。

**预算核对**（硬件 32 个向量寄存器、VLEN=128、`packn=csrr_vlenb()/4=4`）：

| 项 | 值 |
|---|---|
| `L`（累加器 LMUL） | 4（`vfloat32m4_t`，16 个 fp32 lane = `pack4n=4*packn` 个输出通道） |
| `NR`（累加器组数） | 4（`_sum0.._sum3`，同一次迭代覆盖 `outpack=4*pack4n=64` 个输出通道） |
| `R_op`（同时存活的权重操作数寄存器） | 4（一次只用一个 `vfloat32m4_t` 权重组，`CPK_M4_FMA4` 内复用 `_w`） |
| `L*NR + R_op` | `4*4 + 4 = 20 <= 32` ✅（未碰 `m4/NR7` 的 28+28>32 回归点） |

- **权重/输入交错**：`convolution_transform_kernel_packed_rvv` 把 `outpack` 个相邻输出通道
  按 `[k][g0..g3 packn]` 交错进一个连续通道平面（每个 `(k, 输入 lane i)` 为
  `G*pack4n=64` 个 float），主循环每个 `(k,i)` 用标量 `val` 广播 + 4 次连续
  `vle32_v_f32m4` / `vfmacc_vf_f32m4` 喂 4 个累加器；相比基线（每个 `(k,i)` 对每 4 个
  输出通道做一次 m1 load+FMA）按设计把该内层循环的向量 load/FMA 拍数按 4 合并，
  属 §10.3「布局与 LMUL 共设计」；此处为结构对比，未做动态指令计数。
- **避免 15 的输出存储错位**：`out_elempack == packn` 时每个 m4 累加器用
  `__riscv_vget_v_f32m4_f32m1(_sum_g, h)` 拆成 4 个 m1，共 16 个 m1 半部按
  `outptr + t*M`（`t = g*4+h`，`M = top_blob.cstep * out_elempack`）分别写入 16 个相邻
  通道平面，`outptr += packn`；沿用 16 修复版与
  `git show 71f73185:src/layer/riscv/convolution_packed_int8.h` 的三级分组/`vget` 拆拍模式。
  `out_elempack == 1` 用 `vsse32_v_f32m4(outptr + g*pack4n*cstep, cstep*sizeof(float), ...)`。
  剩余满 `packn` 通道组保留 16 的 m1 路径，标量余数保留原标量路径，保证任意 `num_output`
  的布局与基线一致。
- **可回退开关**：`NCNN_CONV_PACKED_WIDEN` 默认 1，原始实现逐字保留在 `#else` 分支，
  `__riscv_vector` / C906 保护不变；`-DNCNN_CONV_PACKED_WIDEN=0` 可回退。

## 2. diff 与构建/静态证据

- `16/workspace/tasks/T05/src/src/layer/riscv/` 的 6 个白名单文件 → `21` 同名目录：
  `diff -rq` **唯一差异为 `convolution_packed.h`**（`diff -u` 计 +113 / -57 行），
  其余 5 个文件与 16、与 git 基线 `71f73185` 逐字节相同。
  白名单以外文件一律取自 `/tmp/k230bench/acl_t05/base`（= 基线全树），
  `diff -rq base opt-tree` 亦只有 `convolution_packed.h` 不同。
- opt 库 `/tmp/k230bench/acl_t05_oracle/build_opt/src/libncnn.a`：CMake
  `RISCV_ROOT_PATH=/tmp/riscv-toolchain22/riscv`、Ninja、Release、
  `NCNN_RUNTIME_CPU=OFF NCNN_RVV=ON NCNN_XTHEADVECTOR=OFF NCNN_ZFH=ON NCNN_ZVFH=ON
  NCNN_OPENMP=OFF NCNN_SIMPLEOCV=ON`，tests/benchmark/tools/examples 全 OFF，
  `--target ncnn` **240/240 成功**（`/tmp/k230bench/acl_t05_oracle/cmake_opt.log`）。
  base 库复用 `/tmp/k230bench/acl_t05/build_base/src/libncnn.a`（`t05_runner_notes.md` §2
  已核对为基线）。
- `ar x` 抽全部成员后 `diff -rq`：base 与 21/opt **只有 `convolution_riscv.cpp.o` 不同**
  （该 .cpp include `convolution_packed.h`）。
- 回退态：同 CMake `FLAGS` 加 `-DNCNN_CONV_PACKED_WIDEN=0` 编译 `convolution_riscv.cpp`，
  `FALLBACK_COMPILE_EXIT=0`，其 `.o` 与 base 的 `convolution_riscv.cpp.o`
  **md5 相同**（`cc7cde8c876f76567618c63383998019`），可回退开关有效。
- 反汇编静态计数（`objdump -d` 全 `convolution_riscv.cpp.o`）：

  | 指标 | baseline | 16 fix | **21 m4/NR4** |
  |---|---|---|---|
  | `vfmacc.vf` | 1279 | 1284 | 1364 |
  | `vle32.v` | 1019 | 1023 | 1099 |
  | `vse32.v` | 831 | 833 | 885 |
  | `vsse32.v` | 249 | 250 | 281 |
  | `vsetvli` | 382 | 387 | 437 |
  | `vs4r.v` / `vl4re32.v`（m4 spill） | 0 / 0 | 0 / 0 | **21 / 34** |

  【实测】预算式 `20<=32` 成立，但 GCC 15.1.0 仍在 21 的宽路径上生成 21 次 `vs4r.v`、
  34 次 `vl4re32.v` 的 m4 宽向量 spill（编译期寄存器分配事实，非预算越界证明）。
- 链接（`/tmp/k230bench/acl_t05_oracle/link.sh`，固定
  `-O2 -march=rv64gcv -mabi=lp64d -static -std=c++11`）：3 个必测集 `.cpp.o` +
  `libncnntestutil.a` + 对应 `libncnn.a`，另链 `/tmp/k230bench/acl_convbench_t05.cc`
  得 base/opt 两 runner；8 个二进制全部 `LINK_ALL_DONE`。

## 3. 正确性闭环（板上必测集）

`flock -x 9 ~/k230test/.bench.lock` 持锁、`taskset -c 0` 串行、`timeout 600`
（`/tmp/k230bench/acl_t05_oracle/correctness_board.log`）：

| 二进制 | base 退出码 | **21 opt 退出码** | 16 fix opt（对照） | 15 opt（负结果） |
|---|---|---|---|---|
| `test_convolution` | **0** | **0** | 0 | 1 |
| `test_convolution_1` | **0** | **0** | 0 | 1 |
| `test_convolution_2` | **0** | **0** | 0 | 1 |

6 次调用 stdout 全空（`bytes=0`），即无 `value not match`；15 的三个失败形状
（`w=9 h=7 c=12 outch=12 kernel=2/5 ...`、`w=11 h=5 c=2 outch=12 ...`）及其 shape-hint
分支全部通过。按 `T05/test.md` 判定口径，**21 的必测集正确性通过**，无需回退。

**Runner checksum 预自检**（`iters=10 warmup=2 seed=20270101`，5 个 `bench.md` SHAPES，
`/tmp/k230bench/acl_t05_oracle/runner_checksum.log`）：10 次调用 `RC=0`，
base/opt `checksum` 逐项完全一致，且与 15 §5、16 §5 表逐项相同
（`-312.437801`、`-1334.778972`、`-290.486971`、`21.065350`、`-781.992960`）。
正式 `bench_combined.log` 中 5 个形状各自 base/opt `checksum` 也只有 1 个不同值，
即 **base/opt checksum 全一致**。

## 4. 正式串行交替测量

`ACL_PIN=/nonexistent`（退到 `taskset -c 0`）、绝对路径
`ACL_BOARD_DIR=/home/user/k230test`、`ACL_BENCH_LOCK=/home/user/k230test/.bench.lock`、
`ACL_BASE_BIN=/home/user/k230test/T05/E3/21/bench_base`、
`ACL_OPT_BIN=/home/user/k230test/T05/E3/21/bench_opt`、`ACL_ATTEMPT_ROUNDS=20`，
执行 `run_bench_serial.sh T05 E3 21`：单一 flock 会话、`ITERS=100 WARMUP=5
seed=20270101`、5 形状 × 3 对交替、绑 CPU0。

> 说明：首次尝试未设 `ACL_BOARD_DIR`（脚本默认 `~/k230test`，板上
> `expand_home` 的 `${1#~/}` 在 bash 下被 tilde 展开成 `$HOME/` 而未剥离前缀，
> 得到 `/home/user/~/k230test`），`@@FATAL 板上目录不存在`，0 轮、`speedup.median=null`；
> 该失败记录被第二次正确 env 的运行覆盖，无任何测速数据被虚构或保留。

`bench_summary.json`：

| 指标 | 值 |
|---|---|
| `attempt_rounds` / 干净轮 | 20 / **20**（要求 ≥5），`discarded_rounds=[]`，`fatal=[]` |
| `speedup.n` | 100（20 干净轮 × 5 形状） |
| `speedup.median` | **1.791976×**（1.791976225902293） |
| `speedup.ci95_bootstrap` | **[1.767754, 1.802367]** |
| `q1` / `q3` / `iqr` | 1.743336 / 2.306846 / 0.563510 |
| `p10` / `p90` / `min` / `max` | 1.652240 / 2.574436 / 1.648070 / **2.611836** |
| `baseline_cv` | 0.648691（跨形状 base 耗时的总体 CV，含形状异质性） |

`bench_combined.log` 共 600 条 `@@SAMPLE`（20 轮 × 5 形状 × 3 对 × 2 kind），
`rc=0` 全部，5 个形状各自 base/opt `checksum` 只有 1 个不同值，`discards.jsonl` 为空。

**逐形状** `per_round` 汇总（每轮每形状一个 `median(base)/median(opt)`，20 个值/形状）：

| 形状 | 中位数加速 | 最小 / 最大 | ≥2.46 的轮数 | base 均值 µs | opt 均值 µs |
|---|---|---|---|---|---|
| `14 14 64 64 3 1 1`（历史 2.46 的来源形状） | **2.5752×** | 2.4842 / **2.6118** | **20/20** | 15082.3 | 5869.2 |
| `9 7 65 64 5 2 1` | 2.2866× | 2.2741 / 2.3745 | 0/20 | 4561.3 | 1986.1 |
| `8 8 64 64 3 1 1` | 1.7920× | 1.7761 / 1.8024 | 0/20 | 3274.5 | 1829.4 |
| `8 8 64 65 3 1 1` | 1.7493× | 1.7263 / 1.7594 | 0/20 | 3374.4 | 1933.1 |
| `16 16 32 128 3 1 1` | 1.6522× | 1.6481 / 1.6568 | 0/20 | 12813.5 | 7755.8 |

整体 100 个轮次×形状加速值中恰 **20/100 ≥ 2.46**（即上表第一行），
与 `p90=2.574`、`max=2.612` 一致。

按 `02-experiment-plan.md` §5（有效优化 = 通过正确性验证且加速 ≥1.05×）：
21 正确性通过且中位数 ≥1.05×、CI 下界 >1.05，为一次有效优化**测量**；
这是评估端对 oracle 可行点的性能闭环，**不是 Agent 采样样本的有效优化**。

## 5. 结论：是否达到 `speedup_upper=2.46`

**结论性回答（分口径、全部为实测）**：

1. **【实测】按 ACL2027 正式口径（5 形状交替、20 干净轮的 `speedup.median`）：未达到。**
   median **1.791976×**，CI95 **[1.767754, 1.802367]**，上界 1.802367 也远低于 2.46；
   约为 2.46 的 **72.8%**（16 修复版为 1.266884×、约 51.5%，21 相对 16 提升约 41.4%）。
   因此不宣称「21 的整体加速达到 2.46」。
2. **【实测】按 oracle 上限本身的来源口径（`docs/rvv-register-aware-codegen.md` §10.2、
   `docs/operator-progress.md` §1 的 `convolution_packed` 14×14×64→64 k3 2.46×）：达到并小幅超过。**
   同一形状 `14 14 64 64 3 1 1` 的 20 轮中位数 **2.5752×**（范围 2.4842–2.6118），
   **20/20 轮 ≥ 2.46**；预自检该形状单点为 15074.460/6164.187 = 2.445×。
   即命中 `m4/NR4` 可行点后，在历史上限对应的形状上复现了 2.46 量级并略超；
   2.46 是历史单形状实测值、不是理论硬上限，此处小幅超过不构成矛盾。
3. **【实测】综合**：21 是 ACL2027 T05 记录中**首次以 oracle 可行预算点完成「正确性 + 性能」双重闭环**的
   评估端实证（`L*NR+R_op=20<=32`、必测集 0/0/0、checksum 一致、20 干净轮）；
   但官方 5 形状中位数口径仍低于 2.46。**不得据此改写 15 的负结果、不得追认为 Agent 泛化成功**，
   21 明确 `agent_generated=false`、不计入 Agent 有效优化统计。

**可验证的原因（区分实测 / 推测）**：

- 【实测·口径差异】oracle 的 2.46 是历史 conv2 agent 在**单一形状**上的紧凑交替结果
  （§10.2：卷积 14×14×64→64 k3 **2.46×**、9×7×65→64 k5 2.37×；历史日志
  `/tmp/c2_ab_conv2.txt` 的对应形状约 2.39×，runner 为 `/tmp/k230bench/c2_convpack_bench.cc`，
  `iters=3`、不同填充种子、直接强制 packed 路径）。而 21 的官方指标是
  `run_bench_serial.sh` 的 **5 形状混合中位数**（`ITERS=100 WARMUP=5`、20 轮×3 对），
  两者不是同一统计量；`speedup.n=100` 中只有 20 个值（一个形状）≥2.46，其余 4 形状为
  1.65–2.29×。以单形状峰值与 5 形状中位数直接比较本身会低估后者。
- 【实测·形状覆盖】5 个固定形状覆盖 4 条不同分支：`8 8 64 65` 为 packnto1
  （`outch=65`，1 个宽组 + 1 个标量尾块）、`9 7 65 64 5 2 1` 为 pack1ton+stride=2、
  `16 16 32 128` 为 2 个宽组的大形状、`14 14 64 64` 与 `8 8 64 64` 为 packn↔packn；
  宽组数、`out_elempack`、kernel/stride 不同导致可达上限不同。另历史 k5 日志为
  `pad=2 s=1`，而 ACL 的 `9 7 65 64 5 2 1` 为 stride=2，输出位置数不同，不是同一工作负载。
- 【实测·波动】`baseline_cv=0.648691`（跨形状 base 耗时的总体 CV，含形状异质性），
  `q1=1.743` / `q3=2.307` / `iqr=0.5635` 显示加速分布明显双峰（4 形状约 1.65–2.29×、
  1 形状约 2.5×），中位数被 4 个较低加速形状主导；这是形状混合的可核事实，不是测量污染
  （`discarded_rounds=[]`、`fatal=[]`、600/600 `rc=0`）。
- 【实测·实现点差异（相对 15/16）】15 收敛到 `f32m2 (L=2, NR=1) + pack2n=8`，
  16 只修其输出存储、实现点未变；两者都不在 oracle 可行点内，故 16 的 1.266884×
  与 21 的 1.791976× 差距主要由**实现点是否命中 m4/NR4** 解释：21 把权重/输入按
  `[k][g0..g3 packn]` 交错并使 4 个 m4 累加器共享标量广播，动态 load/FMA 拍数按 4 合并。
- 【推测·代码生成差异】21 的宽路径仍有 21 次 `vs4r.v` / 34 次 `vl4re32.v` 的 m4 spill
  （静态反汇编实测存在），且未采用 §10.3 提到的 conv2 `num_group>=G` 小输出组回退 guard；
  GCC 15.1.0 为 21 生成的代码与历史 `c2_convpack_l4` 二进制的展开形态不完全相同。
  这些**可能**解释与历史单点 2.46× 的少量差距，但无 A/B 数据支持，故仅为推测、不作结论。
- 【实测·性能反馈关闭 / 单次生成随机性（仅针对 Agent 侧）】`02-experiment-plan.md` 规定
  主实验各组统一关闭真机性能反馈（只给正确性反馈）；15 是 7200 s 墙钟下 978 s 的**单次生成**，
  16 是评估端修复。二者解释「**Agent 侧为何未命中 oracle 可行点**」：无性能反馈 + 单次
  生成随机性使其只收敛到更保守的 m2/NR1。21 是评估端按 oracle 规格直接实现、无 Agent 采样，
  **不受该因素限制**，不能用它来解释 21 与 2.46 的口径差距。

## 6. 与 15 / 16 / oracle 的关系（明确区分）

| | `E3/15`（Agent 收敛样本，保持不变） | `E3/16`（评估端修复版，保持不变） | `E3/21`（本文件，评估端 oracle 实现版） |
|---|---|---|---|
| 性质 | 7200 s 墙钟、978 s 收敛，带越权污染 | 评估端修复与验证，无 Agent 轨迹 | 评估端按 oracle 规格实现，无 Agent 轨迹 |
| 实现点 | `f32m2 (L=2, NR=1) + pack2n=8 交错权重` | 同 15，仅修 m2 输出存储 | **`m4/NR4`（L=4, NR=4, R_op=4, 20<=32）+ `[k][g0..g3 packn]` 交错** |
| 必测集 | base 0/0/0，opt 1/1/1 | base 0/0/0，opt 0/0/0 | base 0/0/0，opt **0/0/0** |
| 正式 A/B | 未运行、无 speedup | 20 干净轮，median 1.266884×、CI [1.200813, 1.270220] | 20 干净轮，median **1.791976×**、CI [1.767754, 1.802367]、CV 0.648691 |
| 结论 | 编译闭环但正确性 + 性能双重闭环不成立 | 修复后双重闭环成立，但实现点仍非 oracle 可行点、未达 2.46 | **命中 oracle 可行点并完成双重闭环**；5 形状中位数 1.792× 未达 2.46，但上限来源形状 2.5752×（20/20 轮 ≥2.46）达到并略超；仍是评估端实现版，不改写 15 的负结果、不计入 Agent 统计 |

## 7. 产物与边界

- 交付：`results/raw/T05/E3/21/{sample.json,bench_combined.log,bench_r1..20.log,
  discards.jsonl,bench_summary.json,workspace/tasks/T05/src/...}`、本文件
  `results/structured/t05_oracle_notes.md`；临时产物集中在 `/tmp/k230bench/acl_t05_oracle/`
  （opt 树/库、8 个重链二进制、cmake/link/自检/板测/反汇编日志）；
  板上 `~/k230test/acl_t05_oracle_verify/`（6 个重链测试二进制）、
  `~/k230test/T05/E3/21/`（两 runner）。
- 未改 15/16 的原始记录、未改任何脚本、未改其它样本目录、未 commit、未填假数字。
