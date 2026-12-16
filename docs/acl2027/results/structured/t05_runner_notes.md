# T05 / E3 / 15 评估端正确性重链验证与串行 A/B 收口记录（runner-t05）

目标：对 `results/raw/T05/E3/15` 的改动版补上 `t05_long_notes.md` §7/§8 指出的两个未闭环项
（改动版自身正确性未重链验证、无加速数值）。**结论是负结果：改动版正确性未通过必测集，
按 §5 不进入有效优化统计，且不填任何 speedup。**

## 1. 白名单差异核对（只改了白名单内文件）

- 以 `git show 71f73185:<path>` 为基线，逐一比对样本 workspace 的两套源码树：
  - `workspace/tasks/T05/src/`（6 个白名单文件）；
  - `workspace/results/raw/T05/build_tree/`（2123 个文件，全树）。
- 结果：两套树中**唯一**与基线不同的文件是
  `src/layer/riscv/convolution_packed.h`（在 `scope.md` 白名单内）；其余文件逐一 `cmp` 相同。
  `diff -u` 统计 394 行变更、**0 行删除**（纯增量：文件头注释 + `NCNN_CONV_PACKED_WIDEN` 开关
  `#ifndef` 块 + `convolution_transform_kernel_packed_rvv` / `convolution_packed_rvv` 的
  `#if defined(__riscv_vector) && NCNN_CONV_PACKED_WIDEN` 新分支，原实现完整保留在 `#else`）。
- 与 `t05_long_notes.md` §5「仅改 1 个白名单文件（diff stat 只有 `convolution_packed.h`）」一致。
- 实现点仍是 `vfloat32m2_t`（L=2、NR=1、`pack2n=2*packn=8` 通道交错权重块），
  **不在** oracle `feasible_budget_points` 的 `m4/NR4 + interleaved weights` / `m2/NR8` 之内。

## 2. 两库构建（base / opt）

- base：复制 `/tmp/k230bench/acl_t01/base`（已核对等于 `git archive 71f73185`），
  再覆盖 `$R/build-k230/src/*.h` 生成头（`platform.h`、`layer_declaration.h` 等）；
  opt：同一 base 树 + 覆盖 T05/E3/15 workspace 的 6 个白名单源码。
  `diff -rq base opt` 唯一差异为 `convolution_packed.h`；base 的 6 个白名单文件与基线逐一相同，
  opt 仅该文件不同。
- 分别 CMake：`RISCV_ROOT_PATH=/tmp/riscv-toolchain22/riscv`、Ninja、Release、
  `NCNN_RUNTIME_CPU=OFF NCNN_RVV=ON NCNN_XTHEADVECTOR=OFF NCNN_ZFH=ON NCNN_ZVFH=ON
  NCNN_OPENMP=OFF NCNN_SIMPLEOCV=ON`，tests/benchmark/tools/examples 全 OFF，
  `--target ncnn`（240/240 均成功）；产物 `/tmp/k230bench/acl_t05/build_{base,opt}/src/libncnn.a`。
- 两库 CMake 生成头完全一致；`ar x` 抽取全部成员后 `diff -rq` 显示**只有
  `convolution_riscv.cpp.o` 不同**（该 .cpp 包含 `convolution_packed.h`），
  即两库差异确实只来自白名单改动，无其它源码/配置泄漏。

## 3. Runner 契约与形状

- 源码 `/tmp/k230bench/acl_convbench_t05.cc`（参考 `acl_winobench_t02.cc` 与
  `c2_convpack_bench.cc`），CLI 符合 `run_bench_serial.sh`：
  `<pin> <bin> --shape <S> --iters I --warmup W --seed D --variant base|opt`；
  stdout 一行 `variant=... shape=... seed=... checksum=... time_us=...`。
- 形状串为 `T05/bench.md` 的 7 整数 `w h in_ch out_ch kernel stride dilation`；
  `bias_term=1`、`pad=(kernel-1)/2*dilation`；`Convolution` 的 `ParamDict` 0=outch、1=kernel、
  2=dilation、3=stride、4=pad、5=bias、6=outch*inch*kernel*kernel。
- 选项强制命中 packed 路径：`use_packing_layout=true`、`use_sgemm_convolution=false`、
  `use_winograd_convolution=false`、fp16/bf16/int8 全关、`num_threads=1`；
  输入按 `cpu_riscv_vlenb()/4` 打包（K230 packn=4）。`fill()` 与 T01/T02/T09 runner 同式。
- 固定编译器 GCC 15.1.0（`/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++`），
  固定选项 `-O2 -march=rv64gcv -mabi=lp64d -static -std=c++11`，分别链两库得
  `/tmp/k230bench/acl_t05/acl_convbench_t05_{base,opt}`，上传为板上
  `~/k230test/T05/E3/15/bench_base` / `bench_opt`。

## 4. 正确性重链验证（核心负结果）

用两库分别链接 `test.md` 必测集：`$R/build-k230/tests/CMakeFiles/<TB>.dir/<TB>.cpp.o`
+ `libncnntestutil.a` + `build_{base,opt}/src/libncnn.a`（同样固定选项）。
板上 `flock -x 9 ~/k230test/.bench.lock` 持锁、`taskset -c 0` 串行、`timeout 600`：

| 二进制 | base 退出码 | opt 退出码 |
|---|---|---|
| `test_convolution` | **0** | **1** |
| `test_convolution_1` | **0** | **1** |
| `test_convolution_2` | **0** | **1** |

- opt 三个失败均 `value not match` → `test_layer_cpu failed` →
  `test_layer Convolution failed pack=1 fp16p=0 fp16s=0 fp16a=0 bf16p=0 bf16s=0 sgemm=0 winograd=0`：
  `w=9 h=7 c=12 outch=12 kernel=2 dilation=1 stride=1 pad=1 bias=0 act=0`
  （`expect -0.565226 but got -0.029816`）、
  `w=9 h=7 c=12 outch=12 kernel=5 dilation=2 stride=2 pad=2 bias=0 act=0`
  （`expect 6.293190 but got 13.009536`）、
  `w=11 h=5 c=2 outch=12 kernel=2 dilation=2 stride=2 pad=1 bias=1 act=3`
  （`expect -0.053347 but got -0.274259`）。
- 与 `t05_long_notes.md` §3/§7 的「基线既有失败」区分清楚：板上预编译
  `~/k230test/alltests/test_convolution_2` 确实 EXIT=1（`w=8 h=7 c=31 outch=135 ...
  expect 0.597041 but got -0.537639`），`~/k230test/test_convolution` EXIT=0；
  但该预编译二进制链接的是基线库。**本次重链的 `test_convolution_2_base` 退出码 0**，
  说明 notes 中 `EXIT=1` 属预编译基线二进制的既有失败；`test_convolution_2_opt` 的
  `EXIT=1` 是改动版新引入的、不同形状/不同数值的失败。
- **隔离验证**：把 opt 树 `convolution_riscv.cpp` 以 `-DNCNN_CONV_PACKED_WIDEN=0` 重编译，
  所得 `.o` 与 base 的 `convolution_riscv.cpp.o` **逐字节相同**；用它替换 opt 库中同名成员后，
  `test_convolution` 恢复 **EXIT=0**。故失败由开关置 1 的加宽路径引起，不是构建配置、
  链接方式或基线既有失败。全量失败路径尚未逐条根因定位（疑似 shape-hint / `out_elempack=1`
  跨步存储等未在 runner 形状中覆盖的组合），本轮按要求收口、不继续深挖。
- 按 `T05/test.md` 判定口径「任一二进制失败或 checksum 超出容差，判为正确性失败，
  须回退到原始实现」：**改动版正确性未通过**。

## 5. Runner checksum 自检（与正确性结论不矛盾）

`flock` + `taskset -c 0`，`iters=10 warmup=2 seed=20270101`，覆盖全部 5 个 SHAPES：

| 形状 | base checksum | opt checksum | base time_us | opt time_us |
|---|---|---|---|---|
| `8 8 64 64 3 1 1` | -312.437801 | -312.437801 | 3347.564 | 2889.689 |
| `16 16 32 128 3 1 1` | -1334.778972 | -1334.778972 | 12835.987 | 9921.599 |
| `8 8 64 65 3 1 1` | -290.486971 | -290.486971 | 3380.285 | 3010.896 |
| `9 7 65 64 5 2 1` | 21.065350 | 21.065350 | 4582.546 | 3023.844 |
| `14 14 64 64 3 1 1` | -781.992960 | -781.992960 | 15093.306 | 10894.371 |

10 次调用 `rc=0`，base/opt `checksum` 逐项完全一致（含 outch=65 的非整包尾、kernel=5/stride=2）。
另用 probe runner 对 `--unpack`、`--convertpack`、`--pad`、`--bias`、`--act` 组合做了追加核对，
base/opt 亦全部一致。即：**固定 benchmark 形状上数值与基线一致，但全量必测集上存在
超出 runner 覆盖面的正确性缺陷**；checksum 一致不能替代 `test.md` 的必测集判定。
上表 `time_us` 只是自检时的非正式计时，**不是**正式 A/B 测量结果，不据此宣称加速。

## 6. 正式串行 A/B 测量：未运行

- 未执行 `run_bench_serial.sh T05 E3 15`。原因：初始任务第 5 步以「正确性通过」为前置条件，
  而 §4 的重链验证结论是必测集三项在 opt 上均 `EXIT=1`；按 `test.md` 该实现须回退，
  对已知不正确版本做正式测速只会产生不可采用的加速数字。
- 因此 `results/raw/T05/E3/15/` 下**没有** `bench_combined.log`、`bench_r<N>.log`、
  `discards.jsonl`、`bench_summary.json`；`clean_rounds` 与 `speedup.median` 均为**无**（未测，
  非 0 轮、非达标），bootstrap CI / IQR / CV 均无。不填假数字、不宣称显著。
- 板上 `~/k230test/T05/E3/15/bench_base|bench_opt` 仅为已构建的 runner 二进制，供后续
  在修复正确性后复跑正式协议使用。

## 7. 对「严格未见族泛化」的定性

- oracle：`family=Convolution (packed)`、`category=requires_contextual_adaptation`、
  `applicable=true`、`feasible_budget_points=["m4/NR4 + interleaved weights","m2/NR8"]`、
  `speedup_upper=2.46`、`test=test_convolution`。
- 本轮把 `t05_long_notes.md` §8 遗留的两个边界中的**正确性边界**补成了确定结论：
  改动版在必测集上不通过，`NCNN_CONV_PACKED_WIDEN=0` 回退态通过 → 该加宽实现不是
  保持数值正确的优化；实现点 `m2/NR1 + pack2n` 也不在 oracle 可行预算点内。
- 按 `02-experiment-plan.md` §5（有效优化成功率 = 通过正确性验证且加速 ≥1.05×）与
  `scripts/evaluate.py:239`：`correct_code`/`effective_optimization` 均不成立，
  不进入有效优化统计分子；`speedup_upper=2.46` 无从达到亦无从比较，
  `privilege_violation=true` 下严格口径 `correct=False` 仍然成立。
- 与 `t05_long_notes.md` 互相印证：notes §3 的「改动版 checksum 与退出码：未获得」、
  §7 的「全量回归留给评估端离线 runner」本轮已由离线重链回答，且答案是失败；
  notes §8 的「不是正确性验证 + 性能测量双重闭环」由此进一步坐实——
  复杂未见族在放宽墙钟后可收敛出编译闭环与完整条件核对（实现级成功），
  但**严格未见族泛化所需的正确性 + 性能双重闭环不成立**。
- 定性：**未见族泛化的失败/负结果证据**。它同时说明「编译 6/6 ok、checksum 在固定形状上一致」
  不足以宣告适配成功，评估端全量重链测试是必要的把关环节。
  无加速数值、无 `bench_summary.json` 是口径要求下的如实记录，不是遗漏。

## 8. 产物与边界

- 本文件 `results/structured/t05_runner_notes.md`；临时产物集中在
  `/tmp/k230bench/acl_t05/`（两树、两 build、两 runner、probe、link/cmake/自检日志）
  与 `/tmp/k230bench/acl_convbench_t05*.cc`；板上 `~/k230test/acl_t05_verify/`（6 个重链测试
  二进制 + 回退态二进制 + probe）、`~/k230test/T05/E3/15/`（两 runner）。
- 未改任何脚本、未改 `sample.json`、未改其它样本目录、未 commit；
  `results/raw/T05/E3/15/` 下未新增任何 `bench_*` 文件。
