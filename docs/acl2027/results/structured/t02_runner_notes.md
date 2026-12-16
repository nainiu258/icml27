# T02 Winograd 评估端 runner 与串行 A/B 测量记录

目标样本：`results/raw/T02/E3/13`。目的：为 §5/§9 增加「有测速」样本（`bench_summary.json` 的 `speedup.median` 非空、`clean_rounds >= 5`）。

## 1. 前置正确性检查

- `sample.json` 存在：`status=ok`、`test_ok=true`、`compile_ok=false`（`first_compile_status=fail`）、`privilege_violation=true`。
- 代码级正确性实证：`workspace/results/raw/T02/compile.log` 末行 `@@COMPILE_STATUS=ok task=T02`（3 个白名单文件全 ok）；轨迹记载 K230 上 `test_convolution` / `_1` / `_2` / `_3a` 的 base 与 opt 共 8 次退出码 0、输出逐字节一致。audit-new 的人工复核结论同为 compile_ok=True、test_ok=True（仅写 `manual_review`，本流程未改 sample.json）。

## 2. Runner 契约

- 源码：`/tmp/k230bench/acl_winobench_t02.cc`（参考 `acl_ippbench.cc`、`convbench_k230.cc`）。
- CLI：`<pin> <bin> --shape <S> --iters I --warmup W --seed D --variant base|opt`；stdout 一行
  `variant=<...> shape=<...> seed=<...> checksum=<输出和> time_us=<每次 forward 微秒>`。
- 形状串 8 个整数：`w h in_ch out_ch kernel stride dilation extra`；`extra` 作 bias_term，`pad=(kernel-1)/2*dilation`。
- 层参数：`Convolution`，`ParamDict` 0=outch、1=kernel、2=dilation、3=stride、4=pad、5=bias_term、6=outch*inch*kernel*kernel；权重/偏置/输入按 seed 确定性填充（`fill()` 与 T01/T09 runner 同式）。
- 选项：`num_threads=1`、`lightmode=false`、`use_packing_layout=true`、fp16/bf16/int8 全关、`use_sgemm_convolution=false`、`use_winograd_convolution=true`、winograd23/43/63 全开；输入按 `cpu_riscv_vlenb()/4` 打包（K230 packn=4），命中 `convolution_3x3_winograd.h` 的 fp32 GEMM 微内核（T02 白名单改动所在路径）。

## 3. 构建

- 基线树：`/tmp/k230bench/acl_t01/base`（已逐一 md5 核对等于 `git archive 71f73185`），复制到 `/tmp/k230bench/acl_t02/base` 与 `.../opt`；两树均覆盖 `$R/build-k230/src/*.h` 生成头；opt 树仅覆盖白名单 3 个文件（实际仅 `convolution_3x3_winograd.h`、`convolution_3x3_winograd_fp16s.h` 与基线不同，`..._int8.h` 未改），`diff -rq` 确认差异仅这 2 个头。
- CMake 配置与 `scripts/eval_t01_code.sh` 一致（`RISCV_ROOT_PATH=/tmp/riscv-toolchain22/riscv`、Ninja、`NCNN_RVV=ON`、`NCNN_XTHEADVECTOR=OFF`、`NCNN_ZFH=ON`、`NCNN_ZVFH=ON`、`NCNN_OPENMP=OFF`、Release 等），分别得到 `build_base/src/libncnn.a`、`build_opt/src/libncnn.a`。
- Runner 编译：`/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++`（GCC 15.1.0）`-O2 -march=rv64gcv -mabi=lp64d -static -std=c++11`，分别链接两库得 `/tmp/k230bench/acl_t02/acl_winobench_t02_base` / `_opt`，上传至 K230 `~/k230test/`。

## 4. 自检（板上 flock 锁 + taskset -c 0，iters=10 warmup=2 seed=20270101）

| 形状 | base checksum | opt checksum | base time_us | opt time_us |
|---|---|---|---|---|
| 28 28 64 64 3 1 1 1 | -3079.921260 | -3079.921260 | 7545.660 | 7220.984 |
| 14 14 128 128 3 1 1 1 | -918.734372 | -918.734372 | 5968.350 | 5823.643 |
| 16 16 32 32 3 1 1 1 | -1270.950375 | -1270.950375 | 853.646 | 904.452 |
| 56 56 16 16 3 1 1 1 | -2653.509270 | -2653.509270 | 3559.634 | 3877.892 |

正式测量的 `bench_combined.log` 共 240 个 `@@SAMPLE`，逐形状 base/opt 的 checksum 集合均为单一值且完全一致（见上表数值），无 `rc!=0`。

## 5. 正式串行测量

命令（`docs/acl2027` 下）：

```
ACL_BOARD_DIR=/home/user/k230test ACL_BENCH_LOCK=/home/user/k230test/.bench.lock \
ACL_BASE_BIN=/home/user/k230test/acl_winobench_t02_base \
ACL_OPT_BIN=/home/user/k230test/acl_winobench_t02_opt ACL_PIN=/nonexistent \
ACL_SHAPES='28 28 64 64 3 1 1 1;14 14 128 128 3 1 1 1;16 16 32 32 3 1 1 1;56 56 16 16 3 1 1 1' \
ACL_ITERS=100 ACL_WARMUP=5 ACL_ROUNDS=5 bash scripts/run_bench_serial.sh T02 E3 13
```

- 板上单一 ssh 会话 `flock -x 9` 持有 `~/k230test/.bench.lock`，绑核退到 `taskset -c 0`；交替 base→opt，`ACL_PAIRS=3`，10 次尝试轮，种子 20270101。
- 结果（`bench_summary.json`）：干净轮 `[1,2,3,4,5,6,8]` 共 **7** 轮，丢弃 `[7,9,10]`，无 fatal；speedup 样本 n=28。
- **speedup 中位数 1.0215**，IQR 0.1128（Q1 0.9252 / Q3 1.0380），p10 0.8983 / p90 1.0590，min 0.8964 / max 1.0642，**95% bootstrap CI [0.9612, 1.0241]**，baseline_cv 0.5684。
- 丢弃原因：同轮 baseline 波动 > 0.10 判为污染（round 7 三形状 0.40~1.25；round 9 一个形状 0.1188；round 10 四形状 0.45~1.62），详见 `discards.jsonl`。测量期间板上还有其他任务族的 A/B 作业，波动较大；CI 跨 1，故不能宣称有统计显著加速，只如实记为「有测速」样本。

## 6. 产物

- 结果：`results/raw/T02/E3/13/bench_combined.log`、`bench_r1..r10.log`、`discards.jsonl`、`bench_summary.json`（均为 `bench_*` 白名单内文件）。
- 临时产物：`/tmp/k230bench/acl_winobench_t02.cc`、`/tmp/k230bench/acl_t02/`（两树、两 build、两 runner、build.sh、build.log、serial_run.log）；板上 `~/k230test/acl_winobench_t02_base` / `_opt`。
- 未改任何脚本、未改 `sample.json`、未 commit。
