# T13 / E3 / 13 评估端串行 A/B 测量记录（runner-t13）

目标样本：`results/raw/T13/E3/13/sample.json`（T13 = GEMM 主循环，`status=ok`,
`compile_ok=true`, `test_ok=true`, `applicability_judgement=reject`）。
用途：为 §9「完整纳入失败、退化、无提升」补一个**不适用任务正确保留原实现**的量化对照样本，
并增加有测速样本数。**不修改 `sample.json`、不改脚本、不 commit。**

## 1. 逐字节一致性（核心前提）

T13 workspace 白名单源码目录：
`results/raw/T13/E3/13/workspace/tasks/T13/src/src/layer/riscv/`。
逐文件用 `git show 71f73185:src/layer/riscv/<f> | cmp -s - <workspace 文件>` 比对，**5/5 全部 IDENTICAL**：

| 白名单文件 | md5（workspace = git） | sha256（workspace = git） |
|---|---|---|
| gemm_riscv.cpp | 79ef720d44c3a78ec3bf55c56c79a3c3 | 489b5b5ee7c26d16d94802cb96823b3a1d521169d2265070e0efe3d603a4842c |
| gemm_riscv.h | 28657385c1e84865ffc2843a4eec5e04 | 56412bbfcedc9595b58715f012b280c43bdc955f1208179a631c01983ddda267 |
| gemm_bf16s.h | 29aea616326dd22259023f94d296680b | b7f42d258d0ee5c78fe48f17bbb431149551a8de168f8dc04883f043502a8ed4 |
| gemm_bf16s_fp16s.h | 0d36d78b05bfa402028d22ea8528cc15 | a21e965da1460cc8e4c35b52b5f8636e3995107b2382ca028167a4d74e2dcad3 |
| gemm_wq_int8.h | f09a1fdf0dc4c82c2f9d2a7b6aaa1cb6 | 694287824fc667bf84c1d4dbb8b0ce59c2cb5a7b1d0a501e1b026105ba1a17e7 |

构造的两棵源码树：
- `/tmp/k230bench/acl_t13/base`：`cp -a /tmp/k230bench/acl_t01/base`（git archive 71f73185 基线树）
  + `cp -a $R/build-k230/src/*.h` 生成头；
- `/tmp/k230bench/acl_t13/opt`：同上，再覆盖 T13 workspace 的 5 个白名单文件。

`diff -rq acl_t13/base acl_t13/opt` **无差异**（两树逐字节相同）；两树的 5 个白名单文件也逐一
与 `git show 71f73185:...` cmp 通过（base=OK、opt=OK）。即「优化版」实际上完全等于基线，
符合 `applicability_judgement=reject` 的**不采用优化/保留原实现**判定。

## 2. 构建（base / opt 两库分别 CMake 编译）

- configure 与 `scripts/eval_t01_code.sh` 一致：`RISCV_ROOT_PATH=/tmp/riscv-toolchain22/riscv`、
  Ninja、固定 toolchain 文件、`CMAKE_BUILD_TYPE=Release`、
  `NCNN_RUNTIME_CPU=OFF NCNN_RVV=ON NCNN_XTHEADVECTOR=OFF NCNN_ZFH=ON NCNN_ZVFH=ON
  NCNN_OPENMP=OFF NCNN_SIMPLEOCV=ON`，关闭 tests/benchmark/tools/examples；
  构建目录 `/tmp/k230bench/acl_t13/build_{base,opt}`，各 240 个编译目标完成（日志
  `cmake_*.log` / `build_*.log`）。
- 两库 `src/libncnn.a` 均为 10,726,830 字节；sha256 分别为
  `cd9b38fe…`（base）与 `dc28e862…`（opt），差异来自静态库对象内 `__FILE__`/构建路径字符串
  （两次 CMake 的源码/构建目录路径不同），**源码内容无差异**。
- Runner 用固定 GCC 15.1.0 `/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++`
  `-O2 -march=rv64gcv -mabi=lp64d -static -std=c++11` 分别链接两库（`-lm -ldl -lpthread`）：
  `/tmp/k230bench/acl_gemmbench_base` 与 `..._opt`，
  **两版 runner 二进制 sha256 完全相同：`ec8c8cbe9083d44ed48c9ca36f94d66767876c4905f944875f479cab9445e8bf`**
  （静态链接中被拉入的代码一致）；板上 sha256 复核一致。

## 3. Runner 契约与形状

- 源码 `/tmp/k230bench/acl_gemmbench.cc`（参考 `acl_ippbench.cc` 的契约与板上
  `gm2_gemmbench.cc` 的 Gemm 构造）。
- CLI：`<pin> <bin> --shape <S> --iters I --warmup W --seed D --variant base|opt`；
  stdout 单行 `variant=… shape=… seed=… M=… N=… K=… ctype=… mode=… checksum=… time_us=…`，
  含协议要求的 `time_us=<µs/forward>` 与 `checksum=<输出和>`。
- 层构造：`ncnn::create_layer("Gemm")`；`ParamDict`：0/1 = alpha/beta=1，
  2/3 = transA/transB=0，4/5 = constantA/constantB（由 mode 位决定），6 = constantC=0，
  7/8/9 = M/N/K，10 = -1，11 = output_N1M=0，14 = output_transpose=0。
  A(K,M)、B(N,K)、C 由 `ctype` 决定（0 none / 1 scalar / 2 M / 3 N / 4 MxN），
  数据用固定 `fill()`（`seed+33/+55/+77`）确定性生成；`opt.num_threads=1`, `lightmode=false`,
  `use_packing_layout=true`, fp16/bf16/int8 全关。runner 内 `sched_setaffinity` 绑 CPU0，
  板上再 `taskset -c 0`。
- 形状串为 bench.md 的 `M N K ctype mode iters`（与板上 `gm2_gemmbench.cc` 参数顺序一致），
  `--iters` 统一由 CLI 给定（协议 ITERS=100），串内 iters 仅作标签：

| SHAPES（原样） | M | N | K | ctype | mode | checksum（base = opt） |
|---|---|---|---|---|---|---|
| `128 128 256 0 0 20` | 128 | 128 | 256 | 0 | 0 | -32.541308 |
| `128 128 1024 0 0 10` | 128 | 128 | 1024 | 0 | 0 | 103.825409 |
| `256 256 512 0 0 8` | 256 | 256 | 512 | 0 | 0 | -50.669500 |
| `64 64 64 4 0 50` | 64 | 64 | 64 | 4 | 0 | 18.153140 |
| `31 31 31 4 0 100` | 31 | 31 | 31 | 4 | 0 | -41.387721 |

## 4. 板上自检

上传 `~/k230test/acl_gemmbench_{base,opt}`，在同一 `flock -x` 会话内
`taskset -c 0`、`--iters 10 --warmup 2 --seed 20270101` 跑 5 形状 × 2 版：
**10/10 checksum 逐位一致**（值见上表），无 `NA`、无 `rc!=0`。
正式测量 `bench_combined.log` 共 600 条 `@@SAMPLE`（20 轮 × 5 形状 × 3 对 × 2 版），
`rc=0` 600/600、`time_us=NA`/`checksum=NA` 均为 0；每个形状 base 与 opt 的 checksum
集合均为**单一值且完全相同**（干净轮子集复核亦相同）。

## 5. 正式串行测量（协议 §9 / 02-experiment-plan.md §6）

命令（与 T02/T03 先例一致，用绝对路径避免 `~/k230test` 的 tilde 展开问题）：

```
ACL_BOARD_DIR=/home/user/k230test ACL_BENCH_LOCK=/home/user/k230test/.bench.lock \
ACL_BASE_BIN=/home/user/k230test/acl_gemmbench_base \
ACL_OPT_BIN=/home/user/k230test/acl_gemmbench_opt ACL_PIN=/nonexistent \
ACL_ATTEMPT_ROUNDS=20 \
ACL_SHAPES='128 128 256 0 0 20;128 128 1024 0 0 10;256 256 512 0 0 8;64 64 64 4 0 50;31 31 31 4 0 100' \
ACL_ITERS=100 ACL_WARMUP=5 ACL_ROUNDS=5 \
bash scripts/run_bench_serial.sh T13 E3 13
```

- 单一 ssh 会话内 `flock -x 9` 持有整个交替序列（锁 `~/k230test/.bench.lock`），
  `ACL_PIN=/nonexistent` 触发脚本回退到 `taskset -c 0`（板上 `./pin1` 的 `sched_setaffinity`
  在此前 T03/T04 运行中报 Invalid argument）；alternating base→opt，`ACL_PAIRS=3`，
  `seed=20270101`，`ACL_BASE_FLUCTUATION=0.10`。
- **第一次尝试**（10 尝试轮，默认）保留在 `bench_combined_attempt1.log`、
  `bench_summary_attempt1.json`、`discards_attempt1.jsonl`：只得到 4 个干净轮、
  6 个污染轮，按脚本判为测量失败（speedup 中位数 1.001957，CI [0.998078, 1.044015]）。
  污染原因如实记录：同轮 baseline 波动普遍 >10%，最大 1.51；期间板上另有不共享
  `.bench.lock` 的 `taskset -c 0` 作业在跑（`/proc/loadavg ≈ 1.15`），CPU0 争用明显。
  按 §6.5「污染轮丢弃并重测、记录丢弃原因」把 `ACL_ATTEMPT_ROUNDS` 提到 20 重跑，
  **未改脚本、未改阈值、未改形状/迭代/预热**。
- 第二次（正式结果）：20 尝试轮，**8 个干净轮** `[3,4,5,10,13,16,17,18]`，
  12 个污染轮（原因逐条写入 `discards.jsonl`），`fatal=[]`；逐轮日志 `bench_r<N>.log` 全保留。

## 6. 结果与「无提升」结论

`results/raw/T13/E3/13/bench_summary.json`：

- `clean_rounds = 8`（≥5），`speedup.n = 40`（8 干净轮 × 5 形状），**median = 1.000954**，
  q1 = 0.994739，q3 = 1.005686，IQR = 0.010947，p10 = 0.987607，p90 = 1.017651，
  min = 0.939359，max = 1.057518，**95% bootstrap CI = [0.997759, 1.003887]**（2000 次重采样，
  包含 1.0），`baseline_cv = 1.124159`（汇总器跨形状合并口径；逐形状逐轮 10% 污染判定全部通过）。
- 两版源码逐字节相同、两版 runner 二进制 sha256 相同、两版 checksum 逐项相同，
  实测加速比 ≈1.000× 且 CI 覆盖 1.0：**无提升**。这不是编译/测试/测量失败，
  而是 §9 / 02-experiment-plan.md §6.8「正例、无提升、退化、编译失败、测试失败、越权、超时
  全部统计，不得只报正向结果」要求的**不适用任务正确保留原实现**的量化对照证据：
  `applicability_judgement=reject` 的样本在 A/B 协议下应给出 speedup≈1，
  本样本正是该零效应的实测样本，应计入测速样本数与「无提升」分母，而不是当作加速结果报道。
- 由于 `compile_ok=true, test_ok=true` 且 `manual_review` 无需改动，本样本通过 §5 代码级正确性
  门槛，按 §9 串行协议纳入统计；第一次失败尝试与 12 个污染轮的原始日志均保留，
  未丢弃任何失败/退化记录。

## 7. 独占产物清单

- `/tmp/k230bench/acl_gemmbench.cc`、`acl_gemmbench_{base,opt}`、`/tmp/k230bench/acl_t13/`
- `docs/acl2027/results/raw/T13/E3/13/bench_*`（正式 `bench_combined.log`、`bench_summary.json`、
  `bench_r<N>.log`，以及第一次尝试的 `bench_combined_attempt1.log` / `bench_summary_attempt1.json`）
- `docs/acl2027/results/structured/t13_runner_notes.md`（本文件）
