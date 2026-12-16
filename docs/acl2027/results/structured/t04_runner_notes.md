# T04 InstanceNorm 评估端 runner 记录（T04/E3/13）

## 结论：按 §5 正确性门槛停止，未完成正式串行 A/B 测量

`results/raw/T04/E3/13/sample.json` 的 `manual_review.review_values` 为
`compile_ok=true, test_ok=false`（audit-new 人工复核：轨迹中无 `test_instancenorm`
执行记录、无 result 事件、无 §3 结构化结果，自动 `test_ok=true` 是解析假象）。
`evaluate.py:154` 的 `correct_code = compile_ok and test_ok` 因此为 False；
`scripts/eval_t01_code.sh:23-39` 的代码级正确性门槛同样会把该样本 SKIP。
按任务「若样本未完成或代码级正确性未验证，报告后停止」与方案 §5（不入优化有效性统计），
**不继续正式测量，不填写任何 speedup 数字**。

## 已完成的构造（可复现，均在本 runner 独占路径内）

- runner 源码：`/tmp/k230bench/acl_inbench.cc`
  - CLI 契约：`--shape "instancenorm w h c iters fp16 pk" --iters I --warmup W --seed D --variant base|opt`
  - stdout 单行含 `time_us=<µs/forward>` 与 `checksum=<输出和>`；额外打印 elembits/elempack/packn。
  - 形状串沿用板上 `nm2_bench.cc` 参数顺序（op w h c iters fp16 pk），
    `--iters` 统一给定（bench.md `ITERS=100`），形状串内的 iters 仅作标签。
  - `ncnn::create_layer("InstanceNorm")`；`pd.set(0,c)`、`pd.set(1,0.001f)`、`pd.set(2,1)`，
    gamma/beta 由 `--seed` 确定性填充（seed+11/seed+23），输入 seed+33；
    fp16 → `cast_float32_to_float16`，pk → `convert_packing`（packn = vlenb/(fp16?2:4)）。
  - inplace 层每次迭代前从 pristine `memcpy` 恢复，计时只含 `forward_inplace`；
    checksum 用自实现 half→float 读取 fp16，不依赖 `__fp16` 编译扩展。
- 两棵源码树（`/tmp/k230bench/acl_t04/{base,opt}`）：复制 `acl_t01/base`（git 基线 71f73185 整树，
  已核对 3 个白名单文件与 `git show 71f73185:...` 逐字一致），
  拷入 `build-k230/src/*.h` 生成头；opt 仅覆盖 T04/E3/13 workspace 的 3 个白名单源码。
- 两库 CMake 编译（`/tmp/k230bench/acl_t04/build_{base,opt}/src/libncnn.a`），
  configure 与 `eval_t01_code.sh` 一致：`NCNN_RUNTIME_CPU=OFF NCNN_RVV=ON
  NCNN_XTHEADVECTOR=OFF NCNN_ZFH=ON NCNN_ZVFH=ON NCNN_OPENMP=OFF`，Release、Ninja、固定工具链。
- 固定工具链链接（`/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++`，
  `-O2 -march=rv64gcv -mabi=lp64d -static -std=c++11`）：
  `/tmp/k230bench/acl_inbench_{base,opt}`，两库仅待评估 3 个源码不同。
- 已上传 K230：`/home/user/k230test/T04/E3/13/{bench_base,bench_opt}`（run_bench_serial.sh 默认路径）。

## 单次 checksum 自检（K230，`K230_CPU=0 ./pin1`，iters=100 warmup=5 seed=20270101）

| shape | base checksum | opt checksum | base µs | opt µs |
|---|---|---|---|---|
| instancenorm 32 32 64 200 1 1 | -4181.967698 | -4181.967698 | 539.521 | 802.977 |
| instancenorm 64 64 128 20 1 1 | -17301.614305 | -17301.614305 | 4910.488 | 4132.473 |
| instancenorm 32 32 64 200 0 1 | -4182.016127 | -4182.016013 | 552.669 | 320.490 |
| instancenorm 16 16 32 200 0 1 | -1151.488058 | -1151.488069 | 78.914 | 19.558 |

fp16 两形状逐位相同；fp32 packn=4 两形状 checksum 差 1.14e-4 / 1.1e-5
（相对约 2.7e-8 / 1e-8），是优化后 m4 宽化改变归约次序的浮点舍入差，
量级远在 test.md「相对误差 ≤1e-4、绝对误差 ≤1e-5」容差内；**非逐位相同，如实记录**。

## 两次失败尝试的原始日志（保留，不丢弃）

1. `bash scripts/run_bench_serial.sh T04 E3 13`：脚本默认 `~/k230test` 被
   `expand_home` 中 `${1#~/}` 的 tilde 展开成 `/home/user/~/k230test`，
   `@@FATAL 板上目录不存在`。修复：环境变量给绝对路径
   `ACL_BOARD_DIR=/home/user/k230test ACL_BENCH_LOCK=/home/user/k230test/.bench.lock`
   （`eval_t01_code.sh` 同样用绝对路径）。
2. 加绝对路径后：10 尝试轮、10 干净轮、0 丢弃，但全部 `time_us=NA`、
   `speedup.median=null` —— 板上 `./pin1` 无 `K230_CPU=0` 时输出
   `sched_setaffinity: Invalid argument` 并 rc=1。修复方式：
   `ACL_PIN=/nonexistent` 强制退到 `taskset -c 0`（`eval_t01_code.sh` 用的办法），
   或用 `taskset -c 0` 作为绑核命令；runner 本身在 `K230_CPU=0 ./pin1` 下 4 形状全部 rc=0。

上述两次的原始记录仍在 `results/raw/T04/E3/13/bench_combined.log`、
`bench_r*.log`、`discards.jsonl`、`bench_summary.json`（speedup.median 为 null，
**不是有效测量结果**，不得当作加速比使用）。
