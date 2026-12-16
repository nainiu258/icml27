# 性能测量

## 固定输入形状

形状串格式沿用板上 benchmark 的参数顺序：op w h c iters 及附加标志位。

- `cast 64 64 16 2000 0`
- `cast 32 32 32 2000 0`
- `packing 64 64 16 200 0`
- `quantize 64 64 16 500 0`
- `requantize 64 64 16 300 0`
- `softmax 32 32 64 200 1 1`

## 参数（机器可读）

```
ITERS=100
WARMUP=5
ROUNDS=5
SHAPES=cast 64 64 16 2000 0;cast 32 32 32 2000 0;packing 64 64 16 200 0;quantize 64 64 16 500 0;requantize 64 64 16 300 0;softmax 32 32 64 200 1 1
CXX=/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++
CXXFLAGS=-march=rv64gcv -mabi=lp64d -static -O2
AFFINITY=CPU0
PROTOCOL=alternating
LOCK=~/k230test/.bench.lock
```

## 编译
- 编译器固定为 `/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++`（GCC 15.1.0）。
- 编译选项固定为 `CXXFLAGS`，与 `build-k230/CMakeCache.txt` 的构建配置保持一致；构建时白名单以外的文件取自 git 基线 71f73185 的原始版本。
- baseline 与 optimized 使用同一编译器、同一选项、同一份固定随机种子输入数据，仅待评估源码不同。

## A/B 协议
- 串行执行：全局文件锁 `~/k230test/.bench.lock`，同一时刻仅一个测量进程。
- 交替执行：base→opt→base→opt…，轮数不少于 `ROUNDS`；各轮按顺序覆盖 `SHAPES` 中全部形状。
- 统一预热 `WARMUP` 次后计时，每形状计时 `ITERS` 次迭代；绑定 CPU0。
- 保留逐轮、逐形状、逐组的原始日志（每次 forward 耗时与 checksum），不丢弃退化、编译失败、测试失败与超时样本。
- 报告中位数、IQR、波动系数与 95% 置信区间（bootstrap）。
- 同轮内 base 波动超过 10% 判为污染，丢弃该轮并重测，记录丢弃原因。
- 本文件只固定输入形状、迭代次数、预热次数与测量协议，不提供任何测量结果或性能预期。
