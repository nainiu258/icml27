# T03 / E3 / 13 评估端串行 A/B 测速记录（runner-t03）

## 前置：代码级正确性
- `sample.json` 存在；自动 `compile_ok=false` 是 `compile_seq` 首条失败造成的解析假象：
  `workspace/results/raw/T03/compile.log` 末行 `@@COMPILE_STATUS=ok task=T03`，3 个白名单文件全部 ok；
  `final_output` §3 记载 K230 `taskset -c 0` 串行运行 `test_pooling` 退出码 0（`test_ok=true`）。
  audit-new 已把 `manual_review` 写为 `field:"compile_ok,test_ok"`，`evaluate.py` 代码级口径 `correct_code=True`。
- 样本 `applicability_judgement=reject`，三个白名单文件（`pooling_riscv.cpp/.h/_zfh.cpp`）与 git 基线
  71f73185 逐字节相同（cmp 验证），即 base 与 opt 源码无差异；两版 runner 二进制 sha256 也相同
  (`1a97ce85…`)。因此期望 speedup ≈ 1.0，本轮属于「无改动样本」的实测对照，不是加速结果。

## Runner 契约
- 源码 `/tmp/k230bench/acl_poolbench.cc`，CLI 符合 `run_bench_serial.sh`：
  `<pin> <bin> --shape "<S>" --iters I --warmup W --seed D --variant base|opt`，
  stdout 单行含 `time_us=<微秒/forward>` 与 `checksum=<输出和>`（另附 mode/global/kernel/packn 等诊断字段）。
- 固定 GCC 15.1.0 `/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++`，
  `-O2 -march=rv64gcv -mabi=lp64d -static -std=c++11`，链接 `-lm -ldl -lpthread`。
- 两库分别由 CMake 编译：`/tmp/k230bench/acl_t03/{base,opt}` （git archive 71f73185 基线树 +
  `build-k230/src/*.h`，opt 覆盖 T03 白名单 3 文件），构建目录 `build_base` / `build_opt`，
  选项同 `eval_t01_code.sh`（`NCNN_RVV=ON`, `NCNN_XTHEADVECTOR=OFF`, `NCNN_ZFH=ON`, `NCNN_ZVFH=ON` 等）。
- 层构造：`ncnn::create_layer("Pooling")` + `ParamDict`：`pd.set(0, mode)`（0=MAX,1=AVE）、
  `1/11` kernel_w/h、`2/12` stride、`3/13/14/15` pad、`4` global_pooling、`5/6/7` 关闭高级模式；
  输入用 `convert_packing` 到 `packn=cpu_riscv_vlenb()/4=4` 走 RVV packn 路径；
  `opt.num_threads=1`, `lightmode=false`, `use_packing_layout=true`, fp16/bf16/int8 全关。
  固定种子 `20270101` 的 `fill()` 生成输入；runner 内 `sched_setaffinity` 绑 CPU0，板上再加 `taskset -c 0`。

## 形状与附加标志位解释
bench.md SHAPES 原样作为 `ACL_SHAPES`（分号分隔，形状串内空格保留），`ACL_ITERS=100`,
`ACL_WARMUP=5`, `ACL_ROUNDS=5`, `ACL_ATTEMPT_ROUNDS=10`（默认 2×ROUNDS）, `ACL_PAIRS=3`,
seed=20270101, `ACL_BASE_FLUCTUATION=0.10`。协议：全局 `flock` 单会话、alternating base→opt、绑 CPU0。

形状串格式 `op w h c iters f0 f1 f2`（iters 由 CLI `--iters` 覆盖，仅记录）：
- `f0` 窗口配置：1 = 3x3 / stride2 / pad0，0 = 2x2 / stride2 / pad0（本组全为 1）
- `f1` pooling mode：1 = AVE，0 = MAX（`pd.set(0, …)`）
- `f2` global_pooling：1 = 整图归约，0 = 滑窗

| 形状串 | mode | global | kernel | checksum（base=opt） |
|---|---|---|---|---|
| `pooling 32 32 64 200 1 1 0` | AVE | 0 | 3x3 s2 | 2.114213 |
| `pooling 32 32 64 200 1 1 1` | AVE | 1 | 3x3 s2 | -0.002838 |
| `pooling 64 64 128 40 1 1 1` | AVE | 1 | 3x3 s2 | -0.000306 |
| `pooling 64 64 128 40 1 0 0` | MAX | 0 | 3x3 s2 | 81056.815814 |

两版 checksum 在全部 4 形状、240 条 `@@SAMPLE` 上逐项完全一致（每形状唯一 checksum 值，
base/opt 两类均覆盖）；`rc=0`，无 `time_us=NA` / `checksum=NA`。

## 串行协议执行细节
- 板上路径 `~/k230test/acl_poolbench_base` 与 `acl_poolbench_opt`，锁 `~/k230test/.bench.lock`。
- 板上默认 `./pin1` 报 `sched_setaffinity: Invalid argument`（官方脚本第一次运行全 NA，已丢弃重跑），
  故按 `eval_t01_code.sh` 的先例设 `ACL_PIN=/nonexistent` 触发 `taskset -c 0` 回退；runner 自身仍绑 CPU0。
- 正式命令：`bash scripts/run_bench_serial.sh T03 E3 13`（10 尝试轮，取 ≥5 干净轮）。

## 结果（bench_summary.json）
- `clean_rounds = 10`（轮 1–10），`discarded_rounds = []`，`fatal = []`，`discards.jsonl` 为空。
- `speedup.n = 40`（10 干净轮 × 4 形状），**median = 0.999308**，q1 = 0.996608，q3 = 1.000471，
  IQR = 0.003863，p10 = 0.989782，p90 = 1.004181，min = 0.978393，max = 1.021254。
- **95% bootstrap CI = [0.998368, 1.000090]**（2000 次重采样），包含 1.0，与「无改动」结论一致。
- `baseline_cv = 1.256876`（汇总器跨形状合并口径；逐形状逐轮的 10% 污染判定全部通过）。
