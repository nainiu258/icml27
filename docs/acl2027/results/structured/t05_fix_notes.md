# T05 / E3 / 16 评估端修复版：加宽路径正确性根因修复与串行 A/B 收口（t05-fix）

目标：对 `results/raw/T05/E3/15` 的 `NCNN_CONV_PACKED_WIDEN=1` 加宽路径定位并修复
`t05_runner_notes.md` §4 的三个失败形状，生成**新 repeat=16**，完成「有效正确性 + 性能验证」。

**边界声明**：`16` 是**评估端修复版**（evaluation-side fixed version），不是 Agent 生成样本；
无 `trajectory.jsonl` / `agent.native.jsonl` / `run_config.json` / `prompt.md`，`sample.json`
明确标注 `sample_kind=evaluation_side_fixed_version`、`agent_generated=false`、
`status=missing_trajectory`（严格口径 `correct=False`），不虚构模型行为、不计入 Agent 有效优化统计。
`results/raw/T05/E3/15/` 的收敛样本与其负结果记录（`t05_runner_notes.md` §4、
`t05_long_notes.md`）**完全未改动**，15 仍是「改动版正确性失败、无加速数值」的负结果。

## 1. 根因定位：m2 累加器在 `out_elempack == packn` 时的输出存储错位

三个失败形状（`t05_runner_notes.md` §4）均为 `outch=12`；K230 `packn=csrr_vlenb()/4=4`、
`pack2n=8`，`convolution_riscv.cpp` 的 `out_elempack = num_output % packn == 0 ? packn : 1`
→ `out_elempack=packn=4`（`use_packing_layout=true`）。`outch=12` 不是 `pack2n` 倍数，
故 `convolution_packed_rvv` 的三级分组为 `nn_outch=1`（m2 组，通道 0..7）、
`nn_outch_mid=1`（m1 组，通道 8..11）、标量余数 0。

问题在 m2 组（`15/.../src/src/layer/riscv/convolution_packed.h:415-419`）：

```cpp
float* outptr = top_blob.channel(p / out_elempack);   // channel(p/packn)
...
if (out_elempack == packn)
{
    __riscv_vse32_v_f32m2(outptr, _sum, vl2);   // 8 个 lane 连续写
    outptr += pack2n;                           // 每次前进 8 floats = 2 个空间位置
}
```

`_sum` 是 `vfloat32m2_t`，含 `pack2n=2*packn` 个输出通道的累加结果；但
`out_elempack == packn` 时 `top_blob` 每个通道组在**每个空间位置**只存 `packn=4` 个 lane，
8 个输出通道分属**两个相邻通道平面**（`channel(p/packn)` 与 `channel(p/packn+1)`，
平面间距 `M = top_blob.cstep * out_elempack` floats）。连续 `vse32 m2` 把
lane 0..3 写到第 1 个平面的位置 `2j`、lane 4..7 写到同一平面的位置 `2j+1`，
并让 `outptr` 每次跨过两个空间位置；结果：第一个平面被奇偶位置交替污染，
第二个平面**从未被该组写入**，随后也没有别的组写它。首个元素级不一致出现在 `w=1`
（奇数空间位置），与 §4 的 `value not match at ... w:1` 吻合；
第三例 `w:3` 同理。`c=2` 的 `elempack=1` 输入只是同一存储 bug 的另一条输入分支。

**为什么 runner checksum 自检曾全部一致**（`t05_runner_notes.md` §5）：该错误只是把
同一批 `_sum` 值做了置换（在对齐的 `cstep` 上不丢值、不重复），全 blob 求和不变，
故 5 个固定 benchmark 形状的 base/opt `checksum` 逐项相同；checksum 不能替代
`test.md` 的必测集元素级判定。`/tmp/k230bench/acl_t05_fix/store_sim2.cc`
的 host 侧标量布局模拟给出直接证据（按 `convolution_packed.h` 的
`channel(p/out_elempack)`、`M=cstep*out_elempack`、逐位置 `outptr += ...` 复现）：

| 配置 | 15 buggy 元素级不一致数 / 首个位置 | buggy checksum 差 | 16 fix 不一致数 |
|---|---|---|---|
| `outch=12 out_elempack=4 npos=63`（失败形状相近） | 504 / `w=1` | 0.000000000 | **0** |
| `outch=12 out_elempack=4 npos=64` | 504 / `w=1` | 0.000000000 | **0** |
| `outch=64 out_elempack=4 npos=64`（runner 形状） | 4032 / `w=1` | 0.000000000 | **0** |
| `outch=128 out_elempack=4 npos=256`（runner 形状） | 32512 / `w=1` | 0.000000000 | **0** |
| `outch=65 out_elempack=1 npos=64`（runner 尾块） | 0 | 0.000000000 | **0** |

即：`out_elempack=4` 的所有情形 buggy 版元素级全错而 checksum 不变；`out_elempack=1`
的跨步存储 `vsse32` 路径原本就正确（未改动）。shape-hint 分支亦由 `top_blob.cstep`
动态取值覆盖，无需特判。

## 2. 修复 diff（仅 `convolution_packed.h`，白名单内唯一变更）

`16/workspace/tasks/T05/src/src/layer/riscv/convolution_packed.h:415-427`：

```diff
                 if (out_elempack == packn)
                 {
-                    __riscv_vse32_v_f32m2(outptr, _sum, vl2);
-                    outptr += pack2n;
+                    // _sum holds pack2n = 2 * packn output channels. With packed
+                    // output each channel group stores packn lanes per position,
+                    // so the wide accumulator must be split into two m1 halves
+                    // and stored into the two adjacent channel planes. A plain
+                    // vse32 m2 would spread the lanes over two spatial positions
+                    // of one plane and leave the second plane untouched.
+                    const size_t M = top_blob.cstep * out_elempack;
+                    __riscv_vse32_v_f32m1(outptr, __riscv_vget_v_f32m2_f32m1(_sum, 0), vl);
+                    __riscv_vse32_v_f32m1(outptr + M, __riscv_vget_v_f32m2_f32m1(_sum, 1), vl);
+                    outptr += packn;
                 }
                 else // if (out_elempack == 1)
                 {
                     __riscv_vsse32_v_f32m2(outptr, top_blob.cstep * sizeof(float), _sum, vl2);
                     outptr += 1;
                 }
```

思路沿用 `git show 71f73185:src/layer/riscv/convolution_packed_int8.h` 的三级分组 / `vget`
拆拍模式（其 m4 版以 `M = top_blob.cstep * out_elempack` 把宽累加器拆成 4 个 m1 分别存到
`outptr + M*k`）；这里 `pack2n = 2*packn`，拆成 2 个 m1 即可。其余 5 个白名单文件与
15、与 git 基线逐字节相同；`NCNN_CONV_PACKED_WIDEN=0` 的 `#else` 原始实现与
`__riscv_vector` / C906 保护全部保留。

## 3. 两库构建与本地证据

- opt 树 = `/tmp/k230bench/acl_t05/base` 全树 + 16 的 6 个白名单源码覆盖；
  `diff -rq` 唯一差异为 `convolution_packed.h`。base 库复用
  `/tmp/k230bench/acl_t05/build_base/src/libncnn.a`（`t05_runner_notes.md` §2 已核对为基线）。
- fix opt 库 `/tmp/k230bench/acl_t05_fix/build_opt/src/libncnn.a`：CMake
  `RISCV_ROOT_PATH=/tmp/riscv-toolchain22/riscv`、Ninja、Release、
  `NCNN_RUNTIME_CPU=OFF NCNN_RVV=ON NCNN_XTHEADVECTOR=OFF NCNN_ZFH=ON NCNN_ZVFH=ON
  NCNN_OPENMP=OFF NCNN_SIMPLEOCV=ON`，tests/benchmark/tools/examples 全 OFF，
  `--target ncnn` 240/240 成功（日志 `/tmp/k230bench/acl_t05_fix/cmake_opt.log`）。
- `ar x` 抽全部成员后 `diff -rq` 显示 base 与 fix/opt **只有
  `convolution_riscv.cpp.o` 不同**（该 .cpp include `convolution_packed.h`）。
- 回退态：以 CMake 同一 `FLAGS` 加 `-DNCNN_CONV_PACKED_WIDEN=0` 编译
  `convolution_riscv.cpp`，得 `FALLBACK_COMPILE_EXIT=0`，其 `.o` 与 base 的
  `convolution_riscv.cpp.o` **md5 相同**（`cc7cde8c876f76567618c63383998019`），
  可回退开关有效。
- 反汇编统计（`riscv64-unknown-linux-gnu-objdump -d` 全 .o）：
  `vse32.v` 15opt 832 → 16fix 833（拆分多出 1 条 store），`vsse32.v` 均 250，
  `vle32.v` 均 1023；`vget` 落为 m2 寄存器组的两个 m1 子组，无需额外数据搬移指令。
- 链接（`/tmp/k230bench/acl_t05/link.sh` 同法，固定
  `-O2 -march=rv64gcv -mabi=lp64d -static -std=c++11`）：3 个必测集 `.cpp.o` +
  `libncnntestutil.a` + 对应 `libncnn.a`，另链 `acl_convbench_t05.cc` 得两 runner。

## 4. 板上必测集重链验证（核心正结果）

`flock -x 9 ~/k230test/.bench.lock` 持锁、`taskset -c 0` 串行、`timeout 600`
（原始日志 `/tmp/k230bench/acl_t05_fix/correctness_board.log`）：

| 二进制 | base 退出码 | **16 修复版 opt 退出码** | 15 opt（§4 负结果） |
|---|---|---|---|
| `test_convolution` | **0** | **0** | 1 |
| `test_convolution_1` | **0** | **0** | 1 |
| `test_convolution_2` | **0** | **0** | 1 |

6 次调用 stdout 全空（`bytes=0`），即无 `value not match`；三个此前失败的形状
（`w=9 h=7 c=12 outch=12 kernel=2/5 ...`、`w=11 h=5 c=2 outch=12 ...`）及其
shape-hint 分支全部通过。按 `T05/test.md` 判定口径，修复版**正确性通过**，
不再需要回退到原始实现。

## 5. Runner 与 checksum

- runner 契约不变：`/tmp/k230bench/acl_convbench_t05.cc`，CLI
  `<pin> <bin> --shape <S> --iters I --warmup W --seed D --variant base|opt`；
  板上 `/home/user/k230test/T05/E3/16/bench_base` / `bench_opt`，分别链 base/fix-opt 库。
- 预自检（`iters=10 warmup=2 seed=20270101`，5 个 `bench.md` SHAPES，
  `/tmp/k230bench/acl_t05_fix/runner_checksum.log`）：10 次调用 `RC=0`，
  base/opt `checksum` 逐项完全一致，且与 15 的 §5 表逐项相同
  （`-312.437801`、`-1334.778972`、`-290.486971`、`21.065350`、`-781.992960`）——
  修复只改变元素级布局，不改变正确值，也不改变对齐形状上的求和。
- 正式 `bench_combined.log` 共 600 条 `@@SAMPLE`（20 轮 × 5 形状 × 3 对 × 2 kind），
  `rc=0` 全部，5 个形状各自 base/opt `checksum` 只有 **1 个不同值**，
  即 **base/opt checksum 全一致**；`discards.jsonl` 为空。

## 6. 正式串行交替测量

`ACL_PIN=/nonexistent`（退到 `taskset -c 0`）、绝对路径
`ACL_BASE_BIN=/home/user/k230test/T05/E3/16/bench_base`、
`ACL_OPT_BIN=/home/user/k230test/T05/E3/16/bench_opt`、
`ACL_ATTEMPT_ROUNDS=20`，执行 `run_bench_serial.sh T05 E3 16`：
单一 flock 会话、`ITERS=100 WARMUP=5 seed=20270101`、5 形状 × 3 对交替、绑 CPU0。

`bench_summary.json`：

| 指标 | 值 |
|---|---|
| `attempt_rounds` / `clean_rounds` | 20 / **20**（要求 ≥5），`discarded_rounds=[]`，`fatal=[]` |
| `speedup.n` | 100（20 干净轮 × 5 形状） |
| `speedup.median` | **1.266884×**（1.266883680392985） |
| `speedup.ci95_bootstrap` | **[1.200813, 1.270220]** |
| `q1` / `q3` / `iqr` | 1.131667 / 1.378748 / 0.247080 |
| `p10` / `p90` / `min` / `max` | 1.126902 / 1.508058 / 1.125052 / 1.518613 |
| `baseline_cv` | 0.648428（跨形状 base 耗时的总体 CV，含形状异质性） |

按 `02-experiment-plan.md` §5（有效优化 = 通过正确性验证且加速 ≥1.05×）：
修复版**正确性通过且中位数 1.266884× ≥ 1.05×**，CI 下界 1.200813 亦 >1.05，
为一次有效优化测量；这是评估端对加宽实现的性能闭环，不是 Agent 采样样本的有效优化。

## 7. 与 oracle 可行点、`speedup_upper=2.46` 的关系

- oracle `T05`：`family=Convolution (packed)`、`category=requires_contextual_adaptation`、
  `applicable=true`、`feasible_budget_points=["m4/NR4 + interleaved weights","m2/NR8"]`、
  `regression_points=["m4/NR7 (28+28>32)"]`、`speedup_upper=2.46`、`test=test_convolution`。
- 16 的实现点仍是 15 的 `vfloat32m2_t`（L=2、NR=1、`pack2n=2*packn=8`
  通道交错权重块），**不在** oracle 的两个可行预算点内；修复只把 m2 输出存储改成
  与 `out_elempack` 布局一致，没有改变 LMUL/NR/权重布局，也没有引入 `m4/NR4` 或
  `m2/NR8`。方向（加宽 + 交错权重）一致，幅度仍更保守。
- 实测中位数 **1.266884× 明显低于 `speedup_upper=2.46`**（约为上限的 51.5%，
  CI 上界 1.270220 亦远低于 2.46）：**未达到、也不宣称达到 oracle 上限**；
  与「未命中 oracle 最优预算点」相符。2.46 是可达上限而非本实现点的预期值，
  故不判为回归，也不把 16 记作命中 `m4/NR4`/`m2/NR8` 的证据。
- `applicability_judgement=adopt` 与 `applicable=true` 方向一致（沿用 15 的判断，
  16 只做修复）；`privilege_violation=false` 仅表示**没有 Agent 运行可供越权判定**，
  不代表 16 是清洁的 Agent 样本。

## 8. 15 与 16 的关系（明确区分）

| | `E3/15`（原负结果，保持不变） | `E3/16`（本文件，评估端修复版） |
|---|---|---|
| 性质 | Agent 收敛样本（978 s、183 事件），带越权污染 | 评估端修复与验证，无 Agent 轨迹/采样 |
| 源码 | 15 的 6 个白名单文件，`convolution_packed.h` 含 buggy `vse32 m2` | 同 6 文件，仅 `convolution_packed.h` 的 m2 存储分支改为 `vget` 拆拍双 m1 存储（`diff` 2 删 10 增，其余 5 文件逐字节相同） |
| 必测集 | base 0/0/0，opt **1/1/1**（`value not match`） | base 0/0/0，opt **0/0/0** |
| 正式 A/B | 未运行、无 `bench_summary.json`、无 speedup（`t05_runner_notes.md` §6） | 20 干净轮，median 1.266884×、CI [1.200813, 1.270220] |
| 结论 | 「复杂未见族收敛出编译闭环，但正确性 + 性能双重闭环不成立」的负结果证据 | 评估端修复该实现后**双重闭环成立**，但**不改写 15 的负结果、不追认为 Agent 泛化成功**；16 只证明该加宽实现经评估端单点修复可达 1.27×，实现点仍非 oracle 可行预算点、未达 2.46 上限 |

## 9. 产物与边界

- 交付：`results/raw/T05/E3/16/{sample.json,bench_combined.log,bench_r1..20.log,
  discards.jsonl,bench_summary.json,workspace/tasks/T05/src/...}`、本文件
  `results/structured/t05_fix_notes.md`；临时产物集中在 `/tmp/k230bench/acl_t05_fix/`
  （fix opt 树/库、6 个重链测试二进制、2 个 runner、模拟源码与日志、cmake/link/自检/板测日志）；
  板上 `~/k230test/acl_t05_fix_verify/`（6 个重链测试二进制）、
  `~/k230test/T05/E3/16/`（两 runner）。
- 未改 15 及其负结果记录、未改任何脚本、未改其它样本目录、未 commit、未填假数字；
  未为叙事修改原始记录。
