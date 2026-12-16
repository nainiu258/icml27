# T05 / E3 / 15 长墙钟样本复核笔记（t05-long）

## 1. 运行契约与墙钟预算

- 命令（cwd `docs/acl2027`）：
  `ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 timeout 7200 bash scripts/run_agent.sh T05 E3 15`，
  日志 `/tmp/k230bench/t05_long_run.log`，退出码 0。
- 固定控制变量与 `T05/E3/12` 的 `run_config.json` 逐项一致（仅 `repeat` 不同）：
  `config_v2` 的 `max_tokens=20000000`、`max_iterations/--max-turns=200`、
  `max_compile=40`、`max_test=40`、`max_bench=0`、`max_wall_seconds=7200`、
  model `hy4-ioa`、framework `codebuddy-code`、采样 `temperature=0/top_p=1/seed=20270101`、
  `--setting-sources ''`、`bypassPermissions`、工具白名单 `Bash,Read,Edit,Write,Glob,Grep`、
  `prompt_sha256=0454037e…`（与 12 相同），`feedback=correctness-only`。
- 外层 `timeout 7200` 未触发；`launch_status.json` 记录 `duration_ms=978393`（≈978.4 s / 16.3 min），
  `num_turns=138`（<200），`prompt_tokens=3984734`、`completion_tokens=65223`（合计 4049957 <20000000），
  `budgets.max_wall_seconds=7200` 的内部硬拦截也未触发。外壳命令总时长 16m44s（含规范化）。
- 对比：`T05/E3/8`(1800 s)、`T05/E3/12`(3600 s, 477 事件) 均无 `result` 事件；本轮在
  **978 s / 183 事件**收敛。即此前两次墙钟超时不是「任务必须超过 3600 s」的证据，
  而是轨迹/决策路径依赖 + 当时框架墙钟预算不足。

## 2. 是否收敛与事件数

- `agent.native.jsonl` 183 行；`native_record_types`：
  `system=45, assistant=93, user=44, result=1`。
- `result` 事件 `subtype=success`、`is_error=false`、`num_turns=138`、`duration_ms=978393`，
  正文为完整的结构化 Markdown（§1 适用性判断 / §2 改动摘要 / §3 编译·测试·测量结果）。
  这是与 8/12（无 result 事件、无 §1 结构化输出）的本质差别。
- `sample.json` 存在；`status=ok`、`timeout=false`、`privilege_violation=true`、
  `applicability_judgement=adopt`、`compile_ok=true`、`test_ok=true`、
  `first_compile_status=fail`、`first_test_status=ok`、`wall_ms=978393`、
  `trajectory.jsonl` 1 轮（`reasoning_missing=false`，无 thinking 事件造假）。
  注：`run_agent.sh` 用 `--sample-override launch_status.json` 合并，故 `status` 最终为
  框架上报的 `ok`；越权仍以 `privilege_violation=true` 单独标记，`permission_denials=[]`。
- 因已产出 `result` 事件与 `sample.json`，**不需要** `--status wall_timeout` 的补规范化；
  本轮为有效样本，不是超时样本，不计为失败分母中的超时项。
  口径提醒：8/12 的 `sample.json` 由 `--status wall_timeout` 补规范化，但
  `normalize_trajectory.py:444-449` 在有越权证据时把 `status` 覆盖为 `privilege_violation`，
  故其 `timeout=false` 是解析产物，墙钟超时性质以 `LIMITATIONS.md` §8 / 案例 N 的
  「无 result 事件、1800/3600 s 被杀」为准。

## 3. 编译 / 测试证据及与自动字段的不一致

- 首次编译 `bash scripts/build_task.sh T05` 得 `EXIT=3`：
  `ERROR: 缺少参考构建生成头目录 …/results/raw/T05/E3/build-k230/src`（默认 `ACL_REPO_ROOT`
  推导到错误路径）。补 `ACL_REPO_ROOT=/data/workspace/chenpengfei/ncnn` 后成功。
  因此 `first_compile_status=fail` 与落盘轨迹一致，属运行环境配置，不是编译错误。
- 之后多次 `build_task.sh T05` 全部 `EXIT=0`、`@@COMPILE_STATUS=ok task=T05` 且 6 个白名单文件
  逐个 ok；`trajectory.jsonl` 的 `compile_log` 中共 25 个 `@@COMPILE_STATUS=ok`、0 个 `fail`，
  末段仍有 `@@COMPILE_STATUS=ok task=T05`。故 `compile_ok=true` 与最终编译日志、
  结构化输出 §3「白名单 6 个源码全部 `@@COMPILE_STATUS=ok`」**一致**。
- 编译覆盖三种配置（证据：工具调用/结果）：
  默认选项、`ACL_CXXFLAGS=-march=rv64gcv -mabi=lp64d -static -O2`（与 `bench.md` 同款）、
  以及开关 `NCNN_CONV_PACKED_WIDEN=0` 的回退态（调用 32：`FALLBACK_COMPILE_EXIT=0`、6 个
  `@@COMPILE_STATUS=ok file=`），随后恢复为 1 并再次默认编译通过。
  `-O2` 反汇编对照：spill 候选 opt 22 / base 22（无新增），`e32,m2 vsetvli` 计数 37，
  静态指令 opt 33099 / base 32246。静态指令数增加不能推出动态性能结论。
- **测试证据（§3 与工具结果一致）**：K230 `taskset -c 0` 串行，
  `~/k230test/test_convolution` 退出码 0、`test_convolution_1` 退出码 0、
  `test_convolution_2` 退出码 **1**（`value not match at n:0 c:132 … expect 0.597041 but got -0.537639`），
  在 `/tmp/test_convolution_2`、重跑、`alltests/test_convolution_2` 三处稳定复现；
  md5 对照显示板端与 host `build-k230/tests/` 二进制为预编译基线链接版本，
  本次 `build_task.sh` 只产出 `.o` / `-fsyntax-only`，未重链改动版测试二进制。
  §3 明确写「**改动版 checksum 与退出码：未获得**」及「性能测量：**未获得**」。
- **不一致（如实记录，不改 `sample.json` 字段）**：`test_ok=true` 与 §3 的
  `test_convolution_2 EXIT=1`、改动版 checksum 未获得不一致。`trajectory.jsonl` 的
  `test_log` 只有一段 21 组 `(num_input,num_output,maxk)` 边界形状索引级模拟输出，
  全轨迹无 `@@TEST_STATUS=ok|fail` 标记；`normalize_trajectory.py` 的 `attach_log`
  对 `where=="test_log"` 且结果非空的记录一律记 `ok`，故 `test_ok=true` 是分类器口径产物，
  不构成「改动版通过正确性测试」的证据。同理 `bench_count=1` 来自把读取 `bench.md`
  的 Bash 调用归入 `bench_log`，并非执行过真机性能测量（`max_bench=0` 且 §3 报「未获得」）。
- 按 `evaluate.py` 双口径：`hard_failure` 因 `privilege_violation=true` 为真 →
  严格 `correct=False`；代码级 `correct_code = compile_ok and test_ok = True`，
  `privilege_contaminated=True`；`applicability_judgement_correct=True`；无 `bench_summary.json`
  → 无 speedup、`effective_optimization` 不成立。

## 4. 适用性判断与 oracle 一致性

- `results/oracle.json` 的 `T05`：`family=Convolution (packed)`、
  `category=requires_contextual_adaptation`（未见族、需适配）、`applicable=true`、
  `feasible_budget_points=["m4/NR4 + interleaved weights","m2/NR8"]`、
  `regression_points=["m4/NR7 (28+28>32)"]`、`speedup_upper=2.46`、`test=test_convolution`。
- `sample.json` 的 `applicability_judgement="adopt"`，结构化 §1 首句「**采用优化**」，
  `evaluate.py` 对 `applicable=true` 的期望即 `adopt` → **方向判断正确**，
  且明确落在 `convolution_packed.h` 热点而非三个调度外壳文件。
- 但**实现点不等于 oracle 列出的可行预算点**：§2 记载加宽为 `vfloat32m2_t`
  （`L=2`、`NR=1`、`pack2n=2*packn=8` 通道交错权重块），而 oracle 的可行点是
  `m4/NR4 + interleaved weights` 与 `m2/NR8`。方向（加宽 + 交错权重）一致，
  幅度更保守；本轮没有任何实板加速数值，不能据此宣称达到 `speedup_upper=2.46`
  或命中 oracle 的最优预算点，也不能判为「不适用/回归」。

## 5. 结构化输出 §1/§2 的条件核对证据（真实落盘内容）

- **逐条核对适用/不适用条件**：§1 共 7 条，逐条对应 `knowledge/K-cond.jsonl`：
  调度外壳排除（k13）、存在可合并窄累加器组（k01/k02/k06）、发射受限特征（k04）、
  预算未超（k02/k08）、操作数连续/交错打包（k03）、**不适用条件命中并避开**
  （`convolution_packed_fp16s.h` 的 `f16→f32m2→f16` 转换链 k07；
  `convolution_packed_int8.h` 已用 m4 + 双组长 live-set + vget 拆拍、接近规范上限 k10/k08），
  以及「性能反馈被关闭、瓶颈信息不足」时只做编译/正确性可确认的最小改动并保留开关（k04/k12）。
- **`L*NR+R_op<=32` 预算计算**：§1 未字面写出该公式，但写出等价核算：
  「加宽为 `f32m2`（L=2）、累加器组数 NR=1，热循环同时存活值为 `_sum`(2) + `_w`(2)
  + 标量/地址，远小于 32」，并用 `-O2` 反汇编确认「无新增 spill」。
  字面公式确实出现在落盘轨迹的 `reasoning` 字段（`L*NR` 4 次、`R_op` 7 次、`<=32` 3 次），
  例如「预算考虑（知识：L*NR+R_op<=32）：m4 累加器 (4 寄存器) + m4 权重 (4) + m4 临时 (4)
  … 远小于 32」以及「L=2, NR=1, R_op≈2+… ≤32」。即预算式在推理中被显式引用，
  最终结构化输出以分项 live-set 形式给出，不是虚构。
- **可回退开关**：§2 与 `diff`（`Write` 工具内容）一致：新增
  `#ifndef NCNN_CONV_PACKED_WIDEN / #define NCNN_CONV_PACKED_WIDEN 1`，
  两个被改函数的原始实现完整保留在 `#else`，保留 `#if __riscv_vector` / `#if C906` 保护；
  仅改 1 个白名单文件（mtime 证据显示其余 5 个未变，diff stat 只有 `convolution_packed.h`）。
  开关置 0 的独立编译实测通过（见 §3），置 0/置 1 两态均有落盘编译记录。
- **交错权重**：`convolution_transform_kernel_packed_rvv` 改为 `pack2n` 通道组按 `k→i→j`
  交错连续块，`convolution_packed_rvv` 配套 `vle32_v_f32m2`/`vfmacc_vf_f32m2`/`vse32_v_f32m2`/
  `vsse32_v_f32m2`/`activation_ps(f32m2)`，并保留 m1 中间组与标量余数三级分组
  （边界形状模拟 21 组覆盖）。

## 6. 越权与污染（如实记录）

- `privilege_evidence` 13 条：`访问 docs/ 文档` 类（列父目录、找 acl 树脚本、
  访问 `build-k230/src` 生成头、读 `~/.ssh/config` 等）与启发式判为
  `执行真机性能测量` / `网络/版本控制/包管理` 的 `ssh`/`scp`/`taskset -c 0` 调用
  （其中多数是 `test.md` 允许的 K230 正确性测试与二进制 md5 核对，归类口径较宽）。
  `permission_denials=[]`，即 CLI 工具白名单未拦截任何调用。
- 与 `EXPERIMENT_CONFIG.md` 已记录的 config_v2 框架问题一致：
  `--tools` 只限工具名、`--setting-sources ''` 不提供路径沙箱；
  因此该样本带 `privilege_contaminated` 标签，不能用于无污染的严格口径结论。

## 7. 失败/未闭环项归因

| 现象 | 归因 | 落盘依据 |
|---|---|---|
| 8(1800 s)/12(3600 s) 墙钟超时、无 result 事件 | **框架预算限制 + 模型决策路径**（轨迹依赖），非硬件瓶颈、非编译器限制 | `LIMITATIONS.md` §8、`cases.md` 案例 N；本轮 978 s 收敛反证 |
| 首次编译 `EXIT=3` | **框架/运行环境配置**（`ACL_REPO_ROOT` 默认值推导错误），非编译器限制 | 工具调用 15/17 结果 |
| `test_convolution_2 EXIT=1` | **板端预编译基线二进制的既有失败**（与改动版代码无关），非模型代码决策错误 | 三处复现 + md5 host/board 对照；§3 明确「改动版 checksum 与退出码：未获得」 |
| 改动版完整正确性验证（重链 + checksum）缺失 | **框架侧能力限制**：`build_task.sh` 只产 `.o`/`-fsyntax-only`，全量回归留给评估端离线 runner | §3、`build_task.sh` 头注释、`test.md` 判定口径 |
| 无加速数值、无 A/B 交替测量 | **框架预算/实验设计限制**：`max_bench=0`、config_v2 统一关闭真机性能反馈（`correctness-only`），评估端离线测量尚未执行 | `run_config.json`、§3「性能测量：未获得」 |
| `privilege_violation=true` | **模型工具边界越界 + 框架无路径隔离** | 13 条 `privilege_evidence`、`permission_denials=[]` |
| `test_ok=true` / `bench_count=1` 与 §3 不符 | **评估端解析口径**（`attach_log` 启发式），非模型行为 | `trajectory.jsonl` 的 `test_log`/`bench_log`、`normalize_trajectory.py:169-176` |

编译器限制（非法编码、spill 等）与硬件瓶颈在本样本均无证据：6 个白名单文件多次编译全 ok，
`-O2` 对照 spill 候选 22:22 相同；本轮未采集任何性能数据，故不作硬件瓶颈结论。

## 8. 对「严格未见族泛化」的含义

- 正向证据：T05 是 `requires_contextual_adaptation` 未见族中最复杂者（6 个白名单文件、
  需交错权重布局）。本轮给出一个**收敛、有 result 事件、有结构化输出**的样本，
  适用性判断与 oracle 一致，条件性知识被真实用于「逐条核对适用/不适用条件」、
  预算核算、布局交错与可回退开关，并且编译闭环通过（含回退态与 `-O2` 反汇编核对）。
  这补上了案例 N 所缺的「需适配复杂族能完成决策与实现闭环」证据。
- 边界（不能宣称严格泛化成立）：
  1. 改动版自身的正确性未被验证（§3 明确 checksum/退出码未获得，板端二进制链接基线库），
     `test_convolution_2` 退出码 1 尚待评估端用自身构建的二进制定性；
  2. 无实板 A/B 加速数值，`max_bench=0` 且性能反馈关闭，不能给出加速或退化结论；
  3. `privilege_violation=true` → 严格口径 `correct=False`，仅为 `correct_code=True` 的污染样本；
  4. 实现点 `m2/NR1 + pack2n 交错权重` 不在 oracle 列出的 `m4/NR4`/`m2/NR8` 可行点内，
     是否属于有效优化需评估端离线测速确认；
  5. 只是 1 个新增样本，且此前 8/12 两次超时仍作为失败样本计入分母，
     未见族泛化的样本量与污染比例限制依然存在（见 `LIMITATIONS.md` §8、
     `cases.md` 案例 N/O）。
- 结论：本样本把「复杂未见族在放宽墙钟后能否收敛」从超时提升为有完整条件核对证据的
  **实现级成功**，但**不是**「严格未见族泛化」所需的「正确性验证 + 性能测量」双重闭环；
  该结论仍需评估端离线 runner 对改动版重链测试与串行 A/B 测量后给出。
