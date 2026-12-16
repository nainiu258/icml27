# 实验框架共享契约（所有构建 agent 必须遵守）

## 目录与归属

```
docs/acl2027/
  SPEC.md                 本契约（只由 team-lead 编辑）
  01-audit-report.md      已完成（team-lead）
  02-experiment-plan.md   已完成（team-lead）
  tasks/                  Agent-tasks 独占
  knowledge/              Agent-knowledge 独占
  scripts/                Agent-scripts 独占
  prompts/                Agent-prompts 独占
  results/                team-lead 独占（实验运行产出）
  tables/                 team-lead 独占
```

**严格禁止**：修改 `docs/acl2027/` 之外任何文件；修改 `src/`；`git commit`；
读取或修改 `docs/rvv-register-aware-codegen.md` 中除 §9/§10 汇总表以外的内容作为 prompt 素材
（避免答案泄漏）；改别人归属的目录。

## 固定常量

- 原始源码基线：`git` HEAD `71f73185`（用 `git show 71f73185:<path>` 取，不要用工作区）
- 目标硬件：K230/C908，RVV 1.0，32 个向量寄存器，VLEN=128 bit，packn=4
- 预算：`L*NR + R_op <= 32`
- 工具链：`/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++` (GCC 15.1.0)，
  `-march=rv64gcv -mabi=lp64d -static`
- 构建参考：`/data/workspace/chenpengfei/ncnn/build-k230/CMakeCache.txt`
- K230 访问：`ssh K230 '...'`，板 `~/k230test/`，`sched_setaffinity` 绑 CPU0
- 正确性 runner：`/tmp/k230bench/run_all_tests.sh`（全量）；单任务用对应 `test_*`
- 任务 ID：`T01`…`T15`，与 `02-experiment-plan.md` §1 表格一一对应
- 实验组：`E0` Vanilla、`E1` Documentation、`E2` Optimization Knowledge、
  `E3` Conditional Knowledge、`E4` Contextual Adaptation

## 去泄漏红线（最高优先级）

任务目录与知识库**不得**包含：
1. 工作区任何优化后的源码（只能从 `git show 71f73185:` 提取）；
2. 开关名（`NCNN_RVV_*` 的具体默认值）、实测加速数字、`docs/operator-progress.md`、
   `docs/register-aware-rvv-paper.md`、`docs/rvv-register-aware-codegen.md` 的 §9.8/§10.2 表格；
3. 具体交错方案字符串 `[k][g0..gL-1 packn]`、`m4/NR7`、`PACK1TON_L=2,NR=14` 等；
4. oracle 内容（`oracle.json` 只在 `docs/acl2027/results/` 下由 team-lead 持有）。

`goal.md` 只描述自然语言目标（如「在给定硬件约束下优化该算子的向量化实现，
保持数值正确，尽可能提升实板性能」），不描述优化手段。

## 统一格式

- 任务 `goal.md` / `scope.md` / `test.md` / `bench.md` 四个文件，Markdown，措辞跨任务一致。
- 知识条目 JSONL：每行 `{"id","text","source","task_leakage_check"}`；
  `K-plain` 与 `K-cond` 的 `id` 一一对应，`text` 的基础事实相同，仅 K-cond 追加条件段。
- Prompt 模板：`prompts/{E0..E4}.md`，含 `{TASK_ID}`、`{GOAL}`、`{SCOPE}`、`{TEST}`、`{BENCH}`、
  `{KNOWLEDGE}` 占位符，组间差异**仅限**知识段与 E4 的筛选流程段。
- 脚本：Bash/Python3，全部可独立执行，输出到 `results/`，不写 `docs/acl2027/` 之外的路径。

## 验收

- `knowledge/check_leakage.py`（实际落点，替代骨架里写的 `scripts/check_leakage.py`）对
  `tasks/` 与 `knowledge/` 扫描，命中红线即 FAIL；`scripts/` 不再重复造扫描器，
  需要时直接调用 `python3 knowledge/check_leakage.py`。
- `scripts/build_task.sh T01` 能编译白名单内源码。
- `scripts/run_bench_serial.sh` 使用 `~/k230test/.bench.lock` 串行、交替、≥5 轮、输出逐轮原始日志。
- `scripts/evaluate.py` 输出结构化指标，明确分母与失败处理。
