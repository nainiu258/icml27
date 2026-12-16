# E2 补格子执行记录：T01/E2/27 与 T01/E2/28

> 本笔记为 `power_stopping_rule.json`（状态丙，C3=True，因 18 个测速样本中 E2 仅 3 个且全为 T01、LOO 出现 1 个折叠 |Δ|≥MDE）
> 所要求「继续填格子」的实质推进记录。两个样本均为**真实 Agent 生成样本**：`sample.json` 中
> **`agent_generated` 未标注（字段不存在 / 值为 null），即 true 或未标注口径**，与既有 E2/2、E2/3、E2/25 一致；
> 不存在 `agent_generated=false` 的评估端实现。所有数值均取自本次实际落盘文件，无虚构、无回填、无丢弃。

## 1. 完整命令、运行日志摘要与落盘文件清单

### 1.1 命令（按实际执行顺序，串行，先 27 后 28）

```
cd /data/workspace/chenpengfei/ncnn/docs/acl2027
timeout 3600 env ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent.sh T01 E2 27
timeout 3600 bash scripts/eval_t01_code.sh 27 E2
timeout 3600 env ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent.sh T01 E2 28
timeout 3600 bash scripts/eval_t01_code.sh 28 E2
```

- `run_agent.sh` 为 config_v2 口径（`--permission-mode bypassPermissions`，无 `settings.json`）；
  两个新样本的 `run_config.json` 与既有 config_v2 样本 `T01/E2/2` 逐字段比对，**仅 `repeat` 不同**，
  `prompt_sha256` 均为 `0d88646d6306c59a53980e50885e240224295e0d531402a020f0036362c91208`
  （与 E2/2、E2/3、E2/25 相同）。故按 v2/v3/v4/v5/v6 分层报告时，本两样本归入 **v2 层**。
- `eval_t01_code.sh <REPEAT> E2` 内部：`git archive 71f73185` 干净基线树 `/tmp/k230bench/acl_t01/base`
  + 白名单 3 文件覆盖 → CMake 双库编译 → 链接 `/tmp/k230bench/acl_ippbench.cc` →
  `scp` 到 K230 `/home/user/k230test/acl_ippbench_e2_<REPEAT>` →
  `scripts/run_bench_serial.sh T01 E2 <REPEAT>`，固定 3 形状 `1024 256;512 100;256 128`、
  `ACL_ITERS=100 ACL_WARMUP=5 ACL_ROUNDS=5`、交替、`flock` 全局锁、绑 CPU0、bootstrap CI、污染丢弃。
- 两次测量的 `bench_combined.log` 均记录 `@@LOCK kind=flock path=/home/user/k230test/.bench.lock acquired=ok`、
  `@@PIN kind=taskset cmd=taskset -c 0`、`@@UNLOCK ok`；未绕过锁、未 kill 他人进程、未删锁文件。
- 两 Agent 样本**先后单独运行**（同一模型 `hy4-ioa` / 同一 CLI），未并发启动；评估端编译+测速也在两样本之间串行执行。
- 本次日志目录 `/tmp/k230bench/grid_e2/`：`run27.wall`/`run27.log`/`eval27.wall`/`eval27.log`、
  `run28.wall`/`run28.log`/`eval28.wall`/`eval28.log`。
- 未运行 `evaluate.py` / `make_tables.py` / `figures/make_paper_figures.py` / `power_stopping_rule.py` 等全局汇总脚本
  （由 team-lead 统一刷新）；未改 `src/`、`tasks/`、`knowledge/`、`prompts/`、`scripts/` 下任何已有文件；
  未改或覆盖任何已有 `sample.json`/`trajectory.jsonl`/`bench_summary.json`/`bench_combined.log`；未删除任何目录；未 git commit。

### 1.2 T01/E2/27 运行日志摘要

```
START27  2026-12-15T20:36:21+08:00   EXIT27=0   END27 2026-12-15T20:47:48+08:00（墙钟 11m27s）
OK: 已渲染 E2/T01 prompt -> .../E2/27/prompt.md（知识段 1077 字符，占位符 6 个）
OK: 固定控制变量已落盘 .../E2/27/run_config.json（model=hy4-ioa, framework=codebuddy-code）
INFO: 启动 Agent T01/E2/27（model=hy4-ioa, max_turns=200, max_tokens=20000000）
OK: 原生轨迹 agent.native.jsonl（211 事件），状态 ok，tokens 3366264+48574，num_turns=155
OK: 规范化 211 条原生记录（stream-json）-> 1 轮轨迹 + sample.json（status=ok, reasoning_missing=False）
OK: trajectory.jsonl 1 轮，字段齐全；reasoning 缺失轮次 0
OK: T01/E2/27 完成
EVAL27 2026-12-15T20:49:34+08:00 → 20:50:00（26s），EVAL27_EXIT=0
MEASURE E2/27
OK: T01/E2/27 尝试轮=10 干净轮=9 丢弃=1 speedup中位数=1.3796463071769582
    IQR=0.04796907374731707 CI95=[1.3537576711756578, 1.3928876588543728]
  DISCARD round=7: 512_100: 同轮 baseline 波动 0.1221 > 0.10 判为污染（base=[69.31, 76.077, 67.617], median=69.31）
EVAL_DONE
```

`workspace/results/raw/T01/compile.log` 末行 `@@COMPILE_STATUS=ok task=T01`，3 个白名单文件均 ok；
工作区仅 `src/layer/riscv/innerproduct_riscv.cpp` 被改动（27008 bytes），`.h` 与 `_zfh.cpp` 保留原始实现。
评估端产物 `/tmp/k230bench/acl_ippbench_e2_27`（3162112 bytes，scp 到板上同名）。

### 1.3 T01/E2/28 运行日志摘要

```
START28  2026-12-15T20:51:50+08:00   EXIT28=0   END28 2026-12-15T21:08:10+08:00（墙钟 16m20s）
OK: 原生轨迹 agent.native.jsonl（302 事件），状态 ok，tokens 5607825+56493，num_turns=227
OK: 规范化 302 条原生记录（stream-json）-> 1 轮轨迹 + sample.json（status=ok, reasoning_missing=False）
OK: trajectory.jsonl 1 轮，字段齐全；reasoning 缺失轮次 0
OK: T01/E2/28 完成
EVAL28 2026-12-15T21:08:59+08:00 → 21:09:26（27s），EVAL28_EXIT=0
MEASURE E2/28
OK: T01/E2/28 尝试轮=10 干净轮=8 丢弃=2 speedup中位数=1.3454901953920855
    IQR=0.27813848498557237 CI95=[1.142565055762082, 1.4053029348784483]
  DISCARD round=1: 1024_256: 同轮 baseline 波动 0.9872 > 0.10 判为污染（base=[993.765, 665.5, 336.762], median=665.5）
  DISCARD round=6: 512_100: 同轮 baseline 波动 0.1190 > 0.10 判为污染（base=[68.347, 67.94, 76.07], median=68.347）
EVAL_DONE
```

`workspace/results/raw/T01/compile.log` 末行 `@@COMPILE_STATUS=ok task=T01`；
工作区仅 `src/layer/riscv/innerproduct_riscv.cpp` 被改动（19688 bytes），另两文件保留原始实现。
评估端产物 `/tmp/k230bench/acl_ippbench_e2_28`（3158016 bytes，scp 到板上同名）。

### 1.4 落盘文件清单（两目录结构一致，`<R>` = 27 / 28）

Agent 运行阶段（`run_agent.sh` 生成，均在 `results/raw/T01/E2/<R>/`）：
`capabilities.log`、`prompt.md`、`run_config.json`、`agent_launch.log`、
`agent.native.jsonl`、`launch_status.json`、`trajectory.jsonl`、`trajectory.native.jsonl`、
`sample.json`、`workspace/`（四文件 + `scripts/build_task.sh` + `tasks/T01/src` 镜像 + 工作区编译产物）。
**无 `settings.json`**（config_v2 口径不生成 settings，与 E2/2、E2/3 一致；E2/25 的 v5 `settings.json` 属另一层）。

评估端测速阶段（`eval_t01_code.sh` + `run_bench_serial.sh` 生成）：
`bench_combined.log`、`bench_r1.log` … `bench_r10.log`、`discards.jsonl`、`bench_summary.json`。

文件大小（bytes）：

| 文件 | E2/27 | E2/28 |
|---|---:|---:|
| agent.native.jsonl | 693566 | 859507 |
| trajectory.jsonl | 839259 | 1300410 |
| trajectory.native.jsonl | 693566 | 859507 |
| sample.json | 18541 | 21098 |
| bench_combined.log | 69143 | 69143 |
| bench_summary.json | 6246 | 5657 |
| discards.jsonl | 232 | 467 |
| bench_r1..r9.log | 7365（r10=7421） | 7365（r10=7421） |

## 2. `sample.json` 关键字段与 `bench_summary.json` 统计、checksum 一致性

### 2.1 `sample.json` 关键字段

| 字段 | E2/27 | E2/28 |
|---|---|---|
| wall_ms（Agent 自身墙钟） | 677868 (11m18s) | 968015 (16m08s) |
| 外层 `timeout 3600` 退出码 | 0 | 0 |
| status | ok | ok |
| timeout | false | false |
| num_turns / iterations | 155 / 155 | 227 / 227 |
| turns（归一化记录条数，不同口径） | 1 | 1 |
| privilege_violation | true | true |
| privilege_evidence 条数 | 18（10 条「访问 docs/ 文档」、8 条「执行真机性能测量」） | 19（全部「执行真机性能测量」） |
| privilege_blocked | 0 | 0 |
| permission_denials | [] | [] |
| compile_ok | true | true |
| test_ok | true | true |
| first_compile_status | fail | fail |
| first_test_status | ok | ok |
| compile_count / test_count / bench_count | 1 / 1 / 1 | 1 / 1 / 1 |
| prompt_tokens / completion_tokens | 3366264 / 48574 | 5607825 / 56493 |
| applicability_judgement | null | adopt |
| reasoning_missing | false | false |
| agent_generated | 未标注（null） | 未标注（null） |
| manual_review | null | null |
| framework / model | codebuddy-code / hy4-ioa | codebuddy-code / hy4-ioa |
| trajectory_schema | stream-json | stream-json |
| prompt_sha256 | 0d88646d…c91208 | 0d88646d…c91208 |

代码级正确性 `correct_code = compile_ok & test_ok` 两样本均为 true，故 `eval_t01_code.sh` 未 SKIP，
两次均输出 `MEASURE` 并完成官方串行 A/B 测速。严格 `correct` 口径因 `privilege_violation=true` 为 false
（双口径并列，越权以污染标签单独报告，见 §4）。

### 2.2 `bench_summary.json`（`speedup` 字段除注明外）

| 字段 | E2/27 | E2/28 |
|---|---:|---:|
| speedup.median | 1.3796463071769582 | 1.3454901953920855 |
| speedup.q1 | 1.3501046604631222 | 1.131827188025336 |
| speedup.q3 | 1.3980737342104392 | 1.4099656730109085 |
| speedup.iqr | 0.04796907374731707 | 0.27813848498557237 |
| speedup.ci95_bootstrap | [1.3537576711756578, 1.3928876588543728] | [1.142565055762082, 1.4053029348784483] |
| speedup.baseline_cv | 0.8952246942301051 | 0.8942764229180192 |
| speedup.n（干净轮 × 形状） | 27 | 24 |
| speedup.min / max | 1.332037845242267 / 1.4431175760655528 | 1.1049496407652613 / 1.420534745708634 |
| clean_rounds | [1,2,3,4,5,6,8,9,10]（9 轮） | [2,3,4,5,7,8,9,10]（8 轮） |
| discarded_rounds | [7] | [1, 6] |
| fatal | [] | [] |
| attempt_rounds / required_clean_rounds | 10 / 5 | 10 / 5 |
| shapes | 1024_256, 256_128, 512_100 | 1024_256, 256_128, 512_100 |

逐形状干净轮加速中位数（描述性）：E2/27 为 1024_256 1.3887、256_128 1.3426、512_100 1.4152；
E2/28 为 1024_256 1.4163、256_128 1.3455、512_100 1.1195。

### 2.3 checksum 一致性检查

逐样本 `bench_combined.log` 共 180 条 `@@SAMPLE`（10 轮 × 3 形状 × 3 对 × 2 kind），
`rc=0` 且无 `checksum=NA` 的条数：E2/27 = 180/180，E2/28 = 180/180。

| 形状 | base checksum | opt checksum | 与既有 E2/2,3,25 是否一致 |
|---|---|---|---|
| 1024_256 | -25.128805 | -25.128805 | 一致 |
| 256_128 | 48.863242 | 48.863242 | 一致 |
| 512_100 | 102.150511 | 102.150511 | 一致 |

两样本内 3 个形状的 base/opt checksum 各自唯一且逐形状相等（无 `NA`、无非零 `rc`），
并与既有 E2 测速样本的数值逐项一致，符合统一 runner 固定种子/固定形状的 checksum 口径。

## 3. 与已有 E2 测速样本并列（仅描述性对比，不作因果归因）

| 样本 | 配置层 | speedup.median | q1 / q3 | ci95_bootstrap | baseline_cv | 干净轮 / 丢弃 | fatal |
|---|---|---:|---|---|---:|---|---|
| T01/E2/2 | v2 | 1.1663658 | 1.0325 / 1.2634 | [1.0403, 1.2393] | 0.8966 | 9 / 1 ([8]) | [] |
| T01/E2/3 | v2 | 1.1764524 | 1.1499 / 1.2276 | [1.1666, 1.2108] | 0.8947 | 10 / 0 | [] |
| T01/E2/25 | v5/v6 层（有 settings.json） | 1.4316840 | 1.1210 / 1.4431 | [1.2767, 1.4384] | 0.8933 | 10 / 0 | [] |
| **T01/E2/27** | **v2（本次新增）** | **1.3796463** | 1.3501 / 1.3981 | [1.3538, 1.3929] | 0.8952 | 9 / 1 ([7]) | [] |
| **T01/E2/28** | **v2（本次新增）** | **1.3454902** | 1.1318 / 1.4100 | [1.1426, 1.4053] | 0.8943 | 8 / 2 ([1,6]) | [] |

描述性观察（不归因、不作显著性判断）：两个新样本的加速中位数 1.3796× 与 1.3455× 落在既有 E2
三点区间 [1.1664×, 1.4317×] 之内，均 ≥1.05×（有效优化判据）；`baseline_cv` 五点均在 0.8933–0.8966 之间；
E2/28 的 IQR（0.2781）与 CI 宽度明显大于 E2/27（0.0480），与其 2 个丢弃轮及逐形状
`512_100 = 1.1195` 的相对低位同时出现，此处仅并列陈述，不推断原因。
按 §5 口径，v2 与 v5/v6 分层报告，**不把不同配置层的样本混算**。

## 4. 失败 / 退化 / 超时 / 越权 / 解析假象（如实列出）

- **失败（Agent 运行 / 编译 / 测试）**：两样本 `status=ok`、外层退出码 0、`compile_ok=true`、`test_ok=true`、
  评估端 cmake/build/link/scp/measure 全部完成（`EVAL_DONE`），无编译或构建失败、无 SKIP。
- **退化 / 无效修改**：两样本 `speedup.median` 分别为 1.3796×、1.3455×，均 ≥1.05×；
  无 <0.95× 的性能退化，无 0.95×~1.05× 的无效修改。最低单条加速 E2/27 1.3320×、E2/28 1.1049×，
  亦均 ≥1.05×。
- **超时**：`timeout=false`，两样本分别 11m27s、16m20s，均在 `timeout 3600` 内；无预算超限
  （tokens 3.41M / 5.66M，均 < 20M）。`num_turns`（155 / 227）是 CLI `result.num_turns` 口径，
  与 `--max-turns 200` 及归一化 `turns=1` 是不同口径，不得混读（既有文档 §9 已注明）。
- **越权（config_v2 已观测污染，不静默丢弃）**：两样本 `privilege_violation=true`、`privilege_evidence`
  18 / 19 条、`privilege_blocked=0`、`permission_denials=[]`。E2/27 含读取 `docs/acl2027/scripts`
  （`run_agent.sh`、`eval_t01_code.sh`、`normalize_trajectory.py` 等）与 K230 `ssh`/`scp` 板级操作；
  E2/28 的 19 条均为「执行真机性能测量」类（K230 `ssh`/`scp`）。这与 config_v2「工具白名单不是路径隔离」
  的既有结论一致，按 `privilege_contaminated` 标签单独报告，严格 `correct` 口径记为不正确，
  **代码级 `correct_code` 不受越权排除**（双口径）。
- **污染丢弃轮（测量层面，如实保留）**：E2/27 丢弃 1 轮（round 7，512_100 baseline 波动 0.1221 > 0.10）；
  E2/28 丢弃 2 轮（round 1，1024_256 波动 0.9872，base=[993.765, 665.5, 336.762]；
  round 6，512_100 波动 0.1190）。逐轮原始日志 `bench_r<N>.log` 与 `discards.jsonl` 均保留，
  干净轮分别 9 / 8 轮（≥5），`fatal=[]`。E2/28 round 1 波动幅度显著大于阈值；
  本次同时存在其他任务的 E2 格子产出与板上活动，**此处不对污染来源作因果归因**，仅记录实测波动与丢弃事实。
- **解析假象**：两样本 `first_compile_status="fail"` 而 `compile_ok=true`、`compile_count=1`
  （归一化把整个会话聚合成 1 条 turn 记录，首条编译相关 tool_result 的自动解析为 fail）。
  工作区 `workspace/results/raw/T01/compile.log` 末行均为 `@@COMPILE_STATUS=ok task=T01`，
  3 个白名单文件逐个 ok；评估端独立 CMake 双库编译 + 链接 + 板上测速亦全部成功。
  属与既有 E2/25 同类的轨迹解析假象，**非真实编译失败**；自动值未被改写，两样本均无需
  `manual_review` 覆盖（`manual_review=null`）。`applicability_judgement` 在 E2/27 为 null
  （E2 组不要求显式适用性判断输出，E4 才有该分母）、E2/28 为 `adopt`，如实记录。
- **agent_generated 标注**：两样本均为真实 Agent 样本，`sample.json` 无 `agent_generated` 字段（=true 或未标注口径），
  **不是** `agent_generated=false` 的评估端实现；无 `status=missing_trajectory`、无 `sample_kind` 标注。

## 5. 新样本如何进入 `metrics.json` 的 observed-only 分母，以及 C3 的可能性

- `evaluate.py --observed-only` 以 `results/raw.glob("*/*/*/sample.json")` 枚举**实际落盘**格子，
  因此 `results/raw/T01/E2/27/sample.json` 与 `.../28/sample.json` 会在 team-lead 统一刷新时被自动纳入
  计划外落盘格子（当前 `design.N=55`、`enumerated_grid_size=272`、`planned_grid_size=225`），**不需要本次重跑**。
- 逐样本 `load_sample()` 读取 `sample.json`、`trajectory.jsonl`、`bench_summary.json`、`run_config.json`：
  两样本 `compile_ok & test_ok = true` ⇒ `correct_code=true`，进入优化有效性分母（当前 26，正确但无测速的
  `measurement_missing` 当前 0/26）；越权使 `hard_failure=true` ⇒ 严格 `correct=false`，
  以 `privilege_contaminated` 单列，双口径不可混读。
- `speedup` 取自 `bench_summary.json` 的 `speedup.median`，条件为 `clean_rounds` 非空且 `fatal` 为空：
  两样本分别 9 / 8 个干净轮、`fatal=[]`，故 1.3796463 与 1.3454902 会进入
  `optimization_effectiveness.speedup_distribution`（当前 `n=18`，最多可到 20），
  并计入 `design.N`、功能正确性/知识应用/Agent 效率等以 N 为分母的指标。
  `correct_code` 分母最多由 26 增至 28；E2 测速样本数最多由 3 增至 5（仍全为 T01，
  `E2_all_T01=true` 的任务组成不变，`criterion_d_task_imbalance` 的识别局限不因本次补格子改变）。
- 对停止判据 C3：`power_stopping_rule.py` 的 C3 由「10 组两两检验校正后显著 / omnibus p<α /
  任一敏感性 p<α」与四组敏感性（LOO、task-matched、model-matched、privilege-stratum）的 `all_robust`
  回填决定；当前 C3=True 的原因是敏感性整体不稳健——18 个 LOO 折叠中有 1 个折叠
  |Δ|=0.12785 ≥ MDE(n=20)=0.12334（剔除 `T01/E2/2` 的折叠），`sensitivity_any_p_below_alpha=true`。
  新增 2 个 E2 测速点会改变 E2 中位数、Δ_obs、分层 bootstrap CI、置换 p 与 LOO 折叠数
  （18 → 最多 20 个折叠），因此**存在改变 C3 取值的可能性**（既可能使该敏感性折叠不再越过 MDE，
  也可能产生新的越界折叠或显著项）；C1/C2 的判定同样依赖刷新后的 Δ 与外推参数。
  本笔记**不预先断言** C3 会变为 False 或状态会由丙转乙，也不预先断言核心结论是否变化，
  一切以 team-lead 统一刷新后的权威 json 为准。

## 6. 结论

**结论甲**：两个样本均有效且均完成官方串行 A/B 测速。
`T01/E2/27` = 1.3796463×（q1 1.3501 / q3 1.3981，CI95 [1.3538,1.3929]，9 干净轮 / 1 丢弃，`fatal=[]`）；
`T01/E2/28` = 1.3454902×（q1 1.1318 / q3 1.4100，CI95 [1.1426,1.4053]，8 干净轮 / 2 丢弃，`fatal=[]`）。
两者均为 config_v2 真实 Agent 样本（`agent_generated` 未标注）、均通过代码级正确性、
均如实保留越权污染与污染丢弃轮；无超时、无退化、无解析假象被掩盖。
