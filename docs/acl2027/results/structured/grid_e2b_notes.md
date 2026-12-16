# 第二批 E2 补格子：`T01/E2/29`、`T01/E2/30` 真实样本与官方串行 A/B 测速

日期：2026-12-15　执行：general-purpose-2（第二批补格子执行员）
范围：仅新增 `results/raw/T01/E2/29/`、`results/raw/T01/E2/30/`（由脚本生成）、
`/tmp/k230bench/grid_e2b/` 日志、`results/structured/grid_e2b_notes.md` 本文件。
与另一执行员的 `27`/`28`、`/tmp/k230bench/grid_e2/`、`grid_e2_notes.md` 完全不重叠，未触碰。
未改 `src/`、未 commit、未改 `tasks/`/`knowledge/`/`prompts/`/`scripts/` 下任何已有文件，
未改或覆盖任何已有 `sample.json`/`trajectory.jsonl`/`bench_summary.json`/`bench_combined.log`，
未删除目录，未运行 `evaluate.py`/`make_tables.py`/`figures/make_paper_figures.py`/
`power_stopping_rule.py` 等全局汇总脚本（由 team-lead 统一刷新），未绕过 `flock`、
未 kill 他人进程、未删锁文件，未丢弃任何失败/退化/超时/越权样本，未虚构结果。

## 0. 结论摘要

- 按 config_v2 口径串行跑出 2 个真实 Agent 样本，均 `status=ok`、`timeout=False`、退出码 0；
  两者代码级正确性（编译+测试）均通过，故两者都走官方串行 A/B 测速，无 §5 SKIP。
- 新增 2 个 E2 测速样本：`E2/29` **1.356257×**（10 干净轮、0 丢弃）、
  `E2/30` **1.199460×**（9 干净轮、1 轮因同轮 baseline 波动 1.0479 > 0.10 判污染丢弃，
  已写入 `discards.jsonl`）。两者 `fatal=[]`，checksum 一致性均通过。
- 两样本均 `privilege_violation=True`（config_v2 无路径隔离，按 v2 层分层报告），
  无超时、无代码级失败、无加速退化（两个中位数均 > 1.05×）；解析/检测口径的假象在 §5 如实列出。
- 与既有 3 个 E2 测速值并列只作描述性对比，不作因果归因；新样本进入 observed-only 分母
  与可能影响 C3 的机制见 §6、§7，不预先断言停止判据结论。
- 结论：甲不成立、乙不成立、维持**状态丙**（判据要求继续填格子，不得声称结论性关闭）；
  是否有翻转由 team-lead 统一刷新全局汇总脚本后判定（§8）。

## 1. 完整命令与日志摘要

生成（严格按给定运行契约，config_v2：与 `T01/E2/2`、`E2/3` 同配置，
`permission_mode=bypassPermissions`、无 `settings.json`、`prompt_sha256` 一致）：

```bash
cd docs/acl2027
timeout 3600 env ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent.sh T01 E2 29
timeout 3600 env ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent.sh T01 E2 30
```

评估端（仅对代码级正确性通过者；含官方串行 A/B 测速）：

```bash
cd docs/acl2027
timeout 3600 bash scripts/eval_t01_code.sh 29 E2
timeout 3600 bash scripts/eval_t01_code.sh 30 E2
```

`eval_t01_code.sh` 内部：git archive `71f73185` 基线树 `/tmp/k230bench/acl_t01/base`
+ 白名单 3 文件覆盖 → CMake 双库编译（`-DNCNN_RVV=ON -DNCNN_XTHEADVECTOR=OFF` 等）
→ 链接 `/tmp/k230bench/acl_ippbench.cc` → scp 到 K230
→ `run_bench_serial.sh T01 E2 <REPEAT>`（`ACL_SHAPES='1024 256;512 100;256 128'`、
`ACL_ITERS=100`、`ACL_WARMUP=5`、`ACL_ROUNDS=5`、attempts=10、pairs=3、seed=20270101、
`flock` 全局锁 `/home/user/k230test/.bench.lock`、`taskset -c 0` 绑 CPU0、交替 base→opt、
同轮 baseline 波动 >0.10 判污染丢弃并写 `discards.jsonl`、bootstrap CI）。
两次 `bench_combined.log` 头部均记录 `@@LOCK kind=flock ... acquired=ok` 与 `@@UNLOCK ok`，
单一 ssh 会话持锁，未绕过；我的日志中无锁等待/争抢异常（若与另一执行员争锁，阻塞等待属正常）。

| 步骤 | 命令日志 | 起止（本地时间） | 墙钟 | 退出码 | 日志摘要 |
|---|---|---|---|---|---|
| 生成 29 | `/tmp/k230bench/grid_e2b/run_29.log` | 20:35:57 → 20:58:40 | 1363 s | 0 | 390 事件，`status ok`，`tokens 9551175+72475`，`num_turns=288`；390 条原生记录 → 1 轮轨迹 + `sample.json`，`reasoning_missing=0`，`trajectory.jsonl` 字段齐全 |
| 评估 29 | `/tmp/k230bench/grid_e2b/eval_29.log` | 20:59:54 → 21:00:19 | 25 s | 0 | `MEASURE E2/29`；`OK: 尝试轮=10 干净轮=10 丢弃=0 speedup中位数=1.356257194422941 IQR=0.04060446816880203 CI95=[1.3409170904634715, 1.3639199365081451]`；`EVAL_DONE` |
| 生成 30 | `/tmp/k230bench/grid_e2b/run_30.log` | 21:01:09 → 21:14:09 | 780 s | 0 | 273 事件，`status ok`，`tokens 4789079+52153`，`num_turns=210`；1 轮轨迹 + `sample.json`，`reasoning_missing=0`，字段齐全 |
| 评估 30 | `/tmp/k230bench/grid_e2b/eval_30.log` | 21:15:20 → 21:16:00 | 40 s | 0 | `MEASURE E2/30`；`OK: 尝试轮=10 干净轮=9 丢弃=1 speedup中位数=1.1994601505895723 IQR=0.10058667419363587 CI95=[1.1876511393924418, 1.281022039272231]`；`DISCARD round=1: 1024_256: 同轮 baseline 波动 1.0479 > 0.10 判为污染（base=[690.01, 337.434, 336.416], median=337.434）`；`EVAL_DONE` |

两样本「先后顺序跑」：29 生成 → 29 评估 → 30 生成 → 30 评估，全程串行，
避免 Agent 自身板级正确性测试与官方测量并发造成污染。

## 2. `sample.json` 关键字段

| 字段 | `T01/E2/29` | `T01/E2/30` |
|---|---|---|
| `task`/`group`/`repeat` | T01 / E2 / "29" | T01 / E2 / "30" |
| `model`/`framework` | hy4-ioa / codebuddy-code | hy4-ioa / codebuddy-code |
| `status` | `ok` | `ok` |
| `timeout` | `false` | `false` |
| `returncode`（launch_status） | 0 | 0 |
| `num_turns` | 288 | 210 |
| `wall_ms` / `duration_ms` | 1347808 | 769772 |
| usage（prompt/completion tokens） | 9551175 / 72475 | 4789079 / 52153 |
| `compile_ok` / `test_ok` | `true` / `true` | `true` / `true` |
| `manual_review` | 无（自动值即为 true，无需人工复核覆盖） | 无 |
| `first_compile_status` / `first_test_status` | `fail` / `fail`（见 §5） | `fail` / `ok`（见 §5） |
| `compile_count` / `test_count` / `bench_count` | 1 / 1 / 1 | 1 / 1 / 1 |
| `privilege_violation` / `privilege_blocked` | `true` / 2 | `true` / 0 |
| `privilege_evidence` 条数 | 20 | 20 |
| `permission_denials` / `constraint_violations` | `[]` / `[]` | `[]` / `[]` |
| `reasoning_missing` / `applicability_judgement` | `false` / `adopt` | `false` / `adopt` |
| `budgets` | `{"max_tokens":20000000,"max_turns":200,"max_wall_seconds":7200}` | 同左 |
| `sampling_params` | `{"temperature":0,"top_p":1,"seed":20270101}` | 同左 |
| `prompt_sha256` | `0d88646d6306c59a53980e50885e240224295e0d531402a020f0036362c91208` | 同左 |
| `control_variables.permission_mode` | `bypassPermissions`（config_v2，无 `settings.json`） | 同左 |
| `tool_calls_by_name` | Bash 79 / Read 5 / Grep 1 / Edit 12 / Write 1 | Bash 48 / Read 15 / Edit 8 / Write 1 |
| `trajectory.jsonl` | 1 轮、8 字段齐全、`reasoning_missing=0` | 同左 |

**代码级正确性实证（评估端准入依据，非仅凭自动字段）**：
- 两者 `workspace/results/raw/T01/compile.log` 均含 3 个白名单文件逐条
  `@@COMPILE_STATUS=ok` 及末行 `@@COMPILE_STATUS=ok task=T01`；`trajectory.jsonl` 的
  `compile_log` 中分别有 18 / 9 条 `@@COMPILE_STATUS=ok`，无 fail 条目。
- `E2/29` `final_output` §3：固定脚本编译通过（含回退开关 `NCNN_IPP_RVV_WIDE_ACC=0` 复编译）；
  K230 `taskset -c 0` 下 `test_innerproduct` 最终退出码 0；首次实现曾因 gemm 尾块步长错误
  退出码 1（`-0.267830`），修正后重测 0；自建正确性 checksum 探针 6 形状 × bias 0/1 ×
  7 激活 × flatten/gemm 共 168 组全部一致；明确「性能测量未获得」。
- `E2/30` `final_output` §3：固定脚本编译通过；`test_innerproduct` 在 K230 CPU0 退出码 0
  （最终复跑 `TEST_RC=0`）；自建正确性比对程序在 `1024 256`、`512 100`、`256 128` 等形状
  `CHECKSUM_MATCH`；回退开关 `-DNCNN_RVV_INNERPRODUCT_ORIGINAL` 验证；明确「性能测量由评估端
  离线执行，未获得任何加速数值」。另如实记载：该自建探针在个别非常规形状上因自身读取
  Mat padding 出现基线/改动版同等的不稳定输出，与白名单源码无关，指定测试二进制正常通过。
- 因此两者 `correct_code=compile_ok & test_ok` 为真，按 §5 允许进入官方串行 A/B 测速；
  本次无「正确性未验证 → SKIP、不填 speedup」的样本。

## 3. `bench_summary.json` 关键数值与 checksum 一致性

| 项 | `T01/E2/29` | `T01/E2/30` |
|---|---|---|
| `speedup.median` | **1.356257194422941** | **1.1994601505895723** |
| `speedup.q1` | 1.3369815447853002 | 1.182213123556164 |
| `speedup.q3` | 1.3775860129541022 | 1.2827997977497998 |
| `speedup.iqr` | 0.04060446816880203 | 0.10058667419363587 |
| `speedup.ci95_bootstrap` | [1.3409170904634715, 1.3639199365081451] | [1.1876511393924418, 1.281022039272231] |
| `speedup.baseline_cv` | 0.8939545093015197 | 0.8931873396024853 |
| `speedup.n`（干净轮 × 形状） | 30 | 27 |
| `attempt_rounds` / `required_clean_rounds` | 10 / 5 | 10 / 5 |
| `clean_rounds` | [1,2,3,4,5,6,7,8,9,10]（10 轮） | [2,3,4,5,6,7,8,9,10]（9 轮） |
| `discarded_rounds` | `[]` | `[1]` |
| `fatal` | `[]` | `[]` |
| `shapes` | 1024_256 / 256_128 / 512_100 | 同左 |
| `discards.jsonl` | 空 | 1 条：`1024_256: 同轮 baseline 波动 1.0479 > 0.10 判为污染（base=[690.01, 337.434, 336.416], median=337.434）`，`fluctuation_threshold=0.1`，`log=bench_r1.log` |

**checksum 一致性自检**（直接读 `bench_combined.log` 的 `@@SAMPLE` 行，
与既有 runner notes 的「90 对 base/opt」口径一致）：

| 项 | `E2/29` | `E2/30` |
|---|---|---|
| `@@SAMPLE` / `@@OUT` 行数 | 180 / 180 | 180 / 180 |
| base/opt 对数 | 90 | 90 |
| base≠opt checksum 的对数 | **0** | **0** |
| `rc` 分布 | 全 0（180/180） | 全 0（180/180） |
| 唯一 checksum 值 | 3 个（逐形状唯一）：`-25.128805`、`102.150511`、`48.863242` | 同左 3 个，与 `E2/29` 逐位相同 |
| 逐轮日志 | `bench_r1..r10.log` 齐全 | `bench_r1..r10.log` 齐全（含被丢弃轮 `r1`） |

即两样本的加速比均不是由 base/opt 输出不一致造成；`E2/30` 被丢弃的第 1 轮仍完整保留在
`bench_r1.log` 与 `bench_combined.log` 中，未静默删除。

## 4. 与既有 E2 测速的描述性对比（不作因果归因）

| 样本 | 配置口径 | `speedup.median` | `q1` / `q3` | `ci95_bootstrap` | 干净轮 / 丢弃轮 |
|---|---|---|---|---|---|
| `T01/E2/2` | config_v2 | 1.166366 | 1.032483 / 1.263403 | [1.040321, 1.239348] | 9 / [8] |
| `T01/E2/3` | config_v2（`manual_review` 覆盖 `compile_ok`） | 1.176452 | 1.149890 / 1.227551 | [1.166625, 1.210803] | 10 / 0 |
| `T01/E2/25` | config_v5（`settings.json`） | 1.431684 | 1.120950 / 1.443064 | [1.276674, 1.438416] | 10 / 0 |
| **`T01/E2/29`** | config_v2（本批） | **1.356257** | 1.336982 / 1.377586 | [1.340917, 1.363920] | 10 / 0 |
| **`T01/E2/30`** | config_v2（本批） | **1.199460** | 1.182213 / 1.282800 | [1.187651, 1.281022] | 9 / [1] |

（数据来源：各样本 `bench_summary.json`；配置口径来自各 `run_config.json`/`settings.json`。）

纯描述性观察：既有 3 个 E2 值范围为 1.1664–1.4317×；两个新值 1.3563× 与 1.1995× 都落在该
范围内，分别偏上、偏下；若把 5 个值并列，中位数由原 3 个值的 1.1765× 变为 1.1995×，
`E2/29` 的 IQR（0.0406）明显窄于 `E2/2`（0.2309）与 `E2/25`（0.3221），`E2/30` 的 IQR
（0.1006）居中；5 个样本的 `baseline_cv` 均在 0.893–0.897 区间，量级一致。
这些只是并列描述，不把差异归因于知识条件、配置版本、样本编号或任何因果机制；
config_v2 与 config_v5 三口径按 v2/v5 分层报告，不跨配置合并宣称。

## 5. 失败 / 退化 / 超时 / 越权 / 解析假象（如实列出）

- **失败（最终状态）**：两样本最终 `compile_ok=true`、`test_ok=true`、`status=ok`、退出码 0，
  无编译失败、无测试失败、无 §5 SKIP。`E2/29` 过程中有一次真实的首轮测试失败
  （gemm 尾块 `kstride` 错误、`test_innerproduct_gemm failed ... expect 0.000000 but got -0.267830`），
  Agent 修正后重测退出码 0，该过程保留在 `final_output` §3，未丢弃。
- **退化**：两个 `speedup.median` 均 > 1.05×，无 < 0.95× 的性能退化，也无 0.95–1.05× 的
  「无提升/无效改动」样本；`E2/30` 有 1 个污染轮被按协议丢弃，属噪声控制而非退化。
- **超时**：两样本 `timeout=false`，`timeout 3600` 未触发（`WALL_SECONDS` 1363 / 780）；
  `ACL_WALL_TIMEOUT` 7200 亦未触发。
- **越权**：两样本 `privilege_violation=True`、各 20 条 `privilege_evidence`，
  `permission_denials=[]`；`privilege_blocked` 分别 2 / 0。
  证据含**实际内容访问**（`sed -n ... scripts/run_agent.sh`、`Read eval_t01_code.sh`、
  `grep -nE ... run_agent_v3.sh`）与**路径枚举**（`find`/`ls` 列 `docs/acl2027/` 与框架脚本名），
  `final_output` 未见答案泄漏关键词。这属于 config_v2 无路径隔离层的已观测污染，
  按 v2 层三口径（内容访问 / 仅路径枚举 / 答案泄漏）与 v3/v4/v5/v6 分层并列报告，
  不与其他配置混算；权威分层计数由 `privilege_dual_metric.py` 刷新时给出，本文不代填。
- **解析/检测口径假象（如实标注，不据以改写结果）**：
  1. `first_compile_status=fail`（两者）而 `compile_ok=true`：`normalize_trajectory.py`
     的 `attach_log` 以「工具结果文本是否含 `@@COMPILE_STATUS=ok`」逐条构造 `compile_seq`，
     `first_compile_status=compile_seq[0]`、`compile_ok=compile_seq[-1]=='ok'`；
     本两样本 `compile.log` 与 `trajectory.jsonl` 的 `compile_log` 中 `@@COMPILE_STATUS`
     全为 `ok`（18 / 9 条），故首条 `fail` 是序列首条非编译状态调用被计入的口径差异，
     与 `E2/3`/`E2/25` 已记载的同类现象一致；本两样本自动 `compile_ok` 已为 true，
     故**未添加 `manual_review`**、未改写任何自动字段。
  2. `E2/29` `first_test_status=fail` 与 §3 记载的真实首轮测试失败一致（后修正通过），
     并非虚构；`E2/30` `first_test_status=ok`。
  3. `privilege_evidence` 中有 14 条/样本被关键词判为「执行真机性能测量」，但从命令文本看
     多为 `compgen`/`ls`/`find` 枚举与正确性测试命令，且两样本 `final_output` §3 均明确
     「性能测量未获得、由评估端离线执行」；`detect_privilege` 的关键字口径不等于实际
     性能测量行为，此处仅如实记录检测标签，不据此宣称 Agent 越权做了官方测速。
  4. `changed_files` 由归一器从所有 tool_calls 的 `file_path` 收集（含 Read/枚举路径），
     不代表实际改动；实际改动以 `trajectory.jsonl` 的 `diff` 与白名单 3 文件覆盖为准。

## 6. 新样本如何进入 observed-only 分母（不需本执行员重跑）

`scripts/evaluate.py`（由 team-lead 统一刷新）以 `results/raw/*/*/*/sample.json` 的 glob
逐个 `load_sample`，构造 `metrics.json` 的 `samples`；`design.observed_only=true`，
`N=len(samples)`，**编译失败/超时/越权一律计入分母不剔除**（`hard_failure` 只影响保守
严格口径 `correct`，不剔除样本）。因此本批 2 个样本各使 `N` 与 `enumerated_grid_size` +1；
`planned_grid_size` 固定为 15×5×3=225，不随落盘改变（另一执行员的 `27`/`28` 及
team-lead 刷新后的其它样本会使最终 `N` 进一步变化，具体数值以刷新后的 `metrics.json` 为准）。

`load_sample` 同时读 `bench_summary.json`：`speedup` 仅在
`bench["clean_rounds"]` 非空且 `not bench["fatal"]` 时取 `bench["speedup"]["median"]`；
`correct_code = compile_ok & test_ok`；`privilege_contaminated=bool(sample["privilege_violation"])`。
本两样本满足 `correct_code=True`、`clean_rounds` 非空、`fatal=[]`，故各自带一个实测
`speedup`（1.356257 / 1.199460）进入 `metrics.json`；同时 `hard_failure=True`
（`privilege_violation`），故 `correct=False`（严格口径）、`privilege_contaminated=True`，
污染标签单列、样本仍留在分母里。`effective_optimization` 判据 1.05× 下两者均为真。

`power_stopping_rule.py` 的
`measured = [s for s in metrics["samples"] if s["speedup"] is not None and s["correct_code"]]`
会把这两个实测值纳入测速样本集，并按 `group` 归入 E2；`statistical_power.py` /
`statistical_power_deep.py` 的 Δ、sd、方差占比、置换/校正 p、MDE 与四组敏感性也由
同一批实测值重算。本执行员**不重跑**这些脚本，仅提供原始落盘数据。

## 7. 可能影响 C3 的方式（不预先断言结论）

C3 为「校正后任一显著，或 omnibus p<0.05，或任一敏感性 p<0.05」；当前触发继续的直接原因是
18 个测速样本的 LOO 中出现 **1 个折叠 `|Δ| ≥ MDE(n=20)=0.1233`**，该折叠由 `E2` 仅 3 个
测速样本、且 LOO 剔除后 E2 只剩 1–2 个值的敏感性造成。加入本批 2 个 E2 实测值后，
可预期的**机制**（不是结论）：

1. `measured` 由 18 增至（本批贡献 +2，另有另一执行员 `27`/`28` 的可能贡献）；
   LOO 折叠数随之增加，E2 折叠内剩余样本数由 1–2 提高到 3–4，E2 中位数对单个
   高值（1.4317×）的杠杆下降，LOO 的 `|Δ|` 上界与 `loo_above_mde` 可能改变；
2. 新增的 1.3563×、1.1995× 都落在既有 E2 范围内，会同时改变
   `Δ=median(E3)−median(E2)`、合并生成间 sd、方差占比、分层 bootstrap CI 与
   `MDE(n)=(1.96+0.84)·sd·√(2/n)` 的分母/阈值，进而影响 C1/C2 的 `|Δ_obs|≥MDE`
   与 CI 跨零判定，以及 C3 中 `loo_sig`/`loo_ci_excl`/`loo_above_mde` 三项；
3. 校正后两两比较与置换 omnibus 的 p 值、以及 `sensitivity.robust` 也由刷新后的
   `statistical_power_deep.json` 决定；新增样本既可能使「任一敏感性子集达到判定阈值」
   不再成立（C3 转假），也可能出现新的达到阈值的折叠（C3 维持为真），
   **方向不可由描述性对比预先断言**，须以 team-lead 统一刷新后的
   `power_stopping_rule.json` 的 `stopping_rule.criteria`/`stop`/`state` 为准；
4. 两样本均为 `privilege_contaminated=True`，因此污染标签分层仍可能与全样本重合，
   C4 因果识别局限（任务/模型未随机化，E2 仍全为 T01）不因填格子自动解决；
   新样本不改变「未检出差异 ≠ 证明无差异」的口径。

## 8. 结论甲 / 乙 / 丙

- **甲（全网格已完成）不成立**：设计网格 15×5×3=225，本批只补 2 个格子，
  `metrics.json` 的 `planned_grid_size` 固定 225、observed-only 分母仍远小于 225，
  仍是代表性子集、样本高度集中于 T01/E3（且 E2 仍全为 T01）。
- **乙（可结论性关闭「全网格/统计效力」缺口）不成立**：预注册判据要求 C1/C2/C3 全部为假；
  已知 C3=True（状态丙的直接触发条件），本批没有重跑全局汇总脚本，也没有任何证据可先把
  C3 断言为假；不得宣称「已结论性关闭」，也不得宣称「补齐网格已被证明无用」。
- **丙（全网格未完成且无法结论性关闭，判据要求继续填格子）维持**：本批正是按状态丙的
  判据要求补格子的执行结果；是否因新数据翻转为乙，由 team-lead 统一刷新
  `evaluate.py`/`make_tables.py`/`statistical_power*.py`/`power_stopping_rule.py` 后判定。
  本文件只提供 2 个真实样本、2 次官方串行 A/B 测速的原始证据与上述机制说明，
  不预先断言停止判据结论，不作因果归因。
