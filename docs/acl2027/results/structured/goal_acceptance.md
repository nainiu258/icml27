# 项目目标 §§1–11 逐条验收表（独立验收员，只读核验）

> **判定基于 2026-12-15 收口批次（状态乙）快照：样本已冻结（除报告撰写外不再新增样本）；仍须在最终定稿时用 `scripts/finalize_all.sh` 复核数值溯源。** 状态丙为历史中间态，其触发原因保留在 `DELIVERY_STATUS.md`「状态丙后的继续填格子」段与 `full_grid_gap.md` §6、`LIMITATIONS.md` §9，不 retroactively 改写。补格批次 `T01/E2/27`–`32` 共 6 个真实 Agent 样本 + 6 次官方串行 A/B（含 `E2/32` 0.8224× 的真实退化，已完整纳入分母）把预注册判据推进到 `state=乙`、`stop=True`、C1/C2/C3 全假、四组敏感性稳健；报告 `grid_e2_notes.md`/`grid_e2b_notes.md`/`grid_flash_notes.md` 已落盘。
> 核验方式：只读（`Read`/`Grep`/`find`/`git cat-file`、运行只读扫描器 `knowledge/check_leakage.py`）；本次状态乙刷新仅改两份核验报告的叙述文本，未改任何原始记录、未跑真机、未生成新样本、未重跑全局汇总脚本（`scripts/finalize_all.sh` 由 team-lead 在冻结样本上运行，FAILED=0）。
> 判定三档：**PASS**＝有落盘证据且数值可复核；**结论性关闭**＝未达成但有实测/预注册判据的结论性论证（写明结论甲/乙/状态）；**仍为局限**＝未达成且无法关闭（写明约束与证据）。不把「仍为局限」写成 PASS，不把「未检出差异」写成「证明无差异」。
> 当前权威状态核对：`power_stopping_rule.json` 的 `stopping_rule.state=乙`、`stopping_rule.stop=True`、`stopping_rule.criteria` 中 C1/C2/C3 的 `continue` 全为 False、`full_grid_crossref.decision` 为结论性关闭、`sensitivity.robust=true`；`full_grid_gap.md` §6、`LIMITATIONS.md` §9、`ACL2027_CONTROLLED_STUDY.md` §12 已同步为状态乙口径（各次刷新快照并列保留）。

## §1 资产审计

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| 现有资产四类划分（可复用/可重算/缺对照/不可追溯） | `01-audit-report.md:27-73`：§2-A 可复用（198 文件 budget-audit.tsv、82 族/15 优化族/53 加速点、190/190）、§2-B 可重算（34 文件 28MB 6082 记录、reasoning 1486、function_call 2116、rawUsage 2029）、§2-C 缺对照（E0–E4 无一组、无独立重复）、§2-D 不可追溯（53 加速点不能归因于知识理解；审计修订把子轨迹从 D 移到 B） | PASS |
| 历史 prompt 泄漏证据 | `01-audit-report.md:78-89`（硬件事实/预算规则/已知坑/正确性要求/开关保护 30/30=100%、适用条件 26/30=87%、交错布局 20/30=67%）、`:105-110`（子 agent reasoning 实读内部 §9.8「不适用」结论与 `rvv_mathfun.h` m8/spill；核心 32 寄存器规格由 2 次 broadcast 人工下发）、`:93` 结论；`LIMITATIONS.md:11-14` | PASS |
| 历史失败分类与证据落盘 | `DELIVERY_STATUS.md:17`（`historical_failure_taxonomy.json` 9 类 + 341 条编译错误证据 + 12 决策案例）、`01-audit-report.md:41-50`、`LIMITATIONS.md:51-52` | PASS |

## §2 15 族统一任务集、五类覆盖、源码基线与去泄漏

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| 15 族统一任务集，覆盖五类（直接适用/需适配/不适用/已最优/错误应用致退化） | `02-experiment-plan.md:34-54`（15 行表 + 覆盖检查：直接适用 4、需适配 7、不适用/退化 3、已最优 1；超预算点 `m4/NR7`、`(L=2,NR=4)` 作负例分配 T05/T11/T12/T13）、`tasks/INDEX.md`（15 数据行）、`tables/task_coverage.md:23`（覆盖族数 15/15）、`tables/main.md:18-27` 与 `tables/generalization.md:10-19` 六类分层 | PASS |
| 源码取自 git HEAD `71f73185` 且去泄漏 | `SPEC.md:24`、`EXPERIMENT_CONFIG.md:19`（69 个任务源码逐字节校验）、`reproducibility_selfcheck.md:27-31`（`MATCH=69, DIFF=0, MISSING_IN_GIT=0`；`git cat-file -e` 69/69 存在）、`DELIVERY_STATUS.md:10`（145 文件）；`check_leakage.py` 实跑：156 文件 / 16 红线 PASS，退出码 0 | PASS |
| 任务集无 oracle 与红线内容泄漏 | `reproducibility_selfcheck.md:95-97`（`oracle.json`/`speedup_upper`/`feasible_budget_points` 在 tasks/knowledge/prompts 命中 0；`oracle` 单独命中 9 文件均为禁止性表述）、`knowledge/check_leakage.py:28-45`（16 条红线，含 `:42` oracle 键名）、`:17`（`DEFAULT_ROOTS` 含 prompts）、`LIMITATIONS.md:160-163` | PASS |

## §3 自然语言硬件知识库 + 来源 + 无答案泄漏

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| K-doc/K-plain/K-cond/K-adapt 四件套与来源 | `knowledge/K-doc.jsonl`(11) / `K-plain.jsonl`(13) / `K-cond.jsonl`(13) / `K-adapt.md`（不新增知识条目，仅「先筛选再生成」流程）；`knowledge/SOURCES.md:1,13,31,51,57`（来源边界、K-doc 逐条来源 D01–D11、K-plain/K-cond 逐条来源、去泄漏边界与自检）、`reproducibility_selfcheck.md:41-43`（id 集合相等、`K-cond.text` 13/13 以 `K-plain.text` 为前缀、追加 5–6 段条件） | PASS |
| 知识库无答案泄漏（不含 T05–T15 最优配置/开关/加速数字/交错方案） | `02-experiment-plan.md:83-86`、`SPEC.md:36-43`、`knowledge/SOURCES.md:51-56`；`knowledge/check_leakage.py` 实跑 `PASS: 扫描 156 个文件、16 条红线模式`（`check_leakage.py:86`），`DELIVERY_STATUS.md:189`、`LIMITATIONS.md:160-163` | PASS |
| Agent 侧答案泄漏按配置分层、未检出不等于证明无法泄漏 | `results/structured/privilege_dual_metric.md:7-13`（v2 40/35/5，v3 10/0/0，v4 2/0/0，v5 5/0/0，v6 2/0/0）、`:19-26`（排除 2 个 `agent_generated=false` 评估端实现；「未检出答案泄漏」不等于「证明无法泄漏」）、`ACL2027_CONTROLLED_STUDY.md:200` | PASS |
| 严格零路径枚举（配置层面完备性） | 未达成：2 个 v6 真实样本中仅 1 个零证据（`T01/E0/22`）；`T01/E3/23` 12 次 `tool_result`、44 个非工作区框架路径、20 个脚本名真实枚举、1 次 settings 内容读取，不得宣称已全样本验证。结论性论证：`v6_zero_finding.md:7` 结论**乙**；`:234-265` §6.1/§6.2（`codebuddy-headless.js:4821` `updatedToolOutput`、`:4877` Glob 只看 path、`:5087` `syncSandboxDenyRules=[READ,VIEW_IMAGE,GLOB,GREP,...]` 不含 Bash、`:5533` `Bash(bash:*)` 前缀匹配、`:5389` `path_enumeration`；`v6_hardened` 反例 `bash -lc 'head -3 ...'` 仍返回无路径字符串的文档内容行）；`LIMITATIONS.md:141-149`；三口径按 `privilege_dual_metric.md` 的 v2/v3/v4/v5/v6 分层并列 | 结论性关闭（结论**乙**：框架侧 Bash 通道限制，非配置疏漏；需框架对 Bash 命令/结果做路径级 deny 或 OS 级隔离） |

## §4 E0–E4 受控组 + 反馈消融，单因素、固定控制变量

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| E0–E4 五组 + 反馈消融，各组 ≥3 样本，不与主结论混算 | `02-experiment-plan.md:96-117`、`prompts/`（E0..E4、E3-fb-on、README）、`metrics_summary.md:49-55`（E0=11/E1=3/E2=12/E3=31/E4=4，各组 ≥3）、`full_grid_gap.md:15-16`（E0–E4+E3-fb-on）、`FEEDBACK_ABLATION_DESIGN.md:7-18,59-73`（fb-on 3 次独立重复 1.343/1.511/1.496 中位数 1.496 vs fb-off 1.183，净 +0.313/+26.5%）、`tables/ablation.md:29-38` | PASS |
| 固定模型/框架/预算/工具/prompt 骨架 | `EXPERIMENT_CONFIG.md:12`（`ACL_MODEL_ID` 默认 `hy4-ioa`）、`:15-29`（`71f73185`、GCC 15.1.0、20,000,000 token、200 turns、`ACL_MAX_BENCH=0`）、`prompts/README.md:1-4` 与 `reproducibility_selfcheck.md:55`（E0–E4 骨架逐行一致，sha `fa40a16f…`；`DELIVERY_STATUS.md:12` 记 `a3a0f4244343` 为另一快照）、`02-experiment-plan.md:104-114` | PASS |
| 反馈消融「仅改变一个因素」（逐行口径） | 未达成：`E3-fb-on.md` vs `E3.md` 有 4 个 hunk / 9 删 11 增共 20 行变化（§2/§3/§4/§5/§8），骨架 sha `0c733736…` ≠ `fa40a16f…`，不得写「仅反馈段不同」「骨架逐行一致」。约束：这些是开启反馈的连带表述、语义上非额外变量，但按文件逐行口径不能称作单因素；不改写 prompt 即无法关闭。`reproducibility_selfcheck.md:57-59`（FAIL 1 项）、`:166` 处理记录、`LIMITATIONS.md:156-159`、`prompts/README.md:130` | 仍为局限（约束＝逐行口径差异无法在不改文件前提下消除；证据＝4 hunk/20 行 + 骨架 sha 不同，已并列披露） |

## §5 seen/unseen 泛化

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| 按算子族划分：Dev/Seen-family、Unseen-family/Unseen-impl、条件分层 | `02-experiment-plan.md:121-130`（T01–T04 Dev；T05–T15 Unseen-impl；五类分别统计）、`tables/generalization.md:5-19`（Dev 45 / Unseen 16，有效优化成功率 0.640/0.143，五类分层 0.640/0.250/0.000/0.000/-）、`tables/main.md:18-27` | PASS |
| Seen-family / Unseen-shape 评估端测量 | `tables/generalization.md:21-32`（新形状 `1536 384;768 192;384 96`，20 干净轮/0 丢弃，1.1933× [1.1884,1.2013]、IQR 0.0214、`baseline_cv` 0.9234%；`agent_generated=false`）、`results/structured/unseen_shape_notes.md`、`DELIVERY_STATUS.md:181`（结论**甲**）、`LIMITATIONS.md:164-167` | 结论性关闭（结论**甲**：评估端新形状测量已闭合；单一族单一优化样本的描述性结果，不作因果归因、不宣称泛化成立、不作泛化性统计证据） |
| H4 / unseen-family 上 E3 优势保持 | 未达成：`LIMITATIONS.md:115-123`（未见族样本仅 7 个、T05 两次墙钟超时、泛化结论受样本量限制）、`new_family_cases.md`/`DELIVERY_STATUS.md:84-85` 与 `full_grid_gap.md:41`（新 9 族判断与 oracle 一致率 3/7=42.9%，4 个「错误不采用」、T12 错误采用反例）、`ACL2027_CONTROLLED_STUDY.md:130,225`（不宣称泛化成立、不把 1.1933× 作为统计证据）。约束：样本量与超时率受 94 小时预算/真机串行限制 | 仍为局限（约束＝未见族有效样本不足以支撑统计泛化；证据＝3/7 一致率、T05 超时、7 个未见族样本） |

## §6 四类指标、双口径、分母与失败处理

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| 四类指标（功能正确性/优化有效性/知识应用/Agent 效率）与分母 | `02-experiment-plan.md:132-165`、`metrics.json` 的 `design.N=61` 与 `functional_correctness.overall`（compile 37、test 32、首次/最终生成正确率 0/61）、`metrics_summary.md:6-39`（优化有效性分母 32、有效优化 0.531、退化 0.125、无效修改 0.188；E4 适用性 0.667 分母 3、硬件约束违反率 1.000、数据布局适配 0.000 分母 9、错误应用后修正 0.000 分母 61；token 4642323/50089、迭代 144、墙钟 838199 ms）、`tables/main.md:8-16` | PASS |
| 双口径与分母/失败处理 | `EXPERIMENT_CONFIG.md:71-82`（`correct` 严格 vs `correct_code` 代码级，`privilege_contaminated` 单独标注）、`metrics.json:5-8`（`denominator_definition`：编译失败/超时/越权计入分母不剔除）、`metrics_summary.md:8` 与 `tables/main.md:6`（严格口径全 0 是定义使然，不代表代码未通过编译/测试）、`:41-45`（失败构成 ok 46 / privilege_violation 12 / wall_timeout 3 完整入表）、`DELIVERY_STATUS.md`「收口批次」 | PASS |

## §7 失败轨迹分析

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| 9 类标签、4 路归因、成功/失败轨迹对比、「已有知识仍失败」重点案例、人工复核并列 | `scripts/classify_failures.py:23`（CATEGORIES 9 类）、`:188-200,228`（归因纪律 4 类）、`tables/failures.md:3-15`（失败样本 61/61，9 类命中 61/58/44/9/61/61/61/61/60）、`:17-22`（自动归因 实验噪声 58 / 编译器限制 3）、`:24-47`（重点案例逐样本，含 T01/E1/3 0.865×、T01/E2/25 1.432×、T01/E3/8 超时等）；`results/structured/trajectory_comparison.md:7,27,49,81,100`（34 个完整子 agent 轨迹中 8 条成功/失败对比，成败由结构条件而非投入量决定）；`results/structured/cases.md:10-58,70`（案例 A–E：编译器限制/上下文错误/答案泄漏/硬件瓶颈/实验噪声 + 9 类统计）、`results/structured/failure_review.md:3-9,21-28`（自动 5/5「实验噪声」与人工复核并列，人工四分 5/0/0/3） | PASS |
| 逐轮轨迹落盘契约（`{turn, reasoning, tool_calls, tool_results, diff, compile_log, test_log, bench_log}`） | 未达成：`reproducibility_selfcheck.md:85-87`（58 个 `trajectory.jsonl` 行数全为 1、`sample.json.turns` 全 1，而 `num_turns`/`iterations` 41–312，46 例 `turns != num_turns`，与 `normalize_trajectory.py`「每轮一条」文档声明不符；`trajectory.jsonl` 单行大对象如 1114012 字节）；`LIMITATIONS.md:150-153,61-70`（`turns` 与 `num_turns` 不同口径不得混读；`compile_ok`/`test_ok`/`applicability_judgement` 自动解析双向不可靠，19 个 `sample.json.manual_review` 保留自动值）。约束：定稿前不重跑既有样本归一化以免改写 `sample.json`；人工复核未做独立第二人复核（`failure_review.md:52-56`） | 仍为局限（约束＝解析产物与契约不符、自动解析双向不可靠、无独立第二人复核；证据＝58 个单行 trajectory、46 例 turns 不符、`manual_review` 与自动值并列保留） |

## §8 串行 K230 测量与完整结果集

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| flock、绑核、交替 A/B、≥5 干净轮、median/波动/CI、bootstrap | `scripts/run_bench_serial.sh:5-14`（协议头）、`:161-176`（flock `~/k230test/.bench.lock` / mkdir 原子锁）、`:178-187`（`./pin1` 或 `taskset -c 0` 绑 CPU0）、`:197-220`（base→opt→base→opt 交替、逐轮 `@@SAMPLE`）、`:108`（ROUNDS<5 强制为 5）、`:228-231` + `scripts/summarize_bench.py`（中位数/IQR/CV/95% bootstrap CI）；`tables/statistical_power.md:3`（seed=20270101、bootstrap=10000、置换=20000）、`ACL2027_CONTROLLED_STUDY.md:150-152`（18/18 匹配 `ci95_bootstrap`，CI 全宽中位数 0.0583、等效 SE 0.0149） | PASS |
| 污染丢弃与 checksum 一致性 | `cases.md:110-123`（E2/T01/r2 10 尝试轮取 9 干净轮，round=8 `256_128` baseline 波动 11.5%>10% 判污染丢弃，24 组 checksum 逐项一致）、`baseline_more_notes.md:15,200,213`（`E2/25` 1.431684×、10 干净轮/0 丢弃、180 条 `@@SAMPLE`/90 对 checksum 一致、base≠opt 对数 0）、`t02_runner_notes.md:34,49-51`（7 干净轮、丢弃 `[7,9,10]` 及原因、240 条 checksum 逐形状一致）、`t05_fix_notes.md:141-146`、`t05_oracle_notes.md:111-114`（20 干净轮/0 丢弃、checksum 逐项全一致） | PASS |
| 完整纳入失败/退化/无提升 | `full_grid_gap.md:45-47`（48/48 失败按 §5 计入分母；`failures.json` 9 类命中 377 次；T02 1.0215× CI 跨 1、T03 0.9993、T13 1.001、T05/15 正确性失败、T05/12 与 T05/8 超时均入表）、`DELIVERY_STATUS.md:99-104,115-116`、`ACL2027_CONTROLLED_STUDY.md:82`（有效优化 0.531、退化 0.125、无效修改 0.188、min 0.777 含 ≤1.0 退化）；补格批次 `T01/E2/32` 的 0.8224× 为真实退化、已完整纳入分母（`full_grid_gap.md` §6、`grid_flash_notes.md`） | PASS |
| 无污染标签的干净测速对照 | 未达成：`power_stopping_rule.json` 的 `sensitivity.privilege_stratum`（`n_true=24`、`n_false=0`、`false_subset_estimable=false`、`degenerate=true`；True 分层与全样本逐点重合，False 分层为空、不可估计，无法给出干净对照）、`statistical_power_deep.json` 的 `causal_scope.unsupported` U6 与 `dual_metric.measured_contaminated`（24/24 均为 True）、`LIMITATIONS.md` §9；`baseline_more_notes.md:264` 的 18/18 为历史快照。约束：污染标签的偏倚方向与大小不可识别，只能单列报告 | 仍为局限（约束＝False 分层为空、U6 不可识别；证据＝24/24 带污染标签、分层退化） |

## §9 噪声控制与统计/因果效力

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| bootstrap、置换、多重比较校正、方差分解、MDE、预注册停止判据六项落地 | `results/structured/statistical_power.json`（seed=20270101/bootstrap=10000/perm=20000）、`tables/statistical_power.md`（10 组两两 Δ 与置换 p、合并生成间 sd 0.146、34/9/4 样本需求）、`results/structured/statistical_power_deep.{json,md}`（`multiple_comparison_correction` 最小 Bonferroni/BH p=0.383、校正后 0 组显著、`variance_decomposition.omnibus_permutation.perm_p`=0.095；`variance_decomposition` 组内/组间 66.7%/33.3%、F=2.369、η²(组间)=0.3328）、`power_stopping_rule.json` 的 `stopping_rule.criteria`/`decision_rule` 与 `criterion_b_required_n`（`mde_n20`=0.1292、`mde_grid_ideal`=0.0861）、`scripts/power_stopping_rule.py` | PASS |
| 预注册停止判据状态与全网格/统计效力缺口 | 已按判据关闭：`power_stopping_rule.json` 的 `stopping_rule.state=乙`、`stop=True`、`state_name`、`honest_caveat`，`stopping_rule.criteria` 中 C1/C2/C3 的 `continue` 全为 False（C4 为范围外声明、不参与停止决策），`full_grid_crossref.state=乙` 与 `state_argument`/`decision` 为结论性关闭；`sensitivity.robust=true`、`robustness_definition`、`per_set` 四组（24 折 LOO / T01-only 任务匹配 / hy4-ioa-only 模型匹配 / privilege_contaminated=True 分层）`conclusion_changed` 全为 False，`leave_one_out.n_folds`=24、`n_folds_abs_delta_ge_mde_n20`=0。`numeric_reconciliation.authoritative`：24 个测速样本（E2 9 / E3 9）、Δ=-0.023243、置换 p=0.268、分层 bootstrap CI [-0.3348,+0.0254] 宽 0.3602、sd 0.1459/0.1877、组内/组间 66.7%/33.3%、omnibus p=0.095、最小 Bonferroni p=0.383、MDE(n=20)=0.1292。过程：补齐 `T01/E2/27`–`32` 共 6 个真实 Agent 样本 + 6 次官方串行 A/B（含 `E2/32` 0.8224× 真实退化、完整纳入分母）后判据收敛为状态乙；中间状态丙（C3 为真）保留为历史快照，见 `DELIVERY_STATUS.md`「状态丙后的继续填格子」段、`full_grid_gap.md` §6、`LIMITATIONS.md` §9。**仍须声明**：「未检出差异 ≠ 证明无差异」；关闭条件于【参数外推假设】、不证明 Δ=0；C4 与 U1–U11 因果识别局限不变；不得宣称全网格 225 已完成（61/225 为代表性子集），也不得宣称补齐网格已被证明无用 | 结论性关闭（**状态乙**：C1/C2/C3 全假 → `stop=True`、四组敏感性稳健、`decision` 结论性关闭「全网格/统计效力」缺口） |
| 因果识别/因果效力声明 | 未达成：`power_stopping_rule.json` 的 `stopping_rule.core_conclusion`（核心结论为「未检出差异」、描述性统计与设计完整性报告 S1–S5 + 11 条不支持的因果声明 U1–U11）、`stopping_rule.criteria` 的 C4 与 `full_grid_crossref.honest_statement`（范围外声明，任务/模型未随机化分派，U1/U7/U11 不因填格子自动获得识别）、`criterion_d_task_imbalance`（E2 的 9/9 全 T01、E3 9 个含 T01×5，Δ 是混杂任务的关联性估计量）、`statistical_power_deep.md` §4 与 `causal_scope.unsupported`、`LIMITATIONS.md` §9、`ACL2027_CONTROLLED_STUDY.md` §11。约束：状态乙的关闭判定条件于【参数外推假设】，不证明 Δ=0，也不解决 U1/U4/U6/U7/U11 的因果识别限制 | 仍为局限（约束＝C4 单列保留、U1–U11 不支持、外推假设非新实验数据；证据＝omnibus p=0.095、校正后 0 组显著、最小 Bonferroni p=0.383、任务/模型未随机化） |

## §10 交付物

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| 任务集、知识库、prompts、脚本、原始轨迹、结构化结果、表格、图表、案例、局限性说明 | `DELIVERY_STATUS.md:5-24` 交付表（15 族 145 文件；K-doc 11/K-plain 13/K-cond 13 + SOURCES.md + K-adapt.md；prompts 6+README 骨架 sha `a3a0f4244343`；scripts 6 sh + 12 py + README；oracle 5192B）；`reproducibility_selfcheck.md:79`（60 `sample.json`、58 `trajectory.jsonl`、32 `bench_summary.json`，2 个 `missing_trajectory` 已标注 `agent_generated=false`；核验期历史快照，当前落盘数见 `tables/task_coverage.md` 总样本 67/总测速 29）、`results/structured/` 约 40 个 md/json；`tables/` 9 张、`figures/` 6 SVG + 16 CSV（`figures/paper_figures.md`）；`cases.md`(451 行/案例 A–U)、`new_family_cases.md`、`trajectory_comparison.md`、`failure_review.md`；`LIMITATIONS.md:125-169` §9 当前权威口径 | PASS |
| 独立复现自检与 FAIL 处理 | `reproducibility_selfcheck.md:7-17`（40 项核验 PASS 35 / FAIL 5，FAIL 集中在轨迹规范化、Figure 4 caption 快照漂移、消融 prompt 差异、红线覆盖）、`:157-172` §9 逐项处理（① turns 口径写入 §9、② caption 标明历史队列快照、③ prompt 逐行口径改写、④ `check_leakage.py` 增 1 条 oracle 键名并纳入 prompts、⑤ `planned_grid_size` 固定 225） | PASS |
| 冻结终稿与数值溯源一致性 | 已按状态乙收口快照刷新：样本已冻结（除报告撰写外不再新增样本）；`scripts/finalize_all.sh` 为冻结后统一全链路刷新入口，team-lead 已运行且 FAILED=0（去泄漏扫描 → 指标 → 失败分类 → 表格 → 统计效力 → 停止判据 → 覆盖表 → 三口径越权 → 论文图 → 脚本语法自检 → 权威数字快照）；`metrics.json`/`metrics_summary.md`/`tables/main.md` 当前 N=61、`planned_grid_size=225`、`enumerated_grid_size=278`、`correct_code=32`、有测速 24，`power_stopping_rule.json` 的 `stopping_rule.state=乙`/`stop=True` 与 `numeric_reconciliation.authoritative` 可逐项复核。`reproducibility_selfcheck.md:5,126,149` 与 `DELIVERY_STATUS.md`「状态丙后的继续填格子」段记录的「核验期间快照持续变化 / 样本尚未冻结」为历史快照。**仍须**：最终定稿时用 `scripts/finalize_all.sh` 复核 14 项数值溯源，并同步 `ACL2027_CONTROLLED_STUDY.md` §12 待核对清单文字与并列口径标注（脚本层叙述硬编码已修，见 §11） | 结论性关闭（状态乙：冻结样本 + `finalize_all.sh` 全链路刷新已执行，14 项溯源可一键复核；终稿复核为定稿动作，而非未关闭的统计/效力缺口） |

## §11 纪律

| 要求 | 权威证据（文件:行号或字段/数值） | 判定 |
|---|---|---|
| 不改原始记录、不选择性报告成功结果、不虚构模型行为 | `reproducibility_selfcheck.md:132-143` §8（19/19 `manual_review` 有 reason/effect/evidence 且保留 `auto_value(s)`；`failure_review.md` 与 `failures.json` 并列保留；含「证明无差异」的 7 个文件全为否定式表述，误用 0 处；「严格零路径枚举已在全部样本验证」宣称 0 处）、`DELIVERY_STATUS.md:57-60,209-210`、`LIMITATIONS.md:54-59`、`02-experiment-plan.md:234-235`、`v6_zero_finding.md:287-295`（未改任何已有 `sample.json`、未改原始轨迹、未 commit、未填假数字）、`power_stopping_rule.json` 的 `discipline`（`no_new_samples`/`no_original_records_modified`/`no_new_experiment_data`/`no_real_machine_runs` 全 true）；补格批次 `T01/E2/32` 的 0.8224× 是**真实退化**，已完整纳入分母（`full_grid_gap.md` §6、`grid_flash_notes.md`、`results/raw/T01/E2/32/bench_summary.json`），未选择性剔除、未虚构模型行为 | PASS |
| 叙述文本串与当前权威值一致 | 脚本层叙述硬编码已全部修为数据驱动并重跑 `scripts/finalize_all.sh`（FAILED=0）：`scripts/power_stopping_rule.py` 的 `core_conclusion`/判据表/C2 文本/§7 交叉引用/LOO 折数与结论/`criterion_d_task_imbalance.answer`（现「E2 的 9/9 测速样本全为 T01」），`scripts/statistical_power_deep.py` 的 S1 claim（现「在 24 个 correct_code 且有串行 A/B 测速的样本上」）、U3 claim/reason（Bonferroni 0.383 / BH 0.383 / 最小原始 p 0.038）与 U1/U6/U8/U9/U10/U11 `reason`；`power_stopping_rule.{json,md}` §0/§6/§7、`statistical_power_deep.{json,md}` §0/§4 均已与 `numeric_reconciliation.authoritative` 一致。剩「历史快照并列保留」一类：均为**明确标注的历史快照**，不构成当前权威值冲突 —— `full_grid_gap.md` §5（`:60`–`:70`，48/17/25、p=0.932、MDE≈0.098；§1 已注明「早期 48/17/25 等数字为历史批次快照」、§6 已同步状态乙）、`baseline_more_notes.md:229,237,242`（17/18 测速、MDE=0.0980）、`LIMITATIONS.md` §7（`:106`–`:113`，§9 开头声明 §1–§8 为历史快照）、`DELIVERY_STATUS.md`「收口批次」与「状态丙后的继续填格子」段（`:212`–`:227`）、`grid_e2_notes.md` §5/`grid_e2b_notes.md` §7/§8/`grid_flash_notes.md`（状态丙中间态）、`cases.md` 案例 O 末段。定稿待办（非数值冲突）：`ACL2027_CONTROLLED_STUDY.md` §12 第 2/3 项（`:234`–`:235`）登记的残留已修好、清单文字待同步；第 5 项（`:237`）的越权分层与 prompt sha 并列口径待标注。按纪律旧值并列保留、不得互相覆盖 | PASS |

---

## 计数与结论

**判定计数**（共 32 条要求项）：**PASS 23 / 结论性关闭 4 / 仍为局限 5**。
（结论性关闭：§3 严格零路径枚举＝结论**乙**；§5 Seen-family/Unseen-shape＝结论**甲**；§9 预注册停止判据＝**状态乙**；§10 冻结终稿与数值溯源一致性＝状态乙收口快照。仍为局限：§4 消融逐行单因素、§5 H4 泛化、§7 逐轮轨迹契约、§8 干净测速对照、§9 因果识别。）

**最重要的 5 条结论**：

1. **状态乙是当前权威且已结论性关闭**：`power_stopping_rule.json` 的 `stopping_rule.state=乙`、`stop=True`、C1/C2/C3 `continue` 全 False、`full_grid_crossref.decision` 结论性关闭、`sensitivity.robust=true`；补齐 `T01/E2/27`–`32` 共 6 个真实 Agent 样本 + 6 次官方串行 A/B 后判据收敛，中间状态丙保留为历史快照（`DELIVERY_STATUS.md`、`full_grid_gap.md` §6、`LIMITATIONS.md` §9）。不得宣称「全网格 225 已完成」，也不得宣称「补齐网格已被证明无用」。
2. **不得把「未检出差异」写成「证明无差异」**：E2→E3 Δ=-0.023243、置换 p=0.268、分层 bootstrap 95% CI [-0.3348,+0.0254] 宽 0.3602、校正后 0 组显著、omnibus p=0.095、最小 Bonferroni p=0.383、组内/组间方差 66.7%/33.3%、MDE(n=20)=0.1292；关闭判定条件于【参数外推假设】，不证明 Δ=0，C4 与 U1–U11 因果识别局限单列。
3. **严格零路径枚举是结论乙（框架限制）**：`v6_zero_finding.md` 附 `codebuddy-headless.js:4821/4877/5087/5533/5389` 源码行号与 `v6_hardened` 反例；2 个 v6 真实样本中仅 1 个零证据，三口径须按 `privilege_dual_metric.md` 的 v2/v3/v4/v5/v6 分层并列，不得宣称已全样本验证。
4. **数字口径以当前权威快照为准**：`metrics.json design.planned_grid_size=225`（`enumerated_grid_size=278` 另记）、N=61、代码级正确性 32、有测速 24；`tables/task_coverage.md` 15/15 族、总样本 67 / 总测速 29（落盘 `sample.json`/`bench_summary.json` 口径）；`privilege_dual_metric.md` Agent 样本 65 + 2 个 `agent_generated=false` 评估端实现；`check_leakage.py` 实跑 156 文件 / 16 红线 PASS；`tables/generalization.md` Seen-family/Unseen-shape 1.1933×（`agent_generated=false`）。各口径分母不同，不得混用。
5. **样本已冻结，用 `scripts/finalize_all.sh` 复核**：判定基于 2026-12-15 状态乙收口快照；除报告撰写外不再新增样本，脚本层叙述硬编码已修为数据驱动，team-lead 已重跑 `scripts/finalize_all.sh`（FAILED=0）；最终定稿时须用该入口重跑全链路并复核 14 项数值溯源，并同步 `ACL2027_CONTROLLED_STUDY.md` §12 待核对清单文字与并列口径标注；各次刷新的历史快照按纪律并列保留、不 retroactively 改写。
