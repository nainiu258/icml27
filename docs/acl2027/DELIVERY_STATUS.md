# 交付状态追踪

对应任务 §11 交付要求。状态随实验推进更新。

| 交付项 | 位置 | 状态 |
|---|---|---|
| 实验审计报告 | `01-audit-report.md` | ✅ 完成（含子 agent 轨迹补发现与答案泄漏修订） |
| 详细实验方案 | `02-experiment-plan.md` | ✅ 完成 |
| 共享契约 | `SPEC.md` | ✅ 完成 |
| 统一任务集（15 族） | `tasks/T01..T15/`, `INDEX.md` | ✅ 完成（145 文件，69 源码逐字节校验 HEAD，去泄漏 PASS） |
| 知识库及知识来源 | `knowledge/*.jsonl`, `K-adapt.md`, `SOURCES.md` | ✅ 完成（K-doc 11 / K-plain 13 / K-cond 13，id 一一对应，去泄漏 PASS） |
| 所有实验组 Prompt | `prompts/E0..E4.md`, `README.md` | ✅ 完成（骨架 sha256 a3a0f4244343 去除组段后逐行一致，E0 无硬件知识） |
| 可复现运行脚本 | `scripts/`（10 个脚本 + README） | ✅ 完成（bash -n / py_compile 全通过，已适配实际 CLI 契约） |
| 主实验固定配置 | `EXPERIMENT_CONFIG.md` | ✅ 完成 |
| 评估端 oracle（独立持有） | `results/oracle.json` | ✅ 完成（15 任务标签 + 上限 + 失败候选） |
| 历史轨迹成本统计 | `results/structured/historical_agent_metrics.json` | ✅ 完成（34 agent，2116 工具调用，1486 reasoning） |
| 历史失败分类 | `results/structured/historical_failure_taxonomy.json`, `historical_evidence.jsonl`, `historical_case_evidence.json` | ✅ 完成（9 类 + 341 条编译错误证据 + 12 个决策案例） |
| 表格模板 | `tables/README.md` | ✅ 完成（待实验数据填充） |
| 实验局限性说明 | `LIMITATIONS.md`, `RESULTS_SUMMARY.md` §5 | ✅ 完成（含越权污染、N=3 效力、归因偏差、解析局限） |
| Agent 原始轨迹（新实验） | `results/raw/<TASK>/<GROUP>/<REPEAT>/`、`results/raw_debug/`（config_v1 调试样本，保留不删除） | ✅ 15+ 样本（含消融、v3、多模型、未见族）+ 2 个调试样本，全部保留 |
| 结构化实验结果 | `results/structured/metrics.json`, `failures.json`, `bench_summary.json` | ✅ N=46、E0–E4 五组齐且各组 ≥3 样本、24 个代码级正确性验证、17 个串行 A/B 测速、50 个样本轨迹、两模型分层 |
| 主实验对比表 / 消融表 / 泛化表 / 失败统计 | `tables/{main,ablation,generalization,failures}.md`, `agent_efficiency_historical.md` | ✅ 已生成（数据随样本更新） |
| 典型成功及失败案例 | `results/structured/cases.md`, `trajectory_comparison.md` | ✅ 完成（8 个历史成败轨迹对比 + 案例 G/H 新实验证据） |
| 可直接用于论文的图表 | `figures/`（7 CSV + plot_paper.py） | ✅ 完成 |

## 优先级对照

- **P0**：审计 ✅、方案 ✅、任务集 ✅、知识库 ✅、Prompt ✅、脚本 ✅、
  oracle ✅、失败轨迹历史分析 ✅、噪声控制协议 ✅（串行锁脚本）；
  **E0–E4 五组受控生成 + 正确性×性能联合评价** ✅ 完成（T01 × repeat=2/3，N=10、7 个串行 A/B 测速；
E1/E4 已补齐，独立重复后 H2 结论已诚实修正）；T12 扩展与反馈消融见下。
- **最终补齐批次（已完成）**：`final_batch.sh` 阶段 A 用 config_v3 细粒度隔离
  （已实测编译可用 + `docs/acl2027/scripts/` BLOCKED）跑无污染 E0/E3；
  阶段 B 补 E1/E4 独立重复、C 补 hy4flash、D 补反馈消融重复、E 补 T05/T09 未见族。
  完成后 `final_finalize.sh` 自动测量并刷新全部表格。

- **P1**：E1/E4 ✅ 已补齐、token/工具成本（历史部分）✅、seen/unseen 泛化 🔄 T12 两样本（未通过正确性）+ T15/E3/5 正确判不适用（案例 M）、
  反馈消融 ✅ 3 次独立重复已量化（fb-on 1.343/1.511/1.496 中位数 1.496 vs fb-off 1.183，净效应 +0.313 / +26.5%）、多模型对比 ✅ 已出表（hy4flash 3 样本，描述性）、
  ≥3 次独立重复 ✅ E0–E4 各组样本数 7/3/4/13/3，均 ≥3（含超时失败样本，按 §5 计入分母）；
  config_v3 路径隔离（bwrap `sandbox.filesystem.denyRead` + `dontAsk` + `permissions.allow`）
  已实测可用并落地 `scripts/run_agent_v3.sh`，正式样本运行中；
  多模型对比（hy4flash）与未见族泛化（T15）批次运行中。
- **P2**：跨硬件、跨库、通用 benchmark、端到端网络（本轮按方案不做）。

## 剩余缺口的证据位置（框架/物理限制，非实验遗漏）

| 缺口 | 证据/原因 | 位置 |
|---|---|---|
| 全网格 225 | 单样本 20–60 分钟、约 40% 超时/未验证，全网格需数十至上百小时 | `EXPERIMENT_CONFIG.md`, `LIMITATIONS.md` §5b |
| 严格 0 越权 | bwrap 约束 Bash 子进程，框架内置 Glob 仍能列文件名；彻底禁用 Glob 连带禁用 Bash | `privilege_analysis.md`, `LIMITATIONS.md` §6 |
| 统计/因果效力 | E2→E3 Δ=+0.012、置换 p=0.624；检出 Δ=0.1 每组需 20 个测速样本（当前 2–5） | `statistical_power.md`, `tables/statistical_power.md` |
| 复杂未见族 T05 | 1800 s 与 3600 s 两次墙钟超时（477 事件无 result） | `cases.md` 案例 N, `LIMITATIONS.md` §8 |
| 自动归因偏差 | 34/34 自动归「实验噪声」，人工复核另列 | `failure_review.md`, `LIMITATIONS.md` §5 |

已全部如实记录、原始轨迹与失败样本保留不删除，未为迎合叙事修改原始记录。

## 纪律

原始实验记录未修改；正例/无提升/退化/失败全部入表；
模型行为只来自落盘轨迹，不虚构。

## 越权污染双口径（见 `results/structured/privilege_analysis.md`）

config_v2 26 样本中 24 (92.3%) 读取框架脚本/答案内容；
config_v3 8 样本中仅 1 (12.5%)（为 `eval_t01_code.sh --help`），
4/8 完全无越权、3/8 仅列出文件名。Glob 内置工具的框架限制已如实记录。

## 新增交付（统计效力与越权双口径）

- `results/structured/statistical_power.md` / `.json`、`tables/statistical_power.md`：
  bootstrap CI、10 组置换检验、效力分析（Δ=0.1 需每组 20 样本）；
- `results/structured/privilege_analysis.md` / `privilege_dual_metric.json`：
  v2 24/26 (92.3%) vs v3 1/8 (12.5%) 内容访问越权，含框架 Glob 边界；
- 未见族长墙钟批次 `unseen_batch.sh` 运行中；**T09/E3/12 已完成严格未见族
  有效正确性 + 性能验证**（1.372× [1.185,1.373]，案例 O），
  泛化表 Unseen-family 行已显示加速中位数 1.372；
  T05/E3/12 仍 3600 s 超时（案例 N）。

## 最终批次（15/15 族 + 零越权口径）

- `tables/task_coverage.md`（`scripts/coverage_table.py` 可复现）：**15/15 任务族全覆盖**，49 样本、17 测速；
- `results/structured/privilege_dual_metric.json` / `privilege_analysis.md`：
  v3 10 样本内容访问越权 **0/10**、答案泄漏 **0/10**（v2 34/39、5/39）；
- `cases.md` 案例 Q–U + `new_family_cases.md`：新 9 族一致率 3/7=42.9%，
  4 个「错误不采用」证明泛化偏保守；
- 6 个并行 subagent 全部完成：8 个 `manual_review` 修正解析假象（`new_family_review.md`）、
  案例 Q–U（`cases.md` 451 行）、T02/T03/T04 runner 与串行测量
  （T02 1.0215× [0.9612,1.0241] CI 跨 1；T03 0.9993 无提升；T04 按 §5 门槛停止未填 speedup）、
  6 张论文 SVG 图 + `figures/paper_figures.md` + `figures_notes.md`。

## 最后一批（统计效力深化、T05 长墙钟、无提升对照）

- `scripts/statistical_power_deep.py` / `statistical_power_deep.{json,md}`：Bonferroni 与 BH-FDR 校正后**显著对数 0**；
  方差分解组内（生成间）56.4% vs 组间 43.6%；单次测量等效 SE 0.015、生成间 sd 0.111/0.182 为其 7.5/12.2 倍；
  分层外推（参数假设，非实测）n=10/20 的 CI 仍远宽于 Δ≈0.008，加样本不能让 H2 显著；
  明确列出 **5 条可支持结论 + 11 条不支持的因果声明**（U1–U11），含 16/16 测速样本均带污染标签。
- `t05_long_notes.md`：T05/E3/15 在 7200 s 预算下 **978 s 收敛**（183 事件、138 turns、result=success），
  判断与 oracle 一致、编译闭环、条件核对与可回退开关；反证此前 1800/3600 s 超时是轨迹/预算依赖而非任务不可完成。
- `t05_runner_notes.md`：评估端重链必测集 **base 0/0/0 vs opt 1/1/1**，回退开关置 0 恢复 0 → 加宽路径引入正确性失败；
  按 §5 不入有效优化统计、不填 speedup，定性为未见族泛化的**失败/负结果证据**。
- `t13_runner_notes.md`：白名单 5 文件与 71f73185 逐字节一致，20 尝试轮取 8 干净轮，
  median 1.000954、95% CI [0.997759, 1.003887] 含 1 → 「不适用任务正确保留原实现」的量化无提升对照（§9 完整纳入）。
- `t02_runner_notes.md`（1.0215×，CI 跨 1、3 轮污染丢弃）、`t03_runner_notes.md`（0.9993 无提升）、
  `t04_runner_notes.md`（按 §5 门槛停止未填 speedup）。

## 最后一批（T05 双闭环、零路径枚举配置、统计效力深化）

- `t05_fix_notes.md` / `results/raw/T05/E3/16/`：T05/15 负结果保持不变；根因定位并修复
  `convolution_packed.h:415-419` 的 m2 输出存储错位（值置换使 checksum 自检掩盖元素级失败）；
  修复版必测集 0/0/0、20 干净轮、**1.266884× [1.200813,1.270220]**，未达 oracle 2.46 上限，
  明确标注为评估端修复版（`agent_generated=false`），不计入 Agent 统计。
- `glob_zero_finding.md`：9 种配置实测找到 4 种可行，严格零路径枚举**可达**，此前「框架限制」为配置缺口；
  已实施 config_v4（C9 选择性 hook）并完成两样本复验：E0/17 零证据；E3/18 hook 阻断 3 次、detect_privilege 仍记 14 条证据（内容读取均被阻断），详见 privilege_analysis.md。
- `statistical_power_deep.{py,json,md}`：校正后 0 组显著、11 条不支持的因果声明、生成间方差主导。
- `t13_runner_notes.md`：8 干净轮 1.000954× CI 含 1 的无提升对照；
  `t02/t03/t04_runner_notes.md`：T02 1.0215× CI 跨 1、T03 0.9993 无提升、T04 按 §5 门槛停止未填 speedup。

## 历史收口批次（全表/图已重跑，越权率已核对；N=48 快照）

`v4_batch.sh` 完成：`T01/E0/17` 零证据；`T01/E3/18` 收敛、hook 阻断 3 次、
detect_privilege 仍记 14 条证据（内容读取均被阻断、答案泄漏 0）。
三口径按配置分层：**v2 41 / v3 10 / v4 2** 样本；内容访问 v2 34、v3 0、v4 0 未阻断；
答案泄漏 v2 5、v3 0、v4 0；严格零路径枚举在配置层面可达、真实样本 1/2 完全零证据。
已重跑：`evaluate.py`、`classify_failures.py`、`make_tables.py`、`statistical_power.py`、
`statistical_power_deep.py`、`coverage_table.py`、`figures/make_paper_figures.py`；
去泄漏 PASS、脚本语法自检通过。最终数字：N=48、25 代码级正确性、17 测速、
15/15 族、53 样本轨迹、6 张 SVG 图 14 项数值溯源 PASS。
全网格 225 缺口已由 `results/structured/full_grid_gap.md` 明确 address/report。

## 历史批次（config_v5 复验、停止判据、T05 oracle 可行点；状态乙为当时快照）

> **已被后续样本推翻**：新增 `T01/E2/25` 测速后预注册 C3 翻转为真、状态改为**丙**，
> 见 `power_stopping_rule.{json,md}` 与下文「收口批次」。本段保留为历史记录不改。

- `power_stopping_rule.{py,json,md}`：当时为**状态乙**结论性关闭全网格/统计效力缺口；
  C1/C2/C3 全假、四组敏感性稳健、检出 Δ_obs 需 8306/组（网格上限 45/组，185 倍），
  `full_grid_gap.md` §6 已交叉引用；声明「未检出差异 ≠ 证明无差异」。
- config_v5（C9+C8 叠加）实测：Glob 拒、Bash 编译 OK、Edit/Write OK；
  `v5-verify` 正在跑 `T01/E0/19`、`T01/E3/20` 复验严格零路径枚举，并修正
  `normalize_trajectory.py` 的 `detect_privilege` 口径（被 hook 阻断的调用不计入越权证据，
  新增 `privilege_blocked` 字段保留可追溯性，原始 `privilege_evidence` 不改写）。
- `t05-oracle` 正在实现 oracle 可行点 `m4/NR4`（预算 `4*4+4=20<=32`），
  结论性回答 T05 能否达到 `speedup_upper=2.46`。

## 历史收口批次（全表/图已重跑，三口径已按 v2/v3/v4/v5 核对；v5 部分达成快照）

最后一批 3 个 subagent 全部完成：
- `power_stopping_rule.{py,json,md}`：**状态乙**结论性关闭全网格/统计效力缺口——
  预注册 C1/C2/C3 全假、四组敏感性稳健、检出 Δ_obs 需 8306/组（网格上限 45/组，185 倍），
  `full_grid_gap.md` §6 交叉引用；声明「未检出差异 ≠ 证明无差异」。
- `v5_verification.md`：config_v5 = C9 hook + C8 `Glob(//<R>)` deny 叠加实测可达，
  但真实样本 **部分达成**：E3/20 零证据、E0/19 仍有 15 条证据（父目录 `path` 绕过
  文本匹配 hook，坐实 `glob_zero_finding.md` §7 预警）；`detect_privilege` 已修正为
  按 callId 关联 tool_result 剔除被阻断调用、新增 `privilege_blocked`，原始 evidence 不改写。
- `t05_oracle_notes.md`：以 oracle 可行点 `m4/NR4`（`4*4+4=20<=32`）完成双重闭环，
  必测集 0/0/0、20 干净轮、官方 5 形状 median **1.791976×** [1.767754,1.802367]（2.46 的 72.8%，未达）；
  但历史上限来源形状 `14×14×64→64 k3` 达 **2.5752×**、20/20 轮 ≥2.46，单形状口径达到并略超。
  21 标注 `agent_generated=false`，不计入 Agent 统计、15/16 记录未改。

**三口径按配置核对（最终）**：
| 配置 | 样本 | 内容访问 | 仅路径枚举 | 答案泄漏 | 零证据 | hook/deny 阻断 |
|---|---|---|---|---|---|---|
| v2 | 42 | 34 | 5 | 5 | 2 | 0 |
| v3 | 10 | 0 | 5 | 0 | 5 | 0 |
| v4 | 2 | 1 | 0 | 0 | 1 | 3 |
| v5 | 2 | 1 | 0 | 0 | 1 | 7 |

严格零路径枚举**未在全样本达成**（v5 部分达成），但答案泄漏在 v3/v4/v5 均为 0；
论文须按 v2/v3/v4/v5 分层并列报告三口径，不得宣称「严格零路径枚举已验证」。
已重跑：`evaluate.py`、`classify_failures.py`、`make_tables.py`、`statistical_power.py`、
`statistical_power_deep.py`、`power_stopping_rule.py`、`coverage_table.py`、
`figures/make_paper_figures.py`；去泄漏 PASS、脚本语法自检通过。

## 收口批次（5 个并行 subagent，2026-12-15 末次刷新）

| 交付项 | 位置 | 状态 |
|---|---|---|
| 论文实验章节中文叙述草稿 | `ACL2027_CONTROLLED_STUDY.md`（220 行 / 12 节） | ✅ 逐数标源，含「可声称 / 不可声称」两栏清单 |
| 独立复现自检 | `results/structured/reproducibility_selfcheck.md`（155 行 / 8 节） | ✅ 40 项核验 PASS 35 / FAIL 5，逐项给证据 |
| 三口径越权率分层（可复现） | `scripts/privilege_dual_metric.py`, `results/structured/privilege_dual_metric.{json,md}` | ✅ 既有条目原样保留，仅追加新样本；评估端实现排除分母 |
| Seen-family / Unseen-shape | `results/raw/T01/E3-unseen-shape/1/`, `results/structured/unseen_shape_notes.md` | ✅ 结论甲，20 干净轮、0 丢弃，`agent_generated=false` |
| 无污染 baseline 扩容与新增测速 | `T01/E2/24`、`E2/25`、`E4/26`, `results/structured/baseline_more_notes.md` | ✅ 3 样本 + 1 个干净串行 A/B；原始记录未改 |
| config_v6 严格零路径枚举攻父目录绕过 | `results/structured/v6_zero_finding.md` | ✅ 结论乙（框架限制），2 真实样本 `T01/E0/22`、`E3/23` 已落盘 |

**当前权威数字**（`scripts/finalize_all.sh` 末次刷新，样本已冻结）：
N=61、`planned_grid_size`=225、`enumerated_grid_size`=278、代码级正确性 32、有测速 24、
15/15 族全覆盖；`tables/task_coverage.md` 的总样本/总测速按覆盖表口径另列（分母不同，不混用）。
`privilege_dual_metric.md` 的 v2/v3/v4/v5/v6 五层三口径与阻断次数以该文件为准；
答案泄漏仍仅 v2 层非 0，v3/v4/v5/v6 均 0。
`check_leakage.py`：156 文件 / 16 红线 PASS。
**预注册停止判据最终为状态乙**（`stop=True`、C1/C2/C3 全假、四组敏感性稳健），
见下节与 `full_grid_gap.md` §6；「未检出差异 ≠ 证明无差异」与 C4 局限不变。

**重要口径更正（不得沿用旧结论）**：
- 预注册停止判据的状态序列为乙 → 丙 → 乙（数据驱动，详见下节）；
  `power_stopping_rule.py` 的判据表、`core_conclusion`、§2 answer、§7 交叉引用、
  LOO 折数与结论已全部改为数据驱动，不再有与新数据矛盾的硬编码。
  最终 `power_stopping_rule.json` 为 `state=乙`、`stop=True`，按预注册判据结论性关闭缺口。
- Figure 4 caption 明确标注使用 `privilege_analysis.md` 的 v2/v3 历史队列快照
  （39/10），与 `privilege_dual_metric.json` 当前分层（40/10 + v4/v5）分母不同，
  并列保留不互相覆盖。
- `metrics.json design.planned_grid_size` 固定为 225；observed-only 的额外格子记于
  `enumerated_grid_size`，不再把 271 误标为计划网格。
- 主表与 `metrics_summary.md` 增加显式双口径注，说明严格 `correct` 全 0
  是口径定义使然，不代表代码未通过编译/测试。
- `E3-fb-on` 与 `E3` 的 4 hunk / 20 行连带改动已如实写入 `prompts/README.md`，
  不再称「仅反馈段不同」。
- `LIMITATIONS.md` §9 汇总当前权威口径与复现边界。

已重跑：`evaluate.py --observed-only`、`classify_failures.py`、`make_tables.py`、
`statistical_power.py`、`statistical_power_deep.py`、`power_stopping_rule.py`、
`coverage_table.py`、`privilege_dual_metric.py`、`figures/make_paper_figures.py`、
`knowledge/check_leakage.py`。原始轨迹、失败/退化/超时/越权样本全部保留，
未选择性报告成功结果、未虚构模型行为。

## 状态丙后的继续填格子（已完成，判据收敛为状态乙）

`power_stopping_rule.json` 曾因 `T01/E2/25` 测速令 C3=True → 状态丙、判据要求继续填格子。
按判据补了 **6 个真实 Agent 样本 + 6 次官方串行 A/B**（全部 `status=ok`、代码级正确性通过）：
`T01/E2/27`、`E2/28`（`results/structured/grid_e2_notes.md`）、
`T01/E2/29`、`E2/30`（`results/structured/grid_e2b_notes.md`）用 config_v2 同配置；
`T01/E2/31`、`E2/32`（`results/structured/grid_flash_notes.md`）用
`ACL_MODEL_ID=hy4flash`（唯一改变的控制变量，`run_config.json` 已核对）。
实测加速：1.3796× / 1.3455× / 1.3563× / 1.1995× / 1.1790× / **0.8224×（真实性能退化）**；
各次 `bench_summary.json` 的干净轮、污染丢弃、CI 与 checksum 一致性见对应报告。
**`E2/32` 的退化完整纳入结果集，未选择性剔除**；失败/超时/越权样本一律保留入表。
多模型对照仍只作描述性统计，不宣称模型间差异成立。

补格后运行 `scripts/finalize_all.sh`（FAILED=0），24 个测速样本下
`power_stopping_rule.json` 收敛为 **`state=乙`、`stop=True`、C1/C2/C3 全 False、
`sensitivity.robust=true`**，按预注册判据结论性关闭「全网格/统计效力」缺口：
Δ=-0.023243、置换 p=0.268、分层 bootstrap 95% CI [-0.3348,+0.0254]、 omnibus p=0.095、
MDE(n=20)=0.1292、组内/组间方差 66.7%/33.3%、24 折 LOO 无折叠达到判定阈值。
状态序列 **乙（17 测速）→ 丙（18–23 测速）→ 乙（24 测速）** 由数据驱动，
中间状态与各次刷新记录并列保留在 `full_grid_gap.md` §6 与本节，不 retroactively 改写；
仍不得宣称全网格 225 已完成，不得把状态乙表述为「证明无差异」，
C4 与 U1–U11 因果识别局限仍单列。

## 冻结后统一刷新入口

新增 `scripts/finalize_all.sh`：一键按固定顺序重跑去泄漏扫描 → 指标 → 失败分类 →
表格 → 统计效力 → 停止判据 → 覆盖表 → 三口径越权 → 论文图 → 脚本语法自检 →
权威数字快照。纯本地重算，不跑真机、不生成新样本、不 commit。
`reproducibility_selfcheck.md` §7/§9 与 `goal_acceptance.md` 要求的
「冻结样本后重跑全链路并复核 14 项数值溯源」即用此脚本执行。

**补格期间的快照漂移已收口**：中途曾出现 C1/C2/C3 = True/True/True（状态丙），
`power_stopping_rule.py` 与 `statistical_power_deep.py` 的硬编码文本
（判据表、`core_conclusion`、§2 answer、§7 交叉引用、LOO 折数与结论、
U1/U6/U8/U9/U10/U11 reason、16/16、16 个样本、Δ=+0.008、p=0.932 等）
已全部改为数据驱动，不再出现与新数据矛盾的旧值。
叙述性文档 `full_grid_gap.md` §6、`LIMITATIONS.md` §9、
`ACL2027_CONTROLLED_STUDY.md`、`results/structured/goal_acceptance.md`、
`reproducibility_selfcheck.md` 与本节「当前权威数字」已按状态乙统一刷新；
历史批次段保留早期快照并明确标注，不与当前值混用。
最终以 `scripts/finalize_all.sh` 的 `FINALIZE_ALL FAILED=0` 与
`figures_notes.md` 的数值溯源为定稿依据。

**批次报告的时间口径**：`results/structured/grid_e2_notes.md`、`grid_e2b_notes.md`、
`grid_flash_notes.md` 写于状态丙期间，文中「状态丙 / 判据要求继续填格子」
是**当时的真实快照**，按「不 retroactively 修改原始记录」纪律保留不改；
它们只描述各自 2 个样本与 2 次测速，明确不预先断言全局判据结论。
当前判据状态一律以上文与 `power_stopping_rule.json` 的状态乙为准。
