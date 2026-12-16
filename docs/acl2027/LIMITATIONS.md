# 实验局限性说明

> 本文件随实验推进更新；当前为预先声明，实验完成后补入实际观测到的局限。

## 1. 历史实验的局限（已确认，来自资产审计）

- **子 agent 轨迹实际可追溯**（审计修订）：`.../subagents/*.jsonl` 有 34 个文件、28MB、
  6082 条记录，含 reasoning 1486、function_call 2116、turn-metrics 49 与 2029 条 `rawUsage`。
  因此历史轨迹可用于**失败分类、成本统计与案例证据**；但仍因缺少对照组，
  不能作为「模型理解/应用知识」的因果证据。详见 `01-audit-report.md` §2-B/§2-D。
- **知识由人工注入**：30/30 个历史 Agent prompt 含硬件事实、预算公式、已知坑、
  正确性/实测要求与编译开关；87% 含适用条件判据、67% 含交错布局方案。
  核心硬件知识（32 寄存器）甚至由人工通过 broadcast 纠正并下发。
  历史实验是「人工规格 + Agent 执行」，不是知识应用实验。
- **模型不统一**：历史主会话混用 `hy4-flash-ioa` 与 `hy4-ioa`。
- **测量污染**：9–11 agent 并发上板，已记录绝对值 2–3× 量化污染与一轮 728% 波动；
  历史加速比来自同源紧凑交替对比，绝对值不可跨轮比较。
- **无对照、无独立重复、无受控预算与工具权限隔离**。

## 2. 本轮实验设计上的局限

- **单一模型与框架**：主实验固定一种基础模型与同一 Agent 框架；结论不自动外推到其它模型（P1 多模型对比）。
- **单一硬件**：仅 K230/C908、RVV 1.0、VLEN=128、单核。不同 VLEN/发射宽度/宽 LMUL 拆分行为的
  核心（K1/X60、C906）未覆盖（P2）。
- **单一算子库**：15 个任务族全部来自 ncnn；跨算子库泛化未做（P2）。
- **oracle 是工程可达上界**：由「人工注入规格下的 agent 产出」经真机验证建立，
  并非理论最优或穷举最优；「有效优化成功率」等指标以此为参照系。
- **知识库人工编写**：K-plain/K-cond 由人依据硬件规范与开发集撰写，其条件条目的
  完整性、表述方式本身是方法变量；不同写法人可能产生不同效果，需在讨论中说明。
- **任务规模与网格完成度**：设计网格为 15 族 × 5 组 × ≥3 次重复 = **225 次受控生成**，
  本环境单次生成实测约 12 分钟以上（受 `--max-turns`、编译与测试轮次影响），
  完整网格需数十小时；本轮按 P0 优先级完成**代表性子集**，
  并在结果中明确报告「已完成样本数 / 设计网格数」与未覆盖格子，
  不得把子集结果表述为全网格结论。统计效力有限，置信区间需如实报告宽度。
- **真机串行测量的时间成本**：单核串行 + ≥5 轮 + 独立重复会显著限制重复次数，
  可能影响尾部指标（如退化比例）的估计精度。
- **性能反馈在主实验关闭**：为隔离额外工具能力；因此结论限于「无性能反馈的知识增强」，
  反馈作用由单独消融回答。
- **正确性容差**：浮点累加顺序随 NR 变化，checksum 采用 ncnn test 容差而非逐位相同；
  极少数变体（interp `HRESIZE_M4`）出现 1e-4 漂移并被默认关闭，需在结果中说明。

## 3. 归因纪律

失败分析必须区分四类原因，不得把所有失败归因于 LLM：
1. **模型决策错误**（需 reasoning + diff 证据）；
2. **编译器限制**（RVV sizeless 类型不可数组、`__riscv_vset`/`vget` 下标需常量、
   C908 上 `vsetvli zero, zero, ...` 非法指令、m4/m8 类型不匹配）；
3. **硬件瓶颈**（带宽受限、宽 `vfmacc_vf` 拆拍、无宽 ALU、widening 转换链锁 m2）；
4. **实验噪声**（并发污染、频率漂移、测量轮次不足）。

历史证据样本已结构化落盘于 `results/structured/historical_evidence.jsonl`
（341 条编译错误片段，带类别标签），可作为第 2 类的真实轨迹证据。

## 4. 报告纪律

- 不修改原始实验记录；
- 不选择性报告成功结果：正例、无提升、退化、编译失败、测试失败、越权、超时全部入表；
- 不虚构模型行为：所有推理片段须来自落盘轨迹；
- 只有通过正确性验证的代码才纳入有效性能优化统计，失败比例单独报告。

## 5c. 轨迹字段解析的双向不可靠（已观测）

`normalize_trajectory.py` 从 stream-json 事件推断 `compile_ok`/`test_ok` 与
`applicability_judgement`，本轮发现**双向都不完全可靠**：
- E3/T01：`compile_ok` 自动 False，但最终编译日志与结构化输出明确 6/6 通过 → 人工复核 True；
- T12/E3：`test_ok` 自动 True，但结构化输出明确写「正确性测试未执行」→ 人工复核 False；
- E2/T01：`applicability_judgement` 因全文「明确不采用的地方」被误判 reject → 改为取结构化节首句。
所有人工复核都以 `sample.json.manual_review`（含证据与 effect）落盘，
自动值保留在 `compile_ok_auto`/`test_ok_auto`，不静默改写。
论文中引用正确性/适用性指标须注明该复核过程。

## 5b. 主实验完成度（本轮实测）

设计网格 225；本轮完成 config_v2 的 T01 × E0/E2/E3 × repeat=2 共 3 个样本
（另有 config_v1 两个调试样本与 config_v2 扩展批次进行中）。
单样本实测 24–30 分钟，完整网格需数十小时，故按 P0 优先级完成代表性子集。
95% CI 是单次生成内部多轮测量的 bootstrap 区间，**不含生成间随机性**；
每组仅 1–2 次独立重复，仍不满足方案 §9 的「≥3 次独立重复」要求；E3 两次 1.607/1.181 已实证生成间随机性可主导结论。

## 5. 自动归因与人工复核的不一致（如实记录）

`classify_failures.py` 对 `E0/T01/r2` 给出的自动归因为「实验噪声」（1/1 失败样本，
9 类命中 8 次），而人工逐条核对 20 条 `privilege_evidence` 后的结论是
**模型决策/工具越界 + 框架无路径隔离**（见 `results/structured/cases.md` 案例 G）。
两者不一致，原因是自动分类为关键词驱动、保守且依赖证据片段中的提示词。
**本轮不修改自动分类结果**，而是并列报告：自动归因作为可复现的一级标注，
人工复核结论作为案例级证据；论文中若使用归因统计须注明该局限。

## 6. 路径隔离的最终边界

config_v3（`dontAsk` + bwrap `sandbox.filesystem.denyRead` + 细粒度 `permissions.allow`）
能阻止 Bash 读取 `docs/acl2027/scripts/`（实测 `BLOCKED`），并让编译/编辑工具可用；
4/7 个 v3 样本 `privilege_violation=False`。但框架内置 Glob 工具不受 bwrap 约束，
仍能列出该目录下的**文件名**（不读内容）；彻底禁用 Glob/Grep 会连带禁用 Bash。
因此 config_v2 的越权污染只能被显著降低、不能被严格归零；
论文中须把「越权率」按 v2/v3 分层报告，并把内置工具边界列为框架限制。

> **更新（config_v4）**：上段是 config_v3 时代的历史结论，保留不改。
> `glob_zero_finding.md` 证明「内置 Glob 边界」是**配置缺口**而非框架限制，已由 C9 选择性
> `PreToolUse` hook 修复并实施为 config_v4；`T01/E0/17` 真实样本 `privilege_violation=False`、
> 0 条证据；`T01/E3/18` 已收敛（250 turns），hook 阻断 3 次（Glob/Grep/Read），
> 但 `detect_privilege` 从 tool_calls 收集证据、不看 tool_result，故仍有 14 条 evidence（其中
> 内容读取均被阻断、未阻断内容读取 0），严格零路径枚举**在配置层面可达、2 个真实样本中 1 个完全零证据**，
> 不得宣称「全样本已验证」。详见 `privilege_analysis.md` 的 config_v4 更新段。

## 7. 统计与因果效力（已量化）

`results/structured/statistical_power.md` 给出 bootstrap CI、置换检验与效力分析：
核心 H2 的 E2→E3 差值 +0.012、置换检验 p=0.624（不显著）；
唯一边缘显著 E1→E3 (p=0.049) 在 10 组两两比较下不成立。
合并生成间 sd≈0.112，检出 Δ=0.1 每组需约 20 个测速样本，当前仅 2–5。
生成间方差远大于单次测量噪声，故瓶颈是独立生成次数而非测量轮次。
**不得把本轮结果表述为知识组织方式的因果收益**。

## 8. 未见算子族泛化的失败证据

`T05/E3/8`(1800 s) 与 `T05/E3/12`(3600 s, 477 事件) 均墙钟超时；
`T09/E3/8`、`T12/E2/2` 亦超时或未通过正确性。
唯一有效的未见族样本是 `T15/E3/5`（已最优族，正确判「不采用优化」）。
**更正**：`T09/E3/12` 已完成严格未见族泛化的有效正确性 + 性能验证
（编译 6/6、K230 test 退出码 0、串行 A/B 1.372× [1.185,1.373]，
见案例 O）；但需适配族中更复杂的 `T05` 仍 3600 s 超时（案例 N），
且未见族样本仅 7 个，**泛化结论仍受样本量限制**。

## 9. 收口阶段新增的口径、效力与复现边界（2026-12-15）

以上 §1–§8 保留为各阶段的历史快照，不因后续样本落盘而改写；本节给出**当前权威口径**，
与历史数字并列保留、不互相覆盖。

- **预注册停止判据的最终状态为「乙」（已结论性关闭，数据驱动收敛）**：
  状态序列完整保留 —— 17 个测速样本时为乙；`T01/E2/25`（1.431684×）落盘后
  C3 翻转为真、改为丙，判据要求继续填格子；随后按判据补
  `T01/E2/27`–`32` 共 6 个真实 Agent 样本与 6 次官方串行 A/B
  （含 `E2/32` 0.8224× 的真实退化，完整纳入结果集），
  在 24 个测速样本下 C1/C2/C3 全假、`stop=True`、**状态乙**，
  四组敏感性整体稳健（`sensitivity.robust=true`），
  按预注册判据结论性关闭「全网格/统计效力」缺口。
  当前权威值：Δ=-0.023243、置换 p=0.268、分层 bootstrap CI [-0.3348,+0.0254]
  宽 0.3602、omnibus p=0.095、MDE(n=20)=0.1292、组内方差 66.7%
  （`power_stopping_rule.json` 的 `numeric_reconciliation.authoritative`）。
  **仍不得宣称全网格 225 已完成，也不得把状态乙表述为「证明无差异」**；
  「未检出差异 ≠ 证明无差异」不变，关闭条件于【参数外推假设】，
  C4 与 U1–U11 因果识别局限仍单列。详见 `full_grid_gap.md` §6、
  `power_stopping_rule.md` §1/§6/§7 与 `DELIVERY_STATUS.md` 历史/收口批次段。
- **三口径越权率按配置分层**：`scripts/privilege_dual_metric.py` 与
  `results/structured/privilege_dual_metric.md` 给出 v2/v3/v4/v5/v6 的内容访问、
  仅路径枚举、答案泄漏、零证据与 hook/deny 阻断次数；`agent_generated=false` 的
  评估端实现明确排除在越权率分母之外。Figure 4 使用 `privilege_analysis.md` 的
  v2/v3 历史队列快照（39/10），与当前分层分母不同，属快照漂移而非绘图错误。
  **严格零路径枚举缺口已结论性关闭（结论乙，`v6_zero_finding.md`）**：
  config_v6 用规范化 `PreToolUse` hook + `PostToolUse.updatedToolOutput`
  结果级过滤堵住了 v5 的父目录 `path` 绕过（E3/23 中 7 次阻断、6 次结果替换），
  `T01/E0/22` 三口径全 0；但 `permissions.allow` 的 `Bash(bash:*)` 前缀放行
  整个 bash 命令族，`PostToolUse` matcher 不含 Bash，`syncSandboxDenyRules`
  也不把 `denyRead` 同步给 Bash，故 `bash -c`/`bash -lc` 仍能列举/读取框架内容
  （再加 deny 且扩 matcher 的实测反例仍被 `bash -lc` 绕过）。这是**框架侧限制**
  而非配置疏漏，需框架对 Bash 命令/结果做路径级 deny 或 OS 级隔离；
  论文须按 v2/v3/v4/v5/v6 分层并列报告，**不得宣称严格零路径枚举已验证**。
- **轨迹归一化口径**：stream-json 的 `_requestId` 是会话级常量，归一化把整个会话
  聚合成 1 条 turn 记录；`sample.json.turns`（记录条数）与 `num_turns`/
  `iterations`（CLI 的 `result.num_turns`）是不同口径，不得混读。
  评估端只用轨迹存在性作分母过滤。见 `scripts/normalize_trajectory.py` 文档串。
- **网格分母**：`metrics.json design.planned_grid_size` 现固定为 15×5×3=225；
  observed-only 另枚举计划外落盘格子，记于 `enumerated_grid_size`，两者不混用。
- **反馈消融 prompt 口径**：`E3-fb-on.md` 与 `E3.md` 唯一改变的**控制变量**是
  真机性能反馈开关，但按文件逐行口径有 4 个 hunk / 20 行变化（§2/§3/§4/§5/§8），
  剥离组段后的骨架 sha 亦不同；论文不得写成「仅反馈段不同」或「骨架逐行一致」。
  见 `prompts/README.md`「反馈消融组」。
- **去泄漏扫描**：`knowledge/check_leakage.py` 现覆盖 16 条红线（新增 oracle 键名
  `speedup_upper`/`feasible_budget_points`/`regression_points`/`budget_points`）
  并把 `prompts/` 纳入默认扫描根；`prompts/README.md` 的说明性红线清单不进入
  Agent 输入，显式排除并注明原因。
- **Seen-family / Unseen-shape**：`results/structured/unseen_shape_notes.md` 与
  `results/raw/T01/E3-unseen-shape/1/` 给出评估端新形状串行 A/B
  （1.1933× [1.1884,1.2013]，20 干净轮、0 丢弃）；`agent_generated=false`，
  单一族单一优化样本的描述性结果，**不作因果归因、不宣称泛化成立**。
- **独立复现自检**：`results/structured/reproducibility_selfcheck.md`（40 项核验）
  逐项列出 PASS/FAIL 与证据；定稿前须冻结样本后重跑全链路并复核 14 项数值溯源。
