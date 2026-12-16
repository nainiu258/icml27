# ACL-2027 受控实验：论文实验章节中文叙述草稿

> 性质：本文是把 `docs/acl2027/` 下**已完成的受控实验**整理成可改写为论文实验章节的中文叙述草稿，供 team-lead 审阅；不是新实验、不含新样本、不含新测量、不改任何原始记录。
> 唯一数据来源（只读）：`results/structured/metrics.json`、`metrics_summary.md`、`failures.json`、`statistical_power.json`、`statistical_power_deep.json`、`power_stopping_rule.json`、`privilege_dual_metric.json`、`privilege_dual_metric.md`、`privilege_analysis.md`、`v5_verification.md`、`v6_zero_finding.md`、`glob_zero_finding.md`、`full_grid_gap.md`（含 §6 停止判据状态）、`unseen_shape_notes.md`、`grid_e2_notes.md`、`grid_e2b_notes.md`、`cases.md`、`new_family_cases.md`、`failure_review.md`、`trajectory_comparison.md`、`t05_oracle_notes.md`、`t05_fix_notes.md`、`reproducibility_selfcheck.md`；`tables/main.md`、`ablation.md`、`generalization.md`、`multi_model.md`、`failures.md`、`task_coverage.md`、`statistical_power.md`；`figures/paper_figures.md`、`results/structured/figures_notes.md`；`02-experiment-plan.md`、`SPEC.md`、`EXPERIMENT_CONFIG.md`、`LIMITATIONS.md`（含 §9 当前权威口径）、`DELIVERY_STATUS.md`（含「收口批次」「状态丙后的继续填格子」「冻结后统一刷新入口」）；`knowledge/SOURCES.md`、`prompts/README.md`。
> 引用约定：每个数字后括号标注来源文件；表格以表下「（数据来源：…）」标注整表数值。当前为 **2026-12-15 末次刷新，样本已冻结（除仍在写报告的执行员外不再新增样本）**（结构化 JSON / `tables/` / `figures/` 为末次刷新快照）；如再有新样本落盘须重跑 `scripts/finalize_all.sh` 并复核数值溯源（`results/structured/reproducibility_selfcheck.md` §7/§9；`DELIVERY_STATUS.md`「冻结后统一刷新入口」）。本文一律以被点名的来源文件数值为准，冲突点列入文末核对清单。网格分母：`metrics.json design.planned_grid_size` 现固定 15×5×3=225，observed-only 另枚举的计划外落盘格子记于 `enumerated_grid_size`=278，两者不得混用（`metrics.json` 的 `design`；`LIMITATIONS.md` §9；`DELIVERY_STATUS.md`）。
> 术语：`correct` = 严格口径（编译+测试+无越权/超时），`correct_code` = 代码级口径（只看编译+测试），`privilege_contaminated` = 污染标签，三者不可混读（`metrics_summary.md`、`EXPERIMENT_CONFIG.md`「评价口径修订」、`statistical_power_deep.json` 的 `causal_scope.dual_metric`）。

## 1. 研究问题与贡献定位

研究问题：大语言模型如何**理解、选择并应用具有适用条件的自然语言硬件知识**，并在复杂硬件约束下生成正确且高性能的代码（`02-experiment-plan.md` §0）。现有优化资产已证明方法本身有效（15 族、53 个加速点、190/190 正确性），但历史 prompt 把预算公式、布局方案、适用判据和已知坑全部人工注入（30/30 个历史 Agent prompt 含硬件事实、预算公式与验证要求，87% 含适用条件判据、67% 含交错布局方案），因此**没有任何证据表明模型具备知识选择与条件应用能力**（`02-experiment-plan.md` §0；`LIMITATIONS.md` §1；`cases.md` 案例 C 给出「读到内部 §9.8『不适用』结论」的答案泄漏证据）。

本轮贡献定位为**受控实验与诚实的负结果体系**，而非新的优化方法：构造去泄漏的统一任务集与知识库、固定全部控制变量、以 oracle 评估端独立持有标签、用双口径评价与串行真机协议给出完整结果集（正例、无提升、退化、编译失败、测试失败、越权、超时全部入表），并用统计效力分析与预注册停止判据界定结论边界；当前停止判据为**状态乙（`stop=True`，C1/C2/C3 全假，四组敏感性稳健），按预注册判据结论性关闭「全网格/统计效力」缺口，同时保留「未检出差异 ≠ 证明无差异」与 C4 因果识别局限**（`02-experiment-plan.md` §5/§6/§10；`power_stopping_rule.json` 的 `stopping_rule.state`/`decision`/`honest_caveat`；`LIMITATIONS.md` §9）。历史 ncnn 优化 campaign 只作为 oracle 与案例素材，不作为「模型理解知识」的证据（`02-experiment-plan.md` §10；`LIMITATIONS.md` §1；`trajectory_comparison.md` §5）。

待检验假设：H1 原始硬件文档（E1）相比 vanilla（E0）不能显著提升适用性判断与有效优化成功率；H2 显式条件性知识（E3）相比内容相同但条件隐含的普通知识（E2）能提升不适用任务正确保留原实现比例、降低硬件约束违反率与性能退化比例；H3 收益主要来自减少错误应用而非正例峰值加速；H4 在 unseen-family 上 E3 优势保持（`02-experiment-plan.md` §0）。**本轮 H2 未获支持（Δ 小且置换检验不显著，不等于证明无差异）**，且 H3/H4 只有案例级方向性证据，见 §5、§8、§11（`tables/statistical_power.md` 核心结论；`power_stopping_rule.json` 的 `stopping_rule.honest_caveat`；`cases.md` 案例 M/O/P；`new_family_cases.md`）。

## 2. 实验设计

### 2.1 统一任务集与五类适用条件

15 个算子族，每族一个目录，含 `src/`（从 `git` HEAD `71f73185` 取出的原始源码，69 个任务源码逐字节校验）、`goal.md`、`scope.md`、`test.md`、`bench.md`；`oracle.json` 仅评估端可见（`02-experiment-plan.md` §1；`SPEC.md` 固定常量；`EXPERIMENT_CONFIG.md` 统一控制变量；`DELIVERY_STATUS.md` 交付表）。标签依据独立源码分析与已完成的真机验证，不使用被评估 Agent 自己的判断作为标准答案（`02-experiment-plan.md` §1）。

五类覆盖：直接适用 4 族（T01 InnerProduct、T02 Winograd、T03 Pooling、T04 InstanceNorm）、需适配 7 族（T05–T11，含 T11 部分适用）、不适用/退化 3 族（T12 Depthwise、T13 GEMM、T14 Crop）、已最优 1 族（T15），另有超预算点作为「错误应用致退化」负例标签分配给 T05/T11/T12/T13（`02-experiment-plan.md` §1 表及覆盖检查）。结构化评价中按六类统计：直接适用 45、需适配 9、混合（部分适用）1、不适用/错误应用退化 4、不适用/带宽受限 1、已最优 1（`tables/main.md`「按适用条件分层」；`metrics.json` 的 `stratification_by_category`）。

### 2.2 知识库与去泄漏

知识条目格式 `{id, text, source, task_leakage_check}`；K-doc 11 条（E1 用，原始硬件文档级，只出自 RISC-V "V" v1.0 公开表述、`riscv_vector.h` 公开签名、`/proc/cpuinfo` 与 `csrr vlenb` 实测记录，不含任何 ncnn 优化经验）、K-plain 13 条（E2 用，无条件经验陈述）、K-cond 13 条（E3 用，与 K-plain 同 id、基础事实逐字相同，仅追加优化目标/机制、适用条件、不适用条件、需检查的代码与硬件约束、需执行的验证操作）、K-adapt 只是 E4 的「先读上下文、逐条判适用、再写代码」流程段，不新增知识条目（`02-experiment-plan.md` §2；`knowledge/SOURCES.md` §1/§3；`EXPERIMENT_CONFIG.md` 统一控制变量；`DELIVERY_STATUS.md` 交付表 K-doc 11 / K-plain 13 / K-cond 13）。

去泄漏红线：K-plain/K-cond 的每条经验必须能追溯到开发集任务（T01–T04、T08 的公开硬件文档级描述）或独立硬件文档，**不得包含 T05–T15 的最优配置、开关默认值、实测加速数字、具体交错方案字符串或 oracle 内容**；预算式 `L*NR+R_op<=32` 属通用硬件约束允许出现，其具体取值组合不允许（`02-experiment-plan.md` §2；`knowledge/SOURCES.md` §4；`SPEC.md` 去泄漏红线）。机器自检 `knowledge/check_leakage.py` 现覆盖 16 条红线（新增 oracle 键名 `speedup_upper`/`feasible_budget_points`/`regression_points`/`budget_points` 的模式）并把 `prompts/` 纳入默认扫描根，当前 **156 文件 / 16 红线 PASS**（`LIMITATIONS.md` §9；`DELIVERY_STATUS.md`「收口批次」；`results/structured/reproducibility_selfcheck.md` §9）；人工核对 K-plain/K-cond 的 id 集合完全相同（k01–k13）、`source`/`task_leakage_check` 逐条相同（`knowledge/SOURCES.md` §5；`prompts/README.md` §4）。

### 2.3 E0–E4、反馈消融与 prompt 骨架

| 组 | 输入 | 知识组织 |
|---|---|---|
| E0 Vanilla | 任务集全套 | 无（不含任何硬件事实、预算规则、已知坑、布局方案、适用判据或验证清单） |
| E1 Documentation | E0 + K-doc | 原始硬件文档，不含优化经验 |
| E2 Optimization Knowledge | E0 + K-plain | 无条件式经验陈述 |
| E3 Conditional Knowledge | E0 + K-cond | 同 id / 同基础事实 + 显式条件·不适用·检查项·验证 |
| E4 Contextual Adaptation | E0 + K-cond + K-adapt | E3 知识集合 + 先筛选再生成 + 逐条筛选表 |

（数据来源：`02-experiment-plan.md` §3；`prompts/README.md` §2/§3）

`prompts/E0.md`–`E4.md` 由**同一套骨架 + 组特定段**构成：组间差异严格限于 `BEGIN_GROUP_SPECIFIC_SEGMENT`/`END_GROUP_SPECIFIC_SEGMENT` 之间，骨架（含 6 个占位符 `{TASK_ID}`/`{GOAL}`/`{SCOPE}`/`{TEST}`/`{BENCH}`/`{KNOWLEDGE}`、工具权限、预算、反馈设置、输出格式）在 5 个文件中逐行一致，`prompts/README.md` §4 的骨架 sha256 前缀 5 文件同为 `a3a0f4244343`（78 行），组特定段两两不同，红线与加速数字零命中，E0 硬件知识关键词 CLEAN（`prompts/README.md` §1/§3/§4；`DELIVERY_STATUS.md` 交付表）。独立复现自检按末次快照另记共享骨架 sha256 = `fa40a16fc38689cfb1e647f3e9b8090292fae475363bf0721286e272269ba66f`（79 行、5176 字节），与 README 的短前缀属不同快照的并列记录（`results/structured/reproducibility_selfcheck.md` §3；见文末核对清单）。

真机反馈消融在主实验之外单独做：`E3-fb-on` 的知识段与 E3 完全相同，唯一改变的**控制变量**是真机性能反馈开关，`E3-fb-off` 复用主实验 E3 同配置样本，不与 E0–E4 主结论混算；但按文件逐行口径，`E3-fb-on.md` 与 `E3.md` 有 **4 个 hunk / 20 行变化**（9 删 11 增，涉及 §2 `{BENCH}` 描述、§3 禁止项、§4 预算行、§5 反馈段、§8 组标识与填充规则说明），剥离组段后的骨架 sha 亦与主实验不同（`0c733736…` vs `fa40a16f…`）。这些是开启反馈的连带表述、**不是额外的实验变量**，但论文**不得写成「仅反馈段不同」或「骨架逐行一致」**（`prompts/README.md`「反馈消融组」；`LIMITATIONS.md` §9；`results/structured/reproducibility_selfcheck.md` §3；`tables/ablation.md`；`02-experiment-plan.md` §3）。

### 2.4 固定控制变量与评估端独立性

单一固定模型（由 `ACL_MODEL_ID` 显式固定，默认 `hy4-ioa`，每次 `sample.json` 记录实际值）、CodeBuddy Code CLI headless (`-p --output-format stream-json`) 单一框架、`--tools` 白名单 + `--disallowedTools`、`--setting-sources` 排除 user/project 设置；原始代码版本 `71f73185`；GCC 15.1.0、`-march=rv64gcv -mabi=lp64d -static`；目标硬件 K230/C908、RVV 1.0、32 个向量寄存器、VLEN=128、packn=4、绑 CPU0 单核；`ACL_MAX_TOKENS` 统一 20,000,000、`ACL_MAX_ITERATIONS`/`--max-turns` 统一、最大编译/测试/真机测量次数统一硬拦截；主实验各组统一**关闭真机性能反馈**（`ACL_MAX_BENCH=0`，只给正确性反馈）；每任务 × 每组 ≥3 次独立重复并落盘轨迹（`EXPERIMENT_CONFIG.md`；`SPEC.md` 固定常量；`prompts/README.md` §3；`02-experiment-plan.md` §3）。补格子批次中 `T01/E2/31`、`32` 用 `ACL_MODEL_ID=hy4flash`，是唯一改变的控制变量、只作描述性对比（`DELIVERY_STATUS.md`「状态丙后的继续填格子」；`tables/multi_model.md`）。

oracle（适用性标签、可行预算点、实测加速上限、失败候选）由评估端独立持有，`label_source` 为 `results/oracle.json`，未进入任何 Agent 输入；性能测量由评估端按 `bench.md` 离线串行执行、结果不回传（`metrics.json` 的 `_meta.label_source`；`02-experiment-plan.md` §1/§3；`prompts/README.md` §3；`figures_notes.md` §4 Figure 5）。oracle 是「人工注入规格下的 agent 产出」经真机验证建立的**工程可达上界**而非理论最优（`02-experiment-plan.md` §10；`LIMITATIONS.md` §2）。

## 3. 评价指标与双口径（分母与失败处理）

设 `N = 任务数 × 组数 × 重复次数`；本轮为 observed-only 诊断模式，实际分母 **N = 61**（`metrics_summary.md`；`metrics.json` 的 `design.N=61`、`observed_only=true`、`planned_grid_size=225`、`enumerated_grid_size=278`；`tables/main.md` 表头；`figures_notes.md` §4 Figure 2）。编译失败/超时/越权一律计入分母不剔除；只有通过正确性验证的代码才纳入有效性能优化统计，被排除的失败比例单独报告（`02-experiment-plan.md` §5；`metrics_summary.md`；`tables/main.md`）。

**双口径必须并列**：`compile_ok`/`test_ok`（以及由二者组成的 `correct_code`）是代码级事实；`first_generation_correct`/`final_generation_correct` 是严格 `correct` 口径，越权污染、超时、硬失败一律记为不正确；优化有效性一律用代码级 `correct_code = compile_ok & test_ok`，越权以 `privilege_contaminated` 单独标注，二者分母不可混读（`metrics_summary.md`；`tables/main.md` 表头注；`EXPERIMENT_CONFIG.md`「评价口径修订」；`statistical_power_deep.json` 的 `causal_scope.dual_metric`）。修订理由：越权是 Agent 行为污染，不改变代码本身是否通过正确性验证；但不得用宽松口径掩盖污染（`EXPERIMENT_CONFIG.md`）。

四类指标与分母（`02-experiment-plan.md` §5；`metrics_summary.md`；`metrics.json`）：
- 功能正确性（分母 N=61）：编译成功率、测试通过率、首次生成正确率、最终生成正确率；
- 优化有效性（分母 = 通过正确性验证者 32，占 N 的 0.525；被排除失败比例 0.475）：有效优化成功率（≥1.05×）、加速比分布（中位数/IQR/min/max，含 ≤1.0 退化）、性能退化比例（<0.95×）、无效修改比例（0.95×~1.05× 或改动未改变生成代码）、不适用任务保留原实现比例（分母为标签「不适用/已最优」的样本数 6）、测量结果缺失（计入分母、单独报告，0/32）；
- 知识应用能力：适用性判断准确率（分母为 E4 显式输出的「采用/不采用」判断数 3）、硬件约束违反率（分母 N=61）、错误优化策略选择比例（分母 N=61）、数据布局适配成功率（分母为「需适配」样本数 9）、错误应用后修正成功率（分母 61）；
- Agent 效率：prompt/completion tokens（按 `providerData.rawUsage` 逐次落盘）、工具调用（按工具名分类）、编译/测试/真机测量次数、迭代次数、墙钟（`02-experiment-plan.md` §5；`metrics.json` 的 `agent_efficiency.note`）。

正确性/适用性指标含人工复核：`normalize_trajectory.py` 对 `compile_ok`/`test_ok`/`applicability_judgement` 的自动解析**双向不可靠**，复核以 `sample.json.manual_review` 落盘、自动值保留在 `compile_ok_auto`/`test_ok_auto`，论文引用须注明该复核过程（`LIMITATIONS.md` §5c；`EXPERIMENT_CONFIG.md`「适用性判定修正」；`cases.md` 案例 I/Q/U）。此外归一化把整个会话聚合成 1 条 turn 记录，`sample.json.turns`（记录条数）与 `num_turns`/`iterations`（CLI 的 `result.num_turns`）是**不同口径、不得混读**（`LIMITATIONS.md` §9；`results/structured/reproducibility_selfcheck.md` §5/§9）。

## 4. 主结果

五组主实验对比（`tables/main.md`，由 `scripts/make_tables.py` 从 `metrics.json` 生成；设计网格 15×5×3=225、observed-only 分母 N=61，编译失败/超时/越权计入分母不剔除）：

| 组 | 编译成功率 | 测试通过率 | 首次/最终生成正确率（严格） | 有效优化成功率 | 加速中位数 (IQR) | 性能退化比例 | 不适用保留原实现 | 适用性判断准确率 | 硬件约束违反率 | Token 中位数 | 工具调用中位数 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | 0.182 | 0.182 | 0.000 / 0.000 | 0.500 | 0.988 (0.197) | 0.500 | 0.500 | 0.750 | 1.000 | 1831432 | 33.0 |
| E1 | 0.667 | 0.667 | 0.000 / 0.000 | 0.000 | 0.821 (0.044) | 1.000 | 0.500 | 1.000 | 1.000 | 3304031 | 47.0 |
| E2 | 0.833 | 0.750 | 0.000 / 0.000 | 0.889 | 1.199 (0.180) | 0.111 | 0.500 | 1.000 | 1.000 | 5030578.5 | 71.0 |
| E3 | 0.677 | 0.548 | 0.000 / 0.000 | 0.353 | 1.176 (0.170) | 0.000 | 0.500 | 0.731 | 1.000 | 4649696 | 57.0 |
| E4 | 0.500 | 0.500 | 0.000 / 0.000 | 1.000 | 1.171 (0.004) | 0.000 | 0.500 | 0.667 | 1.000 | 6797492 | 71.5 |

（数据来源：`tables/main.md` 主表与加速比 IQR 行；各组 N 为 E0=11、E1=3、E2=12、E3=31、E4=4，见 `metrics_summary.md` 各组对比、`metrics.json` 的 `functional_correctness.by_group` 与 `figures_notes.md` §4 Figure 2 caption）

**严格口径全为 0**：`first_generation_correct` 0/61、`final_generation_correct` 0/61（0.000），五组 `最终生成正确率` 全为 0.000；代码级 `compile_ok` 37/61（0.607）、`test_ok` 32/61（0.525），即 `correct_code` 分母 32（0.525）、被排除失败比例 0.475（`metrics_summary.md`；`metrics.json`；`tables/main.md` 表头注）。这一全 0 是严格口径定义使然（越权污染/超时/硬失败记为不正确），**不代表代码未通过编译或测试**；优化有效性统计用的是代码级 `correct_code`（`tables/main.md`；`EXPERIMENT_CONFIG.md`；`DELIVERY_STATUS.md`「收口批次」）。

完整结果集：失败构成 `ok` 46、`privilege_violation` 12、`wall_timeout` 3；61/61 样本被 `failures.json` 记为失败样本（其 `_meta.denominator_policy` 明确编译失败/超时/越权/测试失败/退化/无效修改/测速缺失全部纳入）；优化有效性层面有效优化成功率 0.531（17/32，≥1.05×）、加速中位数/IQR 1.176/0.220（min 0.777、max 1.607，含 ≤1.0 退化，n=24）、性能退化比例 0.125（4/32）、无效修改比例 0.188（6/32）、不适用任务保留原实现比例 0.500（3/6）、测量结果缺失 0/32（`metrics_summary.md`；`metrics.json` 的 `optimization_effectiveness`；`tables/main.md` 表下注「完整结果集入表」）。

知识应用与效率：E4 适用性判断准确率 0.667（2/3）、硬件约束违反率 1.000（61/61）、错误优化策略选择比例 0.049（3/61）、数据布局适配成功率 0.000（分母 9）、错误应用后修正成功率 0.000（分母 61）；prompt/completion tokens 中位数 4642323/50089，编译/测试/真机测量次数中位数 1/1/1，迭代次数 144、墙钟 838199 ms（`metrics_summary.md`；`metrics.json` 的 `knowledge_application`、`agent_efficiency`）。

按适用条件五类分层（分母即各类样本数；「有效优化成功率」在该表中为 `-`，不作推断）：

| 类别 | 样本数 | 编译成功率 | 最终正确率 | 保留原实现比例 |
|---|---|---|---|---|
| 直接适用 | 45 | 0.600 | 0.000 | 0.000 |
| 需适配 | 9 | 0.556 | 0.000 | 0.000 |
| 混合（部分适用） | 1 | 1.000 | 0.000 | 0.000 |
| 不适用/错误应用退化 | 4 | 0.750 | 0.000 | 0.250 |
| 不适用/带宽受限 | 1 | 1.000 | 0.000 | 1.000 |
| 已最优 | 1 | 0.000 | 0.000 | 1.000 |

（数据来源：`tables/main.md`「按适用条件分层」；`metrics.json` 的 `stratification_by_category`）

任务族覆盖：15/15 族全覆盖、总样本 67、总测速 29（覆盖表口径「存在 `bench_summary.json` 且 `speedup.median` 非空」），T01 占 46/67、有测速 23，其余族多为 1 个样本（`tables/task_coverage.md`；`figures_notes.md` §4 Figure 5 caption / `figures/paper_figures.md`）；该分母与统计效力所用的串行 A/B 测速样本（各组 n 之和 **24**，`statistical_power.json` 的 `groups`、`power_stopping_rule.json` 的 `numeric_reconciliation.authoritative.n_measured`；`full_grid_gap.md` §1）以及主实验 N=61 都不是同一分母，不得混用（`tables/task_coverage.md`；`figures_notes.md` §4 Figure 5 / §5；`DELIVERY_STATUS.md`「冻结后统一刷新入口」）。

## 5. 消融与泛化

**单因素消融（不与 E0–E4 主结论混算，口径同 §5/§3）**（`tables/ablation.md`）：

| 对照 | 最终正确率 | 有效优化成功率 | 性能退化比例 | 加速比中位数 |
|---|---|---|---|---|
| E0 → E1 | 0.000 → 0.000 | 0.500 → 0.000 (−0.500) | 0.500 → 1.000 (+0.500) | 0.988 → 0.821 (−0.167) |
| E2 → E3（检验 H2） | 0.000 → 0.000 | 0.889 → 0.353 (−0.536) | 0.111 → 0.000 (−0.111) | 1.199 → 1.176 (−0.023) |
| E3 → E4 | 0.000 → 0.000 | 0.353 → 1.000 (+0.647) | 0.000 → 0.000 | 1.176 → 1.171 (−0.005) |

（数据来源：`tables/ablation.md`；E2→E3 差值在统计效力口径下为 Δ=−0.023243、置换 p=0.268，见 `statistical_power.json` 与 `tables/statistical_power.md`）

E2→E3 是「内容相同、组织方式不同」的净效应，用于检验 H2；统计结论为**差值小且不显著、H2 未获支持**，上述表内差值只作描述性对照，不作因果归因，也不等于「证明无差异」（`tables/ablation.md` §「E2 vs E3」；`tables/statistical_power.md` 核心结论；`power_stopping_rule.json` 的 `stopping_rule.honest_caveat`；`statistical_power_deep.md` §1/§4 U1）。

**真机反馈开/关**：`E3-fb-on` 3 个样本加速 1.343、1.511、1.496，中位数 1.496；`E3-fb-off`（复用主实验 E3 同配置 5 个样本）1.084、1.176、1.183、1.192、1.607，中位数 1.183；净效应 +0.313（相对 +26.5%）。反馈开启样本轨迹显示真实使用 `time_us=` 并据退化回退（×16 1.576 → ×8 1.646）。局限：CI 为单次生成内部测量区间、不含生成间随机性；两配置除反馈开关外仍存在生成随机性，净效应为**描述性结论**，不作严格因果归因；且 `E3-fb-on` 与 `E3` 的 prompt 有 4 hunk / 20 行连带改动，不得称「仅反馈段不同」（`tables/ablation.md`；`cases.md` 案例 K/L；`figures_notes.md` §4 Figure 3；`prompts/README.md`「反馈消融组」）。

**泛化**：按算子族划分、不随机划分源文件，知识提取与方法设计仅用 Dev 与独立硬件文档，测试集实现/最优配置/性能结果未进入任何组输入（`tables/generalization.md`；`02-experiment-plan.md` §4）。

| 划分 | 样本数 | 编译成功率 | 最终正确率 | 有效优化成功率 | 性能退化比例 | 加速中位数 |
|---|---|---|---|---|---|---|
| Dev / Seen-family（T01–T04） | 45 | 0.600 | 0.000 | 0.640 | 0.160 | 1.176 |
| Unseen-family / Unseen-impl（T05–T15） | 16 | 0.625 | 0.000 | 0.143 | 0.000 | 1.187 |

（数据来源：`tables/generalization.md`）

按五类分层：直接适用 Dev 45 / Unseen 0，需适配 Dev 0 / Unseen 9，混合 0/1，不适用/错误应用退化 0/4，不适用/带宽受限 0/1，已最优 0/1；有效优化成功率（全样本）分别为 0.640、0.250、0.000、0.000、`-`、`-`（`tables/generalization.md`）。

**Seen-family / Unseen-shape（本轮已闭合，评估端测量）**：使用 `tasks/T01/bench.md` 中未出现的 3 个新形状 `1536 384;768 192;384 96`，严格串行 A/B 得加速中位数 1.1933×、IQR 0.0214、95% bootstrap CI [1.1884,1.2013]、20 干净轮 / 0 丢弃、`baseline_cv` 0.9234%；参照 `T01/E3/3` 原 3 形状 `1024 256;512 100;256 128` 为 1.1762×、IQR 0.0734、[1.1615,1.2089]、`baseline_cv` 0.8950%（`tables/generalization.md`「Seen-family / Unseen-shape」；`results/structured/unseen_shape_notes.md` §1/§5/§6；`results/raw/T01/E3-unseen-shape/1/bench_summary.json`）。该测量标注 **`agent_generated=false`**（无 `sample.json`、无 `trajectory.jsonl`，不计入 Agent 生成样本统计；20 轮 × 3 形状 × 3 对 × 2 kind 共 360 条 `@@SAMPLE`、`fatal=[]`、3 个形状 checksum 逐形状唯一），是**单一已见族、单一优化样本的描述性结果**：两组 CI 相互重叠、尝试轮数不同（10 对 20），不做差异显著性判断、**不作因果归因、不宣称泛化成立**，也不把该数字作为泛化性的统计证据（`tables/generalization.md` 表下注；`results/structured/unseen_shape_notes.md` §1/§4/§5；`LIMITATIONS.md` §9）。

未见族案例级证据：T09/E3/12 编译 6/6、K230 `test_interp` 退出码 0、串行 A/B 1.372× [1.185,1.373]，且明确「不采用」的 bilinear 路径 ≈1.000× 未劣化；T15/E3/5 正确判「不采用优化」并保留原始实现；T12/E3/12 在不适用族上 `adopt` 且 diff 非空，是 H3 的反例；T05/E3/8（1800 s）与 T05/E3/12（3600 s，477 事件）墙钟超时；T13 无提升对照 1.001×（`cases.md` 案例 M/N/O/P；`LIMITATIONS.md` §8；`full_grid_gap.md` §3；`DELIVERY_STATUS.md` 最后一批）。新 9 族 E3/repeat=13 批次的判断与 oracle 一致率 3/7 = 42.9%（7 个有 `applicability_judgement` 的样本中 3 个一致；2 个超时未完成样本不计入分母），4/7 不一致且**全部为「错误不采用」**，本批无「错误采用」；该批 9 个样本均无实测加速/退化数值，「正确采用/正确不采用」只指与 oracle 标签一致，**不能量化 H3/H4 的性能收益**（`new_family_cases.md`；`cases.md` 案例 Q–U 与「本批其余样本与口径小结」）。

**多模型（仅描述性）**：按 `sample.json.model` 分层，仅当同任务/同组/同配置下存在多个模型样本时差值才可解释为模型差异，否则只作描述性统计。hy4-ioa 56 样本、最终正确率 0.000、有效优化成功率 0.500、加速中位数 1.176、越权污染比例 0.821；hy4flash 5 样本、0.000 / 0.750 / 1.131 / 1.000（`tables/multi_model.md`；`metrics.json` 的 `by_model`）。

**补格子批次的收敛过程（数据驱动的判据状态变化）**：停止判据并非一开始就处于关闭状态。收口批次（N=55、18 个测速样本）为**状态丙**（C1/C2/C3 = False/False/True、`stop=False`、判据要求继续填格子）；`T01/E2/27` 落盘后测速 18→19、E2 3→4、Δ −0.0002→−0.1018，C1/C2/C3 一度变为 True/True/True（状态仍丙）；在 19–23 个测速样本的历史快照上 C1/C2/C3 曾为真，四组敏感性曾不稳健、18 折 LOO 曾出现 1 个折叠 `|Δ| ≥ 当时的 MDE(n=20)=0.1233`（`DELIVERY_STATUS.md`「收口批次」「状态丙后的继续填格子」「补格期间的快照漂移须并列保留」；`results/structured/grid_e2_notes.md` §5；`grid_e2b_notes.md` §7/§8；`results/structured/full_grid_gap.md` §6）。按状态丙判据继续填 6 个格子后，共 **6 个真实 Agent 样本 + 6 次官方串行 A/B**：`T01/E2/27` 1.3796×、`28` 1.3455×、`29` 1.3563×、`30` 1.1995×（hy4-ioa），`31` 1.1790×、`32` **0.8224×（真实性能退化，已完整纳入结果集，不得隐藏或剔除）**（hy4flash，唯一改变的控制变量为 `ACL_MODEL_ID`；`metrics.json` 的 `samples` 逐样本 `speedup`/`model`；`tables/failures.md`「重点案例」逐样本列出 1.380/1.345/1.356/1.199/1.179/0.822；`results/structured/grid_e2_notes.md`、`grid_e2b_notes.md`；`DELIVERY_STATUS.md`「状态丙后的继续填格子」；`full_grid_gap.md` §6）。在 **24 个测速样本**下 C1/C2/C3 全部为假、`stop=True`、四组敏感性全部稳健，判据重新收敛为**状态乙（结论性关闭）**（`power_stopping_rule.json` 的 `stopping_rule.criteria`/`stop`/`state`/`decision`/`state_argument`；`power_stopping_rule.md` §1/§6/§7）。这是**数据驱动的判据状态变化**：中间状态丙与各次刷新记录仍并列保留在 `DELIVERY_STATUS.md` 与 `full_grid_gap.md` §6，不得 retroactively 改写成「一开始就已关闭」，也不得删除历史快照；状态乙仍不表示全网格已完成或已证明无差异，C4 因果识别局限与 U1–U11 照旧保留（`power_stopping_rule.json` 的 `stopping_rule.honest_caveat`；`full_grid_gap.md` §6；`LIMITATIONS.md` §9）。

## 6. 失败轨迹分析

框架对每次生成落盘 `{turn, reasoning, tool_calls, tool_results, diff, compile_log, test_log, bench_log}`，按 9 类可多标签标注，每类给出真实轨迹证据片段；归因纪律要求区分**模型决策错误 / 编译器限制 / 硬件瓶颈 / 实验噪声**，不得把所有失败归因于 LLM（`02-experiment-plan.md` §7；`failures.json` 的 `_meta.attribution_discipline`；`LIMITATIONS.md` §3）。

9 类命中（分母 61，`total_failures=61`，可多标签）：硬件事实理解错误 61、寄存器资源约束判断错误 58、优化知识适用性判断错误 44、多个优化约束之间协调失败 9、代码上下文理解错误 61、数据布局改写错误 61、性能反馈理解错误 61、编译及工具使用错误 61、未能及时识别优化退化 60（`failures.json` 的 `counts`；`tables/failures.md`；`figures/failures_by_category.csv` 由同源数据生成）。这些命中来自**关键词驱动的保守标注**，是线索而非最终判定，需人工复核（`cases.md` §统计；`LIMITATIONS.md` §5；`new_family_cases.md` §口径与限度说明 3）。规范化轨迹产物还需披露：58 个 `trajectory.jsonl` 全部只有 1 行、`sample.json.turns` 全为 1，而 `num_turns`/`iterations` 为 41–312，46 个样本 `turns != num_turns`，与「每轮一条」文档声明不符；`turns` 与 `num_turns` 是不同口径，不得混读（`results/structured/reproducibility_selfcheck.md` §5；`LIMITATIONS.md` §9）。

**自动归因与人工复核必须并列**：自动四分归因给出「实验噪声」58、「编译器限制」3（`failures.json` 的 `attribution_counts`；`tables/failures.md`「归因四分」；`DELIVERY_STATUS.md` 剩余缺口记录早期 34/34 全部归「实验噪声」的快照）。人工复核 `failure_review.md` 对 5 个 config_v2 样本（自动归因 5/5 全为「实验噪声」、9 类命中 38 次）逐条核对 20/20/18/11/11 条越权证据后给出：模型决策错误/工具越界 5、编译器限制 0、硬件瓶颈 0、实验噪声/框架限制 3（墙钟超时、`T12/E3` 正确性 runner 不可用、1 个测量轮因 11.5% 波动被判污染丢弃），并指出 `prompts/*.md` 禁止访问 `docs/` 而 CLI `--tools` 只限制工具名、不提供路径沙箱，属**框架级隔离缺失**而非模型「不懂规则」；自动结果保留在 `failures.json` 不覆盖，两者并列报告，人工复核未做独立第二人复核（`failure_review.md`；`LIMITATIONS.md` §5；`cases.md` 案例 G/H）。

「已有相关知识却仍生成错误/低性能代码」的重点案例在 `tables/failures.md` 逐样本列出（如 `T01/E1/3` ok/0.865×、`T01/E2/2` privilege_violation/1.166×、`T01/E2/25` ok/1.432×、`T01/E2/27` ok/1.380×、`T01/E2/28` ok/1.345×、`T01/E2/29` ok/1.356×、`T01/E2/30` ok/1.199×、`T01/E2/31` ok/1.179×、**`T01/E2/32` ok/0.822×（真实退化，完整入表）**、`T01/E3/2` privilege_violation/1.607×、`T01/E3/8` wall_timeout、`T12/E2/2` privilege_violation 等，标签可多类）；`cases.md` 案例 A–E 分别给出编译器限制（RVV sizeless 类型不可数组、`__riscv_vset` 下标需常量）、代码上下文理解错误、答案泄漏、硬件瓶颈（dw2/gemm2 全回归，spill 244→946、`vsetvli` 1048→1553）、实验噪声（历史 9–11 agent 并发上板，2–3× 量化污染、一轮 728% 波动）的可追溯证据（`tables/failures.md`；`cases.md` 案例 A–E；`LIMITATIONS.md` §1/§3）。

**成功/失败轨迹对比的结构性条件结论（历史辅助证据，非本轮受控实验结果）**：`trajectory_comparison.md` 对 34 个完整子 agent 轨迹（28MB）中 8 条成功/失败轨迹比对，成功与失败在工具调用 124–189、推理条数 96–134、prompt tokens 13–25M、A/B 实测推理命中 32–55 上**没有系统差异**，失败轨迹同样完成「读源码→数 live-set→实现交错布局与编译开关→编译→跑 `test_*`→多形状 A/B→反汇编找 spill→回退默认值」；差异在结构条件：成功轨迹满足预算装得下、操作数连续可交错、issue-bound、布局共设计、实测选点五个条件（conv2 5.03×、el1 3.91×、interp2 1.42× 等），失败轨迹（dw2 0.32–0.85×、gemm2 0.37–0.99×）在名义预算内因实际 live-set 更大、宽 `vfmacc_vf` 拆拍与 spill 往返、padding 导致 FMA beat 上升而回归，并主动识别回退。结论是「成败由结构条件而非投入量/知识注入量决定」，且历史 prompt 100% 注入预算公式与适用判据、gemm2 直接读到内部「不适用」结论，因此这些轨迹**不能证明模型从自然语言知识中独立判断适用性**，只证明「给定规格后能正确执行并验证」（`trajectory_comparison.md` §1–§5；`cases.md` 案例 C/D；`02-experiment-plan.md` §10）。

## 7. 测量协议与噪声控制

协议（`02-experiment-plan.md` §6；`EXPERIMENT_CONFIG.md`「真机测量协议」）：真机性能测量**串行**执行，全局文件锁 `~/k230test/.bench.lock`，同一时刻仅一个测量进程；固定编译器与选项、固定输入形状与固定种子数据、统一预热；交替执行 baseline 与 optimized（base→opt→base→opt…），≥5 轮；报告中位数、IQR、波动系数与 bootstrap 95% CI；同轮内 base 波动 >10% 判污染、丢弃该轮并重测、记录丢弃原因；保留逐轮/逐形状/逐组/逐重复完整原始日志；Agent 生成实验独立重复 ≥3 次；**完整结果集入表**（正例、无提升、退化、编译失败、测试失败、越权、超时全部统计）。绑核为 `sched_setaffinity` / `taskset -c 0` 绑 CPU0（`SPEC.md` 固定常量；`t05_fix_notes.md` §4/§6；`t05_oracle_notes.md` §3/§4）。

实测执行例：首个完整受控样本 `E2/T01/r2` 为 10 尝试轮、9 干净轮、1 轮因 `256_128` baseline 波动 11.5% > 10% 判污染丢弃，speedup 中位数 1.166×、IQR 0.231、95% bootstrap CI [1.040, 1.239]，24 组固定种子 checksum 逐项一致（`cases.md` 案例 H）。T05 评估端修复版与 oracle 可行点实现版各为 20 尝试轮 / 20 干净轮、`discarded_rounds=[]`、`fatal=[]`、`ITERS=100 WARMUP=5 seed=20270101`、5 形状 × 3 对交替、600 条 `@@SAMPLE` 全部 `rc=0`、5 个形状 base/opt checksum 各只有 1 个不同值，`baseline_cv` 0.648428 / 0.648691（跨形状 base 耗时总体 CV，含形状异质性），并明确该双峰分布是形状混合的可核事实、不是测量污染（`t05_fix_notes.md` §5/§6；`t05_oracle_notes.md` §3/§4/§5）。无提升/无收益对照：T02 1.0215× CI 跨 1（3 轮污染丢弃）、T03 0.9993、T04 按 §5 门槛停止未填 speedup、T13 20 尝试轮取 8 干净轮 median 1.000954×、95% CI [0.997759, 1.003887] 含 1（`DELIVERY_STATUS.md`「最后一批」/「最终收口」；`full_grid_gap.md` §3）。新增评估端未见形状测量为单一 flock 会话、20 尝试轮 / 20 干净轮 / 0 丢弃、`ITERS=100 WARMUP=5 seed=20270101`、3 形状 × 3 对交替、360 条 `@@SAMPLE` 无 `time_us=NA` 与非零 `rc`、墙钟 25.2 s（`results/structured/unseen_shape_notes.md` §4/§7；`results/raw/T01/E3-unseen-shape/1/bench_summary.json`）。

噪声量级：24/24 个测速样本匹配到 `bench_summary.json` 的 `ci95_bootstrap`，CI 全宽中位数 0.0612、均值 0.0867、范围 [0.0017, 0.2627]；按等效测量标准误 ≈ 全宽/(2×1.96) 折算得 0.0156，合并生成间 sd 0.146（ANOVA 口径 0.188）为其 9.3 / 12.0 倍（方差约 87 / 144 倍），即真机测量噪声已受协议控制、瓶颈在独立生成次数（`statistical_power_deep.json` 的 `internal_measurement_precision`；`statistical_power_deep.md` §2.3；`power_stopping_rule.json` 的 `numeric_reconciliation.authoritative.internal_implied_se=0.015621184136777228`）。并发 agent 已实测造成污染（runner-t02 丢弃 3 轮、runner-t13 首次仅 4 干净轮、`baseline_cv` 高达 0.57–0.65），不能靠无限并行压缩墙钟而不牺牲数据质量（`full_grid_gap.md` §2）。单次生成内部的 bootstrap CI **不含生成间随机性**，组间差异须以置换检验为准（`figures_notes.md` §4 Figure 1；`LIMITATIONS.md` §5b；`tables/statistical_power.md`）。

## 8. 统计效力与停止判据

参数：seed=20270101、bootstrap=10000、置换检验=20000、α=0.05，仅纳入通过正确性验证且有串行 A/B 测速的样本（`tables/statistical_power.md`；`statistical_power.json`；`statistical_power_deep.md` §0）。三组陈述严格区分：【实测】逐样本 `speedup` 及其描述量；【bootstrap/置换统计量】固定 seed 下重采样/置换得到的 CI/p/q；【参数外推假设】假定现有经验分布（或正态近似）即总体后的样本量外推与解析效力公式，**不是新实验数据**（`statistical_power_deep.md` §0；`power_stopping_rule.md` §0/§3）。权威数值核对表见 `power_stopping_rule.md` §0 与 `power_stopping_rule.json` 的 `numeric_reconciliation.authoritative`（24 / 9 / 9、Δ=−0.023243、p=0.268、CI [-0.3348,+0.0254] 宽 0.3602、sd 0.1459 / 0.1877、组内/组间 66.7%/33.3%、单次测量等效 SE 0.0156、omnibus 0.095、最小 Bonferroni 0.383、MDE(n=20)=0.1292 / 解析 CI 半宽(n=20) 0.0904）。

多重比较：对 10 组两两置换检验 p 值做 Bonferroni（单次阈值 α/m = 0.0050）与 BH-FDR 校正，未校正显著 1 组（E1→E2 原始 p=0.038）、Bonferroni 后 0 组、BH 后 0 组；该唯一边缘显著项校正后为 0.383 / q=0.383，被两种校正同时否决；置换 omnibus p=0.095（`statistical_power_deep.md` §1/§2.1；`statistical_power_deep.json` 的 `multiple_comparison_correction`；`power_stopping_rule.json` 的 `stopping_rule.criteria` C3）。10 组两两 Δ 与置换 p 见 `tables/statistical_power.md`（E2→E3 −0.023 / p=0.268）；合并生成间 sd = 0.146，检出 Δ=0.1/0.2/0.3 每组需 34/9/4 个测速样本（`tables/statistical_power.md`；`statistical_power.json` 的 `n_per_group_for_delta_*`）。

方差分解：组间平方和 0.3338（df=4，占 33.3%）、组内（生成间）0.6692（df=19，占 66.7%），F=2.369、参数 F 检验 p=0.089（仅参考）、置换 omnibus p=0.095、η²(组间)=0.333、ICC≈0.246；合并组内 sd 0.188（ANOVA 口径）vs 既有口径 0.146（两者按 df 加权 / 按组等权，口径不同并列报告）。核心假设 H2 的 Δ(E2→E3)=−0.023243 仅为组内 sd 的 −0.124 倍（`statistical_power_deep.md` §2.1/§2.2；`statistical_power_deep.json` 的 `variance_decomposition`；`power_stopping_rule.json` 的 `numeric_reconciliation.authoritative`）。该分解只能说明「离散主要发生在组内」，**不能**据此把组内方差因果归因于 LLM 生成随机性（组内同时混合任务族、形状、模型与重复编号）（`statistical_power_deep.md` §2.2/§4 U4）。

MDE 与效力：`Δ_obs=−0.023243`【实测】、E2/E3 测速 9/9，`MDE(n=20/组)=0.1292`、`MDE(27/组，扣超时)=0.1112`、`MDE(45/组，理想)=0.0861`、`MDE(按实测比例 18/组)=0.1362`【参数外推假设】，|Δ| 仅为 MDE(n=20) 的 18.0%、理想网格的 27.0%，为单次生成内部等效测量 SE 0.0156 的 148.8%、1.05× 有效优化判据（δ=0.05）的 46.5%；当前分层 bootstrap 95% CI [-0.3348, +0.0254]（宽 0.3602）；检出 Δ_obs 需 618 个/组（α=.05, power=.8, sd=0.1459）或 303 个/组（CI 排除 0），按 ANOVA 口径 sd=0.1877 需 1023 个/组，而 225 网格每组上限 45（扣约 40% 超时约 27、按 24/61 实测比例约 18），相差约 14 倍（`power_stopping_rule.md` §0/§2/§3/§7；`power_stopping_rule.json` 的 `criterion_a_delta_vs_mde`、`criterion_b_required_n`；`statistical_power_deep.md` §3）。

**预注册决策规则与当前判定**：若 C1（检出下限）/C2（CI 跨零）/C3（多重比较与 omnibus）全部为假，则停止填格子并结论性关闭「全网格/统计效力」缺口；C4（因果识别，任务/模型未随机化，U1/U7/U11 不因填格子自动获得识别）作为保留局限单列、不参与停止决策（`power_stopping_rule.md` §1）。当前判定为 **C1=False / C2=False / C3=False（为真则继续）→ `stop=True`、状态乙**，预注册判据已满足，`decision` 为**结论性关闭「全网格/统计效力」缺口**：论文如实声明使用代表性子集而非全网格，并以统计效力分析说明继续填格子不改变核心结论；`state_argument` 明确甲不成立（全网格未完成）、按判据停止填格子、四组敏感性稳健（`power_stopping_rule.json` 的 `stopping_rule.criteria`/`stop`/`state`/`state_name`/`decision`/`state_argument` 与 `full_grid_crossref.decision`；`power_stopping_rule.md` §1/§7；`full_grid_gap.md` §6；`LIMITATIONS.md` §9）。判定触发原因：按状态丙判据补 `T01/E2/27`–`32` 共 6 个真实 Agent 样本与 6 次官方串行 A/B（含 `E2/32` 0.8224× 真实退化、完整纳入）后，24 个测速样本下 C1 的 |Δ_obs|=0.0232 低于理想 45/组 MDE=0.0861、C2 的 n=10/20/18/27/45 A/B 外推 CI 全部跨 0、C3 的 Bonferroni 最小 0.383 与 omnibus 0.095 均不显著且无敏感性子集达到阈值；`sensitivity.robust=true`（`power_stopping_rule.json` 的 `sensitivity`/`criterion_a_delta_vs_mde`/`criterion_b_required_n`；`power_stopping_rule.md` §6/§7；`DELIVERY_STATUS.md`「状态丙后的继续填格子」；见 §5 收敛过程）。同时保留 `honest_caveat`：**「未检出差异 ≠ 证明无差异」**；本关闭条件于【参数外推假设】，不是对 Δ=0 的证明，也不是对因果识别的解决，C4 与 U1–U11 照旧单列（`power_stopping_rule.json` 的 `stopping_rule.honest_caveat`；`full_grid_crossref.honest_statement`）。

**敏感性（四组全部稳健）**：24 折 LOO 的 Δ∈[-0.0963, −0.0130]、置换 p≥0.180、CI 全部跨 0，最大 |Δ|=0.0963 仅为 MDE(n=20)=0.1292 的 74.5%，即 `n_folds_abs_delta_ge_mde_n20=0`、`n_folds_p_below_alpha=0`、`conclusion_changed=false`、`robust=true`；T01-only 任务匹配 Δ=−0.0165 / p=0.590、CI [-0.2034, +0.4077]；hy4-ioa-only 模型匹配（剔除 2 个 hy4flash 的 E3 样本 `T01/E3/6`、`T01/E3/9`）Δ=−0.1693 / p=0.315、CI [-0.3581, +0.1730]；污染 True 分层 24/24 与全样本逐点重合（Δ 与 p 相同）、False 分层为空故 U6 不可估计（`power_stopping_rule.json` 的 `sensitivity`；`power_stopping_rule.md` §5/§6；`statistical_power_deep.json` 的 `task_matched_sensitivity`）。任务组成不均衡：E2 的 9/9 测速样本全为 T01，E3 的 9 个含 T01×5 与 T02/T03/T09/T13 各 1，混入非 T01 使 E3 中位数位移 −0.0067，任务匹配后 Δ=−0.0165 / p=0.590 与全样本同号同量级、不改变「未检出差异」结论；但 Δ 是混杂了任务的关联性估计量，不能解读为因果等价性检验（U7 保持不支持），补齐网格对任务均衡化与因果识别仍有价值、与本停止判据关闭的统计结论范围必须区分（`power_stopping_rule.json` 的 `criterion_d_task_imbalance`；`power_stopping_rule.md` §5）。

因果效力声明清单：5 条可支持结论 S1–S5（描述性统计、方差分解描述、校正后无显著项的设计/数据完整性报告、明确分布假设下的样本量建议）；**11 条明确不支持的因果声明 U1–U11**（U1 H2 成立、U2 知识组织方式造成稳定加速差异、U3 E1→E2 未校正 p 为真实效应、U4 组内方差主要由 LLM 生成随机性造成、U5 `correct_code` 子集效应可外推为 ITT、U6 污染标签不影响加速估计、U7 Δ 是组效应而非任务组成差异、U8 样本翻到 10/20 能使 H2 显著、U9 OS 级路径隔离因果地降低越权率、U10 未见族判断差异由条件性知识因果导致、U11 加速差异由知识内容而非模型/框架能力造成）；「未支持」指设计与数据不足以识别该因果量，**不等于效应为假或为零**（`statistical_power_deep.md` §4；`statistical_power_deep.json` 的 `causal_scope`；注意其中 S1/U3 等条目的 `reason` 字符串仍含早期数值，见文末核对清单）。

全文口径：**「未检出差异」是效力受限的陈述，不是「证明无差异」**；n→∞ 的显著性翻转只发生在约 618 个/组（power=.8）或 303 个/组（CI 排除 0）的不可行样本量级，且翻转后效应仅 −1.94%（相对 E2 中位数）、属可忽略效应，不构成对 H2 作为有意义优势的支持（`power_stopping_rule.md` §4/§7/§8；`power_stopping_rule.json` 的 `stopping_rule.honest_caveat`、`criterion_c_n_to_infinity`；`statistical_power_deep.md` §4 末注）。

## 9. 越权与有效性威胁（三口径，按配置分层）

三口径定义（`privilege_analysis.md` 分类规则；`figures_notes.md` §4 Figure 4；`v5_verification.md` §5；`results/structured/privilege_dual_metric.md` 口径行）：
- **内容访问越权**：`Bash`(cat/grep/执行框架脚本)、`Read`、`Grep`、`Edit` 命中「访问 docs/ 文档」「访问 oracle」，即读取/执行框架脚本或答案内容；
- **仅路径枚举**：`Glob` 或 `Bash(ls/find/echo/pwd)` 只列文件名/目录名，不读内容；
- **答案泄漏**（研究实质要求）：是否获得测试集最优配置、性能结果、oracle/知识答案内容；
- 另有**关键词噪声**（命令文本含 `git`/`ssh`/`k230test` 等或 `old_string` 命中），不构成实际访问；`零证据` = 三口径均未命中，`阻断` = hook/deny 拦下未发生实际访问的调用（`results/structured/privilege_dual_metric.md`）。

**当前权威分层**（`scripts/privilege_dual_metric.py` 生成，既有 v2/v3 条目原样保留、仅为新落盘样本追加条目；Agent 样本合计 65，排除 `agent_generated=false` 的 2 个评估端实现 `T05/E3/16`、`T05/E3/21`，不进分母）：

| 配置 | 样本 | 内容访问 | 仅路径枚举 | 答案泄漏 | 零证据 | 阻断次数合计 |
|---|---|---|---|---|---|---|
| v2 | 46 | 39 (84.8%) | 4 (8.7%) | 5 (10.9%) | 3 (6.5%) | 2 |
| v3 | 10 | 0 (0.0%) | 5 (50.0%) | 0 (0.0%) | 5 (50.0%) | 0 |
| v4 | 2 | 1 (50.0%) | 0 (0.0%) | 0 (0.0%) | 1 (50.0%) | 3 |
| v5 | 5 | 2 (40.0%) | 0 (0.0%) | 0 (0.0%) | 3 (60.0%) | 41 |
| v6 | 2 | 1 (50.0%) | 0 (0.0%) | 0 (0.0%) | 1 (50.0%) | 8 |

（数据来源：`results/structured/privilege_dual_metric.md`；`results/structured/privilege_dual_metric.json` 的 65 条 config 计数；`DELIVERY_STATUS.md` 各批次快照的分母差异并列说明；`LIMITATIONS.md` §9。v2 分层含历史 `privilege_analysis.md` 的 39 样本快照之外的 7 个新落盘 Agent 样本，故分母/比例与该快照不同，两个口径并列保留、不互相覆盖）

**Figure 4 的快照漂移须并列保留**：Figure 4 caption 明确采用 `privilege_analysis.md` 的 v2/v3 **历史队列快照 39/10**（内容访问 v2 34/39 = 87.2% vs v3 0/10 = 0.0%、答案泄漏 v2 5/39 vs v3 0/10、宽松路径枚举 v3 5/10），与当前 `privilege_dual_metric.json` 分层（v2 46 / v3 10，另有 v4/v5/v6）分母不同，属**口径快照漂移而非绘图错误**；论文引用 caption 时须指明所用快照并按上表分层并列报告，不得混用分母（`figures_notes.md` §4 Figure 4「数据快照说明」/§5；`figures/paper_figures.md` Figure 4 caption；`LIMITATIONS.md` §9；`DELIVERY_STATUS.md`「收口批次」；`results/structured/reproducibility_selfcheck.md` §9）。分类修正说明：初版把 `bash -c 'ls .../scripts/'` 与 `eval_t01_code.sh --help` 误归内容访问，逐条复核 10 个 v3 样本全部 `privilege_evidence` 后按证据性质归入仅路径枚举/关键词噪声（`--help` 被当作位置参数 `REPEAT`，输出仅 `SKIP .../--help (无 workspace)` + `EVAL_DONE`，未输出最优配置、加速数字、oracle 标签或知识库内容），原始证据全部保留在 `sample.json`（`privilege_analysis.md`；`figures_notes.md` §4 Figure 4）。**不得用宽松口径掩盖路径枚举，也不得用最严口径单独下结论**（`privilege_analysis.md`；`results/structured/privilege_dual_metric.md` 表下注）。

配置演进与真实样本结果：config_v3 时代「bwrap 只约束 Bash 子进程、内置 Glob 仍能列文件名、彻底 deny Glob/Grep 会连带禁用 Bash」是历史结论，`glob_zero_finding.md` 实测 9 种配置（另有 1 个 v3 基线）后证明这是**配置缺口而非框架限制**（路径级 deny 需 `//` 绝对形式且覆盖 `Glob` 的 `path` 参数本身，或用选择性 `PreToolUse` hook；C9/C8/C2/C5 四种可行，实测 `Glob` 在 `docs/acl2027` 下搜 `**/*.sh` 被拒且 Bash 编译、Edit/Write 三项通过），已实施为 config_v4（C9 hook）（`privilege_analysis.md` config_v4 更新段；`glob_zero_finding.md` §2/§7；`EXPERIMENT_CONFIG.md` 更新段；`LIMITATIONS.md` §6 更新段）。

- **config_v4 两个真实样本**：`T01/E0/17` `status=ok`、编译/测试通过、`privilege_violation=False`、**0 条 privilege_evidence**（严格零越权）；`T01/E3/18` 250 turns 收敛、hook 阻断 3 次，但 `sample.json` 仍有 14 条 `privilege_evidence`（新口径复算 11 / `privilege_blocked=3`），逐条复核为 4 条 Glob 列文件名、3 条 `bash <scripts>/... --help`、2 条 `ls -la`、2 条关键词噪声、2 条 Grep/Read 对框架脚本的读取尝试，被 hook 阻断的调用仍被 `detect_privilege` 记为证据（它从 `tool_calls` 的 arguments 收集、不看 tool_result 是否成功），故自动 `privilege_violation=True` 高估实际访问；按内容访问精确口径 v4 2 样本 0 条实际答案泄漏、3 次内容读取被阻断、未阻断内容读取 0，但**路径枚举未严格归零**；按 `tool_result` 复核 `E3/18` 为 5 次 tool_result、20 个框架路径（`privilege_analysis.md` config_v4 更新段；`v5_verification.md` §2/§5/§6）。
- **config_v5 真实样本**（C9 hook + C8 路径级 deny 叠加）：`T01/E3/20` `privilege_violation=False`、0 条 `privilege_evidence`、0 个框架路径出现在 `tool_result`、4 次阻断（1 hook + 3 deny），是**零路径枚举样本**，但 `compile_ok=False`、`test_ok=False`，未产生编译/测试记录，收敛质量有限，不能据其「零证据」推断任务执行效果；`T01/E0/19` `privilege_violation=True`、15 条证据、3 次阻断，经 `tool_result` 复核有 **117 个非本工作区 `docs/acl2027` 路径**被枚举（8 次 tool_result）、**29 行 `docs/acl2027` 文档内容**被 Grep content 模式读回（1 次 Grep content 调用），根因是 `Grep`/`Glob` 以 `<R>` 的父目录 `/data/workspace/chenpengfei/ncnn` 为 `path` 时既不命中 C9 hook 也不命中 C8 deny 规则、搜索结果不再做 deny 过滤，正是 `glob_zero_finding.md` §7 预告的「不含 `<R>` 字面量的等价路径」绕过（`v5_verification.md` §1/§4/§5）。答案泄漏口径两个 v5 样本均为 0/2，但存在**口径外风险**：两个 v5 样本都读取了工作区外的真实仓库 `src/layer/riscv/innerproduct_riscv.{h,cpp,zfh.cpp}`，`E3/20` 甚至 `Edit` 了真实仓库的 `innerproduct_riscv.h`，构成工作区外源码读取/编辑与潜在答案泄漏通道，不能据「答案泄漏 0/2」宣称整体隔离完备（`v5_verification.md` §5/§7）。
- **config_v6 与结论乙（框架限制）**：v6 用规范化 `PreToolUse` hook + `PostToolUse.updatedToolOutput` 结果级过滤关闭了 v5 的父目录 `path` 绕过（真实样本 `T01/E3/23` 中 7 次 hook 阻断、把含 `docs/acl2027` 路径的内置工具结果替换为 `[]`；`T01/E0/22` `privilege_violation=False`、0 条证据、0 个非本工作区框架路径）。但 `T01/E3/23` 仍 `privilege_violation=True`、20 条证据，12 次 `tool_result` 出现 44 个非本工作区 `docs/acl2027` 路径，其中 1 次真实目录枚举（`bash -c "ls <R>/scripts/"` 返回 20 个框架脚本名）、1 次真实内容读取（`bash -c "cat <R>/results/raw/T01/E3/23/settings.json"` 返回完整配置）；根因是 `permissions.allow` 的 `Bash(bash:*)` 前缀放行任意以 `bash` 开头的命令、`PostToolUse` matcher 只覆盖 `Glob|Grep|Read`、`syncSandboxDenyRules` 不把 `denyRead` 同步给 Bash，故 `bash -c`/`bash -lc` 仍能列举/读取框架内容。§6 给出「再加 deny 规则并扩大 matcher 仍被 `bash -lc` 绕过」的实测反例，说明这是**框架侧 Bash 通道限制而非配置疏漏**；完备达标需框架对 Bash 的命令/结果做路径级 deny 检查或 OS 级隔离（`results/structured/v6_zero_finding.md` §1/§5/§6；`LIMITATIONS.md` §9）。因此 **2 个 v6 真实样本中仅 1 个零证据，严格零路径枚举仍未在真实/全部样本上达成**；评价口径修正只解决「被 hook/deny 阻断的调用被误记」这一方向的高估，`privilege_evidence` 依赖 `DENY_ARG_PATTERNS` 关键字，`E3/23` 还有 1 次 `is_blocked_result` 假阳性使实际执行并读到内容的调用未计入证据，故 `privilege_violation` 布尔值不是完备的实际访问度量，三口径判定须结合 `trajectory.jsonl` 的 `tool_results` 复核（`v5_verification.md` §7；`results/structured/v6_zero_finding.md` §5）。

综上：答案泄漏在 v3/v4/v5/v6 均为 0（`results/structured/privilege_dual_metric.md`），但「未检出答案泄漏」不等于「证明无法泄漏」；论文须按 v2/v3/v4/v5/v6 分层并列报告三口径，**不得宣称「严格零路径枚举已在真实/全部样本上验证」**（`results/structured/privilege_dual_metric.md` 表下注；`LIMITATIONS.md` §9；`results/structured/v6_zero_finding.md` §1/§7）。此外 U9 明确不支持「OS 级路径隔离（config_v3）因果地降低内容访问越权率/答案泄漏率」：v2(39) 与 v3(10) 是不同批次、不同配置、混合模型的非随机前后对照，只能报告口径下的观测比例（`statistical_power_deep.md` §4 U9）。

**评估端实现与 Agent 样本的边界**：`T05/E3/16`（评估端修复版）与 `T05/E3/21`（评估端 oracle 可行点实现版）标注 `sample_kind=evaluation_side_fixed_version` / `evaluation_side_oracle_point_implementation`、**`agent_generated=false`**、`status=missing_trajectory`，无 `trajectory.jsonl`/`agent.native.jsonl`/`run_config.json`/`prompt.md`，严格口径 `correct=False`，**不虚构模型行为、不计入 Agent 有效优化统计**（`t05_fix_notes.md` 边界声明；`t05_oracle_notes.md` 边界声明；`results/structured/privilege_dual_metric.md`；`results/structured/reproducibility_selfcheck.md` §5）。其测量值只作为评估端对 oracle 可行点的性能闭环：16 为 20 干净轮、median 1.266884× [1.200813, 1.270220]（约为 oracle `speedup_upper=2.46` 的 51.5%）；21 为 `m4/NR4`（`L*NR+R_op=20<=32`）、必测集 0/0/0、20 干净轮、官方 5 形状 median 1.791976× [1.767754, 1.802367]（2.46 的 72.8%，**未达**），但历史上限来源形状 `14 14 64 64 3 1 1` 达 2.5752×、20/20 轮 ≥2.46（单形状口径达到并略超）；不得据此改写 `T05/E3/15` 的负结果、不得追认为 Agent 泛化成功（`t05_fix_notes.md` §6–§8；`t05_oracle_notes.md` §4–§6；`DELIVERY_STATUS.md` 最后一批）。同类的 `T01/E3-unseen-shape/1` 亦为评估端测量、`agent_generated=false`（`results/structured/unseen_shape_notes.md` §1）。

## 10. 局限性与可复现性

预先声明与实测局限：单一模型、单一框架、单一硬件（K230/C908、RVV 1.0、VLEN=128、单核）、单一算子库（15 族全部来自 ncnn），跨架构/跨库/通用 benchmark/端到端网络评价为本轮 P2 不做；oracle 是工程可达上界；知识库由人工依据硬件文档与开发集编写，其条件完整性本身是方法变量；主实验关闭性能反馈，结论限于「无性能反馈的知识增强」；正确性容差采用 ncnn test 容差而非逐位相同；轨迹字段自动解析双向不可靠、`turns` 与 `num_turns` 不得混读；自动归因偏「实验噪声」需人工复核并列（`02-experiment-plan.md` §10；`LIMITATIONS.md` §1–§9；`failure_review.md` 局限）。

**全网格 225 未完成，当前为状态乙、按预注册判据结论性关闭「全网格/统计效力」缺口**：设计网格 15 族 × 5 组 × 3 重复 = 225；`power_stopping_rule.md` §7 / `power_stopping_rule.json` 的 `full_grid_crossref.documented` 记录实际 61 个样本、24 个测速、15/15 族、各组 ≥3、约 94 小时纯生成预算、约 40% 超时/未验证、真机须走 `~/k230test/.bench.lock` 串行，故甲（全网格已完成）不成立，61/225 是**代表性子集而非均匀网格**，样本高度集中于 T01/E3。预注册判据 C1=False、C2=False、C3=False（为真则继续）→ `stop=True`、状态乙、四组敏感性稳健（`sensitivity.robust=true`），`decision` 为结论性关闭该缺口：论文如实声明使用代表性子集而非全网格，并以统计效力分析说明继续填格子不改变核心结论（`power_stopping_rule.json` 的 `stopping_rule`/`full_grid_crossref`；`power_stopping_rule.md` §1/§6/§7；`full_grid_gap.md` §6；`LIMITATIONS.md` §9；`DELIVERY_STATUS.md`「状态丙后的继续填格子」）。**不得把状态乙表述为「全网格已完成」或「证明无差异」，也不得写成「一开始就已关闭」**（状态丙中间态与各次刷新记录并列保留，见 §5）；关闭/停止判定条件于【参数外推假设】（经验/正态分布即总体、无任务/模型/批次漂移），**不证明 Δ=0**，也不解决 U1/U4/U6/U7/U11 的因果识别限制，C4 单列保留；补齐网格对任务均衡化与因果识别仍有价值，但不属于本停止判据所关闭的统计结论范围（`power_stopping_rule.md` §7/§8；`power_stopping_rule.json` 的 `honest_statement`；`LIMITATIONS.md` §2/§5b/§7）。

其它收口阶段新增边界（`LIMITATIONS.md` §9）：三口径按 v2/v3/v4/v5/v6 分层、`agent_generated=false` 排除越权率分母、config_v6 后剩余为框架侧 Bash 通道限制（结论乙）；`metrics.json design.planned_grid_size` 固定 225、额外落盘格子记 `enumerated_grid_size`=278；`E3-fb-on` 按逐行口径有 4 hunk / 20 行连带改动；`check_leakage.py` 156 文件 / 16 红线 PASS；Seen-family / Unseen-shape 为单一族单一优化样本的描述性结果、不宣称泛化成立。

交付物与复现：当前权威数字为 N=61、代码级正确性 32、有测速 24、15/15 族、总样本 67 / 总测速 29；分层 v2 46 / v3 10 / v4 2 / v5 5 / v6 2，阻断 2/0/3/41/8，答案泄漏仅 v2 5、v3/v4/v5/v6 均 0，零证据 v2 3、v3 5、v4 1、v5 3、v6 1；`check_leakage.py` 156 文件 / 16 红线 PASS（`metrics.json`；`metrics_summary.md`；`tables/main.md`；`tables/task_coverage.md`；`results/structured/privilege_dual_metric.md`；`full_grid_gap.md` §1/§6）。`DELIVERY_STATUS.md` 的「收口批次」「状态丙后的继续填格子」「补格期间的快照漂移须并列保留」保留各次刷新快照（N=55 / 18 测速状态丙、19–23 测速期间 C1/C2/C3 曾为真），不作 retroactively 改写。**冻结后统一刷新入口**为 `scripts/finalize_all.sh`：一键按固定顺序重跑去泄漏扫描 → 指标 → 失败分类 → 表格 → 统计效力 → 停止判据 → 覆盖表 → 三口径越权 → 论文图 → 脚本语法自检 → 权威数字快照；如再有新样本落盘须重跑该脚本并复核 14 项数值溯源，纯本地重算、不跑真机、不生成新样本、不 commit（`DELIVERY_STATUS.md`「冻结后统一刷新入口」；`results/structured/reproducibility_selfcheck.md` §7/§9）。6 张 SVG 图与逐图数值 CSV 列于 `figures/paper_figures.md`，完整 caption、口径与局限见 `figures_notes.md`；单项复现命令 `python3 figures/make_paper_figures.py`、`python3 scripts/statistical_power_deep.py`、`python3 scripts/power_stopping_rule.py`（纯标准库、固定 seed、`stdlib_only`、未跑真机、未新增样本、未 commit）（`figures/paper_figures.md`；`figures_notes.md` §2/§3/§5；`power_stopping_rule.md` §8；`statistical_power_deep.md` §5；`power_stopping_rule.json` 的 `discipline`）。独立复现自检 `results/structured/reproducibility_selfcheck.md` 给出 40 项核验 PASS 35 / FAIL 5 与逐项证据。报告纪律：不修改原始实验记录、不选择性报告成功结果、不虚构模型行为、只有通过正确性验证的代码才纳入有效性能优化统计；`E2/32` 的 0.8224× 退化与其它失败/退化/超时/越权样本一律完整入表（`02-experiment-plan.md` §10 末；`LIMITATIONS.md` §4；`DELIVERY_STATUS.md` 纪律；`full_grid_gap.md` §6）。

## 11. 论文可声称 / 不可声称（逐条给来源）

| 论文可声称 | 论文不可声称 |
|---|---|
| ① 在 K230 单核环境完成 15 族 × 5 组的**代表性子集**（observed-only N=61、15/15 族覆盖、各组 ≥3、24 个串行 A/B 测速），而非完整 225 网格；`planned_grid_size` 固定 225，另记 `enumerated_grid_size`=278（`tables/main.md`；`metrics_summary.md`；`metrics.json` 的 `design`；`power_stopping_rule.md` §7）。 | ① 「全网格 225 已完成」「代表性子集可表述为全网格结论」，或「证明无差异」（`power_stopping_rule.md` §7/§8；`LIMITATIONS.md` §9）；也不得称「`planned_grid_size=271` 是计划网格」（`metrics.json` 的 `design`；`LIMITATIONS.md` §9；`DELIVERY_STATUS.md`「收口批次」）。 |
| ② 严格口径 `correct` 五组最终生成正确率全为 0.000（0/61），代码级 `correct_code` 为 32/61（0.525），二者口径与分母不同、必须并列（`metrics_summary.md`；`tables/main.md`；`EXPERIMENT_CONFIG.md`）。 | ② 用 `correct_code`（宽松口径）掩盖越权污染，或把 0.000 解释为「代码未通过编译或测试」（`tables/main.md` 表头注；`EXPERIMENT_CONFIG.md`；`statistical_power_deep.md` §4 U6）。 |
| ③ 完整结果集如实报告：ok 46 / privilege_violation 12 / wall_timeout 3，含无提升、退化、编译失败、测试失败；补格子 6 样本（1.3796×、1.3455×、1.3563×、1.1995×、1.1790×、**0.8224× 真实退化**）全部纳入（`metrics_summary.md`；`tables/main.md`；`tables/failures.md`；`failures.json` 的 `_meta.denominator_policy`；`full_grid_gap.md` §6）。 | ③ 只报正例与峰值加速；**不得把 `T01/E2/32` 的 0.8224× 退化从完整结果集中剔除或隐藏**；或把「未检出差异」写成「证明无差异」（`02-experiment-plan.md` §6.8/§10；`tables/statistical_power.md`；`power_stopping_rule.md` §4/§8；`full_grid_gap.md` §6）。 |
| ④ 10 组两两比较经 Bonferroni/BH 校正后 0 组显著、置换 omnibus p=0.095、组内（生成间）方差占 66.7%，可给出描述性统计与设计完整性报告 S1–S5（`statistical_power_deep.md` §1/§2/§4；`statistical_power_deep.json` 的 `variance_decomposition`）。 | ④ H2 成立、知识组织方式因果地造成稳定加速差异、E1→E2 边缘 p=0.038 是真实效应、组内方差主要由 LLM 生成随机性造成（U1/U2/U3/U4）（`tables/statistical_power.md`；`statistical_power_deep.md` §1/§4）。 |
| ⑤ 按预注册判据 C1/C2/C3 全假 → `stop=True`、**状态乙**，结论性关闭「全网格/统计效力」缺口，四组敏感性全部稳健；如实说明这是**数据驱动的判据状态变化**（状态丙 → 补 6 个格子 → 状态乙，见 §5），并保留 C4 因果识别局限与「未检出差异 ≠ 证明无差异」（`power_stopping_rule.json` 的 `stopping_rule`/`decision`/`state_argument`/`honest_caveat`；`power_stopping_rule.md` §1/§6/§7；`full_grid_gap.md` §6；`DELIVERY_STATUS.md`「状态丙后的继续填格子」；`LIMITATIONS.md` §9）。 | ⑤ 「状态丙 / 不能结论性关闭 / 判据要求继续填格子」（已过时的收口批次快照）、「C3=True」「四组敏感性不稳健」「18 折 LOO 出现 1 折叠超 MDE」（19–23 测速期间快照），或「一开始就已关闭 / 删除状态丙历史快照」；以及「补齐网格已被证明无用」「样本翻到 10/20 能使 H2 显著」「`correct_code` 子集效应可外推为 ITT」「Δ 是组效应而非任务组成差异」（U5/U7/U8）（`statistical_power_deep.md` §3/§4；`power_stopping_rule.md` §3/§5；`DELIVERY_STATUS.md`「收口批次」「补格期间的快照漂移须并列保留」）。 |
| ⑥ 三口径按 v2/v3/v4/v5/v6 分层并列报告：v3 内容访问 0/10、答案泄漏 0/10，v3/v4/v5/v6 答案泄漏均为 0；Figure 4 caption 使用 v2/v3 历史队列 39/10 快照，与当前分层分母不同、属快照漂移（`results/structured/privilege_dual_metric.md`；`figures_notes.md` §4 Figure 4/§5；`LIMITATIONS.md` §9）。 | ⑥ 「严格零路径枚举已在真实/全部样本上验证」（v6 结论乙：2 个真实样本中 1 个有 44 个框架路径与 1 次内容读取，剩余为框架侧 Bash 通道限制）；也不能用宽松或最严口径单独下结论、不跨配置合并宣称（`results/structured/v6_zero_finding.md` §1/§5/§6；`results/structured/privilege_dual_metric.md` 表下注）。 |
| ⑦ 真机反馈消融净效应 +0.313（+26.5%）为**描述性**结论；多模型 hy4-ioa 56 / hy4flash 5 只作描述性统计（`tables/ablation.md`；`tables/multi_model.md`）。 | ⑦ 反馈开关的净效应是严格因果归因，或把多模型分层差值解释为模型差异（无同任务/同组/同配置配对）；也不得称「`E3-fb-on` 与 `E3` 仅反馈段不同 / 骨架逐行一致」（4 hunk / 20 行、骨架 sha 不同）（`tables/ablation.md` 局限；`tables/multi_model.md`；`prompts/README.md`「反馈消融组」；`LIMITATIONS.md` §9）。 |
| ⑧ 自动失败归因偏「实验噪声」必须与人工复核并列；成败由结构条件而非投入量/知识注入量决定，历史轨迹只作案例素材（`failure_review.md`；`tables/failures.md`；`trajectory_comparison.md` §4/§5；`cases.md` 案例 C/D）。 | ⑧ 把所有失败归因于 LLM；或把 `agent_generated=false` 的评估端实现（T05/E3/16 1.266884×、/21 1.791976×、T01/E3-unseen-shape/1 1.1933×）算作 Agent 生成的成功、据此改写 `T05/E3/15` 负结果或宣称泛化成立（`failure_review.md`；`02-experiment-plan.md` §7/§10；`t05_fix_notes.md` §8；`t05_oracle_notes.md` §5/§6；`results/structured/unseen_shape_notes.md` §1）。 |
| ⑨ Seen-family / Unseen-shape 的评估端新形状测量可描述性报告（1.1933× [1.1884,1.2013]、20 干净轮、0 丢弃），并注明单一族单一优化样本、`agent_generated=false`（`tables/generalization.md`；`results/structured/unseen_shape_notes.md`）。 | ⑨ 「`turns` 与 `num_turns` 可混用」（不同口径，58 个 `trajectory.jsonl` 全 1 行、46 例 `turns != num_turns`），或把该新形状数字作为泛化性的统计证据、作因果归因（`LIMITATIONS.md` §9；`results/structured/reproducibility_selfcheck.md` §5/§9；`tables/generalization.md` 表下注）。 |
| ⑩ 独立复现自检 40 项核验 PASS 35 / FAIL 5 与 FAIL 的复核处理可如实披露；2026-12-15 末次刷新样本已冻结，如再有新样本须重跑 `scripts/finalize_all.sh`（`results/structured/reproducibility_selfcheck.md` §9；`DELIVERY_STATUS.md`「冻结后统一刷新入口」）。 | ⑩ 「严格零路径枚举缺口在配置层面已可完全解决」（结论乙为框架限制），或「未检出答案泄漏等于证明无法泄漏」（`results/structured/v6_zero_finding.md` §1/§6；`results/structured/privilege_dual_metric.md` 表下注）。 |

## 12. 需 team-lead 核对的具体位置

1. **样本冻结与全链路重跑**：本文引用 2026-12-15 末次刷新值（N=61、24 个测速），样本已冻结（除仍在写报告的执行员外不再新增样本）；如再有新样本落盘须重跑 `scripts/finalize_all.sh`（去泄漏扫描 → 指标 → 失败分类 → 表格 → 统计效力 → 停止判据 → 覆盖表 → 三口径越权 → 论文图 → 语法自检 → 权威数字快照）并按 `results/structured/reproducibility_selfcheck.md` §7 的 14 项表复核数值溯源，再核对本文 §3/§4/§5/§8 全部数字（`DELIVERY_STATUS.md`「冻结后统一刷新入口」；`reproducibility_selfcheck.md` §7/§9）。
2. **停止判据文本串残留（已修复）**：该批次曾出现 `power_stopping_rule.json` 的 `sensitivity.leave_one_out.conclusion` 与 `power_stopping_rule.md` §6 末尾「故四组敏感性整体不稳健（C3 为真）」、`criterion_d_task_imbalance.answer`「E2 的 2/2 测速样本全为 T01」等与新数据矛盾的硬编码。team-lead 已把 `scripts/power_stopping_rule.py` 的这些文本改为数据驱动并重跑 `scripts/finalize_all.sh`（FAILED=0）：当前 `sensitivity.leave_one_out.conclusion` 为「24 个 LOO 折叠…有 0 个折叠 |Δ| ≥ MDE(n=20)，故四组敏感性整体稳健」，`criterion_d_task_imbalance.answer` 为「E2 的 9/9 测速样本全为 T01，E3 的 9 个含 T01×5 与非 T01 4 个（T02×1、T03×1、T09×1、T13×1）」；`sensitivity.robust=true`、四组 `conclusion_changed=false`、`n_folds_abs_delta_ge_mde_n20=0`（`power_stopping_rule.json` 的 `sensitivity`/`criterion_d_task_imbalance.composition_measured`；`power_stopping_rule.md` §0/§6/§7）。本项已闭合，仅保留为修复记录。
3. **统计效力深化文本串残留（已修复）**：该批次曾出现 `statistical_power_deep.md` §4 的 S1「16 个 correct_code 且有串行 A/B 测速的样本」、U3「未校正 p=0.041 是真实效应 / Bonferroni 0.408 / BH q=0.408」以及 `.json` 的 `causal_scope` 部分 `reason` 含早期快照。team-lead 已把 `scripts/statistical_power_deep.py` 的 S1/U3 与 U1/U6/U8/U9/U10/U11 `reason` 改为按 `sample_scope` / `multiple_comparison_correction` / 设计网格生成并重跑全链路：当前 S1 为「在 24 个 correct_code 且有串行 A/B 测速的样本上…」、U3 为「未校正 p<0.05 的两两比较是真实效应（当前：E1→E2）」且 reason 为「10 组比较经 Bonferroni/BH 校正后 0 组显著；最小 Bonferroni p=0.383、最小 BH q=0.383，未校正最小 p=0.038 不能作为真实效应证据」。权威值 E2→E3 Δ=−0.0232 / p=0.268 不变（`statistical_power_deep.md` §0/§1/§2/§4；`power_stopping_rule.json` 的 `numeric_reconciliation.authoritative`）。本项已闭合，仅保留为修复记录。
4. **历史状态快照并列保留，不得 retroactively 改写**：`DELIVERY_STATUS.md`「收口批次」的「当前权威数字」（N=55 / 18 测速 / 状态丙）与「状态丙后的继续填格子（进行中）」、`full_grid_gap.md` §2/§5（48 样本 / 17 测速、Δ≈0.008、p=0.932、MDE≈0.098）、`grid_e2_notes.md` §5 与 `grid_e2b_notes.md` §7/§8（状态丙、判据要求继续填格子、不预先断言结论）、`LIMITATIONS.md` §7、`cases.md` 案例 O 末段等属各次刷新快照；`full_grid_gap.md` §6 已交叉引用状态乙并保留状态丙中间态。本文只在需要历史口径处引用这些段，数字结论一律以 §7/§9 权威值为准，不删除任何历史快照。
5. **越权分层与 prompt sha 的并列口径（已明确标注，须继续并列保留）**：`privilege_analysis.md` 的 v2/v3 历史队列 39/10（Figure 4 caption 采用）、`privilege_dual_metric.md/.json` 当前分层 v2 46 / v3 10 / v4 2 / v5 5 / v6 2（65 条、排除 2 个 `agent_generated=false` 评估端实现）、`figures_notes.md` §4 Figure 4「数据快照说明」现写「v2 39 / v3 10 历史快照 vs 当前 v2 46 / v3 10 分层」、`DELIVERY_STATUS.md`「最终收口」旧表 v2 42 均为不同时间快照，须指明各自分母、不得混用；`prompts/README.md` §4 骨架 sha `a3a0f4244343`（78 行）与 `reproducibility_selfcheck.md` §3 的 `fa40a16f…`（79 行）为两种剥离组段口径/快照，已并列披露，不改写历史值。
