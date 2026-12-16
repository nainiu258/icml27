# 实验资产审计报告（ACL 2027 补充实验 · 第 1 步）

审计日期：2026-12-14。范围：ncnn RVV 算子库两轮优化实验的全部可追溯资产。
**本轮未重跑任何算子实验**，仅做只读审计。

## 1. 资产清单

| 资产 | 位置 | 规模 | 可追溯性 |
|---|---|---|---|
| 原始源码 | `git` HEAD `71f73185` | 274 个 RVV 文件 | 完整（git） |
| 优化后源码 | 工作区（未提交） | 89 个 riscv 文件改动，+7387/−134 行 | 完整（`git status`/`git diff`） |
| 文件中间版本 | `/home/chenpengfei/.codebuddy/file-history/01a25efe-.../` | 77 个快照 | 部分（快照无语义标注） |
| 静态预算审视 | `docs/budget-audit.tsv`, `.md` | 198 文件 × (m1/m2/m4/m8 声明数, FMA, 预算类别) | 完整 |
| 主会话轨迹 | `.../projects/data-workspace-chenpengfei-ncnn/01a25efe-....jsonl` | 4.9 MB，1508 条记录 | 完整 |
| ├ function_call | 同上 | 416 次（Bash 231、Edit 59、Agent 30、SendMessage 27、Read 24、TaskOutput 21、Write 9…） | 完整，含 `providerData.reasoning` / `model` / `rawUsage` |
| ├ message | 同上 | 238 条（user 110、assistant 128），含 teammate 最终报告 | 完整 |
| ├ turn-metrics | 同上 | 26 条，含 `tokenDelta`、`durationMs` | 完整 |
| └ reasoning / summary | 同上 | 272 / 9 条 | 完整 |
| 辅助 trace | `/home/chenpengfei/.codebuddy/traces/**/*.jsonl` | 275 文件、19919 记录、19212 span | 仅 `cli` / `prompt_suggestion` / `summary` / `prompt_hook` 等辅助 agent，`totalTokens` 全 0 |
| **子 agent 完整轨迹**（审计中补发现） | `.../01a25efe-.../subagents/*.jsonl` | **34 文件、28 MB、6082 条记录**：reasoning 1486、function_call 2116、function_call_result 2110、message 225、turn-metrics 49、session-meta 96 | **完整**，含 `providerData.rawContent` 推理文本、`agent`/`isSubAgent` 标记、`model`、`rawUsage` |
| 正确性结果 | `/tmp/k230bench/alltests_result.txt`、`sweep_final.out` 等 | 190/190 通过（多个检查点） | 完整 |
| 真机 A/B 数据 | 板上 `~/k230test/`（544 文件，14 个 `*.txt`、30 个 `*.sh`）；`/tmp/k230bench/`（163 文件：24 `.cc`、20 `.sh`、22 `.txt`、7 `.a`、8 `.o`） | 53 个汇总加速点 + 逐轮原始日志 | 部分（脚本与结果在，但无统一 schema） |
| 汇总文档 | `docs/rvv-register-aware-codegen.md`（§1–10）、`docs/register-aware-rvv-paper.md`、`docs/operator-progress.md`、`docs/icml-dataset-seed.csv` | 82 族全表、15 优化族、53 加速点 | 完整 |
| 编译/构建配置 | `build-k230/CMakeCache.txt`、`build-baseline`、`build-agent-*` | 优化库与全开关关闭库均 EXIT=0 | 完整 |
| 失败/退化候选 | 文档 §6.4 / §10.3、各 `*_result.txt`、agent 最终报告 | dw2/gemm2 全族回归 + 多个超预算点 | 部分（散布） |

## 2. 四类划分

### A. 可以直接复用的结果
- 198 文件的静态预算审视表（`budget-audit.tsv`）：可直接作为任务集的静态特征与适用性标签依据。
- 82 族 / 15 优化族 / 53 加速点的**优化结果本身**：可作为 oracle（该算子是否存在可行优化、最优预算点、实测加速上限）。
- 190/190 正确性结果、双库构建配置、交叉编译命令、测试 runner（`run_all_tests.sh`）。
- 硬件实测事实（32 vregs、VLEN=128、packn=4）与 `!__riscv_xtheadvector` 等约束。
- 全部失败/退化候选：可直接作为「错误应用优化策略导致退化」任务的标签与对照。

### B. 可以从已有轨迹中重新统计的结果
- **Agent 初始 Prompt 全文**：30 次 `Agent` 调用全部可提取（prompt 长度 1008–3163 字符），含 `name`/`description`/`resume`/`run_in_background`。
- **模型版本**：`providerData.model` 显示两种——`hy4-flash-ioa`（138 次）、`hy4-ioa`（280 次）。
- **主会话 token / 工具调用 / 编译次数 / 测试次数**：`rawUsage`（414 条，prompt_tokens 累计 115,688,787、completion 239,340）、`turn-metrics`（tokenDelta 合计 43,506,047、durationMs 合计 9,049,631）、416 次 function_call 可按工具分类计数。
- **人工干预记录**：27 次 `SendMessage`（含 4 次 broadcast），时间戳与内容完整；主会话 110 条 user message。
- **编译错误与修复轨迹**：可从 assistant/tool 结果中重建（如 `convolution_3x3_winograd.h` 数组错误、`batchnorm_bf16s.h` 类型转换、`convolution1d_riscv.cpp` `#endif` 配平等至少 8 次共享树破坏与修复）。
- **Agent 最终报告**：teammate-message 中的定量结果可结构化。
- **子 agent 逐步轨迹**（补发现，原误判为不可追溯）：34 个 `subagents/*.jsonl` 共 6082 条记录，
  2116 次 function_call（Bash 1401、Edit 234、Read 194、SendMessage 50、TaskUpdate 47、
  Write 46、TaskList 42、TaskOutput 42、TaskCreate 35、TaskGet 22、Grep 3）、1486 条
  reasoning（含 `rawContent` 推理文本）、49 条 turn-metrics、2029 条 `rawUsage`
  （prompt_tokens 累计 225,592,236、completion 1,028,762）。模型分布
  `hy4-ioa` 5569 / `hy4-flash-ioa` 290，并带 `isSubAgent: true` 标记。
  由此可精确统计**子 agent 的 token、工具调用、编译/测试次数、迭代次数与推理链**，
  并支撑 §8 的失败轨迹分类。

### C. 缺少对照、需要重新运行的实验
- **全部 E0–E4 知识对照实验**：现有 30 个 Agent 调用没有一个属于 vanilla / documentation-only / 普通知识 / 条件性知识的受控分组；所有 prompt 都注入了同类硬件事实与规则。
- **适用性判断准确率、硬件约束违反率、错误策略选择比例**等知识应用指标：无独立标注、无对照组，无法计算。
- **首次生成正确率 / 无效修改比例 / 不适用任务保留原实现比例**：现有实验只记录最终态，无逐次生成记录。
- **跨算子族的 seen/unseen 泛化**：未做族级划分与知识隔离。
- **真机反馈开/关消融**：所有 agent 都能上板测量，无法隔离该工具能力。
- **独立重复运行**：没有同一任务、同一模型的多次独立生成。
- **串行、无噪声污染的真机测量**：现有数据明确记录了 9–11 agent 并发造成的绝对值污染（一轮报 728% 波动），只能用作 oracle 参照，不能作为新实验的测量协议。

### D. 无法追溯执行过程、不能支撑 Agent 研究结论的结果
> **审计修订说明**：初次审计只查看了 `traces/`，误判子 agent 轨迹不可追溯。
> 后续在 `.../01a25efe-.../subagents/*.jsonl` 找到 34 个完整子 agent 轨迹（见 §2-B 补发现），
> 因此该项从 D 类移到 B 类。此处保留真正的不可追溯项。

- **53 个加速结果仍不能归因于「模型在某一步理解了某条知识」**：虽然子 agent 的推理链与工具调用
  可完整追溯，但所有 prompt 都已注入预算公式、适用判据与布局方案（§3），**没有对照组**，
  因此无法把成功归因于知识理解而非规格执行。轨迹可用于失败分析与成本统计，不能用于因果声称。
- `file-history` 的 77 个快照无语义标注，无法可靠重建「哪次编辑由哪条知识触发」。
- 主会话 `turn-metrics.tokenDelta`（合计 43,506,047）是整轮增量，不是单次生成成本；
  子 agent 的逐次 `rawUsage` 可补足，但两者口径不同，不可直接相加。
- 历史实验无独立重复、无随机种子/多次采样记录。

## 3. 人工规则 vs Agent 自主完成（核心结论）

对 30 个 Agent prompt 做关键词覆盖统计：

| 人工注入内容 | 覆盖的 prompt 数 |
|---|---|
| 硬件事实（32 vregs / VLEN=128 / packn=4 / C908 / K230） | **30/30 (100%)** |
| 32 寄存器预算规则（`L*NR+R_op<=32`、m4≤7、m2≤14） | **30/30 (100%)** |
| 已知坑与失败经验（sizeless 数组、illegal instruction、`vsetvli`、spill、回退） | **30/30 (100%)** |
| 正确性 / 实测要求（test_*、A/B、checksum、绑 CPU0） | **30/30 (100%)** |
| 编译开关与 `!__riscv_xtheadvector` 保护 | **30/30 (100%)** |
| 适用条件 / 判据（不适用、issue-bound、带宽、回归） | 26/30 (87%) |
| 交错布局方案（`[k][g0..gL-1 packn]` 等） | 20/30 (67%) |

**由人工提供的规则**：寄存器预算公式、硬件事实、交错布局模式、适用/不适用判据、已知失败模式、开关与保护约定、正确性验收标准、A/B 协议、文件归属划分、每个任务的预算点候选（如 m4/NR4、m2/NR14、L=8）。
特别地，主会话第 1 次 broadcast 明确叫停了「固定 16 寄存器」的错误假设，第 2 次 broadcast 下发实测的 32 寄存器规格——**核心硬件知识由人工实测并注入，不是 Agent 自主发现**。

**由 Agent 自主完成的**：具体文件内的 intrinsic 改写、宏展开/模板递归实现、局部布局设计、编译错误修复、测试执行、A/B 脚本编写与数字回报、部分族的「不适用」判定与回退决策。

**结论**：现有实验是「人工提供完整规格 + Agent 按规格实现」的**工程执行**，不是「给 Agent 自然语言知识、由模型判断适用性并生成代码」的**知识应用**实验。它可以证明优化方法有效（15 族、53 加速点），但**不能证明代码大模型理解、选择和应用带适用条件的硬件知识**。这正是本轮必须补实验的原因。

## 4. 现有实验的混杂因素（不能作为 ACL 主实验）

1. 模型不统一：`hy4-flash-ioa` 与 `hy4-ioa` 混用。
2. 知识注入不统一但同质：所有组都拿到了预算公式与已知坑，没有 E0/E1/E2/E3 梯度。
3. 人工实时干预 27 次（含知识纠正、编译错误修复指令、收口要求）。
4. 工具权限与性能反馈对所有组开放，无隔离。
5. Token / 迭代 / 工具预算无上限、无记录口径（只有主会话累计值）。
6. 9–11 个 agent 并发上板，真机测量有已知污染。
7. 无独立重复运行、无随机种子/多次采样。
8. 无独立重复运行、无随机种子/多次采样（子 agent 轨迹实际可追溯，见 §2-B 补发现）。
9. **答案泄漏（从子 agent 推理链中证实）**：历史 agent 可直接读到 `docs/` 下的汇总文档。
   例如 `agent-9abca77d...` 的 reasoning 明确写着 "Note section 9.8 says 'gemm fp16/bf16/int8
   变体（15 文件）| 不适用 | 转换链锁 m2...'"；`agent-71738e2a...` 的 reasoning 在讨论
   `rvv_mathfun.h` 已有 m8 变体与 erf/gelu 的 spill 风险。也就是说**适用性结论与失败模式
   在生成前就已作为上下文可见**，不能作为模型独立判断适用性的证据。
   本轮 `SPEC.md` 已把 `docs/` 排除出被评估 Agent 的可访问范围，并设 `check_leakage.py` 红线扫描。

## 5. 缺失结果清单

| 缺失项 | 优先级 |
|---|---|
| 统一任务集（15 族 × 适用条件标签） | P0 |
| 知识库（含来源、无答案泄漏） | P0 |
| E0 vanilla / E1 doc / E2 普通知识 / E3 条件性知识 | P0 |
| 正确性 × 性能联合评价的结构化结果 | P0 |
| 失败轨迹结构化分类（9 类） | P0 |
| 串行真机测量协议与原始日志 | P0 |
| E4 上下文适配、seen/unseen 泛化 | P1 |
| 真机反馈开/关消融、多模型对比、token/工具成本 | P1 |
| 跨硬件/跨库、端到端网络 | P2 |

## 6. 成本估算（用于方案排期）

- 已有资产审计：已完成（本报告），无需重跑算子实验。
- 任务集 + 知识库 + prompt + 运行脚本：可从现有 82 族表、head 源码、190 测试与 A/B 脚本**组装**，主要成本是标注与去泄漏检查。
- 主实验 E0–E3 × 15 任务 × 独立重复 ≥3 次：需 ~180 次受控 Agent 生成；若每次含编译+测试+串行真机测量，真机部分必须串行，是主要时间瓶颈。
- 现有 oracle 结果（53 加速点 + 失败候选）可直接用作**评分标准**，不必重新搜索最优实现，显著降低评估成本。
- 子 agent 轨迹**已确认可追溯**（`subagents/*.jsonl`，34 文件/28MB），可直接用于失败轨迹分析与成本统计；新实验框架需沿用同样的落盘机制并加统一 schema。

> 本报告未修改任何原始实验记录、未选择性报告成功结果、未虚构模型行为。
> 所有数字来自 `git`、主会话 jsonl、`traces/`、板上结果文件与 `docs/` 汇总文档的只读统计。
