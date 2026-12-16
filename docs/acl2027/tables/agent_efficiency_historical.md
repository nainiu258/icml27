# Agent 效率与成本（历史轨迹，真实统计）

来源：`results/structured/historical_agent_metrics.json`（34 个 `subagents/*.jsonl` 逐文件统计）、
`historical_failure_taxonomy.json`、`trajectory_comparison.md`。
**这是历史工程实验的成本描述，不是 E0–E4 受控实验的结果**，不能用于知识增强的因果结论。

## 1. 全量分布（34 个 agent）

| 指标 | 中位数 | 最小 | 最大 | 合计 |
|---|---|---|---|---|
| 工具调用次数 | 13 | 1 | 189 | 2116 |
| reasoning 条数 | 9 | 0 | 134 | 1486 |
| prompt tokens | 585,590 | 21,949 | 24,572,887 | 225,592,236 |
| completion tokens | — | — | — | 1,028,762 |

分布极度右偏：多数 agent 是短命的（前 5 个 agent 因名字复用被后续启动覆盖、
或为早期审计/辅助任务），只有 8 个主力族跑到 124–189 次工具调用。
主会话另有 416 次 function_call、414 条 `rawUsage`、26 条 turn-metrics
（tokenDelta 合计 43,506,047、durationMs 合计 9,049,631）。

## 2. 成功族 vs 失败族（8 个主力 agent）

| 组 | n | 工具调用中位数 | 范围 |
|---|---|---|---|
| 成功族（6） | 6 | 159.5 | 124–189 |
| 全回归族（2） | 2 | 153.0 | 141–165 |

**结论**：成功与失败轨迹的成本几乎相同 —— 失败不是投入不足。
详细逐轨迹对比见 `results/structured/trajectory_comparison.md`。

## 3. 模型使用（混杂变量的真实证据）

| 模型 | main-session 次数 | subagent 轨迹次数 |
|---|---|---|
| `hy4-ioa` | 280 | 5569 |
| `hy4-flash-ioa` | 138 | 290 |

历史实验**混用两种模型**，这是 `01-audit-report.md` §4 列出的混杂因素之一；
本轮 `EXPERIMENT_CONFIG.md` 已把 `ACL_MODEL_ID` 统一固定为 `hy4-ioa`，
并由 `sample.json` 逐次记录实际值。

## 4. 工具调用构成（34 个 subagent 合计 2116 次）

| 工具 | 次数 |
|---|---|
| Bash | 1401 |
| Edit | 234 |
| Read | 194 |
| SendMessage | 50 |
| TaskUpdate | 47 |
| Write | 46 |
| TaskList | 42 |
| TaskOutput | 42 |
| TaskCreate | 35 |
| TaskGet | 22 |
| Grep | 3 |

## 5. 9 类失败原因命中（历史轨迹，保守关键词标注需人工复核）

| 类别 | 命中 |
|---|---|
| 数据布局改写错误 | 175 |
| 优化知识适用性判断错误 | 119 |
| 硬件事实理解错误 | 72 |
| 编译及工具使用错误 | 65 |
| 未能及时识别优化退化 | 53 |
| 性能反馈理解错误 | 47 |
| 代码上下文理解错误 | 24 |
| 多个优化约束之间协调失败 | 17 |
| 寄存器资源约束判断错误 | 14 |

逐条核对（`trajectory_comparison.md` §3–§4）显示主因是**硬件瓶颈 + 编译器限制**，
不是模型误解硬件事实；关键词命中只是线索，不能当作最终归因。

## 6. 对本轮实验的用途

- 作为 E0–E4 的**成本基线参照**（同一框架/模型下的历史成本量级）；
- 为 `classify_failures.py` 的 9 类与四分归因提供已标注的历史证据；
- 为「知识增强不减少探索成本、但应减少错误应用」这类假设提供可检验的对照。
