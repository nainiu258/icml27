# E0–E4 Prompt 模板说明

本目录含 5 个实验组的 prompt 模板与本文档。`E0.md`–`E4.md` 由**同一套骨架**加**组特定段**构成：
组间差异严格限于 `<!-- BEGIN_GROUP_SPECIFIC_SEGMENT -->` 与 `<!-- END_GROUP_SPECIFIC_SEGMENT -->`
两标记之间的内容；骨架（标记之外，含全部占位符、工具权限、预算、反馈设置、输出格式）在 5 个文件中逐行一致。
知识内容通过引用 `knowledge/` 文件填充，**不在 prompt 里复制具体答案**。

## 1. 占位符填充规则

| 占位符 | 填充来源 | 执行者 / 时机 |
|---|---|---|
| `{TASK_ID}` | 任务目录名 `T01`…`T15` | 固定运行框架在启动 Agent 前一次性填充 |
| `{GOAL}` | `tasks/{TASK_ID}/goal.md` 全文 | 同上 |
| `{SCOPE}` | `tasks/{TASK_ID}/scope.md` 全文 | 同上 |
| `{TEST}` | `tasks/{TASK_ID}/test.md` 全文 | 同上 |
| `{BENCH}` | `tasks/{TASK_ID}/bench.md` 全文 | 同上 |
| `{KNOWLEDGE}` | 见下表（各组不同） | 同上 |

- 前 5 个占位符的来源与措辞对所有组、所有任务完全相同（统一任务集四文件，见 SPEC.md 统一格式）。
- `{KNOWLEDGE}` 填充：读取对应 `knowledge/*.jsonl`，按文件顺序取每行 JSON 的 `text` 字段，以换行拼接。
- 组特定段中的「`{KNOWLEDGE}` 填充规则」是给运行框架的元数据；Agent 看到的是已填充后的最终文本，
  不读取 `knowledge/` 文件本身，也不读取 `docs/` 下任何文档（见骨架 §3 禁止项）。
- 骨架中的元叙述（如「由固定运行框架统一固定」）面向运行框架与评估端，不构成对 Agent 开放的路径。

各组 `{KNOWLEDGE}` 填充来源：

| 组 | 填充内容 |
|---|---|
| E0 | 空字符串 |
| E1 | `knowledge/K-doc.jsonl` 全部 `text` |
| E2 | `knowledge/K-plain.jsonl` 全部 `text` |
| E3 | `knowledge/K-cond.jsonl` 全部 `text` |
| E4 | `knowledge/K-cond.jsonl` 全部 `text` + `knowledge/K-adapt.md` 全文（流程段，追加注入） |

## 2. 组间差异矩阵

| 组 | 组标识 | 知识源 | 知识组织方式 | 附加机制 | 附加输出要求 |
|---|---|---|---|---|---|
| E0 | Vanilla | 无 | — | — | — |
| E1 | Documentation | `K-doc.jsonl` | 原始硬件文档（不含 ncnn 优化经验） | — | — |
| E2 | Optimization Knowledge | `K-plain.jsonl` | 无条件式经验陈述 | — | — |
| E3 | Conditional Knowledge | `K-cond.jsonl` | 同 id / 同基础事实 + 显式条件·不适用·检查项·验证 | — | — |
| E4 | Contextual Adaptation | `K-cond.jsonl` + `K-adapt.md` | 同 E3 | 先按任务上下文筛选、逐条采用/不采用及理由、再写代码 | 逐条知识筛选表 |

设计约束核对：

- E0 不含任何硬件事实、预算规则、已知坑、布局方案、适用判据或验证清单
  （对应 `01-audit-report.md` §3 中 30/30 prompt 被人工注入的反面教材）。
- E1 仅原始硬件文档，不含优化经验、适用判据或验证清单。
- E2 与 E3 的知识条目 `id` 一一对应、基础事实完全相同；差异**仅是知识组织方式**
  （E3 在基础事实段后追加条件段），E3 不多出任何额外硬件事实或经验条目。
- E4 的知识集合与 E3 完全相同，只增加 `K-adapt.md` 的「先筛选再生成」流程段；
  `K-adapt.md` 为自然语言流程、非额外知识条目。SPEC.md 允许 E4 的筛选流程段作为组间差异之一。
- 组特定段中「适用判据 / 验证清单 / 条件」等词仅用于**描述知识的组织方式**（是否显式含条件与清单），
  不是注入的判据或清单内容；这类词不出现在 E0。

## 3. 固定控制变量清单

骨架已逐行一致地落实以下各项（数值类由固定运行框架统一给定、对所有组相同，不写进 prompt 以免漂移）：

| 控制变量 | 落实位置 | 说明 |
|---|---|---|
| 基础模型及版本 | 运行框架 | 单一固定模型、记录 model id |
| Agent 框架与工具权限白名单 | 骨架 §3 | 允许读任务信息/白名单源码、编辑白名单源码、编译、跑 `{TEST}`、结构化输出；禁止 `docs/`、其他任务目录、`oracle`、网络、性能测量 |
| 原始代码版本 | 任务集 `src/`（`git` HEAD `71f73185`，SPEC 固定常量） | 各组一致 |
| 最大 Token / 最大迭代 / 最大编译·测试·测量次数 | 骨架 §4，运行框架硬拦截 | 取值对所有组、任务、重复完全相同，逐次落盘 |
| 编译与测试环境 | 运行框架固定工具链与选项 | 各组一致 |
| 性能反馈可用性 | 骨架 §5 | **所有组统一关闭真机性能反馈，只给正确性反馈**；`{BENCH}` 由评估端离线串行执行、结果不回传 |
| 输出格式要求 | 骨架 §7 | 适用性判断、改动摘要、编译/测试/测量结果三组一致；E4 额外逐条筛选表 |
| 随机性与独立重复 | 运行框架 | 每任务 × 每组 ≥3 次独立重复，记录采样参数 |
| 任务集 | 统一任务集（goal/scope/test/bench 四文件） | 15 族，各组一致 |

真机反馈开/关消融（`E3-feedback-on` vs `E3-feedback-off`）在主实验之外单独做，仅改变性能反馈开关，不与 E0–E4 主结论混算。

## 4. 去泄漏自检方法

红线清单（来自 `SPEC.md` §36–43、`01-audit-report.md` §3 与任务要求）：
`NCNN_RVV_*` 开关默认值、实测加速数字、具体最优预算点、`[k][g0..gL-1 packn]` 等交错方案字符串、
`docs/operator-progress.md` 与 `docs/register-aware-rvv-paper.md` 的汇总表内容、
`docs/rvv-register-aware-codegen.md` §9.8/§10.2 表格、开关名与 `__riscv_xtheadvector` 保护约定、
硬件事实数值（寄存器数 / VLEN / packn / 型号）、oracle 内容。

自检步骤与可复现命令（纯读、不写任何文件）：

```bash
cd docs/acl2027/prompts && python3 - <<'PY'
import re
B = "<!-- BEGIN_GROUP_SPECIFIC_SEGMENT -->"
E = "<!-- END_GROUP_SPECIFIC_SEGMENT -->"
N = ["E0","E1","E2","E3","E4"]
T = {n: open(n+".md", encoding="utf-8").read() for n in N}

# (1) 骨架一致性：剥离两标记及其间内容后逐行一致
sk = {n: T[n][:T[n].index(B)] + T[n][T[n].index(E)+len(E):] for n in N}
print("骨架逐行一致:", len(set(sk.values())) == 1)
print("组特定段两两不同:", len({T[n][T[n].index(B):T[n].index(E)] for n in N}) == 5)

# (2) 红线扫描（含加速数字）
RL = ["NCNN_RVV_","VLEN","vlenb","packn","C908","K230","L*NR","R_op",
      "m4/NR7","NR=14","PACK1TON_L","[k][g","spill","__riscv_xtheadvector",
      "operator-progress","register-aware-rvv-paper","32 个向量寄存器"]
for n in N:
    s = T[n]
    print(n, "红线:", [k for k in RL if k.lower() in s.lower()],
          "加速数字:", re.findall(r"\d+\.\d+\s*[×x]", s))

# (3) E0 去泄漏：硬件知识关键词与审计 §3 类别词必须为空
CAT = ["预算规则","适用判据","验证清单","已知坑","布局方案","交错方案","交错布局"]
hits = [k for k in RL+CAT if k.lower() in T["E0"].lower()]
print("E0 硬件知识关键词:", hits or "CLEAN")

# (4) 占位符完整
PH = ["{TASK_ID}","{GOAL}","{SCOPE}","{TEST}","{BENCH}","{KNOWLEDGE}"]
print("占位符完整:", all(all(x in T[n] for x in PH) for n in N))
PY
```

判据：

1. 骨架一致性为 True 且组特定段两两不同；
2. 5 个文件红线与加速数字均为空；
3. `E0` 硬件知识关键词为 `CLEAN`；
4. 6 个占位符在 5 个文件均出现；
5. 人工复核组特定段只出现 `knowledge/` 文件名与填充规则，不含任何知识条目 `text`、条件条款内容或答案数字，
   且骨架中不出现组名差异。

当前自检结果：骨架 sha256 前缀 5 文件同为 `a3a0f4244343`（78 行），组特定段两两不同，
6 个占位符齐全，红线与加速数字零命中，`E0` 硬件知识关键词零命中（CLEAN）。

## 反馈消融组

`E3-fb-on.md`：知识段 `{KNOWLEDGE}` 与 `E3.md` **完全相同**（K-cond 13 条），
唯一改变的**控制变量**是真机性能反馈开关。按文件逐行口径，`E3-fb-on.md` 与 `E3.md`
有 4 个 hunk / 20 行变化，涉及 §2（`{BENCH}` 描述）、§3（禁止项 3）、§4（预算行）、
§5（反馈段标题与正文）、§8（组标识与填充规则说明）；剥离组特定段后的骨架 sha 亦与主实验
`fa40a16f…` 不同（`0c733736…`）。这些改动均为「开启性能反馈」这一控制变量的连带表述与组标识，
**不是额外的实验变量**，但论文措辞不得写成「仅反馈段不同」或「骨架逐行一致」。
对应 `FEEDBACK_ABLATION_DESIGN.md`；`E3-fb-off` 复用主实验 `T01/E3/*`（同配置，不重复生成）。
组名需 `run_agent.sh` 的 `^E[0-4](-fb-(on|off))?$` 校验支持。
