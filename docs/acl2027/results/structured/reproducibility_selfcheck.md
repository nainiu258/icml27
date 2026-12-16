# ACL-2027 受控实验：可复现性与纪律自检（独立只读核验）

核验时间：2026-12-15（末次复核约 19:33）；核验范围：`docs/acl2027/` 全部交付物；核验方式：只读命令（`find`/`sha256sum`/`git show`/`grep`/`python3` 统计）、`bash -n`、`py_compile`（缓存写 /tmp）、`knowledge/check_leakage.py`。未修改任何已有文件，未运行任何生成新样本或真机测量的脚本，未读取 `results/oracle.json` 内容。

**核验期间上游快照持续变化（历史快照，重要前提）**：本次核验中，其他任务在 19:19、19:26–19:27 两轮重跑了 `evaluate.py`/`make_tables.py`/`make_paper_figures.py` 等，且 19:27 后仍有新样本落盘（`T01/E0/22`、`T01/E3/23` 等）。因此下文一律以**末次复核时的当前值**为准，并显式给出时间戳；这不是静态冻结快照。该段描述的是核验当时的收口批次情形，属**历史快照**；当前权威口径为 2026-12-15 **状态乙收口快照**：样本已冻结（除报告撰写外不再新增样本），最终定稿时以 `scripts/finalize_all.sh` 一键重跑全链路并复核 §7 的 14 项数值溯源（见 §9「状态乙收口后的复核」）。

## 总结论

按 8 节拆出 **40 个核验项：PASS 35 / FAIL 5**；8 节中 4 节全项 PASS、4 节含 FAIL（§3、§5、§6、§7）。任务集、知识库、脚本语法、人工复核纪律四类底座可靠；**FAIL 集中在「轨迹规范化产物与契约不符」「图表 caption 与所列 JSON 数据源的快照口径漂移」「消融 prompt 差异超出反馈段」「红线模式覆盖不全」**。

最重要的 3 个问题：

1. **轨迹规范化产物与脚本契约不符（§5，1 项 FAIL）**：58 个 `trajectory.jsonl` 全部只有 1 行（单个 `{"turn":1,...}` 大对象），58 个 `sample.json` 的 `turns` 全为 1，而 `num_turns`/`iterations` 为 41–312，**46 个样本 `turns != num_turns`**；`scripts/normalize_trajectory.py` 文档声明「每轮一条」。这是 reproducibility 章节必须披露的解析产物局限。
2. **快照竞态与残留口径漂移（§7，2 项 FAIL）**：19:27 重跑图表后，图 2/图 5 的过期数字已修复（当前 `N=54`、E2=6、Dev n=38、31/8/4、sd=0.139 均与上游一致）；但 Figure 4 caption 仍写 `v2 34/39 (87.2%)`、`v2 答案泄漏 5/39`，而 caption 所列数据源之一 `privilege_dual_metric.json`（19:24）现为 `v2 35/40 (87.5%)`、`5/40`。该差异已在 `figures_notes.md` §5 文档化为「按 `privilege_analysis.md` 的 v2/v3 队列为准」，属口径漂移而非绘图错误，但论文引用 caption 时须指明所用快照。另 `planned_grid_size=271` 与全文 225 网格（15×5×3）冲突。
3. **消融 prompt 差异超出「仅反馈段」（§3，1 项 FAIL）**：`E3-fb-on.md` 与 `E3.md` 有 4 个 hunk、9 删 11 增共 20 行变化，涉及 §2/§3/§4/§5/§8，剥离组特定段后的骨架 sha 也不同（`0c733736…` vs 主实验 `fa40a16f…`）。

其余需关注：`check_leakage.py` 只覆盖 `oracle.json` 字面串，未覆盖 `speedup_upper`/`feasible_budget_points`，且默认扫描根不含 `prompts/`（§6）。

---

## 1. 任务集

**核验命令**：`ls -d tasks/T*/ | wc -l`；`find tasks -type f | wc -l`；`wc -l tasks/INDEX.md`；`find tasks/T*/src -type f | wc -l`；逐文件 `sha256sum <f>` 与 `git show 71f73185:<rel> | sha256sum` 比较（`rel` = 去掉 `tasks/T*/src/` 前缀后的仓库相对路径），并用 `git cat-file -e 71f73185:<rel>` 排除「git 中不存在」的伪匹配。

**证据**：

- 15 个任务族目录（`T01`–`T15` 连续），`find tasks -type f` = **145** 文件；每族 = 5 个固定文档（`goal.md`/`scope.md`/`test.md`/`bench.md`/`meta.json`）+ src 文件，即 15×5 + 69 = 144，再加 `INDEX.md` = 145。
- `tasks/INDEX.md` 共 **21 行**，其中**15 行任务数据行**（第 5–19 行，T01–T15），另有标题、表头、分隔行与尾注。「15 行」按任务行口径成立。
- `find tasks/T*/src -type f` = **69**；逐族 3/3/3/3/6/3/5/6/6/6/6/6/5/2/6，与 `INDEX.md` 的「src 文件数」列逐族一致，合计 69。
- 全量 sha256 比对：**MATCH=69, DIFF=0, MISSING_IN_GIT=0, TOTAL=69**；`git cat-file -e` 也确认 69/69 路径存在于 `71f73185`。不一致文件：无。
- `71f73185` 为真实 commit（`vulkan: optimize cooperative matrix flash attention (#7283)`），基线可用。

**判定**：PASS（4/4 项：族数/文件数；INDEX 行数；69 文件逐字节一致；INDEX src 数与实存一致）。

## 2. 知识库

**核验命令**：`wc -l knowledge/K-*.jsonl`；`python3` 逐行 `json.loads` 比对 id 集合与 `text` 前缀；`cat knowledge/SOURCES.md`；`python3 knowledge/check_leakage.py`。

**证据**：

- `K-doc.jsonl` **11** 条、id `D01..D11`（全唯一）；`K-plain.jsonl` **13** 条、`K-cond.jsonl` **13** 条，id 均为 `k01..k13`（各 13 个唯一 id）。字段均为 `id/source/task_leakage_check/text`。
- id 集合相等（无 plain-only / cond-only）；`source` 与 `task_leakage_check` 逐条相同；`K-cond.text` **13/13** 以 `K-plain.text` 为前缀（基础事实逐字一致），其后追加 5–6 段条件与验证段（plain 60–102 字节，cond 451–609 字节）。例：`k01` 追加「优化目标/优化机制/适用条件/不适用条件/需检查的代码与硬件约束/需执行的验证操作」。
- `knowledge/SOURCES.md` 存在（7412 字节），含 K-doc 逐条来源表（D01–D11）、K-plain/K-cond 逐条来源表与去泄漏自检步骤。
- `python3 knowledge/check_leakage.py` 输出：`扫描根：.../knowledge`、`扫描根：.../tasks`；`PASS: 扫描 150 个文件、15 条红线模式，未发现红线内容。`；退出码 0。150 = knowledge 5 个可扫描文本 + tasks 145。

**判定**：PASS（4/4 项：条数与 id 集合；plain/cond 一一对应且基础事实一致；SOURCES.md 存在；去泄漏脚本输出）。

## 3. Prompt

**核验命令**：`sha256sum prompts/*`；Python 按 `<!-- BEGIN_GROUP_SPECIFIC_SEGMENT -->` / `<!-- END_GROUP_SPECIFIC_SEGMENT -->` 剥离组特定段后比较骨架与计算 sha256；`grep -nEi 'VLEN|LMUL|vlenb|RISC-V|intrinsic|寄存器|向量|spill|vsetvli|32 个|带宽' prompts/E0.md`；`diff -u prompts/E3.md prompts/E3-fb-on.md`。

**证据**：

- 文件齐备：`E0.md`（2a8f4fab…）、`E1.md`（0b675660…）、`E2.md`（6079aee…）、`E3.md`（29a2ebd1…）、`E4.md`（0ed19536…）、`E3-fb-on.md`（4db99a6d…），另 `README.md`（b98a5882…）。
- 骨架（标记之外 79 行、5176 字节）在 E0–E4 **逐行一致**；**共享骨架 sha256 = `fa40a16fc38689cfb1e647f3e9b8090292fae475363bf0721286e272269ba66f`**（E0/E1/E2/E3/E4 全部相同）。组特定段分别为 10/10/10/12/22 行，两两不同。
- E0 硬件知识扫描：仅命中标题「算子向量化优化任务」与正文「向量化实现的性能」两处通用措辞，**无** VLEN/LMUL/vlenb/RISC-V/intrinsic/寄存器数/spill/vsetvli/32 个向量寄存器等硬件事实数值，组特定段明确 `{KNOWLEDGE}` 填充为空字符串。
- `E3-fb-on.md` vs `E3.md`：**4 个 hunk，9 行删除 / 11 行新增（20 行变化）**，行号 `@@ -19,7 +19,7 @@`（§2 `{BENCH}` 描述）、`@@ -35,7 +35,7 @@`（§3 禁止项 3）、`@@ -45,19 +45,19 @@`（§4 预算行 + §5 反馈段）、`@@ -80,10 +80,10 @@`（§8 组标识与填充规则说明）。剥离组特定段后的骨架 sha 为 `0c733736374341187a19293556964c5d6002ff904365cc5f323b520e3b23a5dc`，与主实验骨架不同（骨架差异 5 处：§2 第 22 行、§3 第 38 行、§4 第 48 行、§5 第 54 行标题、§5 第 56–60 行正文）。

**判定**：PASS 3 项（文件齐备；E0–E4 骨架逐行一致并记录 sha；E0 不含硬件知识）；**FAIL 1 项**——「E3-fb-on 与 E3 仅反馈段不同」不成立：差异延伸至 §2/§3/§4/§8 且骨架 sha 不同。说明：这些改动在语义上都是「开启性能反馈」这一控制变量的连带修改，但按文件逐行口径不能称作「仅反馈段不同」，论文措辞需限定。

## 4. 脚本

**核验命令**：`for f in scripts/*.sh; do bash -n "$f"; done`；`python3` 调 `py_compile.compile(..., cfile='/tmp/acl2027_pycache*/...')` 覆盖 `scripts/*.py` 与 `figures/make_paper_figures.py`、`figures/plot_paper.py`、`knowledge/check_leakage.py`；`find ... -name '*.pyc' -newermt ...`。

**证据**：

- `scripts/*.sh` **6 个**，`bash -n` 全 PASS：`build_task.sh`、`eval_t01_code.sh`、`run_agent.sh`、`run_agent_v3.sh`、`run_bench_serial.sh`、`run_grid.sh`；SH_FAIL=0。
- 末次复核时 `scripts/*.py` 为 **12 个**（19:23 新增 `privilege_dual_metric.py`）+ 3 个指定/附带脚本 = **15 个**，`py_compile` 全 PASS（PY_TOTAL=15, PY_FAIL=0）：`make_paper_figures.py`、`plot_paper.py`、`check_leakage.py`、`classify_failures.py`、`coverage_table.py`、`evaluate.py`、`launch_agent.py`、`make_tables.py`、`normalize_trajectory.py`、`power_stopping_rule.py`、`privilege_dual_metric.py`、`render_prompt.py`、`statistical_power.py`、`statistical_power_deep.py`、`summarize_bench.py`。
- 缓存全部落在 `/tmp`，核验后仓库内无新增 `.pyc`。仓库中已存在 `scripts/__pycache__/`、`figures/__pycache__/`（10 个 `.pyc`，为核验前既有文件，本次未改动）。

**判定**：PASS（3/3 项：bash -n；py_compile；无仓库污染）。

## 5. 结果完整性

**核验命令**：`find results/raw -name <file> | wc -l`；Python 遍历 `results/raw/*/*/*/sample.json` 检查同目录 `trajectory.jsonl`、`status`、`num_turns`、`turns`，并统计 `trajectory.jsonl` 行数。

**证据**（末次复核时）：

- `sample.json` **60**、`trajectory.jsonl` **58**、`bench_summary.json` **32**（位于 `results/raw/<TASK>/<GROUP>/<REPEAT>/`）。`status` 分布：`ok` 42、`privilege_violation` 13、`wall_timeout` 3、`missing_trajectory` 2。核验开始时为 58/56/30，期间新增 2 个样本，故计数为动态快照。
- 有 `sample.json` 但缺 `trajectory.jsonl` 的 **2 个**（如实列出，未修改）：
  - `results/raw/T05/E3/16/sample.json`（`status=missing_trajectory`、`agent_generated=false`、`sample_kind=evaluation_side_fixed_version`）
  - `results/raw/T05/E3/21/sample.json`（`status=missing_trajectory`、`agent_generated=false`、`sample_kind=evaluation_side_oracle_point_implementation`）
  两者 `note` 已明确声明「不含 trajectory.jsonl 等 Agent 运行产物、不计入 Agent 统计」，属已知的评估端样本，不是静默缺口。
- **`status=ok` 且 `num_turns<=1` 的样本：0 个**。12 个 `num_turns=1` 的样本状态全为 `privilege_violation`（11）或 `wall_timeout`（1），对应 `trajectory.jsonl` 均 1 行，属合理终止记录而非解析假象。
- **额外发现的可疑解析产物（FAIL）**：58 个 `trajectory.jsonl` 的**行数全为 1**（`Counter({1:58})`），单个记录为 `{"turn":1, "reasoning":..., "tool_calls":...}` 大对象（如 `T01/E0/19/trajectory.jsonl` 1 行 1114012 字节）；58 个 `sample.json` 的 `turns` 字段**全为 1**，而 `num_turns`/`iterations` 为 41–312，**46 个样本 `turns != num_turns`**（另 12 个两者同为 1）。`scripts/normalize_trajectory.py` 文档声明输出「`trajectory.jsonl` 每轮一条」。`trajectory.native.jsonl` 58 个齐全，`trajectory_schema=stream-json` 58 个、2 个手工样本为 None。

**判定**：PASS 3 项（计数；缺轨迹样本如实标注；`status=ok && num_turns<=1` 为 0）；**FAIL 1 项**——规范化轨迹与「每轮一条」契约不符，`sample.json.turns=1` 与 `num_turns` 系统性不一致（46 例），需按解析产物局限披露。

## 6. 评估端 oracle 隔离

**核验命令**：`grep -rn -F 'oracle.json' tasks knowledge prompts`；同法搜 `speedup_upper`、`feasible_budget_points`、`oracle`、`加速上界`、`可行预算点`；`grep -rl -E 'speedup_upper|feasible_budget_points' . --exclude=oracle.json`；`python3 knowledge/check_leakage.py prompts`；通读 `knowledge/check_leakage.py` 的 `RED_LINES` 与 `DEFAULT_ROOTS`。

**证据**：

- `oracle.json`、`speedup_upper`、`feasible_budget_points` 在 `tasks/`、`knowledge/`、`prompts/` 中**命中 0 个文件**（末次复核仍为 0/0/0）。`oracle` 单独命中 9 个文件，均为禁止性表述：E0–E4/E3-fb-on 骨架 §3「禁止访问 … `oracle`」、README 控制变量表与红线清单、SOURCES.md 去泄漏说明，以及 `check_leakage.py` 自身的模式字面串。**未把 oracle 标签写入任何 Agent 可见输入目录**。
- `results/oracle.json` 存在（5192 字节，2026-12-14 13:44），本次仅取元数据、未读取内容。
- 关键词仅出现在评估端/结果文档中：`ACL2027_CONTROLLED_STUDY.md`、`DELIVERY_STATUS.md`、`RESULTS_SUMMARY.md`、`scripts/privilege_dual_metric.py`、`results/structured/{cases,new_family_cases,t05_fix_notes,t05_long_notes,t05_oracle_notes,t05_runner_notes}.md`、`results/raw/T05/E3/21/sample.json`，共 11 个文件；prompt 骨架明令禁止 Agent 访问 `docs/` 与 oracle，故不构成输入泄漏。
- `check_leakage.py` 的 15 条红线中，`("oracle 内容", r"oracle\.json")` **覆盖 `oracle.json`**；具体配置类另覆盖 `NCNN_RVV_`、`[k][g`、`g0..g`、`PACK1TON`、`m\d+/NR\d`、`NR=\d`、`NR\d`、`L=\d`、`LMUL=\d`、加速比数字/区间、百分比提升、内部汇总文档名、`_ab*_result.txt`。
- **覆盖缺口**：红线中**没有** `speedup_upper` 与 `feasible_budget_points` 字面模式（也无泛化的 oracle 键名模式）；`DEFAULT_ROOTS = [HERE, HERE.parent/"tasks"]` **不含 `prompts/`**。把扫描器显式指向 `prompts/` 得到 `FAIL: 命中去泄漏红线 11 处（扫描 7 个文件）`，全部落在 `prompts/README.md` 第 78–100 行的「红线清单/自检脚本」示例文本（如 `NCNN_RVV_`、`[k][g`、`m4/NR7`、`PACK1TON_L` 等），属说明性列举而非注入给 Agent 的内容，但说明默认 `PASS` 的覆盖范围有限。

**判定**：PASS 2 项（三目录 0 引用；`oracle.json` 红线模式存在）；**FAIL 1 项**——红线模式未覆盖 `speedup_upper`/`feasible_budget_points`，默认扫描根也未含 `prompts/`；当前隔离结论由本次 grep 独立验证，而非脚本保证。

## 7. 图表数值溯源（6 张 SVG + 14 项数值）

**核验命令**：`find figures -name '*.svg' | wc -l`（6）、`find figures -name '*.csv' | wc -l`（16）；通读 `results/structured/figures_notes.md` 与 `figures/paper_figures.md`；Python 逐项比对 `results/structured/{metrics,privilege_dual_metric,statistical_power,statistical_power_deep,power_stopping_rule}.json` 与 `figures/fig*_data.csv`、`tables/*.md`、`figures/main_by_group.csv`、`figures/generalization_by_split.csv`；`stat -c '%y %n'` 比对时间戳。**末次复核按 19:26–19:27 重跑后的当前快照重新逐项核对**（首次核对时的 3 项过期数字已由 19:27 重跑修复）。

**证据**：6 张 SVG 齐备（`fig1_speedup_ci`、`fig2_main_rates`、`fig3_feedback_ablation`、`fig4_privilege_dual`、`fig5_coverage_generalization`、`fig6_statistical_power`），8 个 `fig*_data.csv` 与 16 个 CSV 齐备。

| # | 文档声称（figures_notes.md / paper_figures.md，19:27 版） | 当前权威值（末次复核） | 判定 |
|---|---|---|---|
| 1 | seed=20270101, bootstrap=10000, 置换=20000 | `statistical_power.json`: 20270101/10000/20000 | PASS |
| 2 | 各组 n=2–9 | `sp.json` groups: 2,2,3,9,2 | PASS |
| 3 | 图 1 五组 median/ci_lo/ci_hi（15 值） | `fig1_speedup_ci_data.csv` 与 `sp.json` 三位小数全等（E2 现为 n=3, 1.176/1.166/1.432） | PASS |
| 4 | 图 1 IQR 五值 | `tables/main.md` IQR 行 0.197/0.044/0.133/0.170/0.004 与 `fig1` CSV 一致 | PASS |
| 5 | 图 2 组规模 E0=11,E1=3,E2=6,E3=30,E4=4；功能正确性 N=54 | `metrics.json design.N=54`，by_group 分母 11,3,6,30,4 | PASS |
| 6 | 图 2 五组四项率 | `fig2_main_rates_data.csv` 与 `main_by_group.csv` 逐格一致（0 处差异） | PASS |
| 7 | Not a full 271-cell grid | `metrics.json design.planned_grid_size=271` | PASS（但见下注） |
| 8 | 严格口径五组最终生成正确率均 0.000 | `metrics.json` by_group `final_generation_correct.rate` 全 0.0 | PASS |
| 9 | 图 3 fb-on 1.343/1.511/1.496、fb-off 1.084/1.176/1.183/1.192/1.607、中位数 1.496/1.183、净 +0.313 (+26.5%) | `tables/ablation.md` 与 `fig3_feedback_ablation_data.csv` 逐项一致 | PASS |
| 10 | 图 4 `v2 34/39 (87.2%)` vs `v3 0/10` 内容访问 | `privilege_dual_metric.json`（19:24）：v2 **40 样本 / 35 内容访问 (87.5%)**，v3 10/0；caption 的 34/39 来自 `privilege_analysis.md`（17:10）的 v2/v3 历史队列 | **FAIL（快照口径漂移）** |
| 11 | 图 4 三口径 0/10、5/10、0/10 与 `v2 答案泄漏 5/39` | v3 三口径与 JSON 完全一致；v2 `answer_leak=5`，但 JSON 分母为 **40**（caption 用 39） | **FAIL（同上，v3 无误）** |
| 12 | 图 5 15 族 / 60 样本 / 23 测速 / T01=39 | `tables/task_coverage.md`「覆盖族数：15/15；总样本 60；总测速 23」与 `fig5_coverage_data.csv` 一致 | PASS |
| 13 | 图 5 Dev n=38、compile 0.553/0.625、effective 0.579/0.143、degradation 0.158/0.000、median 1.171/1.187 | `fig5_generalization_data.csv` 与 `generalization_by_split.csv` 逐格一致 | PASS |
| 14 | 图 6 31/8/4、sd=0.139、18 测速、10 对、min p=0.090、E2→E3 Δ=-0.000/p=1.000 | `sp.json`: 31/8/4、0.139299、Σn=18、min p=0.090045、Δ=-0.000235/p=1.0；`figures_notes.md` §5 亦写 18 个测速样本 | PASS |

- 时间戳证据：首轮核对时图表/notes 为 18:55、上游 19:19，出现 N=50/E2=4/Dev n=34 与 `fig2`/`fig5` CSV 的 3 处过期数字；19:26–19:27 上游与图表被再次重跑（`metrics.json` 19:26:47、`tables/main.md`/`main_by_group.csv` 19:26:50、`statistical_power.json` 19:26:51、6 张 SVG 与 `fig*_data.csv`/`figures_notes.md`/`paper_figures.md` 19:27:00），上述 3 项已修复。但 19:27 之后仍有新样本写入（如 `T01/E0/22` 19:27:33、`T01/E3/23` 在运行），**该时点仍非冻结快照（历史快照）**；当前样本已冻结，权威数字由 `scripts/finalize_all.sh` 的「权威数字快照」输出给出。
- Figure 4 差异说明：`figures_notes.md` §5 已明确写「越权双口径按 `privilege_analysis.md` 的 v2/v3 队列为准（v2 34/39, v3 0/10）；`privilege_dual_metric.json` 核对为 v2 35/40, v3 0/10」，`fig4` 只读 `privilege_analysis.md` 的结果表（JSON「仅核对，不用于绘图」）。因此第 10/11 项是**已文档化的两个快照口径**与 caption 所列数据源不一致，属严格口径下的 FAIL，不是绘图脚本算错。
- 附带口径冲突（非 14 项之一；历史快照，已由 §9 ⑤ 修复为 `planned_grid_size=225`、`enumerated_grid_size=278` 另记）：`metrics.json design.planned_grid_size=271`、`tables/main.md`/`metrics_summary.md` 写「15 任务 × 5 组 × 3 重复 = 271」，而 `power_stopping_rule.json full_grid_crossref.documented.design_grid=225`（15×5×3=225），`full_grid_gap.md`/`ACL2027_CONTROLLED_STUDY.md` 也用 225 网格；`figures_notes.md` §5 亦提示 18 个测速样本与 `DELIVERY_STATUS.md` 叙述需核对。

**判定**：PASS 12 / **FAIL 2**（第 10、11 项）；图 1/2/3/5/6 的所有数值与当前 JSON/表格一致。

## 8. 纪律检查

**核验命令**：Python 抽取全部 `sample.json` 的 `manual_review`；`ls -l results/structured/{failure_review.md,new_family_review.md,failures.json}`；`grep -rn '证明无差异\|未检出差异' --include='*.md' --include='*.json' .`；`grep -rn '严格零路径枚举\|已验证\|全样本达成' --include='*.md' .`；抽读复核文档。

**证据**：

- 抽查（实际全量核对）**19 个** `sample.json` 带 `manual_review` 字段：19/19 有非空 `reason`、`effect`，19/19 有 `evidence` 非空列表（每条 2–4 项，指向 `compile.log`、`final_output §3`、`trajectory.jsonl`、`agent.native.jsonl` 等具体证据），并记录 `auto_value(s)`/`review_value(s)` 与原值不改写。示例：`T01/E2/24`、`T04/E3/13`、`T07/E3/13`、`T12/E3/2`、`T14/E3/13` 均给出「自动 test_ok=True 为 `TEST_HINTS` 关键词解析假象」及证据链。
- `results/structured/failure_review.md`（4268 字节）、`new_family_review.md`（9414 字节）与自动分类 `failures.json` **并列保留**；`failure_review.md` 开头明确「自动结果保留在 `failures.json` 不覆盖，两者并列报告」，并配 `failure_review.json`；`new_family_review.md` 明确「只改 `sample.json` 的 `manual_review` 字段，自动值与原始轨迹一律保留」，列出 9 族逐族依据。
- 「未检出差异 → 证明无差异」误用：**0 处**。含「证明无差异」的 7 个文件（`statistical_power_deep.{json,md}`、`full_grid_gap.md`、`power_stopping_rule.{json,md}`、`DELIVERY_STATUS.md`、`ACL2027_CONTROLLED_STUDY.md`）全部为否定式表述（「未检出差异 ≠ 证明无差异」「不是『证明无差异』」「不得把…表述为…证明无差异」）。
- 「严格零路径枚举已在全部样本验证」宣称：**0 处**。`privilege_analysis.md`「不得宣称『严格零路径枚举已在全部样本上验证』」；`v5_verification.md`「部分达成、不宣称已达成」；`DELIVERY_STATUS.md`「严格零路径枚举未在全样本达成（v5 部分达成）」；`LIMITATIONS.md`、`EXPERIMENT_CONFIG.md`、`figures_notes.md` §4 Figure 4、`ACL2027_CONTROLLED_STUDY.md` §⑥ 均写「配置层面可达、真实样本 1/2 完全零证据」「按 v2/v3/v4/v5 分层并列报告三口径」。当前实际为部分达成，文档口径一致。

**判定**：PASS（4/4 项：manual_review 证据；复核文档并列保留；无「证明无差异」误用；无「全样本严格零路径枚举」虚报）。

---

## 需要 team-lead 处理的事项

1. **定稿前先冻结再重跑一次全链路（历史快照，已由状态乙收口处理）**：核验期间 19:19 / 19:26–19:27 两轮重跑、19:27 后仍持续落新样本，`metrics.json`/`statistical_power.json`/`privilege_dual_metric.json`/表格/图表的 mtime 不一致。冻结后按 `evaluate.py` → `make_tables.py` → `statistical_power*.py` → `coverage_table.py` → `make_paper_figures.py` 顺序重跑，并用本报告 §7 的 14 项表复核；该项现由 `scripts/finalize_all.sh` 按固定顺序统一执行（team-lead 已运行、FAILED=0），样本已冻结，最终定稿时再运行一次即可复核数值溯源。
2. **统一 Figure 4 的快照口径**：caption 写 `v2 34/39 (87.2%)`、`答案泄漏 v2 5/39`（来自 `privilege_analysis.md` 的 v2/v3 历史队列），而所列数据源 `privilege_dual_metric.json` 现为 `35/40 (87.5%)`、`5/40`。建议在 caption 中显式标注「v2/v3 历史队列快照，v4/v5 分层另报」，或重跑 `privilege_analysis.md` 后统一；勿把两个分母混用。
3. **统一 271 与 225 网格口径**：`metrics.json design.planned_grid_size=271` 与「15×5×3=271」算术不符（15×5×3=225），停止判据与全文用 225。需说明 271 的来源与含义，或并列说明二者不同口径。
4. **披露轨迹规范化局限**：58 个 `trajectory.jsonl` 单行、`sample.json.turns=1` 与 `num_turns=41–312`（46 例不符）属解析产物，与 `normalize_trajectory.py`「每轮一条」契约不符。reproducibility 章节应说明该字段口径，或由负责人重跑规范化（不得改写原始 `trajectory.native.jsonl`）。
5. **收窄消融 prompt 的表述**：把「`E3-fb-on` 与 `E3` 仅反馈段不同」改为「除反馈开关及其连带的白名单/预算/组标识表述外其余一致」；如需严格「仅组特定段不同」，需把 §2/§3/§4 的连带差异移入组特定段并复验骨架 sha。
6. **补强红线模式与扫描范围**：在 `knowledge/check_leakage.py` 的 `RED_LINES` 增加 `speedup_upper`、`feasible_budget_points` 等 oracle 键名模式，并把 `prompts/` 纳入 `DEFAULT_ROOTS`；`prompts/README.md` 的红线字面清单需标注为说明性文本以免新扫描误报。当前无实际泄漏，该项为防御性建议。
7. **保持 2 个 `missing_trajectory` 样本的排除口径**：`T05/E3/16`、`T05/E3/21` 已正确标注 `agent_generated=false`、`status=missing_trajectory`，勿在汇总或重跑时误计入 Agent 样本数。

## 9. 复核后处理记录（team-lead，2026-12-15）

本节记录上述 5 项 FAIL 在复核后的处理方式；**原始实验记录未改**，只修脚本层
缺陷与叙述口径，并保留快照漂移的并列报告。

| 原 FAIL | 处理 | 证据 |
|---|---|---|
| ① `turns=1` 与 `num_turns` 不符 | 不重跑既有样本归一化（避免改写 sample.json）；在 `scripts/normalize_trajectory.py` 文档串与 `LIMITATIONS.md` §9 明确两者为不同口径、评估端只用轨迹存在性作分母过滤 | `scripts/normalize_trajectory.py` 输出说明；`LIMITATIONS.md` §9 |
| ② Figure 4 caption 34/39 与 JSON 35/40 漂移 | 明确 caption 采用 `privilege_analysis.md` 的 v2/v3 历史队列快照（39/10），当前分层（40/10 + v4/v5）另报，分母不混用 | `figures_notes.md` §4 Figure 4「数据快照说明」与 §5；`results/structured/privilege_dual_metric.md` |
| ③ `E3-fb-on` 差异超出「仅反馈段」 | 把 `prompts/README.md` 改为逐行口径的准确描述（4 hunk / 20 行、骨架 sha 不同、连带表述非额外变量） | `prompts/README.md`「反馈消融组」；`LIMITATIONS.md` §9 |
| ④ 红线未覆盖 oracle 键名、默认不扫 prompts | `knowledge/check_leakage.py` 增 1 条 oracle 键名模式（共 16 条）并把 `prompts/` 纳入默认根；`prompts/README.md` 说明性清单显式排除并注明原因 | `python3 knowledge/check_leakage.py` → PASS 156 文件 / 16 模式 |
| ⑤ `planned_grid_size=271` 与 225 冲突 | `evaluate.py` 的 `design.planned_grid_size` 固定为 15×5×3=225，另记 `enumerated_grid_size` 与口径说明；`make_tables.py` 主表、`metrics_summary.md` 同步 | `metrics.json design`；`tables/main.md` 表头；`metrics_summary.md` |

另：`power_stopping_rule.py` 的硬编码「状态乙 / 已结论性关闭」文字已改为数据驱动
（新增 E2/25 测速后 C3 为真、状态丙），避免在新数据下虚报结论。该**状态丙为历史中间态**：
按判据补齐 `T01/E2/27`–`32` 后判据重新收敛为状态乙，仍由数据驱动生成而非硬编码回填。
详见 `LIMITATIONS.md` §9 与 `DELIVERY_STATUS.md`「收口批次」/「状态丙后的继续填格子」段。

### 状态乙收口后的复核（2026-12-15）

补格批次 `T01/E2/27`–`32` 共 6 个真实 Agent 样本 + 6 次官方串行 A/B
（含 `T01/E2/32` 0.8224× 的**真实退化**，已完整纳入分母，未选择性剔除、未虚构模型行为）
把预注册判据推进到 `power_stopping_rule.json` 的 `stopping_rule.state=乙`、
`stop=True`、C1/C2/C3 全假、`full_grid_crossref.decision` 结论性关闭、
`sensitivity.robust=true` 与四组敏感性稳健；中间状态丙保留为历史快照
（`DELIVERY_STATUS.md`、`full_grid_gap.md` §6、`LIMITATIONS.md` §9）。
**上述 5 项 FAIL 记录与其处理证据原样保留、不删除。**

- **已修的脚本层硬编码**：`scripts/power_stopping_rule.py` 的 `core_conclusion`
  （omnibus p、显著性与组内方差占比改为数据驱动）、C1–C4 判据表、C2 文本
  （逐 n 的 A/B CI 排除 0 情况由 `c2_checks` 生成）、§7 交叉引用
  （`state`/`state_argument`/`decision`/`why_grid_would_not_help` 随数值生成）、
  LOO 折数与「整体稳健 / 不稳健」结论（由 `len(loo)`、`loo_above_mde`、`sensitivity.robust`
  决定），不再出现「A/B CI 全部跨 0」「均 ≫ Δ_obs」等与新数据矛盾的硬编码；
  `criterion_d_task_imbalance.answer` 现按 `comp`/`comp3`/`e2`/`e3`/`non_t01_e3`
  生成（「E2 的 9/9 测速样本全为 T01，E3 的 9 个含 T01×5 与非 T01 4 个」）；
  `scripts/statistical_power_deep.py` 的 S1 claim 现按 `sample_scope.n_measured_speedup`
  生成（「在 24 个 correct_code 且有串行 A/B 测速的样本上…」）、U3 claim/reason 现按
  `multiple_comparison_correction` 生成（Bonferroni 0.383 / BH 0.383 / 最小原始 p 0.038），
  U1/U6/U8/U9/U10/U11 `reason` 亦改为引用实测值；早期叙述里的 16/16、16 个样本、
  `Δ=+0.008`、`p=0.932` 不再作为当前权威值写入（仅保留在 `power_stopping_rule.json` 的
  `numeric_reconciliation.note` 与明确标注的历史快照中作对照）。上述 S1/U3 叙述硬编码
  已全部修为数据驱动并重跑 `scripts/finalize_all.sh`（FAILED=0），对应
  `power_stopping_rule.{json,md}` 与 `statistical_power_deep.{json,md}` 已刷新。
- **新增统一刷新入口**：`scripts/finalize_all.sh`（冻结样本后按固定顺序重跑
  去泄漏扫描 → 指标 → 失败分类 → 表格 → 统计效力 → 停止判据 → 覆盖表 →
  三口径越权 → 论文图 → 脚本语法自检 → 权威数字快照），纯本地重算，
  不跑真机、不生成新样本、不 commit；team-lead 已运行且 FAILED=0，
  本报告 §7 的 14 项数值溯源改由该入口复核；如再有新样本落盘须重跑一次。
- **去泄漏脚本当前状态**：`python3 knowledge/check_leakage.py` 实跑
  `PASS: 扫描 156 个文件、16 条红线模式，未发现红线内容`，退出码 0
  （16 条 = 原 15 条 + oracle 键名模式；默认扫描根含 `prompts/`），与 §9 ④ 的处理证据一致。
- **纪律声明不变**：不改原始记录、不选择性报告成功结果、不虚构模型行为；
  `T01/E2/32` 的 0.8224× 是真实退化且已完整纳入分母；
  「未检出差异 ≠ 证明无差异」，C4 与 U1–U11 因果识别局限单列，
  不得宣称全网格 225 已完成（61/225 为代表性子集）。
