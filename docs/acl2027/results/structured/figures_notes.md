# 论文图表生成说明与 Figure Captions

生成时间：2026-12-15 22:08；共 6 张图：`fig1_speedup_ci.svg`, `fig2_main_rates.svg`, `fig3_feedback_ablation.svg`, `fig4_privilege_dual.svg`, `fig5_coverage_generalization.svg`, `fig6_statistical_power.svg`。

## 1. 绘图方式与环境（matplotlib 版本 / 所用绘图方式）

- 默认环境 `python3` = Python 3.10.12，`import matplotlib` 失败：`ModuleNotFoundError: No module named 'matplotlib'`，
  `numpy` 亦不可用；直接运行 `python3 figures/plot_paper.py` 会在 `import matplotlib` 处报错。
- 检查到临时依赖目录 `/tmp/opencode/ablation-plot-deps` 含 **matplotlib 3.10.9 + numpy 2.2.6**；
  在临时副本目录以 `PYTHONPATH=/tmp/opencode/ablation-plot-deps python3 plot_paper.py` 可跑通并生成 4 张 PNG，
  但中文标签会触发 `Glyph ... missing from font(s) DejaVu Sans` 警告（字体缺字），且该依赖位于 `/tmp`、不可复现。
- 因此正式交付图**改用纯 Python 标准库生成 SVG 矢量图**（`xml`/`csv`/`json`/`re`/`html` 等，无第三方依赖、无字体缺字风险），
  标签统一用 ASCII 英文，必要的中文口径名以 UTF-8 文本并列标注；矢量图可直接用于论文排版。
- 生成脚本：`figures/make_paper_figures.py`；每张图内嵌 caption（Source / Caveat 行），与本文 §4 的 caption 完全一致。

## 2. 数据读取路径（全部数值来自既有 json/md/csv，无编造）

| 图 | 读取路径 | 取用字段 |
|---|---|---|
| 1 | `results/structured/statistical_power.json`, `tables/statistical_power.md`, `tables/main.md`, `figures/main_by_group.csv` | groups.n/median/ci_lo/ci_hi；加速比 IQR |
| 2 | `tables/main.md`（由 `scripts/make_tables.py` 从 `results/structured/metrics.json` 生成），`figures/main_by_group.csv`, `figures/correctness_by_group.csv`, `results/structured/metrics.json` | 5 组四项率、各组 N、design.planned_grid_size |
| 3 | `tables/ablation.md`（真机反馈开/关） | fb-on/fb-off 逐样本加速、中位数、净效应 |
| 4 | `results/structured/privilege_analysis.md`（结果表 + 第三口径），`results/structured/privilege_dual_metric.json`（仅核对，不用于绘图） | v2/v3 样本数、内容访问/仅路径枚举/无越权、v3 内容访问 0/10、答案泄漏 0/10 |
| 5 | `tables/task_coverage.md`, `tables/generalization.md`, `figures/generalization_by_split.csv` | 15 族样本/测速数；两划分的率与加速中位数 |
| 6 | `results/structured/statistical_power.json`, `tables/statistical_power.md` | n_per_group_for_delta_0.1/0.2/0.3、pooled_generation_sd、pairs E2→E3 |

交叉校验由脚本 `load_data()` 中的断言完成：main.md 与 main_by_group.csv 一致；generalization.md 与 generalization_by_split.csv 一致；
task_coverage.md 的「总样本/总测速」与逐行求和一致；privilege_analysis.md 表内 3 类计数之和 = 样本数且百分比自洽；
statistical_power.json 的三点效力值出现在 statistical_power.md 的叙述中；ablation.md 的中位数差 = 净效应。

## 3. 复现命令

```bash
cd /data/workspace/chenpengfei/ncnn/docs/acl2027
python3 figures/make_paper_figures.py        # 6 SVG + 配套 CSV + paper_figures.md + figures_notes.md
python3 -m py_compile figures/make_paper_figures.py   # 语法检查
# 可选：验证原脚本在有 matplotlib 的环境下是否可运行（仅检查，不作为交付图）
# PYTHONPATH=/tmp/opencode/ablation-plot-deps python3 figures/plot_paper.py
```

刷新上游数据后重跑第一条命令即可同步所有图与 caption；脚本不修改任何上游表格/JSON，不跑真机、不 commit。

## 4. Figure captions（数据来源、口径与局限）

### Figure 1. Speedup median with bootstrap 95% CI by group (E0-E4)

- 文件：`figures/fig1_speedup_ci.svg`；对应论文小节：§3 核心对照实验 / §5 评价指标 / §6 真机噪声控制协议。
- 数据来源：results/structured/statistical_power.json; tables/statistical_power.md; tables/main.md; figures/main_by_group.csv。
- 配套数值 CSV：`figures/fig1_speedup_ci_data.csv`。

**Caption（与图内一致）**

> Source: results/structured/statistical_power.json (groups: median / ci_lo / ci_hi / n); figures/main_by_group.csv; tables/main.md (IQR).
> Caveat: n=2-9 timed samples per group; this bootstrap CI does not include
> generation-to-generation randomness (LIMITATIONS.md Sec. 5b/7); CI width is not a between-group significance test (Sec. 10).

**口径与局限**

- 口径：仅纳入通过正确性验证且有串行 A/B 测速的样本；bootstrap 95% CI（seed=20270101, bootstrap=10000）为报告值，未重新抽样。
- 阈值线 1.05× 取自 02-experiment-plan.md §5「有效优化成功率」定义；1.00× 为无变化基线。
- 局限：CI 不含生成间随机性，各组 n 仅 2–9；组间差异须以 tables/statistical_power.md 的置换检验为准（见 Figure 6）。
- IQR 数据同表列出于 fig1_speedup_ci_data.csv，不画入图中以免与 bootstrap CI 混淆。

### Figure 2. Main-experiment rates by group (E0-E4)

- 文件：`figures/fig2_main_rates.svg`；对应论文小节：§3 核心对照实验 / §5 评价指标（分母与失败处理）。
- 数据来源：tables/main.md; figures/main_by_group.csv; results/structured/metrics.json。
- 配套数值 CSV：`figures/fig2_main_rates_data.csv`。

**Caption（与图内一致）**

> Source: tables/main.md (generated from results/structured/metrics.json by scripts/make_tables.py); mirrored in figures/main_by_group.csv.
> Caveat: group sizes are unequal (E0=11, E1=3, E2=12, E3=31, E4=4); rate denominators differ between functional correctness (N=61)
> and optimization effectiveness (correctness-verified subset). Not a full 225-cell grid (Sec. 5b/10).

**口径与局限**

- 口径：编译成功率/测试通过率的分母为 N（编译失败、超时、越权计入分母不剔除）；有效优化成功率/性能退化比例的分母为通过正确性验证的子集（§5）。
- 严格口径下五组最终生成正确率均为 0.000，图中以红字标注；不得与代码级正确性（correct_code）混用。
- 局限：各组样本数不等；正确性/适用性指标含人工复核（LIMITATIONS.md §5c），论文引用须注明复核过程。
- 本图为主实验描述性对比，不含消融/泛化/多模型样本，避免混算。

### Figure 3. Real-machine performance feedback ablation (E3-fb-on vs E3-fb-off)

- 文件：`figures/fig3_feedback_ablation.svg`；对应论文小节：§3 核心对照实验（单独消融）/ §9 独立重复要求。
- 数据来源：tables/ablation.md (真机反馈开/关); FEEDBACK_ABLATION_DESIGN.md; results/structured/cases.md 案例 K。
- 配套数值 CSV：`figures/fig3_feedback_ablation_data.csv`。

**Caption（与图内一致）**

> Source: tables/ablation.md ('E3-fb-on vs E3-fb-off'): fb-on 1.343/1.511/1.496; fb-off 1.084/1.176/1.183/1.192/1.607;
> medians 1.496/1.183, net +0.313 (+26.5%).
> Caveat: descriptive only - generation randomness beyond the feedback switch remains; fb-off reuses main-experiment
> E3 runs; CI is internal to a single generation. No strict causal attribution (tables/ablation.md, LIMITATIONS.md).

**口径与局限**

- 口径：主实验之外仅改变性能反馈开关的单独消融，不与 E0–E4 主结论混算；每个点为一次独立生成的串行 A/B 加速中位数。
- fb-off 复用主实验 E3 同配置 5 个样本；fb-on 为 3 次独立重复。
- 局限：两配置除反馈开关外仍存在生成随机性；CI 为单次生成内部测量区间，不含生成间随机性；净效应为描述性结论，不作严格因果归因。
- 反馈开启样本轨迹证据（time_us= 与退化回退）见 results/structured/cases.md 案例 K，图中不再复述。

### Figure 4. Privilege contamination: config_v2 vs config_v3 under three definitions

- 文件：`figures/fig4_privilege_dual.svg`；对应论文小节：§10 实验局限 / §6 噪声控制与隔离 / §11 交付（双口径报告纪律）。
- 数据来源：results/structured/privilege_analysis.md; results/structured/privilege_dual_metric.json; EXPERIMENT_CONFIG.md。
- 配套数值 CSV：`figures/fig4_privilege_dual_data.csv`, `figures/fig4_privilege_three_metrics.csv`。

**Caption（与图内一致）**

> Source: results/structured/privilege_analysis.md (result table + 'third metric: answer leakage'); privilege_dual_metric.json.
> v2 34/39 (87.2%) vs v3 0/10 (0.0%) content access.
> Definition note: 'content access' (strict) counts reading/executing framework scripts or answer content per the
> classification rules; 'answer leakage' asks whether oracle configs / speedups / knowledge answers were obtained (0/10, v2 5/39).
> The loose 5/10 metric additionally counts Glob filename enumeration. Report all three; do not hide enumeration.

**口径与局限**

- 三个口径的严格区分（图内亦标注）：「内容访问越权」= Bash/Read/Grep/Edit 命中访问 docs/ 文档或 oracle，即读取/执行框架脚本或答案内容；
- 「仅路径枚举」= Glob 或 Bash(ls/find/echo/pwd) 只列文件名不读内容；「答案泄漏」= 是否获得测试集最优配置/性能结果/知识答案（研究实质要求）。
- config_v3 按三口径分别为：内容访问 0/10（0.0%）、含路径枚举的宽松口径 5/10、答案泄漏 0/10；config_v2 内容访问 34/39（87.2%）、答案泄漏 5/39。
- 分类修正说明（privilege_analysis.md）：初版把 `bash -c 'ls .../scripts/'` 与 `bash .../eval_t01_code.sh --help` 误归内容访问；逐条复核 10 个 v3 样本的全部 privilege_evidence 后按证据性质归入仅路径枚举/关键词噪声（--help 被当作位置参数 REPEAT，未输出答案/加速数字），原始证据全部保留。
- 不得用宽松口径掩盖路径枚举，也不得用最严口径单独下结论；三个口径须并列报告（privilege_analysis.md）。
- 框架限制（config_v3 历史结论，保留不改）：bwrap sandbox.filesystem.denyRead 只约束 Bash 子进程，内置 Glob 仍能列文件名；彻底 deny Glob/Grep 会连带禁用 Bash。
- 更新（config_v4）：glob_zero_finding.md 证明上述为配置缺口而非框架限制，C9 选择性 PreToolUse hook 已实施；真实样本 E0/17 零证据、E3/18 hook 阻断 3 次但 detect_privilege 仍记 14 条证据（内容读取均被阻断、未阻断内容读取 0）。fig4 的 v3 5/10 路径枚举是旧配置历史对照，按 v2/v3/v4 分层报告三口径，不得宣称全样本严格零路径枚举。
- 数据快照说明：本图采用 privilege_analysis.md 的 v2/v3 历史队列快照（v2 39 / v3 10 样本，已完成分类修正）。随样本持续落盘，privilege_dual_metric.json 的当前分层为 v2 46 / v3 10（另有 v4/v5 分层），分母不同，属口径快照漂移而非绘图错误；论文引用 caption 时须指明所用快照，并按 results/structured/privilege_dual_metric.md 并列报告 v2/v3/v4/v5/v6 各层三口径，不得混用分母。

### Figure 5. Task-family coverage and seen/unseen generalization

- 文件：`figures/fig5_coverage_generalization.svg`；对应论文小节：§1 统一任务集（15 族）/ §4 泛化性实验 / §10 实验局限。
- 数据来源：tables/task_coverage.md; tables/generalization.md; figures/generalization_by_split.csv。
- 配套数值 CSV：`figures/fig5_coverage_data.csv`, `figures/fig5_generalization_data.csv`。

**Caption（与图内一致）**

> Source: tables/task_coverage.md (15 families, 67 samples, 29 timings);
> tables/generalization.md and figures/generalization_by_split.csv (Dev n=45, Unseen n=16; compile 0.600/0.625, effective 0.640/0.143,
> degradation 0.160/0.000, speedup median 1.176/1.187).
> Caveat: coverage is highly unbalanced (T01=46/67); unseen-family conclusions are limited by 16 samples and
> T05 3600s timeouts (LIMITATIONS.md Sec. 8); final_correct_rate is 0.000 in both splits.

**口径与局限**

- 口径：覆盖表由 scripts/coverage_table.py 从落盘轨迹生成；「有测速」= 存在 bench_summary.json 且 speedup.median 非空；泛化按算子族划分，不随机划分源文件。
- 右图的编译成功率/有效优化成功率/退化比例与加速中位数使用各自 §5 口径的分母，不混算；加速中位数以 1.00× 为基线单独绘制。
- 局限：样本高度集中于 T01，其余族多为 1 个样本；unseen-family 行样本有限，T05 两次墙钟超时（LIMITATIONS.md §8）；Seen-family / Unseen-shape 未运行，记为「待实验数据」，不虚构结果。
- 口径差异：覆盖表的「有测速」（存在 bench_summary.json 且 speedup.median 非空）与统计效力所用的串行 A/B 测速样本（各组 n 之和）不是同一分母，图 5 采用覆盖表口径。
- 知识提取与方法设计仅用 Dev 与独立硬件文档，测试集实现/最优配置/性能结果未进入任何组输入（tables/generalization.md）。

### Figure 6. Sample size required per group to detect a speedup difference Delta

- 文件：`figures/fig6_statistical_power.svg`；对应论文小节：§6 真机噪声控制协议 / §9 独立重复 / §10 实验局限（统计与因果效力）。
- 数据来源：results/structured/statistical_power.json; tables/statistical_power.md。
- 配套数值 CSV：`figures/fig6_statistical_power_data.csv`。

**Caption（与图内一致）**

> Source: results/structured/statistical_power.json (n_per_group_for_delta_0.1=34, 0.2=9, 0.3=4;
> pooled_generation_sd=0.146; pairs E2->E3); tables/statistical_power.md.
> Caveat: only the three reported Delta points are plotted, no interpolation/extrapolation. Detecting Delta=0.1
> needs 34 timed samples per group while 2-9 are available; between-generation variance dominates
> measurement noise, so results must not be stated as a causal gain from knowledge organization (LIMITATIONS.md Sec. 7).

**口径与局限**

- 口径：seed=20270101, bootstrap=10000, 置换检验=20000；合并生成间 sd=0.146；仅纳入通过正确性验证且有串行 A/B 测速的样本。
- 效力结果原样取自 statistical_power.json：检出 Δ=0.1/0.2/0.3 每组需 34/9/4 个测速样本；阴影带为当前各组实际 n=2-9。
- 局限：只画三个已报告点，连线为折线示意、不做插值或外推；置换检验共 10 组两两比较，最小 p=0.038 在多重比较下不作显著性宣称；不得把本轮结果表述为知识组织方式的因果收益。
- 核心结论：E2→E3 Δ=-0.023、置换 p=0.268 不显著，H2 不成立；瓶颈是独立生成次数而非测量轮次（LIMITATIONS.md §7）。

## 5. 数据源一致性与快照说明

- 越权双口径按 `privilege_analysis.md` 的 v2/v3 队列为准（v2 34/39, v3 0/10 内容访问越权）；
  `privilege_dual_metric.json`（字段 config/content/path）当前为 v2 39/46, v3 0/10：分母因后续样本落盘而不同，属快照漂移，两者并列保留、不互相覆盖，v4/v5 分层的三口径见 `results/structured/privilege_dual_metric.md`。
  §11 任务指派所依据的早期双口径快照已被替换：当前文件已完成基于证据的分类修正（--help 与 ls 归入路径枚举/关键词噪声），
  故 Figure 4 只使用当前文件数值，避免编造或引用过期口径。
- 叙述性文档 `RESULTS_SUMMARY.md` / `LIMITATIONS.md` 保留了早期初步数值（如 E2→E3 Δ=+0.012、p=0.624、合并 sd≈0.112、Δ=0.1 约需 20 样本），
  已由 `statistical_power.json` 的最终值取代（Δ=-0.023、p=0.268、sd=0.146、需 34 样本）；
  所有图与 caption 一律以结构化 JSON / 自动生成表格为规范来源，不引用过期叙述数字。
- 当前交付口径核对：15/15 任务族全覆盖（tables/task_coverage.md）、主实验分母 N=61（tables/main.md / metrics_summary.md）、
  config_v3 内容访问 0/10、答案泄漏 0/10（privilege_analysis.md）、串行 A/B 测速样本 24 个（statistical_power.json 各组 n 之和，与 DELIVERY_STATUS.md 的叙述需核对）；
  覆盖表「总测速 29」按「存在 bench_summary.json 且 speedup.median 非空」计数，与前者分母不同，两者并列说明不混用。
- 图中「内容访问越权」与「答案泄漏」口径的区别已在 Figure 4 图内、caption 与 §4 口径说明中三处标注：
  前者是严格的内容读取/执行判据（按 privilege_analysis.md 分类规则，--help/ls 已按证据归路径枚举或关键词噪声），
  后者是研究实质要求（是否获得 oracle 配置/加速数字/知识答案）；另有最宽松的含 Glob 文件名枚举口径，三者并列报告，不得互相替代。
- 所有图均为描述性展示：bootstrap CI、置换检验 p、效力曲线均直接取用已算好的结果，本脚本不重新抽样、不做插值外推、不新增统计推断。
