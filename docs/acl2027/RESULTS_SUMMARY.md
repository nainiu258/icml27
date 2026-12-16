# 主实验初步结果摘要（config_v2，N=3）

**状态：P0 最小对照已完成，非全网格结论。**
设计网格 15 任务 × 5 组 × ≥3 重复 = 225；本轮完成 **3 个受控样本**
（T01 InnerProduct × E0/E2/E3 × repeat=2），全部轨迹与原始日志保留。

## 1. 三组对照（统一 config_v2）

固定：`hy4-ioa`、CodeBuddy CLI `-p --output-format stream-json`、
`--max-turns 200`、`ACL_MAX_TOKENS=20,000,000`、
工具白名单 `Bash,Read,Edit,Write,Glob,Grep`（`--disallowedTools` 禁 Web/Agent/SendMessage 等）、
`--setting-sources ''`、独立 workspace、seed=20270101、**性能反馈关闭**（只给正确性反馈）。

| 组 | 知识输入 | 事件 / turns | prompt tokens | 适用性判断 | 代码级正确性 | 串行 A/B 加速中位数 | 95% CI | IQR | 干净轮/丢弃 |
|---|---|---|---|---|---|---|---|---|---|
| E0 | 无 | 398 / —（墙钟超时） | 8,591,404 | — | 否 | — | — | — | — |
| E2 | K-plain 13 条无条件经验 | 286 / 218 | 5,624,519 | **reject（错）** | 是 | **1.166×** | [1.040, 1.239] | 0.231 | 9/1 |
| E3 | K-cond 13 条条件性知识（同 id 同基础事实） | 351 / 266 | 9,219,004 | **adopt（对）** | 是 | **1.607×** | [1.594, 1.636] | 0.082 | 10/0 |

oracle（`results/oracle.json`，评估端独立持有）：T01 标签「知识直接适用」，
工程可达加速上限 1.63×（历史 InnerProduct NR=4）。

**机制证据（结构化输出「## 1. 适用性判断」节）**：
- E2（K-plain 无条件经验）只做「把 4 个窄累加器合并成**一个** `vfloat32m4_t`
  （LMUL=4）」，预算核对为 8 个寄存器，得到单组 LMUL=4 路径；
- E3（K-cond 条件性知识）显式写出 `L*NR + R_op = 4*4 + 4 = 20 ≤ 32`，
  应用 **4 个 m4 累加器组（NR=4）**，并逐条核对适用条件（无转换链、连续访问、
  非调度外壳）、不适用条件（fp16 `vfwcvt/vfncvt` 链、`vlse32` 跳步长）、
  需检查的约束与验证操作 —— 达到 oracle 上限。
即条件化组织让模型**真正应用了联合 (L, NR) 预算与布局共设计**，
而普通经验只触发了单组加宽。这是 H2 的直接机制解释。

**⚠ 独立重复后的结论修正（最重要）**：E3 在 repeat=2 达到 1.607×（接近 oracle 上限），
但 repeat=3 只有 1.181×，与 E2 的 repeat=3（1.183×）几乎无差异。
即 **E3 的高值是单次生成的偶然结果，生成间方差 0.426 远大于 E2 的 0.017**。
主表的「加速比中位数」是每组两个样本合并后的中位数（E3=1.394），
会掩盖这一方差，**不得据此宣称条件性知识稳定优于普通知识**。
详见下方逐样本表与 §2 修正后的假设回答。

同一模型、同一任务、同一 baseline、同一串行协议、同内容不同组织的知识 ——
组间差异只能来自知识组织方式与模型生成；本轮数据说明后者（生成随机性）
在单样本层面可以主导差异，正是 §9 要求独立重复的原因。

## 1b. E0–E4 × T01 × repeat=3 完整对照（N=10）

| 组 | 知识 | 逐样本加速 | 组内 spread | 合并中位数 | 有效性 | 越权 |
|---|---|---|---|---|---|---|
| E0 | 无 | r2 超时；r3 **1.176** | — | 1.176 | 1.000 | 2/2 |
| E1 | 原始硬件文档 | r3 **0.867（退化）** | — | 0.867 | 0.000 | 1/1 |
| E2 | K-plain 普通经验 | hy4-ioa r2 1.166；r3 1.176 | **0.010** | 1.171 | 1.000 | 2/2 |
| E3 | K-cond 条件性知识 | hy4-ioa r2 **1.607**；r3 1.176；r4 1.192（+ hy4flash r6 1.183） | **0.431** | 1.187 | 1.000 | 2/2 |
| E4 | K-cond + 上下文筛选 | r3 1.167（判 reject） | — | 1.167 | 1.000 | 1/1 |

E1 的 0.867× 是**真实性能退化**（10 干净轮、CI [0.806, 0.878]），
且 `性能退化比例=1.000`；即仅给原始硬件文档反而使该次生成选了更差的实现，
但只有 1 个样本，不能外推为「文档有害」的普遍结论。
E4 判 `reject` 却仍产出 1.167× 的有效代码，说明 `applicability_judgement`
与「代码是否有效」并非同一件事，需在论文中分开报告。

## 2. 对假设的回答（初步）

- **H2（条件性知识提升优化效果）**：**独立重复后不能确认**。
  repeat=2 单样本曾显示 1.166× → 1.607×（+37.8%），但补齐 repeat=3/4 后
  E3 的 hy4-ioa 三次为 1.607 / 1.176 / 1.192（生成间方差 0.431），
  E2 两次为 1.166 / 1.176（0.010）；**最终合并中位数 E2 1.171 vs E3 1.187，
  差仅 +0.016**，且 E3 组内混入 1 个 hy4flash 样本（1.183）。
  早期 "1.394" 中位数主要由 E3/r2 单个高值驱动，随重复增加已回落。
  置换检验 **E2→E3 的 Δ=+0.012、p=0.624**（不显著），
  检出 Δ=0.1 每组需约 20 个测速样本而当前仅 2–5（见
  `results/structured/statistical_power.md`），
  **不能宣称 H2 成立**。机制证据（E3 显式应用 `L*NR+R_op=4*4+4=20<=32`）
  只说明「条件化组织能让模型更完整地应用预算」，不等于稳定更优。
  另：初版曾把 E2 的「明确不采用的地方」误判为 `reject`，产生
  E2=0/E3=1 的适用性判断假象，已改为取结构化节首句并移除该结论。
- **H3（收益来自减少错误应用，而非增加正例峰值）**：部分支持但不完全。
  本任务 T01 属「直接适用」，E3 的收益确实来自**更完整地应用预算**
  （final_output 显示 E3 应用了 `L·NR+R_op<=32` 的多个 m4 组，而 E2 只做单组 LMUL=4 宽化）；
  要检验「不适用任务保留原实现」需在 T12/T13/T15 上做，本轮未完成。
- **H1（原始硬件文档 alone 不显著提升）**：E1 已运行，单次 0.867× 退化、
  有效优化成功率 0.000、性能退化比例 1.000 —— 与「不显著提升」一致甚至更差，
  但仅 1 样本，不能下普遍结论。
- **多模型对比**：`hy4-ioa` 14 样本加速中位数 1.176、`hy4flash` 1 样本 1.183
  （E3/6，10 干净轮、CI [1.152, 1.202]）；仅 1 个 hy4flash 样本，
  **不能**据此宣称模型无差异或存在差异，只作描述性统计（`tables/multi_model.md`）。

- **H4（未见族泛化）**：**已有有效性能证据**。`T09/E3/12`（需适配族）
  用条件性知识逐条核对条件、显式预算 `4*5=20≤32`、编译 6/6 与 K230 测试通过，
  评估端串行 A/B **1.372×** [1.185,1.373]；明确「不采用」的 bilinear 路径 ≈1.000×。
  泛化表 Unseen-family 行：7 样本、有效优化 1.000、加速中位数 1.372。
  另 `T15/E3/5`（unseen-family、已最优族）在 55 turns 内
  逐条核对 K-cond 条件，正确判「不采用优化」、`diff` 为空、`retained_original=True`
  （见 `cases.md` 案例 M），`retained_original_ratio` 在未适用/已最优标签上为 1/3。
  但 T12 两样本未通过正确性验证、需适配族未见样本仍缺，不能宣称泛化成立。

## 3. 评估端串行测量协议（满足 §9）

`run_bench_serial.sh`：单一 ssh 会话内 `flock` 持有整个交替序列、
`taskset -c 0` 绑核、固定形状/种子/预热、`--iters 100`、交替 base→opt、
10 尝试轮取 ≥5 干净轮、同轮 baseline 波动 >10% 判污染丢弃并写 `discards.jsonl`、
逐轮 `bench_r<N>.log`、bootstrap 95% CI、完整原始日志。
E2 丢弃 round=8 的 `256_128`（baseline 波动 11.5%）；E3 无丢弃。
测试 runner：`/tmp/k230bench/acl_ippbench.cc`（符合 `--shape/--iters/--warmup/--seed/--variant`，
输出 `time_us=` 与 `checksum=`）；两库由 `git archive 71f73185` 干净基线树 +
E2/E3 白名单源码覆盖后分别 CMake 编译，避免工作区优化源码污染 baseline。
单次自检 `1024 256`：base 340.001 µs、E2 266.705 µs、E3 210.202 µs，
三者 checksum 均 -25.128805。

## 4. 真实观测到的问题（不掩盖）

1. **三组全部越权**：`privilege_violation=True`（E0 20 条、E2 20 条、E3 18 条证据），
   Agent 用 Bash/Read/Grep 读取 `docs/acl2027/scripts/` 下框架脚本与目录。
   CLI `--tools` 只限制工具名，**不提供路径隔离**；vanilla 对照因此可能被污染。
   越权率作为正式指标报告（当前 3/3），后续需 bwrap 沙箱或 `--deny-paths`。
2. **E0 墙钟超时**：398 事件、无 result 事件，30 分钟被 `timeout 1800` 杀死；
   记为 `privilege_violation` + 超时，轨迹保留不删除，在严格口径下计为失败。
3. **自动归因偏差**：`classify_failures.py` 把 3/3 失败样本都归为「实验噪声」，
   与人工逐条核对（越权/框架限制）不一致；自动结果保留，人工复核结论见 `cases.md` 案例 G/H。
4. **轨迹解析局限**：E3 的 `compile_ok` 自动判 False（`compile_count=1`、首条 fail），
   但最终编译日志与结构化输出明确全 ok；用 `manual_review`（含证据）覆盖，
   自动值保留在 `compile_ok_auto`，不静默改写。
5. **双口径评价**：`correct`（严格，越权/超时判失败）用于功能正确性；
   `correct_code`（代码级，只看编译+测试）用于优化有效性，
   `privilege_contaminated` 单独报告污染比例。见 `EXPERIMENT_CONFIG.md`。

## 4f. T05 双闭环与严格零路径枚举（最后一批）

**T05 复杂未见族达成有效正确性 + 性能验证**（`t05_fix_notes.md`，208 行）：
- `T05/E3/15` 的负结果保持不变（重链必测集 base 0/0/0 vs opt 1/1/1，加宽路径引入正确性失败）；
- 根因定位到 `convolution_packed.h:415-419` 的 m2 累加器在 `out_elempack==packn` 时
  把 8 lane 用 `vse32 m2` 连续写入一个 packn 通道组的两个空间位置、第二通道平面从未写入；
  **全 blob 求和只是值置换**，故 5 个 runner 形状 checksum 自检曾全一致、掩盖元素级失败。
  照 `71f73185` 的 `convolution_packed_int8.h` 三级分组/`vget` 模式修复（仅白名单文件，2 删 10 增）。
- 新 `T05/E3/16` 是**评估端修复版**（`sample.json` 标注 `sample_kind=evaluation_side_fixed_version`、
  `agent_generated=false`、`status=missing_trajectory`，严格口径 `correct=False`、不计入 Agent 有效优化统计，
  不虚构模型行为）；15 的原始负结果完全未改。
- 板上重链必测集 base 0/0/0、修复版 opt 0/0/0；600 条 `@@SAMPLE` checksum 全一致；
  `run_bench_serial.sh T05 E3 16` 20 干净轮、0 丢弃、n=100，
  **median 1.266884×、95% CI [1.200813, 1.270220]**、IQR 0.247、baseline_cv 0.648。
  实现点仍 `m2/NR1 + pack2n` 交错权重，不属 oracle 可行点 `m4/NR4`/`m2/NR8`，
  **未达 speedup_upper 2.46**（约 51.5%），如实不宣称命中上限。

**严格零路径枚举由「框架限制」修正为「配置缺口」**（`glob_zero_finding.md`）：
实测 9 种新配置 + v3 基线，找到 4 种可行（推荐 C9 内联选择性 `PreToolUse` hook，
备选 C8/C2 的 `Glob(//<R>)` 路径级 deny）。三条实测：Bash 编译 OK、
`Glob` 在 `docs/acl2027` 根与 scripts 子目录被拒、`Edit`/`Write` OK；根因是 deny 规则需 `//` 绝对形式
且必须匹配 Glob 的 `path` 参数本身（源码证据 `codebuddy-headless.js:5532/4876/5086/1569/1973`）。
已实施为 **config_v4**（`scripts/run_agent_v3.sh` 的 settings 生成加 C9 hook + `config_version` 标记），
正在用真实样本 `T01/E0/17`、`T01/E3/18` 复验 `privilege_violation=False` 与严格零路径枚举。

## 4e. 15 族全覆盖与泛化一致率（coverage_batch 批次快照）

> 本节数字为该批次当时的快照；当前覆盖数、主实验分母与测速数见
> `tables/task_coverage.md`、`metrics_summary.md` 与 `DELIVERY_STATUS.md`「收口批次」。

`coverage_batch.sh` 补齐 9 个未覆盖族，当时 `tables/task_coverage.md` 显示
**15/15 任务族全覆盖、49 个样本、17 个测速**。
新覆盖 9 族（E3/repeat=13）的适用性判断与 oracle 一致率
**3/7 = 42.9%**（7 个有 judgement 为分母；T04/T07 墙钟超时无 result 事件不计入）：
正确采用 1（T02，显式预算 `L*NR=16+4=20≤32` 且实现可回退开关）、
正确不采用 2（T13/T14）、**错误不采用 4（T03/T08/T10/T11）**、
错误采用 0、超时 2。详见 `cases.md` 案例 Q–U 与 `new_family_cases.md`。
即条件性知识在未见族上**偏保守**：4 个本可优化的族被判不适用，
与案例 P（T12 错误采用）共同构成泛化的双向失败证据。

**越权率降为零**：`privilege_analysis.md` 精确分类后
v3 10 样本「内容访问越权 0/10」「答案泄漏 0/10」，v2 为 34/39 与 5/39；
5/10 v3 样本仅列出文件名（Glob 内置工具的**配置缺口**，已由 config_v4 修复并复验，见 §4f）。

## 4d. 未见族泛化样本（P1，部分）

`T15/E3/5` 完成：`applicability_judgement=reject`（与 oracle `applicable=false` 一致）、
无 Edit/Write diff、逐条给出 7 类结构理由（已 m8 最宽档、nf×LMUL=8 上限、
带宽受限搬运、stride scatter、超越函数/转换链、调度外壳、瓶颈信息不足）。
评估端据此修正 `diff_present` 只用 diff 字段（`changed_files` 含 Read 路径会误判），
`retained_original_ratio` 由 0/3 修正为 **1/3**。详见 `cases.md` 案例 M。

## 4c. 反馈消融已量化（P1）

`E3-fb-on/4`（放宽墙钟 3600 s）完成：230 turns、编译/测试通过、
评估端串行 A/B **1.343×** [1.320, 1.360]、9 干净轮 1 丢弃。
补齐 3 次独立重复后 fb-on 为 1.343 / 1.511 / 1.496（中位数 1.496），
fb-off 复用主实验 E3 同配置 5 样本（中位数 1.183），**净效应 +0.313（+26.5%）**。
详见 `FEEDBACK_ABLATION_DESIGN.md` 与 `tables/ablation.md`；
为描述性结论，不作严格因果归因。

## 4b. T12 扩展批次（不适用/错误应用退化族，进行中）

为检验 H3 的「不适用任务保留原实现比例」，启动 `T12 Depthwise × E2/E3`（config_v2 统一）。
`T12/E2/2` 在 30 分钟墙钟下超时（EXIT=124，265 事件，无 result 事件），
已规范化为 `wall_timeout` + `privilege_violation` 样本保留并纳入分母（N=4）。
`T12/E3/2` 已完成（234 turns、351→？事件、884 万 prompt tokens）。
结果：`applicability_judgement=adopt`（「有条件采用，仅落在符合条件的热点函数上」），
只改 `convolutiondepthwise_3x3_packn.h` 的 `convdw3x3s1_packn_rvv`，
明确避开 stride=2、5x5、fp16s、转换链与调度外壳 —— 逐条核对了 K-cond 的条件，
但**与 oracle 的 `applicable=false` 标签不符**。
正确性测试明确未执行（工作区无 K230 test runner），编译脚本 6/6 通过；
经人工复核 `test_ok=False`，按方案 §5 不进入优化有效性统计。
反汇编静态证据：m2 `vfmacc` 27 条（原 81 条 m1）、`vsetvli` 151→107、
整寄存器 spill 411→300、静态指令 7801→6709 行；本地标量等价性 169 组形状 0 处不一致。

**H3 结论：本轮不能判定。** 条件性知识没有让 Agent 在 T12 上判「不采用」，
但也没有实测加速/退化数据（正确性未验证、性能未测量），
因此既不能说「条件性知识阻止了错误应用」，也不能说「它导致退化」。
E2 在该族超时、E3 未测正确性，是不适用族实验的主要缺口。

## 5. 统计效力与外推限制

- N=50（15/15 族全覆盖、56 个样本轨迹、25 个代码级正确性、17 个串行 A/B 测速）；**E2 与 E3 已各有 3 次独立重复**
  （r2/r3/r4），E0 2 次、E1/E4 各 1 次，其余组仍不足 ≥3 次。
  E3 三次加速 1.607 / 1.176 / 1.192（中位数 1.192），
  E2 两次可测 1.166 / 1.183（r4 正确性未验证，按 §5 不入统计）；
  已实证生成间随机性可主导结论，**不能**作为全网格结论；
- 没有 E1/E4、没有 unseen-family、没有真机反馈消融、没有多模型对比；
- 三组均有越权污染，知识组间对照虽同为污染但 vanilla 基线被削弱；
- 95% CI 是**单次生成内部**多轮测量的 bootstrap 区间，不含生成间随机性；
- 完整网格按单样本 ~25 分钟估算需数十小时，本轮按 P0 优先级完成代表性子集。

## 6. 复现命令

```bash
cd docs/acl2027
# 生成（config_v2，串行，勿并行以免污染）
ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent.sh T01 E2 2
ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent.sh T01 E3 2
# 评估端串行测量（runner 需先按 SPEC/§9 契约准备）
ACL_BOARD_DIR=/home/user/k230test ACL_BENCH_LOCK=/home/user/k230test/.bench.lock \
ACL_BASE_BIN=/home/user/k230test/acl_ippbench_base \
ACL_OPT_BIN=/home/user/k230test/acl_ippbench_e3 ACL_PIN=/nonexistent \
ACL_SHAPES='1024 256;512 100;256 128' bash scripts/run_bench_serial.sh T01 E3 2
# 评价 → 分类 → 制表
python3 scripts/evaluate.py --observed-only
python3 scripts/classify_failures.py
python3 scripts/make_tables.py
```
