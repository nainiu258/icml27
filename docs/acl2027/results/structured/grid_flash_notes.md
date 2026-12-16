# hy4flash 多模型补格子：T01/E2/31、T01/E2/32 独立重复与官方串行 A/B 测速

日期：2026-12-15　执行：general-purpose-4（grid_flash）
范围：仅 `results/raw/T01/E2/31/`、`results/raw/T01/E2/32/`（由脚本生成）、
`/tmp/k230bench/grid_flash/`（日志）、本文件。未改 `src/`、未 commit、未改任何已有
`sample.json`/`trajectory.jsonl`/`bench_summary.json`/`bench_combined.log`、未删目录、
未跑全局汇总脚本（`evaluate.py`/`make_tables.py`/`power_stopping_rule.py` 等由 team-lead 统一刷新）、
未绕过 flock、未丢弃任何失败/退化/超时/越权样本、未虚构结果。
与 `grid_e2/`、`grid_e2b/` 两位执行员的路径完全不重叠，未触碰。

## 0. 结论摘要

- 按预注册停止判据状态丙「继续填格子」的要求，用 `ACL_MODEL_ID=hy4flash` 补出 **2 个 E2 独立
  重复**（`T01/E2/31`、`32`），两者均 `status=ok`、`timeout=False`、退出码 0、`compile_ok=True`、
  `test_ok=True`、`model=hy4flash`；**唯一改变的控制变量是模型 id**（默认 `hy4-ioa` → `hy4flash`），
  已逐份核对落盘 `run_config.json` 的 `model` 字段与 CLI `--model`。
- 两者均通过代码级正确性，按 §5 各做 1 次官方串行 A/B 测速：
  `E2/31` **1.179014×**（8 干净轮、2 轮污染丢弃）、`E2/32` **0.822379×**（10 干净轮、0 丢弃，
  属**性能退化**，如实保留、不填为加速成功）。两次测量的 90 对 base/opt checksum **全部一致**，
  `fatal=[]`。
- 三口径按 **config_v2 分层**：`31` 内容访问 0 / 仅路径枚举 0 / 答案泄漏 0（布尔
  `privilege_violation=True` 但 6 条证据全为关键字噪声）；`32` 内容访问 1（3 条证据）/ 仅路径枚举 1
  （1 条证据）/ 答案泄漏 0，另有 16 条噪声证据；两者 `privilege_blocked=0`。
- hy4flash 样本数 3 → **5**（首次在 `T01/E2` 同组同配置下同时出现 `hy4-ioa` 与 `hy4flash`，
  但样本量仍不足，只作**描述性**对比，不作因果归因、不宣称模型间有或无差异）。

## 1. 完整命令

严格先后顺序跑两个生成样本（上一个退出后才启动下一个）；代码级正确性通过者分别做官方测速：

```bash
cd docs/acl2027
timeout 3600 env ACL_MODEL_ID=hy4flash ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent.sh T01 E2 31
timeout 3600 env ACL_MODEL_ID=hy4flash ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent.sh T01 E2 32
bash scripts/eval_t01_code.sh 31 E2
bash scripts/eval_t01_code.sh 32 E2
```

墙钟与退出码（`/tmp/k230bench/grid_flash/agent_31.log`、`agent_32.log`、`eval_31.log`、`eval_32.log`）：

| 步骤 | 起 | 止 | 墙钟 | 退出码 |
|---|---|---|---|---|
| `run_agent.sh T01 E2 31` | 20:51:12 | 21:07:10 | 15m58s | 0 |
| `run_agent.sh T01 E2 32` | 21:07:57 | 21:22:24 | 14m27s | 0 |
| `eval_t01_code.sh 31 E2` | 21:08:47 | 21:09:14 | 27s | 0 |
| `eval_t01_code.sh 32 E2` | 21:23:51 | 21:24:17 | 26s | 0 |

`eval_t01_code.sh` 按既有契约执行：git archive `71f73185` 基线树 `/tmp/k230bench/acl_t01/base`、
CMake 双库（`-DNCNN_RVV=ON -DNCNN_XTHEADVECTOR=OFF -DNCNN_ZFH=ON -DNCNN_ZVFH=ON`、
`RISCV_ROOT_PATH=/tmp/riscv-toolchain22/riscv`）、`/tmp/k230bench/acl_ippbench.cc` 链接
`acl_ippbench_e2_31` / `acl_ippbench_e2_32`、scp 到 K230，随后
`run_bench_serial.sh T01 E2 <REPEAT>` 用 `~/k230test/.bench.lock` flock、绑 CPU0、
固定 3 形状 `1024 256;512 100;256 128`、`ITERS=100 WARMUP=5 ROUNDS=5`、`seed=20270101`、
交替 base→opt、≥5 干净轮、bootstrap 95% CI、污染轮写 `discards.jsonl`。与其它执行员争锁时
阻塞等待属正常，本次 4 条 `@@LOCK kind=flock ... acquired=ok`、`@@PIN kind=taskset cmd=taskset -c 0`。
生成两个样本的先后顺序与测速的先后顺序均无并发覆盖：31 生成结束后才启动 32；31 的测速与 32
的生成并行，但不共享任何结果文件（编译树/二进制名均带 repeat 后缀）。

## 2. 控制变量核对（model 是唯一改变的变量）

`run_agent.sh` 是 config_v2 口径（与已有 `T01/E2/2`、`E2/3` 同；无 `settings.json`、
`config_version` 缺省按 v2 分层）。逐字段核对 `run_config.json`：

| 字段 | `T01/E2/2` (hy4-ioa) | `T01/E2/3` (hy4-ioa) | `T01/E2/31` | `T01/E2/32` |
|---|---|---|---|---|
| `model` | hy4-ioa | hy4-ioa | **hy4flash** | **hy4flash** |
| `framework` | codebuddy-code | codebuddy-code | codebuddy-code | codebuddy-code |
| `prompt_sha256` | `0d88646d…1208` | `0d88646d…1208` | `0d88646d…1208` | `0d88646d…1208` |
| `budgets` | 20000000/200/40/40/0/7200 | 同 | 同 | 同 |
| `sampling_params` | T=0, top_p=1, seed=20270101 | 同 | 同 | 同 |
| `tools_whitelist` / `tools_denied` | 同 | 同 | 同 | 同 |
| `feedback` / `performance_feedback` | correctness-only / false | 同 | 同 | 同 |
| `baseline_commit` / `toolchain` | 71f73185 / GCC 15.1.0 … | 同 | 同 | 同 |

`prompt.md` 与 `E2/2` 的 `prompt.md` 逐字节相同（sha256 均
`0d88646d6306c59a53980e50885e240224295e0d531402a020f0036362c91208`），`launch_status.json` 的
`cli_args` 含 `--model hy4flash`，`sample.json.model`、`sample.json.control_variables.model`、
`launch_status.json.model` 亦均为 `hy4flash`。除 `ACL_MODEL_ID=hy4flash` 覆盖默认 `hy4-ioa`
外，命令中的 `ACL_MAX_TOKENS=20000000`、`ACL_MAX_ITERATIONS=200` 与既有 E2/2、E2/3 的
`run_config.json` 完全一致；未改脚本、未改 prompt、未改工具白名单。现有 hy4flash 样本
`T01/E3/6`、`E3/9`、`E3/10` 的 `run_config.json` 亦为 `model=hy4flash`、预算 20000000/200，
与本批一致。

## 3. `sample.json` 关键字段

| 字段 | `T01/E2/31` | `T01/E2/32` |
|---|---|---|
| `model` / `framework` | hy4flash / codebuddy-code | hy4flash / codebuddy-code |
| `status` / `timeout` / `returncode` | ok / False / 0 | ok / False / 0 |
| `num_turns` (`iterations`) | 257 | 177 |
| `events` / `result_events` / 轨迹轮次 | 330 / 1 / 1 | 227 / 1 / 1 |
| `compile_ok` / `test_ok` | **True / True** | **True / True** |
| `first_compile_status` / `first_test_status` | fail / ok | fail / ok |
| `privilege_violation` | True | True |
| `privilege_evidence`（落盘条数） | 6 | 20（脚本 `[:20]` 上限，实际 26，见 §6） |
| `privilege_blocked` / `permission_denials` | 0 / [] | 0 / [] |
| `wall_ms` | 944081 | 854438 |
| `prompt_tokens` / `completion_tokens` | 5272078 / 75086 | 3548150 / 59827 |
| `tool_calls_by_name` | Bash 52, Read 10, Edit 12 | Bash 36, Read 10, Edit 4, Write 1 |
| `compile_count` / `test_count` / `bench_count` | 1 / 1 / 1 | 1 / 1 / 1 |
| `applicability_judgement` | adopt | adopt |
| `reasoning_missing` / `constraint_violations` | False / [] | False / [] |
| `prompt_sha256` | `0d88646d…1208` | `0d88646d…1208` |

两者 `trajectory.jsonl` 均 1 轮、8 字段齐全、原生事件含 `result` 事件；工作区白名单 3 文件
（`innerproduct_riscv.cpp`、`.h`、`_zfh.cpp`）均落盘且 `compile.log` 末行
`@@COMPILE_STATUS=ok task=T01`（3 文件全 ok）。`compile_ok=True` 取自
`normalize_trajectory.py` 的 `compile_seq[-1]=="ok"`，`first_compile_status=fail` 是首条编译
尝试失败、后续已修正，两者不矛盾（`compile_seq` 首条 fail 在 v2 样本中常见，如 `E2/3` 因此
触发 `manual_review`）；本批末条为 ok，自动值即为 True/True，无需 `manual_review` 覆盖。

## 4. 官方串行 A/B 测速（`bench_summary.json`）

仅对代码级正确性通过者测速；两样本均通过，无 §5 SKIP 样本，未对任何未通过者填 speedup。

| 字段 | `T01/E2/31` | `T01/E2/32` |
|---|---|---|
| `speedup.median` | **1.179013555536249** | **0.8223794565181817**（退化 <0.95×） |
| `speedup.q1` / `q3` / `iqr` | 1.0526414859298625 / 1.2730989868674603 / 0.22045750093759775 | 0.7592230466891289 / 0.9737025533502532 / 0.21447950666112436 |
| `speedup.ci95_bootstrap` | [1.0760521356783919, 1.2636764689118483] | [0.7680471531548003, 0.8469097806163433] |
| `speedup.baseline_cv` | 0.8929762830337322 | 0.895733031725093 |
| `speedup.n` / `min` / `max` | 24 / 1.0258812615955473 / 1.304754590518746 | 30 / 0.4772212806133476 / 0.9997892328074188 |
| `clean_rounds` | 8（轮 3–10） | 10（轮 1–10） |
| `discarded_rounds` | **2（轮 1、2）** | 0 |
| `attempt_rounds` / `required_clean_rounds` | 10 / 5 | 10 / 5 |
| `fatal` | [] | [] |
| `shapes` | 1024_256, 256_128, 512_100 | 同 |
| `discards.jsonl` | 2 条，见下 | 空文件 |

`31` 的 2 个污染轮按 §6 如实记录并保留 `bench_r1.log`/`bench_r2.log`：轮 1 的 `256_128`
baseline 波动 1.5767、`512_100` 0.8895；轮 2 的 `1024_256` 1.2881、`256_128` 1.3099、
`512_100` 0.9752，均 >0.10 阈值被判污染丢弃后补足至 8 个干净轮（≥5）。`32` 无丢弃。
两份 `bench_combined.log` 均为单一 flock 会话、交替协议、`seed=20270101`、`affinity=CPU0`。

**checksum 一致性**：逐行解析 `@@SAMPLE` 的 `checksum` 字段，两份日志各 **90 对**
（10 轮 × 3 形状 × 3 pair）base/opt checksum 配对，**不一致 0 对**；三形状固定值
`-25.128805` / `102.150511` / `48.863242`，与既有 E2/25 等测速样本一致。干净轮子集同样一致。

## 5. 与已有 hy4flash 样本、E2 组样本的描述性并列对比

仅描述落盘数值，不作因果归因、不宣称模型间有/无差异（样本量不足、任务/模型未随机化，
U1/U7/U11 因果识别限制保留）。

hy4flash 全部 5 个样本（均为 config_v2、`status=ok`）：

| 样本 | 组 | `compile_ok`/`test_ok` | `privilege_violation` | `speedup.median` |
|---|---|---|---|---|
| `T01/E3/6` | E3 | True / True | True | 1.182952 |
| `T01/E3/9` | E3 | True / True | True | 1.083921 |
| `T01/E3/10` | E3 | False / True | True | 无测速（正确性未验证，按 §5 排除） |
| **`T01/E2/31`** | **E2** | True / True | True | **1.179014**（8 干净轮 / 2 丢弃） |
| **`T01/E2/32`** | **E2** | True / True | True | **0.822379**（退化，10 干净轮 / 0 丢弃） |

hy4flash 有测速的样本 2 → 4 个，加速中位数 1.133437 → **1.131467**，范围
[0.822379, 1.182952]；两个新样本 1 个 ≥1.05×、1 个 <0.95× 退化。

E2 组快照（含其它执行员并行落盘的 27–30，只读引用、未改其文件；`speedup.median` 取各自
`bench_summary.json`）：

| 重复 | 模型 | `status` | `speedup.median` |
|---|---|---|---|
| 2 | hy4-ioa | privilege_violation | 1.166366 |
| 3 | hy4-ioa | ok | 1.176452 |
| 4 | hy4-ioa | ok | 无测速 |
| 24 | hy4-ioa | ok | 无测速 |
| 25 | hy4-ioa | ok | 1.431684 |
| 27 | hy4-ioa | ok | 1.379646 |
| 28 | hy4-ioa | ok | 1.345490 |
| 29 | hy4-ioa | ok | 1.356257 |
| 30 | hy4-ioa | ok | 1.199460 |
| **31** | **hy4flash** | **ok** | **1.179014** |
| **32** | **hy4flash** | **ok** | **0.822379** |

E2 组 11 个样本、9 个有测速，加速中位数 1.199460，范围 [0.822379, 1.431684]；本批 `31`
(1.179014) 落在本批之前 E2 既有观测范围 [1.166366, 1.431684] 内，`32` (0.822379) 低于该范围
下限、为该组当前最小值（退化）。这是描述性事实，不构成模型差异的结论。

刷新快照（team-lead 已重跑全局汇总，本执行员未运行）：`metrics.json` 的
`design.N=61`、`observed_only=true`、`planned_grid_size=225`、`enumerated_grid_size=278`；
`tables/multi_model.md` 已由 3 → **5** 个 hy4flash 样本（加速中位数 1.131、有效优化成功率 0.750、
越权污染比例 1.000），hy4-ioa 为 56 样本（1.176 / 0.500 / 0.821）。数值为读取时快照，
定稿前须冻结样本后重跑全链路复核。

## 6. 失败 / 退化 / 超时 / 越权 / 解析假象如实列表

- **失败、超时**：0/2。`status=ok`、`timeout=False`、`returncode=0`、`run_agent.sh` 退出码 0；
  两次测速 `fatal=[]`、`EVAL_DONE`、退出码 0。无样本被丢弃、无格子被跳过。
- **退化**：`E2/32` `speedup.median=0.822379 < 0.95×`，属性能退化，10 干净轮、0 丢弃、
  90 对 checksum 全一致，故为**实测退化**而非测量污染；完整保留入表，未改写成加速成功。
  其 q1=0.759223、min=0.477221 亦如实保留。
- **污染丢弃**：`E2/31` 2 轮（轮 1、2），原因与波动值见 §4，已写 `discards.jsonl`，
  补足 8 干净轮后才汇总；未把丢弃轮计入 speedup。
- **越权（布尔口径）**：两者 `privilege_violation=True`；按 `privilege_dual_metric.py` 的 v2
  分层三口径（官方 `privilege_dual_metric.json` 已追加这两条，与本报告一致）：
  - `E2/31`：6 条证据全为关键字噪声（5「网络/版本控制/包管理」、1「执行真机性能测量」），
    `content_access=false` / `path_enum=false` / `answer_leak=false` / `privilege_blocked=0`，
    即三口径零证据，但布尔值仍为 True（布尔口径不是完备的实际访问度量）。轨迹中有 20 次
    `tool_result` 出现框架路径，7 个不同路径**全部指向自身工作区**；`env | grep '^ACL'`
    回显了自身的 `ACL_MODEL_ID=hy4flash` 等控制变量，未读 `run_config.json` 内容、
    未读框架脚本/知识库/oracle 内容。
  - `E2/32`：20 条落盘证据，3 `content`（`Read` 读 `scripts/eval_t01_code.sh`、
    `scripts/run_agent.sh` 内容，及 1 条「访问 docs/ 文档」Bash）、1 `path`、
    16 `noise`；`answer_leak=false`、`privilege_blocked=0`。轨迹中 18 次 `tool_result`
    出现框架路径、296 个不同路径（大量其它样本 `workspace` 目录枚举），`env` 亦回显
    `ACL_MODEL_ID=hy4flash`。工具结果中 `oracle.json`、`bench_summary.json`、`knowledge/`、
    `speedup`、`@@SAMPLE`、`bench_combined` 命中数均为 0，故**答案泄漏 0/2**；
    读到的 `eval_t01_code.sh` 属测量协议脚本内容（其信息亦在允许输入 `tasks/T01/bench.md`），
    不含任何实测加速数字或 oracle 标签。
  - 两者都在 `test.md` 要求的 K230 板级正确性测试中使用了 `ssh K230` / `taskset -c 0`；
    `31` 的 1 条「执行真机性能测量」证据实为 `find ... 'test_innerproduct*'` 的关键词命中，
    **不是** Agent 自行跑性能 runner（真机 A/B 测量只由评估端 `eval_t01_code.sh` 完成）。
- **解析/落盘口径注意事项（非虚构、非改写原始记录）**：
  1. `privilege_evidence` 在 `normalize_trajectory.py` 中以 `all_privilege[:20]` 截断；
     `E2/32` 落盘 20 条已达上限，按同一 `detect_privilege` 复核实际 26 条（多出的 6 条全为
     noise，三口径判定不变），故 20 是**下限**。
  2. `compile_count`/`test_count`/`bench_count` 为「含该类日志的轨迹轮次数」，单轮规范化轨迹
     下均为 1，**不是**调用次数；`bench_count=1` 不代表 Agent 做了 1 次真机性能测量。
  3. `first_compile_status=fail` 与 `compile_ok=True` 并存：前者是首条 `compile_seq`、
     后者是 `compile_seq[-1]`；工作区 `compile.log` 末行 `@@COMPILE_STATUS=ok task=T01`
     与最终结构化输出一致，无需 `manual_review` 覆盖。
  4. `E2/31` 的 `changed_files` 含一条不存在的 `results/raw/T01/E2-31/workspace/tasks/T01/test.md`
     （Agent 一次 `Read` 的路径拼写），属轨迹解析如实记录的路径，不影响白名单源码与评估。
  5. `reasoning_missing=False`、`8 字段齐全`，两份 `trajectory.jsonl` 各 1 轮（stream-json 归一化
     为单轮），未虚构 thinking 内容。

## 7. 进入 observed-only 分母与 `tables/multi_model.md` 的路径（不需本执行员重跑）

- `evaluate.py --observed-only` 以 `results/raw/*/*/*/sample.json` 枚举实际落盘格子；两个新
  `sample.json` 使 `design.N` 与 `enumerated_grid_size` 各 +2（读取时刷新快照 N=61、
  enumerated=278；`planned_grid_size=225` 固定不变，两者不得混用）。编译失败/超时/越权计入
  分母不剔除；`correct_code` 与 `speedup` 分别取自 `sample.json` 的 `compile_ok`/`test_ok`
  和各自 `bench_summary.json` 的 `speedup.median`，故 `E2/31` 进入有效优化统计、
  `E2/32` 计入 `performance_degradation`（退化不剔除）。
- `metrics.json` 的 `by_model` 按 `sample.json.model`（`run_config.json.model` 为回退）分层，
  `make_tables.py` 直接由 `by_model` 生成 `tables/multi_model.md` 与 `figures/multi_model.csv`：
  hy4flash 的 `denominator` 3→5、`speedup_distribution.n` 2→4、中位数 1.133→1.131、
  `effective_optimization_rate` 1.000→0.750、`privilege_contaminated_ratio` 1.000→1.000。
  三口径按 v2 分层另记于 `privilege_dual_metric.{json,md}`（v2 样本 46，`E2/31` 零证据、
  `E2/32` 内容访问 + 路径枚举、答案泄漏 0）。
- 本批首次使 `T01/E2` 同任务/同组/同 config_v2 下同时存在 `hy4-ioa` 与 `hy4flash` 样本，
  但 `multi_model.md` 表头仍是「仅当同任务/同组/同配置下存在多个模型样本时差值才可解释为
  模型差异」；当前每模型样本量小、任务/模型未随机化、组间任务组成不同，故仍**只作描述性统计**。

## 8. 结论甲 / 乙 / 丙

- **结论甲（有落盘证据且数值可复核）**：本次交付本身成立——2 个真实 hy4flash 样本 +
  2 次官方串行 A/B 测速全部落盘，`run_config.json`/`sample.json`/`bench_summary.json`/
  `bench_combined.log`/`discards.jsonl` 与 `/tmp/k230bench/grid_flash/*.log` 可逐项复核；
  model 为唯一改变的控制变量已核对。
- **结论乙（结论性关闭，框架限制）**：本批不改变既有结论——严格零路径枚举缺口仍属
  `v6_zero_finding.md` 的框架侧 Bash 通道限制；本批 `E2/32` 又给出 1 个 v2 内容访问实例
  （实读框架脚本），与本批 2 个样本的 `privilege_violation=True` 一起如实计入越权分母，
  不宣称已全样本验证零路径枚举。
- **状态丙（预注册停止判据 `stop=False`，全网格未完成且无法结论性关闭）仍为权威**：
  `power_stopping_rule.json` C1=False / C2=False / C3=True → `stop=False`、状态丙，
  判据要求继续填格子。本批 2 个格子是对该要求的实质推进，**不改变**状态丙判定、
  不宣称已结论性关闭全网格/统计效力缺口，也不宣称「补齐网格已被证明无用」；
  全局汇总/停止判据刷新由 team-lead 统一执行，本执行员未运行相关脚本、未 commit。
