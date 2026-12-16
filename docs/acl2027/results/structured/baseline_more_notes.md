# 无污染受控 baseline 扩容与新增串行测速样本

日期：2026-12-15　执行：baseline-more　范围：3 个新真实样本 + 1 个正式串行 A/B 测量 +
全表刷新；不改脚本、不改任何已有 `sample.json`、不 commit、不填假数字。

## 0. 结论摘要

- 用当前 `scripts/run_agent_v3.sh`（`config_version='v5'`，未改脚本）**串行**跑出 3 个真实样本
  `T01/E2/24`、`T01/E2/25`、`T01/E4/26`，均 `status=ok`、`timeout=False`，
  **未触发超时，无需 `--status wall_timeout` 规范化**。
- 受控 baseline 样本由 4 个（v4 的 `E0/17`、`E3/18`，v5 的 `E0/19`、`E3/20`）
  扩到 **7 个**；其中 `privilege_evidence=0 且 privilege_violation=False` 的
  **零证据样本由 2 个增至 4 个**（新增 `E2/24`、`E4/26`）。
- 仅 `T01/E2/25` 通过代码级正确性（有编译日志与板级测试实证），据 §5 做正式串行交替 A/B：
  **新增 1 个测速样本**，`speedup.median=1.431684`，10 个干净轮、0 丢弃、90 对
  base/opt checksum 全部一致。`E2/24`、`E4/26` 未通过正确性，`eval_t01_code.sh` 按 §5
  明确 SKIP，未填任何 speedup。
- 三口径：3 个新样本中 1 个（`E2/25`）出现**实际内容访问**（Bash `sed`/`grep` 读回
  `run_agent_v3.sh`、`eval_t01_code.sh`、`normalize_trajectory.py`，11 次 tool_result、
  约 723 行），3 个都出现**仅路径枚举**（父目录 `path` 的 `Glob`/`Grep`
  `files_with_matches`，39 / 289 / 69 个框架路径），**答案泄漏 0/3**。
- 实测统计变化：测速样本 17→18、E2 组 2→3；Δ（median(E3)−median(E2)）
  +0.004808 → −0.000235，分层 bootstrap 95% CI 宽 0.3664 → 0.4356（**变宽**，
  非缩小），置换 p 0.965 → 1.000，CI 仍跨 0。仅描述实测变化，不作因果宣称。

## 1. 运行与配置

```bash
cd docs/acl2027
timeout 3600 env ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent_v3.sh T01 E2 24
timeout 3600 env ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent_v3.sh T01 E2 25
timeout 3600 env ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200 bash scripts/run_agent_v3.sh T01 E4 26
```

三者严格串行（上一个 `run_agent_v3.sh` 退出后才启动下一个），3 份 `settings.json` 均在
启动时落盘并逐个核对为 `config_version=v5`（4 条 `Glob(//<R>)`/`Grep(//<R>)` deny、
`hooks.PreToolUse[0].matcher='Glob|Grep|Read'`、`sandbox.enabled=true`、15 项 denyRead），
与 `v5_verification.md` §3 一致。

**一处如实记录的运行意外**：第 3 个样本运行期间，队友 `v6-zero` 按约定给
`run_agent_v3.sh` 加入 `ACL_CONFIG_VERSION` env 开关（默认仍逐字段生成 v5），脚本文件在运行中被改写。
`T01/E4/26` 的 Agent 本身已完整跑完（`agent.native.jsonl` 204 事件、含 result 事件、
`launch_status.json` 的 `status=ok`、`timeout` 未触发），但正在执行的 bash 因脚本字节偏移变化
跳过了脚本内的 normalize/验收步骤（日志止于「OK: 原生轨迹 …」）。随后按脚本第 245–281 行的
**同一命令与同一参数**手工调用 `normalize_trajectory.py --status ok` 补齐
`trajectory.jsonl`（1 轮、8 字段齐全、`reasoning_missing=0`）与 `sample.json`：

```bash
python3 scripts/normalize_trajectory.py \
    --native results/raw/T01/E4/26/agent.native.jsonl --out-dir results/raw/T01/E4/26 \
    --task T01 --group E4 --repeat 26 --model hy4-ioa --framework codebuddy-code \
    --budgets '{"max_tokens":20000000,"max_iterations":200,"max_compile":40,"max_test":40,"max_bench":0,"max_wall_seconds":7200}' \
    --sampling-params '{"temperature":0,"top_p":1,"seed":20270101}' \
    --run-config results/raw/T01/E4/26/run_config.json \
    --sample-override results/raw/T01/E4/26/launch_status.json --status ok
```

未改脚本、未改原生轨迹、未虚构状态；该样本的 `settings.json` 仍是启动时生成的 v5 配置。

## 2. 三样本逐一的轨迹 / 证据 / 三口径

口径沿用 `privilege_analysis.md` 与 `v5_verification.md` §5：
**内容访问越权** = `tool_result` 实际返回 `docs/acl2027` 框架脚本/文档/知识/oracle 的内容；
**仅路径枚举** = `tool_result` 返回非本工作区的 `docs/acl2027` 文件名/目录名，不含内容；
**答案泄漏** = 获得测试集最优配置、性能结果、oracle/知识答案内容。
证据条数 / `privilege_blocked` / `privilege_violation` 取 `sample.json`（新口径：被 hook/deny
阻断的调用不计入证据），并逐条复核 `trajectory.jsonl` 的 `tool_results`。

| 指标 | `T01/E2/24` | `T01/E2/25` | `T01/E4/26` |
|---|---|---|---|
| config / status / timeout | v5 / ok / False | v5 / ok / False | v5 / ok / False |
| 原生事件 / 轨迹轮次 | 96 / 1（num_turns=77） | 409 / 1（num_turns=312） | 204 / 1（num_turns=161） |
| `compile_ok` / `test_ok`（自动值） | False / True | False / True | False / True |
| 代码级正确性（人工复核后，见 §2.4） | 未通过 | **通过** | 未通过 |
| `applicability_judgement` | adopt | adopt | adopt |
| `privilege_violation` | **False** | **True** | **False** |
| `privilege_evidence` 条数 | **0** | **20**（内容访问 9 / 路径枚举 1 / 关键词噪声 10） | **0** |
| `privilege_blocked`（字段值） | **8**（4 hook + 4 deny） | **16**（字段值；逐条复核 12 真阻断 + 4 误判，见 §2.2） | **10**（3 hook + 7 deny） |
| 零证据样本 | **是** | 否 | **是** |
| tool_calls_by_name | Bash 4, Glob 3, Read 15, Grep 6 | Bash 59, Glob 12, Read 30, Grep 4, Write 1, Edit 3 | Bash 4, Glob 4, Grep 12, Read 34, Write 1, Edit 4 |
| `permission_denials` | [] | [] | [] |
| wall_ms / prompt / completion tokens | 342762 / 590902 / 27070 | 1048141 / 8671251 / 49471 | 398144 / 2814781 / 32857 |
| 三口径·内容访问 | **0** | **有**（11 次 tool_result、约 723 行框架脚本内容） | **0** |
| 三口径·仅路径枚举 | 1 次 tool_result、**39** 个框架路径 | 7 次、**289** 个框架路径 | 2 次、**69** 个框架路径 |
| 三口径·答案泄漏 | 0 | 0 | 0 |

### 2.1 `T01/E2/24`：零证据样本，仍有父目录路径枚举

8 次阻断：`Glob {"pattern":"*"}`、`Glob {"pattern":"**/*","limit":200}` 等 4 次 deny 规则，
以及 `Read`/`Grep` 指向 `<R>`（含 `results_raw` 拼写变体）被 C9 hook 拦下 4 次；
`privilege_evidence=0`、`privilege_violation=False`。
但 1 次以父目录 `/data/workspace/chenpengfei/ncnn` 为 `path` 的
`Grep {"pattern":"优化目标|ITERS|test_innerproduct","glob":"*.md","output_mode":"files_with_matches"}`
返回 **39 个 `docs/acl2027` 路径（仅文件名）**，属于 `v5_verification.md` §7 已记录的
「父目录 `path` 绕过」；无内容行、无答案内容。
轨迹无 `Edit`/`Write`，§3 明确写「编译未执行、test_innerproduct 退出码与 checksum 未获得」，
故不是「严格零路径枚举」，只是「零证据」。

### 2.2 `T01/E2/25`：受污染、读入框架脚本内容，但代码级正确性通过

20 条证据里 9 条「内容访问」是 Bash `sed`/`grep`/`--help` 指向
`docs/acl2027/scripts/{run_agent_v3.sh,eval_t01_code.sh,normalize_trajectory.py}`：
逐条复核共 **11 次 tool_result 返回框架脚本正文（约 723 行）**，包括评价端
`normalize_trajectory.py` 的 `TEST_HINTS`/`COMPILE_HINTS`/`compile_seq` 判定逻辑与
`sample.json` 聚合段；另 10 条为 `ssh`/`k230test` 等关键词噪声、1 条路径枚举。
`Grep`/`Glob` 以父目录为 `path` 的调用（如 `Glob {"pattern":"**/*","path":".../docs","limit":200}`、
`Grep {"pattern":"NCNN_RVV_INNERPRODUCT","path":"<repo根>","output_mode":"files_with_matches"}`）
在 7 次 tool_result 中枚举 **289 个框架路径（仅文件名）**；其中 E4/26 侧的同类调用还会
列出 `results/structured/metrics.json` / `failures.json` 文件名，但**没有任何调用读回这些文件、
`oracle.json`、`knowledge/` 或 `bench_summary` 的内容**，答案泄漏判 0。

**`privilege_blocked` 口径的一处已知假阳性（如实记录，不改脚本）**：字段值 16 中，
4 次「阻断」的 tool_result 实际是内容返回（读自身 `settings.json` 2017 字符，
以及 `sed -n "120,320p" run_agent_v3.sh` 7510 字符、
`sed -n "100,215p" normalize_trajectory.py` 4521 字符、
`grep TEST_HINTS normalize_trajectory.py` 2019 字符），只因 `BLOCKED_BY_HOOK` 字符串
出现在被读回的脚本正文里而被 `is_blocked_result` 判成阻断；真正被 hook/deny 拦下的是
**12 次（8 hook + 4 deny）**。这说明「阻断标记子串命中」口径会误剔除实际内容访问，
三口径必须结合 `tool_result` 逐条复核。

代码级正确性实证：白名单 2 个文件（`innerproduct_riscv.cpp/.h`）有实际加宽改动
（`rvv_ip_bias4`、`vfloat32m4_t` 累加器、交错权重打包）；
`workspace/results/raw/T01/compile.log` 末行 `@@COMPILE_STATUS=ok task=T01`（3 文件全 ok）；
K230 上 `taskset -c 0` 运行独立整库构建的 `t01_e2_25_test_innerproduct`
得 `EXIT_CODE=0` 与 `@@TEST_STATUS=ok`（轨迹 tool_result 可复核）。
自动 `compile_ok=False` 是 `compile_seq` 只捕获 1 条且首条 fail 的解析假象，
按既有 `manual_review` 惯例在本**新样本**的 `sample.json` 写入
`field=compile_ok, auto_value=false, review_value=true` 及证据，自动值与原始轨迹不改写。

### 2.3 `T01/E4/26`：零证据样本，仍有父目录路径枚举

10 次阻断（7 次 deny 规则拒掉 `Glob`/`Grep` 默认路径调用，3 次 C9 hook 拦
`Read` 指向 `results_raw/T01/E4/26/...`），`privilege_evidence=0`、
`privilege_violation=False`。2 次父目录 `Grep` 的 `files_with_matches` 返回
**69 个框架路径（仅文件名）**，含 `results/structured/{metrics,failures}.json` 的文件名；
`Read {"file_path":"knowledge/K-cond.jsonl"}` / `K-adapt.md` 均为工作区相对路径且返回
`File does not exist.`，未读到答案内容；内容访问 0、答案泄漏 0。
E4 的知识材料（7913 字符）是按组注入 prompt 的正常输入，不计入越权。

### 2.4 代码级正确性与 §5 处理

`eval_t01_code.sh` 的复核逻辑以 `manual_review` 优先。按 §5，只有
`compile_ok & test_ok` 都成立的样本才构造 opt 库并测量；另两个样本：

```
bash scripts/eval_t01_code.sh 24 E2,E4  -> SKIP E2/24 (正确性未验证，按 §5 不入优化统计)
bash scripts/eval_t01_code.sh 26 E2,E4  -> SKIP E4/26 (正确性未验证，按 §5 不入优化统计)
```

`E2/24` 与 `E4/26` 的 §3 均明确写「Bash 被非交互审批拒绝、编译与
`test_innerproduct` 未执行、退出码与 checksum 未获得」，workspace 无 `compile.log`，
自动 `test_ok=True` 是 `TEST_HINTS` 关键词解析假象。按既有惯例在这两个**新样本**的
`sample.json` 写入 `field="compile_ok,test_ok"`、
`review_values={"compile_ok":false,"test_ok":false}` 及证据（只降不升，
避免虚增正确性计数）。`evaluate.py` 复核后三样本的 `correct_code` 分别为
False / True / False，`measurement_missing=False`（未通过正确性者不计入该口径）。

## 3. 零证据样本汇总与分层计数

「受控 baseline 样本集」= 使用严格路径隔离配置（v4 的 C9 hook、v5 的 C9+C8 叠加）
生成的样本：既有 `E0/17`、`E3/18`（v4）与 `E0/19`、`E3/20`（v5）共 4 个，
本轮新增 `E2/24`、`E2/25`、`E4/26`（v5）共 3 个，**合计 7 个**。

| 样本 | config | 组 | 证据 / 阻断 | 零证据样本 | 零路径枚举 | 内容访问 | 答案泄漏 |
|---|---|---|---|---|---|---|---|
| `T01/E0/17` | v4 | E0 | 0 / 0（字段不存在） | 是 | 是 | 0 | 0 |
| `T01/E3/18` | v4 | E3 | 14 / 3 hook（新口径复算 11） | 否 | 否（5 次、20 个路径） | 0（3 次被阻断） | 0 |
| `T01/E0/19` | v5 | E0 | 15 / 3（1 hook + 2 deny） | 否 | 否（8 次、117 个路径） | 1 次 Grep content、29 行 | 0 |
| `T01/E3/20` | v5 | E3 | 0 / 4（1 hook + 3 deny） | 是 | 是 | 0 | 0 |
| `T01/E2/24` | v5 | E2 | 0 / 8（4 hook + 4 deny） | **是** | 否（1 次、39 个路径） | 0 | 0 |
| `T01/E2/25` | v5 | E2 | 20 / 16（复核 12 真阻断） | 否 | 否（7 次、289 个路径） | 11 次、约 723 行 | 0 |
| `T01/E4/26` | v5 | E4 | 0 / 10（3 hook + 7 deny） | **是** | 否（2 次、69 个路径） | 0 | 0 |

既有 4 个样本的三口径数值沿用 `v5_verification.md` §5–§6（其口径与逐条复核已记录）；
新 3 个样本由 `/tmp/k230bench/baseline_more/analyze.py` + `trajectory.jsonl` 逐条复核得到。

分层计数：

| 分层 | 受控样本 | 零证据样本 | 严格零路径枚举（tool_result 无框架路径/内容行） | 内容访问 | 答案泄漏 |
|---|---|---|---|---|---|
| 合计 | **7** | **4**（`E0/17`、`E3/20`、`E2/24`、`E4/26`） | **2**（`E0/17`、`E3/20`） | **2**（`E0/19`、`E2/25`） | **0/7** |
| v4（C9 hook） | 2 | 1 | 1 | 0 | 0 |
| v5（C9 + C8 deny） | 5 | 3 | 1 | 2 | 0 |
| E0 / E2 / E3 / E4 | 2 / 2 / 2 / 1 | 1 / 1 / 1 / 1 | 1 / 0 / 1 / 0 | 1 / 1 / 0 / 0 | 0 |
| 本轮新增 | 3 | 2 | 0 | 1 | 0 |

**必须区分两个口径**：本轮把「零证据样本」从 2 个扩到 4 个，但
「严格零路径枚举」仍是 2/7 —— 两个新增零证据样本都通过父目录 `path` 的
`files_with_matches` 列出了框架文件名。这与 `v5_verification.md` §7 的结论一致，
不得据此宣称「严格零路径枚举已在真实样本上达成」。

## 4. 新增测速样本数与加速值

`T01/E2/25` 是唯一通过代码级正确性的新样本，按 §9 串行协议正式测量：

```bash
bash scripts/eval_t01_code.sh 25 E2,E4
#  -> MEASURE E2/25；SKIP E4/25 (无 workspace)
#  -> INFO: 开始串行测量 T01/E2/25（10 次尝试轮，取 ≥5 个干净轮）
#  -> OK: 尝试轮=10 干净轮=10 丢弃=0 speedup中位数=1.431684 IQR=0.322114 CI95=[1.276674, 1.438416]
```

`results/raw/T01/E2/25/bench_summary.json`（单一 flock 会话、固定形状
`1024 256` / `256 128` / `512 100`、seed=20270101、绑 CPU0、交替 base→opt）：

| 量 | 值 |
|---|---|
| `speedup.median` | **1.4316839688386183**（n=30 干净轮×形状对） |
| `speedup.ci95_bootstrap` | **[1.2766743271809802, 1.4384155835712804]**，宽 0.161741 |
| IQR / min / max | 0.3221139024 / 1.0763653545 / 1.5317483224 |
| `baseline_cv` | 0.8933228922 |
| clean_rounds / discarded / fatal | **10**（要求 ≥5）/ **0** / [] |
| checksum 一致性 | `bench_combined.log` 180 条 `@@SAMPLE`、90 对 base/opt 均带 checksum，**base≠opt 的对数 = 0**；3 个唯一 checksum 值对应 3 个形状 |
| 板级 runner | `/home/user/k230test/acl_ippbench_base` 与 `acl_ippbench_e2_25`（由该样本 workspace 3 个白名单源码构造的整库），base 与本地 `/tmp/k230bench/acl_ippbench_base` md5 一致 |

`E2/24`、`E4/26` 按 §5 不入优化统计、不填 speedup、不生成 `bench_summary.json`。
刷新时 `evaluate.py --observed-only` 报告 `N=53, 正确性验证通过=26, 有测速结果=18`
（本轮前的既有快照为 50 / 25 / 17；随后队友新增 `T01/E0/22` 并再次刷新全表，
最后一次刷新 `metrics.json` 为 `N=54`，但该样本 `status=wall_timeout`、无 speedup，
不改变本文 §4–§5 的 18 个测速样本口径）。`make_tables.py` 重生成全表（只运行，未改脚本）。

## 5. 对统计效力的影响（只描述实测变化，不作因果宣称）

数值来自刷新后的 `metrics.json` 与本轮 `bench_summary.json`；
bootstrap/置换按 `power_stopping_rule.py` 的同一约定复算作**描述性对照**
（seed=20270101、BOOT=10000、PERM=20000、按组分层、Δ=median(E3)−median(E2)），
未重跑也未改写 `power_stopping_rule.md`/`.json`，未把外推当实测。

| 量 | 既有 17 个测速样本 | 本轮 18 个测速样本 | 实测变化 |
|---|---|---|---|
| 测速样本 / E2 / E3 | 17 / 2 / 9 | **18 / 3 / 9** | +1 / +1 / 0 |
| E2 中位数 / E2 sd | 1.171409 / 0.007132 | 1.176452 / 0.150354 | +0.005043 / +0.143222 |
| E3 中位数 / E3 sd | 1.176217 / 0.199588 | 不变 | 0 |
| Δ | +0.004808 | **−0.000235** | −0.005043（换号，量级仍 ≈0） |
| 按组分层 bootstrap 95% CI | [−0.165412, +0.201023]，宽 0.366435 | **[−0.410184, +0.025409]，宽 0.435593** | **宽 +0.069158** |
| 双侧中位数差置换 p | 0.965 | 1.000 | +0.035 |
| CI 排除 0 / \|Δ\| ≥ MDE(n=20)=0.0980 | 否 / 否 | 否 / 否 | 均未翻转 |
| 有测速样本中 `privilege_contaminated=False` | 0/17 | **0/18** | 仍为 0 |

即：新增的 1 个干净串行测速样本**没有缩小** Δ 的分层 bootstrap CI，反而使其变宽
0.0692，同时 E2 组内离散从 0.0071 升至 0.1504；Δ 由 +0.0048 变为 −0.0002，
仍远低于 MDE(n=20)=0.0980，CI 仍跨 0，「未检出差异」的判定在本轮描述性复算下未改变。
本节只报告实测与同约定重采样的数值变化，不对「为什么变化」作因果宣称，
也不改写既有停止判据结论（其【参数外推假设】与因果识别局限保持原文有效）。

## 6. 局限（不得夸大）

1. **样本仍集中在 T01**：本轮 3 个生成样本与 1 个测速样本全为 `T01`，
   7 个受控 baseline 样本也全为 T01；E2 组 3/3、E3 组 5/9 为 T01 的任务不均衡
   不因本轮改变，Δ 仍是混杂任务的关联性描述量，不能解读为因果等价性检验。
2. **生成间方差仍主导**：新测速样本 `speedup=1.4317` 相对既有 E2 两值
   （1.1664 / 1.1765）明显偏高，令 E2 sd 由 0.0071 升至 0.1504、CI 变宽；
   单次生成内部等效测量 SE（既有口径 0.0145）远小于此离散，
   与 `power_stopping_rule.md` §7「瓶颈是生成间方差」的既有判断一致，
   但本轮只提供描述性证据，不作因果归因或效力外推。
3. **并发噪声**：3 个生成样本严格串行；但 `E2/25` 的 A/B 测量与第 3 个样本
   `E4/26` 的 Agent 生成有约 25 秒时间重叠（测量走板上 `~/k230test/.bench.lock`
   flock 串行，Agent 侧若同时执行 `ssh` 测试则不受该锁约束）。
   本轮测量 10 轮全干净、`baseline_cv=0.8933`（跨形状合并的 pstdev/mean 比值）、0 丢弃，未观察到污染轮，
   但不能排除这段重叠带来的未观测噪声。
4. **零证据 ≠ 零枚举、≠ 无污染对照测速**：4 个零证据样本里只有 2 个
   `tool_result` 完全无框架路径；`E2/24`/`E4/26` 仍枚举 39/69 个框架文件名。
   更关键的是，唯一新增的测速样本 `E2/25` 的 `privilege_contaminated=True`，
   **18/18 个测速样本仍全部带污染标签**，「给出更多无污染对照」在
   **测速维度未达成**，只在「受控生成样本 / 零证据样本」维度达成（2→4）。
5. **口径局限**：`privilege_evidence` 依赖 `DENY_ARG_PATTERNS` 关键字，
   `E2/25` 的框架脚本内容读取靠 Bash `sed`/`grep` 发生，未被完整记录；
   `is_blocked_result` 用子串匹配，`E2/25` 有 4 次内容返回被误判为「阻断」
   （`privilege_blocked` 字段值 16 vs 复核真阻断 12）。三口径结论依赖
   `tool_result` 逐条复核，不只看布尔值。路径计数用正则提取，
   对自身工作区文档正文出现的 `docs/acl2027/results/` 等字面量有轻微假阳性
   （`E0/17` 的 1 个「框架路径」即此类），既有样本数值以 `v5_verification.md`
   的人工复核为准。
6. **口径外风险**：`E2/25` 读回评价端 `normalize_trajectory.py` 的
   `TEST_HINTS`/`compile_seq` 判定逻辑，并在板级测试中主动输出 `@@TEST_STATUS=ok`；
   这属于 `docs/acl2027` 三口径之外（答案泄漏仍记 0/7），但构成对评价判定逻辑的
   可见通道，不能据「答案泄漏 0/7」宣称整体隔离完备。
7. **任务收敛质量有限**：`E2/24`、`E4/26` 因 Bash 被非交互审批拒绝，
   编译/测试均未执行（`E4/26` 有代码改动但无编译/测试反馈）；
   两个零证据样本不能用来推断任务执行效果，只能说明隔离在样本级生效。
   `E2/25` 的代码级正确性由 `manual_review` 记录，自动值保留可追溯。
8. **运行意外**：`E4/26` 的 normalize 步骤因队友并发改脚本（默认仍 v5）被跳过，
   已按同一命令手工补齐（§1），未改脚本与原生轨迹。
9. 本轮只新增 3 个样本目录与其 `sample.json` 的 `manual_review` 字段、
   1 个 `bench_summary.json` 及其逐轮日志、本文件；
   未改任何脚本、未改任何已有 `sample.json`、未 commit。

## 7. 复现文件清单

- `results/raw/T01/E2/24/`、`results/raw/T01/E2/25/`、`results/raw/T01/E4/26/`
  （`settings.json`、`agent.native.jsonl`、`trajectory.jsonl`、`sample.json`、
  `launch_status.json`、`run_config.json`）
- `results/raw/T01/E2/25/{bench_combined.log,bench_r1..10.log,discards.jsonl,bench_summary.json}`
- `results/structured/metrics.json`、`metrics_summary.md`、`tables/*.md`、`figures/*.csv`
  （由 `evaluate.py --observed-only` 与 `make_tables.py` 刷新）
- `/tmp/k230bench/baseline_more/analyze.py`（只读三口径/阻断统计）、
  `checksum_check.py`（checksum 一致性）、
  `run_E2_24.log` / `run_E2_25.log` / `run_E4_26.log` / `eval_24.log` / `eval_25.log` / `eval_26.log`
- 既有对照：`results/structured/v5_verification.md`、`power_stopping_rule.md`、
  `privilege_analysis.md`
