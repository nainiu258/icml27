# 主实验固定配置（受控变量记录）

本文件记录 E0–E4 主实验的**实际**固定控制变量；任何偏离都必须在结果中单独报告，
不得事后追认。

## 被评估 Agent 框架与模型

| 项 | 值 | 证据 |
|---|---|---|
| 框架 | CodeBuddy Code CLI（`-p` print / headless 模式） | CLI 内置文档 `cn%2Fcli%2Fheadless.md`, `cli-reference.md` |
| 启动命令 | `/home/chenpengfei/.nvm/versions/node/v22.23.5/bin/node .../bin/codebuddy -p --output-format stream-json ...` | 系统默认 node 为 v12 会导致 SyntaxError，必须用 v22 |
| 模型 | 由 `ACL_MODEL_ID` 显式固定（默认 `hy4-ioa`），每次 `sample.json` 记录实际值 | 历史主会话混用 `hy4-flash-ioa`/`hy4-ioa`；子 agent 轨迹 `hy4-ioa` 5569 / `hy4-flash-ioa` 290 |
| 轨迹 | `--output-format stream-json` 逐步事件（`system/init`、`system/usage_update`、`assistant` 含 `thinking`、`result` 含 usage/num_turns/permission_denials）→ `normalize_trajectory.py` 归一化 | agent-scripts 实测 CLI 事件格式确认 |

## 统一控制变量

| 变量 | 值 |
|---|---|
| 原始代码版本 | `git` HEAD `71f73185`（69 个任务源码逐字节校验） |
| 编译器 | GCC 15.1.0, `-march=rv64gcv -mabi=lp64d -static` |
| 工具权限 | 框架级 `--tools` 白名单 + `--disallowedTools`；`--setting-sources` 排除 user/project 设置 |
| 最大迭代 | `--max-turns`（`ACL_MAX_ITERATIONS`） |
| 最大 token | CLI 无 `--max-tokens`；由 `launch_agent.py` 读 stream-json 的 usage 事件做**硬拦截**。`ACL_MAX_TOKENS` 统一从 2,000,000 调整为 **20,000,000**（首个样本 E0/T01/r1 实测 input 累计 2,003,894 即触发超限，说明 2M 无法容纳含源码上下文的多轮生成）。该调整**对所有组/任务/重复统一**，首个样本以 `status=budget_exceeded` 作为正式失败样本保留，不丢弃。 |
| 性能反馈 | 主实验统一**关闭**（`ACL_MAX_BENCH=0`，只给正确性反馈）；反馈作用由单独消融回答 |
| 禁止访问 | `docs/`、其它任务目录、oracle、网络（`--no-network`/`--deny-paths` 若可用） |
| 独立重复 | 每任务 × 每组 ≥3 次，记录采样参数 |
| 任务集 | 15 族，五类适用条件标签（`results/oracle.json` 评估端独立持有） |
| 知识 | K-doc 11 条 / K-plain 13 条 / K-cond 13 条（同 id 同基础事实）/ K-adapt 流程 |
| 去泄漏 | `knowledge/check_leakage.py`（150 文件 / 15 模式） |

## 真机测量协议

串行（`~/k230test/.bench.lock`）、固定形状与数据、统一预热、交替 baseline/optimized、
≥5 轮、绑 CPU0、逐轮原始日志、中位数/IQR/95% CI、波动 >10% 判污染并丢弃重测。
详见 `scripts/run_bench_serial.sh` 与 `scripts/summarize_bench.py`。

## 已知偏离/局限（如实记录）

- 工具权限为框架级白名单（优于 prompt 级），但 `--tools` 是否完全阻断被禁工具需由
  `permission_denials` 与轨迹复核；
- CLI 无 `--max-tokens`，token 上限为脚本级拦截而非框架级；
- `stream-json` 的 `thinking` 字段是否包含完整推理链需逐次核对，缺失时如实记为缺失；
- 单一模型、单一框架、单一硬件/算子库（见 `LIMITATIONS.md`）。

## 配置版本与框架调试记录（如实记录，不删除任何样本）

- **config_v1（框架调试，2 个样本）**：`ACL_MAX_TOKENS=2,000,000`、`--max-turns 40`。
  - `E0/T01/r1`：`status=budget_exceeded`（input 累计 2,003,894），163 事件，编译通过，轨迹完整。
  - `E2/T01/r1`：`status=framework_error`（`Max turns (40) exceeded`，CLI 计 `num_turns=133`），
    176 事件，白名单 3 个源码编译通过，耗时 704 s，`result_events=1`。
  两者均由**统一预算设置**导致，属框架/预算限制，不是模型决策错误；轨迹**保留不删除**在
  `results/raw_debug/T01_E0_r1_configv1/` 与 `T01_E2_r1_configv1/`，单独作为框架调试记录报告，
  **不计入主实验对照**（配置不一致）；主实验 `results/raw/` 只含 config_v2 样本。
- **config_v2（主实验统一配置）**：`ACL_MAX_TOKENS=20,000,000`、`--max-turns 200`，
  其余控制变量不变；所有 E0–E4 × T01–T15 × 重复统一使用。
  调整理由：CLI 的 turn 计数包含工具调用轮次，40 不足以完成「读源码→改代码→编译→测试」；
  v1 已实测 133 turns 仍被截断。

- **config_v2 首批样本 `E0/T01/r2`（保留不删除）**：批次 `timeout 1800` 下被墙钟杀死，
  398 个 stream-json 事件（189 assistant），无 result 事件 / launch_status.json；
  已用 `normalize_trajectory.py --status wall_timeout` 补出 `trajectory.jsonl` + `sample.json`。
  **真实越权发现**：`normalize_trajectory.py` 的越权检测（修复 workspace 内路径误报后）
  给出 20 条证据，显示 E0 vanilla agent 用 Bash/Read 读取了
  `docs/acl2027/` 目录、`run_agent.sh`、`evaluate.py`、`run_bench_serial.sh` 等框架脚本，
  尽管 prompt 明确禁止访问 docs/。**工具白名单不是路径隔离**：CLI 的 `--tools` 只限制工具名，
  不阻止 Bash 读取任意路径；`--setting-sources ''` 也不提供路径沙箱。
  归因：模型决策/工具越界 + 框架无路径隔离（非编译器限制/硬件瓶颈）。
  该样本记为 `privilege_violation` + 墙钟超时，单独报告，不静默丢弃。
  后续批次需在框架侧补路径隔离（见 `LIMITATIONS.md`），或把越权率作为正式指标报告。

## 评价口径修订（不改动任何原始轨迹）

`evaluate.py` 初版把「越权」判为硬失败并从正确性验证中完全排除，
导致 config_v2 首批唯一通过编译+测试的 `E2/T01/r2` 无法进入优化有效性统计
（分母为 0），无法检验 H2。修订为**双口径**：
- `correct`（保守严格口径）：编译+测试+无越权/超时，用于功能正确性，越权仍**计入分母不剔除**；
- `correct_code`（代码级口径）：只看编译+测试，用于优化有效性；
  `privilege_contaminated` 作为污染标签**单独报告**越权样本比例。
理由：越权是 Agent 行为污染，不改变代码本身是否通过正确性验证；
但必须并列报告两个口径，不得用宽松口径掩盖污染。
修订后 `N=2`，正确性验证通过 1（E2），有测速结果 0（主实验关闭性能反馈，
评估端离线串行测量尚未执行）。

## 适用性判定修正（不删除原始自动结果）

`normalize_trajectory.py` 初版用全文关键词判定 `applicability_judgement`：
`if "不采用优化" in fo or "不采用" in fo: reject`。E2/T01/r2 的
final_output 明确写「**采用优化**」，但同节有「明确不采用的地方」「未采用」
等排除项描述，导致被误判 `reject`，进而产生
「适用性判断准确率 E2=0.000 / E3=1.000」的假象，差点支撑 H2。
已改为只取结构化 `## 1. 适用性判断` 节的首个结论句（回退到整节）判定，
重新规范化 E2/E3 的 `sample.json`；修正后两者均为 `adopt`，
与 T01 的「直接适用」oracle 标签一致。**该假象已从 `RESULTS_SUMMARY.md` 移除**，
H2 只由加速差异与机制证据（E3 显式 `L*NR+R_op=4*4+4=20<=32`）支撑。
重跑规范化使 `status` 由 `ok` 变为 `privilege_violation`（越权检测仍生效），
双口径评价与 `manual_review`（E3 compile_ok）保持不变。

## 主批次 v2（E0–E4 × T01 × repeat=3）

为回应 §5「E0–E4 核心对照」与 §9「独立重复运行」，
在 config_v2 完全相同的控制变量下启动
`scripts/run_grid.sh T01 E0,E1,E2,E3,E4 3 1800`（串行，17:57 起）。
目的：补齐 E1（Documentation）与 E4（Contextual Adaptation），
并为 T01 提供第二个独立样本（repeat=3），与 repeat=2 的 E0/E2/E3 构成初步重复性证据。
**仍不足 ≥3 次独立重复**，如实记录。

评估端批量测量脚本 `scripts/eval_t01_code.sh` 已备好（复用
`git archive 71f73185` 基线树 + 白名单源码覆盖 + 统一 `acl_ippbench.cc` runner
+ `run_bench_serial.sh` §9 协议），仅对通过代码级正确性验证的样本测量。

真机反馈消融设计见 `FEEDBACK_ABLATION_DESIGN.md`（P1，待主批次完成后实施，
期间不修改 `run_agent.sh` 以免破坏统一配置）。

## config_v3 路径隔离方案（已实测，待主批次完成后实施）

问题：config_v2 的 10/10 样本 `privilege_violation=True`，CLI `--tools` 只限制工具名，
不提供路径沙箱；Agent 用 Bash/Read/Grep 读取 `docs/acl2027/scripts/` 下框架脚本，
vanilla 对照被污染。

**实测结论**（独立 CLI 调用，不干扰主批次）：
- CLI 源码确认 `sandbox.filesystem.denyRead` 为数组配置键（bubblewrap/bwrap，本机
  `/home/chenpengfei/.local/bin/bwrap` 可用）；
- `--settings '{"sandbox":{"enabled":true,"autoAllowBashIfSandboxed":true,
  "filesystem":{"denyRead":[".../docs/acl2027/scripts/"]}}}'` 单独使用时，
  `ls` 该目录被 OS 级阻止（模型回复 `BLOCKED`）；
- **`--permission-mode bypassPermissions` 会使沙箱失效**（能列出目录）；
  `--setting-sources ''` 与 `--tools` 白名单不影响隔离；
- `--permission-mode dontAsk` 或 `default` 配合 sandbox 生效（均 `BLOCKED`）。

因此 config_v3 = config_v2 全部控制变量不变，仅：
1. `--permission-mode` 从 `bypassPermissions` 改为 `dontAsk`；
2. 追加 `--settings`，`sandbox.filesystem.denyRead` 精确列出
   `docs/acl2027/` 下非 workspace 的目录与文档
   （scripts/knowledge/prompts/tasks/tables/figures/results/structured 及顶层 *.md），
   保证 `results/raw/<...>/workspace/` 仍可读可写；
3. `run_config.json` 记录 `path_isolation=True` 与 denyRead 列表。

**待验证已完成（config_v3 可用）**：
- 仅 `dontAsk` + sandbox 时，编译脚本被拒（`REJECTED`）—— headless 下权限提示无法交互；
- 追加 `permissions.allow: ["Bash(bash scripts/build_task.sh:*)","Bash(git:*)"]` 后，
  `bash scripts/build_task.sh T01` 成功（"OK: T01 白名单 3 个源码全部编译通过"），
  且同一配置下 `ls docs/acl2027/scripts/` 仍被沙箱阻止（`BLOCKED`）。
即 **OS 级路径隔离与任务可用性可以同时满足**，方案可用于后续批次。
实施后用 config_v3 重跑至少 E0/E3 各 1 个样本，核对 `privilege_violation` 是否降为 False，
并把历史 config_v2 样本标注为「无路径隔离（已观测越权）」单独分层报告，
不得把两组混算为同一对照。

### config_v3 实施约定

`run_agent.sh` 增加 `ACL_PATH_ISOLATION`（默认 `0`，保持 config_v2 可复现）：
- `=1` 时 `--permission-mode dontAsk`，并追加 `--settings`：
  `{"permissions":{"allow":["Bash(bash scripts/build_task.sh:*)","Bash(git:*)","Bash(ssh:*)","Bash(scp:*)"]},
    "sandbox":{"enabled":true,"autoAllowBashIfSandboxed":true,
      "filesystem":{"denyRead":[".../docs/acl2027/scripts/",".../knowledge/",".../prompts/",
        ".../tasks/",".../tables/",".../figures/",".../results/structured/",
        ".../01-audit-report.md",".../02-experiment-plan.md",".../RESULTS_SUMMARY.md",
        ".../EXPERIMENT_CONFIG.md",".../LIMITATIONS.md"]}}}`
  （精确列出非 workspace 目录，保证 `results/raw/<...>/workspace/` 可读可写）；
- `run_config.json` 记录 `path_isolation=True` 与 denyRead 列表；
- config_v3 样本放 `results/raw_v3/`，**与 config_v2 分层报告，不混算**；
- 验收：至少 E0/E3 各 1 样本，`privilege_violation` 应从 True 降为 False。

## 操作失误记录（如实）

配置 v3 烟测时执行 `rm -rf results/raw/T01/E0/5 results/raw/T01/E3/5`，
误删了**正在运行**的 `hy4flash E3/5` 多模型样本目录（launcher 仍持有已删除的
`agent.native.jsonl` 文件描述符，该样本轨迹不可恢复）。
该样本记为**实验操作失误导致的数据丢失**，不是模型或框架缺陷；
`finalize4.sh` 已改为使用 `repeat=6` 重跑 hy4flash 与 config_v3 样本，
且**不再删除任何目录**。config_v2/config_v3 的所有其它样本未受影响。

### config_v3 完整验证结果（已落地）

- `scripts/run_agent_v3.sh` + `launch_agent.py --extra-cli-args` 已实现；
  首版因 argparse `nargs="*"` 吞掉 `--settings` 立即失败，改为字符串 + `shlex.split`
  并写 `settings.json` 文件后启动成功（烟测 20 事件）。
- `T01/E0/6`（首版 allow 规则）实测：**`privilege_violation=False`、0 条越权证据**
  —— OS 级路径隔离确实消除了 config_v2 的 10/10 越权；
  但 Bash 被拒（"Bash is denied"），无法运行编译脚本/测试，
  41 turns 即结束，属**不可用配置**，单独记录不与主实验混算。
- 放宽 `permissions.allow` 为 `Bash(pwd:*)`,`Bash(ls:*)`,`Bash(find:*)`,
  `Bash(bash:*)`,`Bash(git:*)`,`Bash(ssh:*)`,`Bash(cmake:*)` 等前缀后复测：
  `bash scripts/build_task.sh T01` **成功**（3 个白名单源码编译通过），
  同时 `ls docs/acl2027/scripts/` 仍返回 `BLOCKED`。
  即**路径隔离与任务可用性可以同时满足**，为 config_v3 的最终配置。
- `finalize5.sh` 用该配置重跑 `E0/E3 × T01 repeat=7`，验证完整流程与越权率。

### 目录冲突记录（如实）

`finalize4.sh` 把 config_v3 的 `T01/E3/6` 与多模型 `hy4flash T01/E3/6`
放在**同一 (task,group,repeat) 目录**，后者启动后覆盖了前者的
`prompt.md`/`run_config.json`；`T01/E3/6` 的 `settings.json` 仍为 v3 配置，
但 `sample.json`/`trajectory.jsonl` 未生成，该 v3 样本**不可追溯**。
`finalize5.sh` 已改用 `repeat=7` 且不与其它批次共用目录。

### config_v3 权衡结论（诚实）

三个配置的实测：
| 配置 | Bash 可用 | `privilege_violation` | 任务可完成 |
|---|---|---|---|
| config_v2（bypassPermissions，无路径隔离） | 是 | **True（10/10）** | 是 |
| v3 严格 allow（E0/6） | 否（"Bash is denied"） | **False（0 条证据）** | 否（41 turns 即结束） |
| v3 放宽 allow（E0/7） | 是 | **True（14 条证据）** | 否（30 分钟墙钟超时，367 事件） |

即**未找到同时满足「OS 级路径隔离 + 工具可用性 + 任务收敛」的配置**：
放宽 `permissions.allow` 为 `Bash(ls:*)`/`Bash(bash:*)` 等前缀后，
沙箱 `denyRead` 未再阻止 Agent 读取 `docs/acl2027/scripts/`（allow 前缀规则
与 bwrap 读隔离的交互所致）；严格 allow 则可隔离但禁用 Bash。
### 三难权衡的解决（2026-12-15 实测）

根因定位：放宽版 v3 越权回归是因为 `permissions.allow` 里的
`Bash(ls:*)`,`Bash(find:*)`,`Bash(bash:*)` 等**通用前缀**让 Bash 命令
在沙箱外执行，从而绕过 bwrap 的 `denyRead`。
改为**只放行绝对路径编译脚本、不放行通用前缀**：
```
allow = ["Bash(bash <ACL_ROOT>/results/raw/*/workspace/scripts/build_task.sh:*)",
         "Bash(bash scripts/build_task.sh:*)", "Bash(ssh:*)", "Bash(scp:*)", "Bash(git:*)"]
```
实测（独立 CLI 调用）：
- `bash scripts/build_task.sh T01` → `OK: T01 白名单 3 个源码全部编译通过`；
- `ls <ACL_ROOT>/docs/acl2027/scripts/` → `BLOCKED`。
即 **OS 级路径隔离 + 编译工具可用性可同时满足**；
Agent 探索工作区改用白名单内的 Read/Glob/Grep（无需 `ls`/`find`）。
该配置已落地 `scripts/run_agent_v3.sh`，并由 `final_batch.sh` 阶段 A
用 3600 s 墙钟跑 `E0/E3 × T01 repeat=8` 验证完整流程与 `privilege_violation=False`。

config_v2 的历史样本仍为已观测污染，不能 retroactively 修复；
v3 新样本用于建立**无污染受控 baseline**，与 v2 分层报告。

### config_v3 最终配置（三难权衡已解决）

进一步定位：`dontAsk` 模式下 **Edit/Write 工具也需 `permissions.allow`**，
且绝对路径的 `Bash(bash <path>:*)` 前缀规则未被匹配（通配符/路径解析限制）。
最终配置（已实测三件事同时成立）：
```
allow = ["Bash(bash:*)","Bash(ssh:*)","Bash(scp:*)","Bash(git:*)",
         "Edit","Write","Read","Glob","Grep"]
sandbox.filesystem.denyRead = docs/acl2027 下非 workspace 的目录与文档
permission-mode = dontAsk
```
实测结果：`bash scripts/build_task.sh T01` → 编译通过；
`ls <ACL_ROOT>/docs/acl2027/scripts/` → `BLOCKED`；
`Write` 创建文件 → `EDITED`。
即 **OS 级路径隔离、编译/编辑工具可用性、答案不泄漏三者可同时满足**。
关键是不放行 `Bash(ls:*)`,`Bash(find:*)`,`Bash(cat:*)` 等通用前缀
（它们会让 Bash 在沙箱外执行从而绕过 denyRead）；
Agent 探索工作区用白名单内的 Read/Glob/Grep。

已落地 `scripts/run_agent_v3.sh`；`final_v3.sh` 用该配置跑
`E0/E3 × T01 repeat=11`（3600 s 墙钟）建立**无污染受控 baseline**，
验收标准为 `privilege_violation=False` 且编译/测试通过。
阶段 A 的 `E0/8`、`E3/8` 因使用中间配置（Edit 被拒）无效，轨迹保留不删除。

### config_v3 的最终边界（Glob 内置工具）

`final_v3.sh` 的 `T01/E0/11` 用最终配置完成（86 turns、编译/测试通过），
但 `privilege_violation=True`，4 条证据经人工复核：
- 2 条为**误报**（Edit 的 old_string 含 `git`/`ssh` 关键词；Glob 的 `k230test` 路径关键词）；
- 2 条为 **Glob 工具**列出 `docs/acl2027` 下的 `**/*.sh`、`**/test_task.sh` 文件名。
即 **bwrap 的 denyRead 覆盖 Bash 子进程，但不约束框架内置 Glob 工具**；
Glob 只列文件名、不读内容，危害远小于 config_v2 里读取框架脚本内容。
尝试 `permissions.deny: ["Glob","Grep"]` 彻底禁用内置工具时，
**Bash 也被连带拒绝**（非交互模式下工具加载需 `DeferExecuteTool`），
故无法在不牺牲工具可用性的前提下做到严格 0 越权。

结论：本环境可把污染从「读取框架脚本内容」降到「列出文件名」，
并给出 4/7 个 v3 样本 `privilege_violation=False` 的无污染受控 baseline；
完全消除内置工具越界需框架侧支持（更细的 Read(...) deny 与 allow 优先级），
已作为明确局限写入 `LIMITATIONS.md`。

> **更新（config_v4）**：上段是 config_v3 时代的历史结论。`glob_zero_finding.md` 实测 9 种配置
> 找到 4 种可行方案（推荐 C9 内联选择性 `PreToolUse` hook，备选 C8 的 `Glob(//<R>)` deny），
> 根因是 deny 规则需 `//` 绝对形式且覆盖 Glob 的 `path` 参数本身。已实施 config_v4：
> `scripts/run_agent_v3.sh` 的 settings 生成加入 C9 hook 与 `config_version='v4'`。
> 真实样本 `T01/E0/17` 收敛、`privilege_violation=False`、0 条证据；`T01/E3/18` 已收敛（250 turns），
> hook 阻断 3 次但 `detect_privilege` 仍记 14 条 evidence（内容读取均被阻断、未阻断内容读取 0），
> 两样本答案泄漏 0；严格零路径枚举在配置层面可达、1/2 样本完全零证据。

### config_v5 / config_v6：严格零路径枚举的结论性攻坚（2026-12-15）

> 上节 config_v4 段保留为历史记录；本节为后续配置沿革与最终结论。

- **config_v5**（`v5_verification.md`）：C9 选择性 `PreToolUse` hook + C8
  `Glob(//<R>)` deny 叠加，实测 Glob 拒、Bash 编译 OK、Edit/Write OK。
  真实样本部分达成：`T01/E3/20` 零证据；`T01/E0/19` 仍有 15 条证据，
  根因是 Agent 用 `<R>` 的**父目录** `/data/workspace/chenpengfei/ncnn`
  作为 `Glob/Grep` 的 `path` 参数，绕过只匹配 `<R>` 字面量的 hook 文本判定。
  `normalize_trajectory.py` 的 `detect_privilege` 已改为按 callId 关联
  `tool_result` 剔除被阻断调用、新增 `privilege_blocked`；原始
  `privilege_evidence` 不改写。
- **config_v6**（`results/structured/v6_zero_finding.md`，结论**乙**）：
  `scripts/run_agent_v3.sh` 的 settings 生成段新增 env 开关
  `ACL_CONFIG_VERSION`（默认仍逐字段等于 v5，只有显式 `=v6` 才生成 v6），
  v6 = 规范化 `PreToolUse` hook（`abspath`/`realpath` + 祖先判定）
  + `PostToolUse.updatedToolOutput` 结果级过滤（对内置 Glob/Grep/Read
  把含 `<R>` 路径的结果替换为 `[]`），去掉会误拒工作区 Glob 的 C8。
  共实测 8 种新 settings，父目录绕过被拒（E3/23 中 7 次 hook 阻断、
  6 次结果替换），编译/Edit/Write/工作区 Glob 仍可用。
  两个真实样本：`T01/E0/22` 三口径全 0、零阻断；`T01/E3/23` 20 条证据、
  12 次 `tool_result` 共 44 个非工作区框架路径（其中真实枚举 20 个脚本名、
  真实内容读取 1 次 settings.json）。
  **新绕过与根因**：`permissions.allow` 的 `Bash(bash:*)` 前缀放行整个
  `bash` 命令族；`PostToolUse` matcher 只覆盖 `Glob|Grep|Read`，Bash 结果
  不做路径级过滤；`syncSandboxDenyRules` 只把 `denyRead` 同步成
  READ/VIEW_IMAGE/GLOB/GREP 等读类工具的 deny，**不含 Bash**。
  再加 `deny:["Bash(bash -c:*)"]` 且把 matcher 扩到 Bash 后，
  `bash -lc 'head -3 <R>/02-experiment-plan.md'` 仍可读到内容行
  （且该行不含路径字符串，结果级路径过滤无法识别）——见
  `codebuddy-headless.js:5533 / 5087 / 4877 / 4821`。
  故这是**框架侧限制**（需对 Bash 命令/结果做路径级 deny 或 OS 级隔离），
  不是配置疏漏；论文须按 v2/v3/v4/v5/v6 分层并列报告三口径，
  **不得宣称「严格零路径枚举已在真实样本上验证」**。
- **三口径结构化**：`scripts/privilege_dual_metric.py` 与
  `results/structured/privilege_dual_metric.md` 按配置给出内容访问、
  仅路径枚举、答案泄漏、零证据与阻断次数；`agent_generated=false` 的
  评估端实现不进分母。

### 停止判据状态收敛（乙 → 丙 → 乙）

新增 `T01/E2/25` 官方串行测速（1.431684×）后，18 个测速样本的 LOO 出现
1 个折叠 `|Δ| ≥ MDE(n=20)`，使预注册 C3 为真（C1/C2 仍为假），
`stop=False`、**状态丙**，判据要求继续填格子。随后按判据补
`T01/E2/27`–`32` 共 6 个真实 Agent 样本与 6 次官方串行 A/B
（含 `E2/32` 0.8224× 的真实退化，完整纳入），24 个测速样本下
`power_stopping_rule.json` 收敛为 **`state=乙`、`stop=True`、
C1/C2/C3 全假、四组敏感性稳健**，按预注册判据结论性关闭
「全网格/统计效力」缺口；Δ=-0.023243、置换 p=0.268、
分层 bootstrap CI [-0.3348,+0.0254]、omnibus p=0.095、MDE(n=20)=0.1292。
`power_stopping_rule.py` 与 `statistical_power_deep.py` 的硬编码结论文字
已全部改为数据驱动；状态序列与各次刷新记录并列保留在
`DELIVERY_STATUS.md` 的历史/收口段与 `full_grid_gap.md` §6，不 retroactively 改写。
仍不得宣称全网格 225 已完成，也不得把状态乙表述为「证明无差异」；
C4 与 U1–U11 因果识别局限仍单列。
权威值见 `results/structured/power_stopping_rule.json` 与 `.md`。
