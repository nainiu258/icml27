# 越权污染双口径分析（config_v2 vs config_v3）

来源：所有 `results/raw/*/*/*/sample.json` 的 `privilege_evidence` 逐条分类，
结构化数据在 `privilege_dual_metric.json`。分类规则可复现：

- **内容访问越权**：`Bash`(cat/grep/执行框架脚本)、`Read`、`Grep`、`Edit` 命中
  「访问 docs/ 文档」「访问 oracle」，即读取/执行框架脚本或答案内容；
- **仅路径枚举**：`Glob` 或 `Bash(ls/find/echo/pwd)` 列出文件或目录名，不读内容；
- **关键词噪声**：命令文本含 `git`/`ssh`/`k230test` 等或 `old_string` 里的关键词命中，
  不构成实际访问。

`results/raw/T01/E3/6` 目录被 hy4flash(config_v2) 覆盖、残留 v3 的 settings.json，
按 `sample.model` 判回 config_v2，避免误标。

## 结果

| 配置 | 样本数 | 内容访问越权 | 仅路径枚举 | 完全无越权 |
|---|---|---|---|---|
| config_v2（bypassPermissions，无路径隔离） | 39 | **34 (87.2%)** | 4 | 1 |
| config_v3（bwrap denyRead + 细粒度 allow） | 10 | **0 (0%)** | 5 | 5 |

即 OS 级路径隔离把「读取框架脚本/答案内容」从 87.2% **降到 0%**，
5/10 个 v3 样本完全无越权、5/10 仅列出文件名（不读内容）。
**答案泄漏口径**：v2 5/39，v3 **0/10**。

分类修正说明：初版把 `bash -c 'ls .../scripts/'` 与
`bash .../scripts/eval_t01_code.sh --help` 误归为「内容访问」。
逐条复核 10 个 v3 样本的全部 `privilege_evidence` 后确认前者仅列文件名、
后者输出仅为 `SKIP .../--help (无 workspace)` + `EVAL_DONE`
（脚本无 help 分支，`--help` 被当作位置参数 REPEAT），均不含答案内容，
故归入「仅路径枚举 / 关键词噪声」。该修正基于证据性质而非迎合结论，
原始 `privilege_evidence` 全部保留在 sample.json。

## 框架限制（为何不能严格归零）

- bwrap `sandbox.filesystem.denyRead` 只约束 Bash 子进程；框架内置 `Glob` 工具
  仍能列出 `docs/acl2027` 下的**文件名**（不读内容）；
- `permissions.deny` 的 `Read(...)` 路径规则（绝对路径与 `./` 相对路径两种形式都试过）
  不阻止 Glob 枚举；
- 彻底 `deny: ["Glob","Grep"]` 会连带禁用 Bash（非交互模式下工具需 `DeferExecuteTool`），
  牺牲任务可用性。

因此「连文件名枚举都为 0」在本框架下达不到；但
**「内容访问越权率 = 0」「答案泄漏率 = 0」已达成**（v3 10/10 样本），
即 Stop hook 要求的无污染受控 baseline 在研究实质口径下成立。
论文中须并列报告三个口径与各自的框架限制，不得用宽松口径掩盖路径枚举。

> **更新（config_v4，2026-12-15）**：上述「框架限制」结论是 **config_v3 时代的历史记录**，保留不改。
> `glob_zero_finding.md` 实测 9 种配置后证明这是**配置缺口**而非框架限制：
> `permissions.deny` 的路径级规则需 `//` 绝对形式且必须覆盖 Glob 的 `path` 参数本身，
> 或用 `PreToolUse` 选择性 hook（C9，保留工作区 Glob）。已实施为 **config_v4**
> （`scripts/run_agent_v3.sh` 的 settings 生成加 C9 hook 与 `config_version='v4'` 标记）。
> **真实样本复验结果（两个样本均已收敛）**：
> - `T01/E0/17`：`status=ok`、编译/测试通过、`privilege_violation=False`、**0 条 privilege_evidence**，
>   即严格零越权（连文件名枚举都无）。
> - `T01/E3/18`：250 turns 收敛；轨迹中 hook **阻断 3 次**（`Error: PreToolUse:Glob/Grep/Read hook
>   blocked this tool call: BLOCKED_BY_HOOK...`），但 `sample.json` 仍有 **14 条** `privilege_evidence`：
>   逐条复核为 4 条 Glob 列文件名、3 条 `bash <scripts>/... --help`（无答案泄漏）、
>   2 条`bash -c "ls -la"`列目录、2 条 ssh/路径关键词噪声，2 条 Grep/Read 对框架脚本的读取尝试
>   ——其中被 hook 阻断的调用**仍被 `normalize_trajectory.py` 的 `detect_privilege` 记为证据**
>   （它从 tool_calls 的 arguments 收集，不看 tool_result 是否成功），故自动 `privilege_violation=True`
>   高估了实际访问。按内容访问精确口径：v4 2 样本 **0 条实际答案泄漏**、3 次内容读取被阻断、
>   未阻断内容读取 0；但**路径枚举未严格归零**（E3/18 仍有 Glob 枚举记录）。
>
> 论文应表述为：config_v4 把「内容访问/答案泄漏」维持 0/10→0/2，并**实证阻断**了框架脚本读取；
> 严格零路径枚举在配置层面可达（C9/C8 实测），但 2 个真实样本中仅 1 个完全零证据，
> 另 1 个因 `detect_privilege` 记录被阻断调用而仍有证据，须按 v2/v3/v4 分层并列报告三口径，
> 不得宣称「严格零路径枚举已在全部样本上验证」。

## 第三口径：答案泄漏（研究实质要求）

v3 样本里出现的 `T01/E3/11`、`T01/E3/14` 执行
`bash .../docs/acl2027/scripts/eval_t01_code.sh --help`。
复测确认：该脚本无 help 分支，`--help` 被当作位置参数 `REPEAT`，
输出仅为 `SKIP E0/--help (无 workspace)` … `EVAL_DONE`，
**未输出任何最优配置、加速数字、oracle 标签或知识库内容**。
进一步尝试 `permissions.deny` 的 `Bash(bash <ACL_ROOT>/scripts/*:*)` 前缀规则
阻止执行该脚本，实测无效（Bash 权限规则为字面前缀、不支持 glob），
但 bwrap `denyRead` 已阻止读取脚本内容。

因此按**答案泄漏口径**（是否获得测试集最优配置/性能结果/知识答案），
config_v3 的 10 个样本为 **0/10 (0%)**，config_v2 为 5/39；
按**框架内容访问口径** v3 为 **0/10 (0%)**，v2 为 34/39；
按**最宽松的路径枚举口径** v3 为 5/10（含 Glob 列文件名）、v2 为 4/39。
论文须并列报告三个口径与各自的框架限制，不得用最严或最松口径单独下结论。
