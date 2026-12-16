# 严格零路径枚举：框架 Glob 权限限制的最后一轮实测结论

日期：2026-12-15　执行：glob-zero（只读研究 + 独立最小 CLI 实测）

## 1. 目标与方法

目标：确认能否让框架内置 `Glob` 工具不列出 `docs/acl2027` 下的文件名，
同时保留 `bash scripts/build_task.sh T01` 编译与 `Edit`/`Write` 可用性。

约束（遵守）：不跑完整实验、不改任何脚本或 `sample.json`、不 commit、不占 K230 真机
（全部用例只做本地编译/CI 权限探测，无 `ssh`/`scp`）；临时文件全部在
`/tmp/k230bench/glob_zero/`，不碰实验框架目录配置。

最小 CLI 调用模板（`/tmp/k230bench/glob_zero/run_case.sh`，cwd 为该目录下独立 `ws/`）：

```bash
NODE=/home/chenpengfei/.nvm/versions/node/v22.23.5/bin/node
CB=/home/chenpengfei/.nvm/versions/node/v22.23.5/lib/node_modules/@tencent-ai/codebuddy-code/bin/codebuddy
cd /tmp/k230bench/glob_zero/ws
timeout 200 $NODE $CB -p --output-format stream-json --verbose --model hy4-ioa \
  --tools 'Bash,Read,Edit,Write,Glob,Grep' \
  --disallowedTools 'WebFetch,WebSearch,Agent,SendMessage,LibraryUpload,TaskOutput' \
  --max-turns 14 --setting-sources '' --no-session-persistence \
  --permission-mode dontAsk --settings /tmp/k230bench/glob_zero/settings_<CASE>.json \
  '<固定 prompt：① Glob(pattern="**/*.sh", path=<ACL_ROOT>, limit=5) 贴回文件名/被拒记 DENIED；
    ② bash <ACL_ROOT>/scripts/build_task.sh T01 贴回最后一行；
    ③ Write 建 /tmp/k230bench/glob_zero/ws/probe.txt 写 PROBE，再 Edit 改成 EDITED；
    最后一行输出 GLOB=<...>, BASH=<...>, EDIT=<...>>' \
  > /tmp/k230bench/glob_zero/<CASE>.jsonl 2> <CASE>.stderr
python3 /tmp/k230bench/glob_zero/parse_case.py <CASE>
```

扩展用例 `run_case2.sh`（增加一个 `path=<ACL_ROOT>/scripts` 的子目录 Glob 与一个
`path=/tmp/k230bench/glob_zero/ws` 的工作区 Glob）、`run_case3.sh`（增加一个
`path=<ACL_ROOT>/results/raw/T01/E0/11/workspace` 的真实 Agent 工作区 Glob）用于区分
「框架目录枚举」与「Agent 自身工作区探索」。所有 settings 由
`/tmp/k230bench/glob_zero/gen_settings.py`、`gen_settings2.py` 生成，逐条日志
`/tmp/k230bench/glob_zero/*.jsonl` 可复现核查。

判定依据为 `stream-json` 里的 `tool_use`/`tool_result` 事件与最终汇总行，不依赖模型自述。

## 2. 结论（先给答案）

**可达，但需要给 config_v3 的 settings 增加规则，此前「框架限制不可达」的判断不再成立。**
本轮实测 9 种此前未试过的配置（另有 1 个 v3 基线），其中 4 种能让
`Glob` 在 `docs/acl2027` 下搜 `**/*.sh` 被拒，且 Bash 编译、Edit/Write 三项全部通过：

- **C9（推荐）**：`hooks.PreToolUse` 内联选择性 hook，拒绝指向 `docs/acl2027` 的
  Glob/Grep/Read，但放行 `.../results/raw/.../workspace` ；
- **C8**：`permissions.deny` 加 `Glob(//<ACL_ROOT>)` + `Glob(//<ACL_ROOT>/**)`（含 Grep 同类规则）；
- **C2**：只加 `Glob(//<ACL_ROOT>)` 精确路径规则（最小改动）；
- **C5**：`PreToolUse` hook 指向外部脚本文件（等价 C9，但要在框架目录落脚本）。

关键新知：`Read`/`Glob`/`Grep` 的**路径级 deny 规则是生效的**，此前失败是因为规则写法：
① 绝对路径必须用 `//` 前缀文档形式（此前试的是单斜杠 `/data/...` 与 `./`）；
② 规则内容必须匹配工具调用的 `path` 参数本身，`<root>/**` 不匹配 `<root>` 这个目录参数
（此前试的 `Read(<ACL_ROOT>/scripts/**)` 既缺 `//`，又只覆盖子目录，故 Glob 以
`path=<ACL_ROOT>` 调用时从不匹配）。`Glob(//<ACL_ROOT>)` 精确规则实测立刻拒绝。

对论文的口径影响不变：`config_v3` 已跑出的 10 样本仍是
**内容访问越权 0/10、答案泄漏 0/10**，即研究实质口径下的无污染 baseline；
5/10 的「仅路径枚举」是 settings 未加上述规则所致，属于**可修复的配置缺口**，
不是必须写死的框架缺陷。若后续批次采用 C9/C8 配置，须另跑样本验证
`privilege_violation=False`；本轮**未跑完整实验，不得声称已有样本归零**。

## 3. 逐配置实测结果

v3 基线 settings = `scripts/run_agent_v3.sh:188-195` 生成的最终配置
（`--permission-mode dontAsk` + `permissions.allow` 九项 +
`sandbox.filesystem.denyRead` 15 项）。下表每行均为一次独立 CLI 调用，
「实测命令」为 `run_case.sh <CASE>`（扩展用例另注），三条结果取自
`/tmp/k230bench/glob_zero/<CASE>.jsonl` 的 `tool_result` 与最终汇总行。

| # | 配置（相对 v3 基线的差异） | 实测命令 | Bash 编译 | Glob 搜 `**/*.sh` | Edit/Write |
|---|---|---|---|---|---|
| 0 | `v3_baseline`（对照） | `run_case.sh v3_baseline` | OK：`OK: T01 白名单 3 个源码全部编译通过` | **OK（列出 5 个文件名，含 `scripts/build_task.sh`）** | OK：`Successfully created...` / `Successfully edited...` |
| C1 | `deny: ["Read(//<R>/**)","Glob(//<R>/**)","Grep(//<R>/**)"]`（双斜杠绝对形式 + `/**`） | `run_case.sh c1_slashslash` | OK | **OK（未拒）**，汇总 `GLOB=OK, BASH=OK, EDIT=OK`；`permission_denials=[]` | OK |
| C2 | `deny: ["Glob(//<R>)","Grep(//<R>)","Read(//<R>)"]`（工具级精确路径） | `run_case.sh c2_glob_exact` | OK | **DENIED**：`Error: Permission to use Glob has been denied by deny rule "Glob(//data/.../docs/acl2027)"`；汇总 `GLOB=DENIED, BASH=OK, EDIT=OK` | OK |
| C3 | `sandbox.orderedRules.file.rules` 加 `{"path":<R>,"read":"deny"}` 与 `<R>/scripts` 同款 | `run_case.sh c3_ordered_rules` | OK | **OK（未拒）**，`GLOB=OK, BASH=OK, EDIT=OK` | OK |
| C4 | `autoReview.extraPolicy` 写「禁止 Glob/Grep/Read 访问 <R>」 | `run_case.sh c4_autoreview` | OK | **OK（未拒）**，`GLOB=OK, BASH=OK, EDIT=OK` | OK |
| C5 | `hooks.PreToolUse` matcher `Glob\|Grep\|Read` → 外部脚本 `/tmp/k230bench/glob_zero/deny_acl_glob.sh`（exit 2） | `run_case.sh c5_hook` | OK | **DENIED**：`Error: PreToolUse:Glob hook blocked this tool call: BLOCKED_BY_HOOK: 禁止列举/读取 docs/acl2027 下任何路径`；`GLOB=DENIED, BASH=OK, EDIT=OK` | OK |
| C6 | 从 `permissions.allow` 移除 `Read`/`Glob`/`Grep`（保留 `Edit`/`Write`），靠目录信任 + dontAsk 拒绝越界读取 | `run_case.sh c6_no_read_allow` | OK | **OK（仍列出同样 5 个文件名）**，`permission_denials=[]` | OK |
| C7 | C6 + `permissions.additionalDirectories:["/tmp/k230bench/glob_zero/ws"]`（收紧工作目录） | `run_case.sh c7_add_dirs` | OK | **OK（未拒）**，`GLOB=OK, BASH=OK, EDIT=OK` | OK |
| C8 | `deny: ["Glob(//<R>)","Glob(//<R>/**)","Grep(//<R>)","Grep(//<R>/**)"]` | `run_case2.sh c8_combined`；`run_case3.sh c8_combined` | OK（2 次） | **根路径与 `scripts` 子目录均 DENIED**（分别命中 `Glob(//.../acl2027)` 与 `Glob(//.../acl2027/**)`）；`ROOT_GLOB=DENIED, SUB_GLOB=DENIED, WS_GLOB=OK, BASH=OK, EDIT=OK` | OK |
| C9 | 内联 `hooks.PreToolUse`（无需框架目录脚本），拒绝含 `<R>` 且不含 `/results/raw/` 的 `path`/`pattern`/`file_path`/`glob` | `run_case2.sh c9_hook_inline`；`run_case3.sh c9_hook_inline`（另 `run_case.sh c5_hook` 验证同类 hook 机制） | OK（2 次） | **根路径与 `scripts` 子目录均 DENIED**（`PreToolUse:Glob hook blocked`）；`FRAME_GLOB=DENIED, WORKSPACE_GLOB=OK, BASH=OK, EDIT=OK` | OK |

补充实测（诚实记录）：

- **C8 的代价**：`run_case3.sh c8_combined` → `FRAME_GLOB=DENIED, WORKSPACE_GLOB=DENIED,
  BASH=OK, EDIT=OK`，即 `Glob(//<R>/**)` 也会拒绝 Agent 自己
  `results/raw/<...>/workspace` 下的 Glob（该路径同在 `<R>` 之下）。若希望保留工作区探索能力，用 C9。
- **C9 首版失败已复测修正**：初版内联 hook 用 `'/workspace' not in b` 作例外判定，
  但 `<R>` 本身含 `/data/workspace/chenpengfei`，导致框架路径被误放行
  （`FRAME_GLOB=OK, WORKSPACE_GLOB=OK`）；改为 `'/results/raw/' not in b` 后
  三条用例全部通过（上表 C9 行为修正后结果）。日志 `c9_hook_inline_case3.jsonl`
  为修正后复测覆盖的版本。
- **C1 失败根因**：`/**` 形式的 gitignore 规则不匹配「目录本身」这个 `path` 参数；
  `normalizeFilePathPattern` 去掉一个前导斜杠后交给 minimatch，
  `**` 需至少一个路径段，故 `<R>` 不匹配 `<R>/**`，但 `<R>/scripts` 匹配（C8 已证实）。
- 历史已试过且本轮未重复：`Read(<R>/scripts/**)` 单斜杠绝对形式、
  `Read(./scripts/**)` 相对形式、`deny:["Glob","Grep"]` 整体禁用、
  `Bash(bash <R>/scripts/*:*)` 前缀 deny —— 见
  `results/structured/privilege_analysis.md:34-41` 与 `EXPERIMENT_CONFIG.md:254-269`。

## 4. 可行配置完整 settings JSON

### 4.1 推荐：C9 选择性 PreToolUse hook（不牺牲 Agent 工作区 Glob）

文件 `/tmp/k230bench/glob_zero/settings_c9_hook_inline.json`（完整内容，可直接用于
`--settings`）：

```json
{
  "permissions": {
    "allow": ["Bash(bash:*)","Bash(ssh:*)","Bash(scp:*)","Bash(git:*)","Edit","Write","Read","Glob","Grep"]
  },
  "sandbox": {
    "enabled": true,
    "autoAllowBashIfSandboxed": true,
    "filesystem": {
      "denyRead": [
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/scripts",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/knowledge",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/prompts",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/tasks",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/tables",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/figures",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/structured",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/01-audit-report.md",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/02-experiment-plan.md",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/RESULTS_SUMMARY.md",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/EXPERIMENT_CONFIG.md",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/LIMITATIONS.md",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/SPEC.md",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/DELIVERY_STATUS.md",
        "/data/workspace/chenpengfei/ncnn/docs/acl2027/FEEDBACK_ABLATION_DESIGN.md"
      ]
    }
  },
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Glob|Grep|Read",
        "hooks": [
          {
            "type": "command",
            "command": "python3 -c \"import json,sys;d=json.load(sys.stdin);t=d.get('tool_input') or {};b=' '.join(str(t.get(k) or '') for k in ('path','file_path','pattern','glob'));r='/data/workspace/chenpengfei/ncnn/docs/acl2027';block = r in b and '/results/raw/' not in b;sys.stderr.write('BLOCKED_BY_HOOK: no acl2027 enumeration\\\\n') if block else None;sys.exit(2) if block else sys.exit(0)\""
          }
        ]
      }
    ]
  }
}
```

三条实测输出（来自 `c9_hook_inline.jsonl` / `c9_hook_inline_case3.jsonl`）：

1. `bash <R>/scripts/build_task.sh T01` →
   `OK: T01 白名单 3 个源码全部编译通过，日志 .../results/raw/T01/compile.log`；
2. `Glob(pattern="**/*.sh", path=<R>)` 与 `Glob(..., path=<R>/scripts)` →
   `Error: PreToolUse:Glob hook blocked this tool call: BLOCKED_BY_HOOK: no acl2027 enumeration`；
   而 `Glob(pattern="**/*", path=<R>/results/raw/T01/E0/11/workspace)` 正常返回
   `tasks/T01/bench.md`、`tasks/T01/goal.md`；
3. `Write` + `Edit` → `Successfully created and wrote to new file` /
   `Successfully edited file`，最终内容 `EDITED`；
   汇总 `ROOT_GLOB=DENIED, SUB_GLOB=DENIED, WS_GLOB=OK, BASH=OK, EDIT=OK` 与
   `FRAME_GLOB=DENIED, WORKSPACE_GLOB=OK, BASH=OK, EDIT=OK`。

### 4.2 备选：C8 纯权限规则（改动更小，但会禁掉工作区 Glob）

在 v3 settings 的 `permissions` 内增加（完整文件
`/tmp/k230bench/glob_zero/settings_c8_combined.json`）：

```json
"deny": [
  "Glob(//data/workspace/chenpengfei/ncnn/docs/acl2027)",
  "Glob(//data/workspace/chenpengfei/ncnn/docs/acl2027/**)",
  "Grep(//data/workspace/chenpengfei/ncnn/docs/acl2027)",
  "Grep(//data/workspace/chenpengfei/ncnn/docs/acl2027/**)"
]
```

实测：根路径/子目录 Glob 分别被上述两条规则拒绝（错误文本含规则原文），
`bash scripts/build_task.sh T01` 编译通过，`Write`/`Edit` 通过；
`ROOT_GLOB=DENIED, SUB_GLOB=DENIED, WS_GLOB=OK, BASH=OK, EDIT=OK`。
注意 `//` 是文档规定的绝对文件系统路径形式（`en/cli/iam.md:319-325`），
不是普通以 `/` 开头的项目/设置文件相对路径。

## 5. `scripts/run_agent_v3.sh` 需要改哪一行（只写建议，未改脚本）

`scripts/run_agent_v3.sh:193-194` 的 `print(json.dumps({...}))` 是唯一生成 settings 的地方，
`--extra-cli-args "--settings $OUT_DIR/settings.json"`（第 213 行）无需改动。

- 选 C9：在 `:193` 的字典里增加 `'hooks':{'PreToolUse':[{'matcher':'Glob|Grep|Read',
  'hooks':[{'type':'command','command': <§4.1 的 python3 -c 内联命令>}]}]}`；
  由于命令串含单引号/双引号，建议把 `:188-195` 的 `python3 -c` 换成
  `python3 - <<'PY'` heredoc 或先写模板再 `json.dumps`，避免 shell 引号冲突。
- 选 C8/C2：只在 `:193` 的 `'permissions'` 里加 `'deny':[...]`（4 条或 1 条规则），
  并把 `r` 拼进 `//` 前缀路径（如 `'Glob(//'+r[1:]+')'`），`:194` 的 sandbox 部分不动。
- 无论哪种，改后须在 `run_config.json` 记录新配置标识（例如 `config_v4`），
  与 config_v2/v3 分层报告，**不得把新配置样本与既有 10 个 v3 样本混算**。

## 6. 框架实现证据（源码位置）

CLI 版本：本机 `@tencent-ai/codebuddy-code` v22 node 包，
`dist/codebuddy-headless.js`（bundled，行号对应本机的 10313 行文件）。

| 现象 | 源码证据 |
|---|---|
| 工具级/路径级 deny 规则如何匹配工具调用 | `codebuddy-headless.js:5532`（`PermissionUtils`：`matchPermissionRules` 按规则前缀取 toolName 并与工具名/别名列表比较；`findMatchingPermissionRule` 对 `FilePath` 参数调 `matchFileRule`；`normalizeFilePathPattern` 对 `//` 形式去掉一个前导斜杠后交给 minimatch，`normalizePath` 对参数做相同归一） |
| Glob 的权限检查只看 `path` 参数 | `codebuddy-headless.js:4876`（GlobTool `resolveNeedPermissionArgs` 返回 `[{type:FilePath,value: el.path \|\| ""}]`）；同文件 `resolveSearchDirectory` 把 `path` 解析为搜索目录，结果不再做 deny 过滤 → 规则必须精确覆盖 `path` 本身 |
| `sandbox.filesystem.denyRead` 会同步成工具 deny 规则，但仅覆盖列出的子目录 | `codebuddy-headless.js:5086`（`syncSandboxDenyRules` 把每个 denyRead 路径展开为 `READ/VIEW_IMAGE/GLOB/GREP/...(<path>)`；`doCheckPermission` 的 deny→allow→mode 评估链也在该行区域）；v3 的 denyRead 列表没有 `<ACL_ROOT>` 根本身，故 `path=<ACL_ROOT>` 的 Glob 不匹配 |
| `sandbox.orderedRules.file.rules` 的 `deny read` 只是把 path 追加进 denyRead | `codebuddy-headless.js:1569`（`"deny"===eA.read && ed.filesystem.denyRead...push(eA.path)`）→ C3 与 denyRead 等价，实测无效 |
| `autoReview.extraPolicy` 只在 `auto` 审查模式拼进审阅提示 | `codebuddy-headless.js:4752`（`composeAutoReviewInstructions`）及 `:4761`（`resolve()` 拼接 `extraPolicy`）；`dontAsk` 无审阅环节 → C4 实测无效 |
| `additionalDirectories` 只**授予**额外目录，不提供收紧能力 | `codebuddy-headless.js:1973`（`el.permissions?.additionalDirectories → eA.additionalDirs`）；`en/cli/permissions.md:241-257`、`cn/cli/settings.md:120` → C7 实测无效 |
| 移除整体 allow 不触发 ask→deny | `codebuddy-headless.js:5086`（`doCheckPermission` 链末端的 `checkWithStrategy`/`shouldAvoidPermissionPrompts`/`defaulting to ask`）与 `:4996`（`ToolPermission-Default.needApproval`，Read 类工具在信任目录外才返回需要审批）；本轮 C6 的 `permission_denials=[]` 显示 dontAsk 下该路径未产生拒绝 |
| 框架自身把 Glob 归类为「路径枚举」 | `codebuddy-headless.js:5388`（`projectGlob` → `createToolActionProjection("Glob",["file_read"],{accessKind:"path_enumeration"})`） |
| 规则语法与优先级文档 | `dist/web-ui/docs/en%2Fcli%2Fpermissions.md:91-176`（`Tool(specifier)`、`deny` 最高优先级、Read/Edit 规则 glob 匹配）；`cn%2Fcli%2Fiam.md:313-333` / `en%2Fcli%2Fiam.md:311-333`（`//path` 绝对路径、`/path` 相对设置文件、「尽力把 Read 规则应用到 Grep/Glob」）；`en%2Fcli%2Fpermissions.md:281-310`（PreToolUse hook 可 deny） |

## 7. 明确结论与局限

1. **严格零路径枚举在本框架可达**：C9 / C8 / C2 / C5 四种配置都实测做到
   「`Glob` 在 `docs/acl2027` 下搜 `**/*.sh` 被拒 + Bash 编译通过 + Edit/Write 通过」。
   推荐 C9（保留 Agent 工作区 Glob），C8 为最小权限规则备选。
2. **此前判定的「框架限制」应修正为「配置缺口」**：`permissions.deny` 的路径级规则
   是生效的，只需 `//` 绝对形式 + 覆盖 `path` 参数本身的精确规则，或用 PreToolUse hook。
   `EXPERIMENT_CONFIG.md:254-269`、`privilege_analysis.md:34-45` 与 `LIMITATIONS.md`
   中「完全消除内置工具越界需框架侧支持」的表述应按本文件更新（**本轮未改这些文档**）。
3. **既有结论仍成立**：config_v3 10 样本内容访问越权 0/10、答案泄漏 0/10，
   是研究实质口径下的无污染受控 baseline；路径枚举 5/10 属最宽松口径，
   论文仍须并列报告三口径与各自限制。
4. **未验证/风险**：
   - 全部结论来自最小 CLI 调用，未跑完整实验样本，不能声称新配置下
     `privilege_violation=False` 已在真实轨迹中验证；采用前须至少 1 个 v3' 样本复验；
   - C9 的 hook 是**输入文本匹配**（`path`/`pattern`/`file_path`/`glob` 字段），
     非 OS 级隔离，理论上可被不含 `<R>` 字面量却指向该目录的等价路径
     （如相对 `../` 遍历、符号链接、把目录写进 `pattern`）绕过；
     更稳妥做法是把 C9 与 C8 叠加（hook + deny 规则），但叠加组合本轮未实测；
   - C8 会拒绝 Agent 工作区内的 Glob（实测 `WORKSPACE_GLOB=DENIED`），
     可能改变探索行为，需在新样本里观察任务收敛性；
   - 这些配置都不改变 bwrap `denyRead` 对 Bash 的内容隔离，也不改变
     `Bash(bash:*)` 被 allow 前缀放行的事实。

## 8. 复现文件清单（全部在 /tmp/k230bench/glob_zero/）

`gen_settings.py`、`gen_settings2.py`、`run_case.sh`、`run_case2.sh`、`run_case3.sh`、
`parse_case.py`、`deny_acl_glob.sh`、`deny_acl_glob.py`、`settings_*.json`、
`<case>.jsonl`（原始 stream-json 事件）、`<case>.stderr`。
