#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# run_agent.sh <TASK_ID> <GROUP> <REPEAT>
#
# 实验运行入口：固定模型/框架/最大 token 预算/最大迭代次数/工具权限白名单，
# 填充 prompts/<GROUP>.md 的 6 个占位符后启动被评估 Agent，
# 逐 agent 落盘完整轨迹到 results/raw/<TASK_ID>/<GROUP>/<REPEAT>/trajectory.jsonl。
#
# 使用本机实际可用的 CodeBuddy CLI（v22 node 显式调用，系统默认 node v12 会 SyntaxError）：
#   -p --output-format stream-json --system-prompt-file <prompt.md> --model <id>
#   --tools <白名单> --disallowedTools <黑名单> --max-turns <n>
#   --setting-sources '' --no-session-persistence --permission-mode <mode>
# stream-json 事件逐行原样落盘 agent.native.jsonl，再由 normalize_trajectory.py 归一化为
# 「每轮一条」的 trajectory.jsonl（含 turn/reasoning/tool_calls/tool_results/diff/
# compile_log/test_log/bench_log）；若无 thinking 事件，reasoning 如实留空并标
# reasoning_missing，不虚构。CLI 无 --max-tokens，由 launch_agent.py 用 usage 事件硬拦截。
# 框架不支持逐 agent 落盘时明确报错退出（7），禁止静默降级。
set -euo pipefail

usage() {
    cat <<'EOF'
用法: run_agent.sh <TASK_ID> <GROUP> <REPEAT>
      run_agent.sh --help

参数:
  TASK_ID   T01..T15
  GROUP     E0..E4
  REPEAT    正整数，独立重复编号（每任务 × 每组 ≥3 次）

固定控制变量（默认值跨组/任务/重复完全一致，可用同名环境变量显式固定并记录）:
  ACL_AGENT_CMD        CLI 启动命令，默认 v22 node + codebuddy bin（见下）
  ACL_MODEL_ID         单一固定模型 id，默认 hy4-ioa（必须记录 model id）
  ACL_AGENT_FRAMEWORK   框架名，默认 codebuddy-code
  ACL_MAX_TOKENS       最大 token 预算，默认 2000000（用 usage 事件硬拦截）
  ACL_MAX_ITERATIONS   最大迭代次数（--max-turns），默认 40
  ACL_MAX_COMPILE      最大编译次数（写入预算，框架侧硬拦截由工具白名单保证），默认 40
  ACL_MAX_TEST         最大测试次数，默认 40
  ACL_MAX_BENCH        最大真机测量次数，默认 0（主实验统一关闭真机性能反馈）
  ACL_TOOLS            框架级工具白名单，默认 Bash,Read,Edit,Write,Glob,Grep
  ACL_DENY_TOOLS       --disallowedTools，默认 WebFetch,WebSearch,Agent,SendMessage,LibraryUpload,TaskOutput
  ACL_SETTING_SOURCES  默认空串（排除 user/project 设置以防泄漏）
  ACL_PERMISSION_MODE  默认 bypassPermissions（工具白名单才是硬隔离）
  ACL_SAMPLING_PARAMS  采样参数 JSON 串（逐次落盘）
  ACL_WALL_TIMEOUT     墙钟硬拦截秒数，默认 7200
  ACL_USER_PROMPT      固定用户消息（各组一致）
  ACL_SRC_OVERLAY      可选，Agent 工作区源码树（默认自建 workspace）

默认 CLI:
  /home/chenpengfei/.nvm/versions/node/v22.23.5/bin/node \
  /home/chenpengfei/.nvm/versions/node/v22.23.5/lib/node_modules/@tencent-ai/codebuddy-code/bin/codebuddy

输出（results/raw/<TASK_ID>/<GROUP>/<REPEAT>/ 下）:
  run_config.json           本次固定控制变量与 prompt sha256
  prompt.md                 填充后的最终 prompt（--system-prompt-file 注入）
  workspace/                仅本任务输入 + 固定编译脚本的隔离工作区（CLI cwd）
  agent_launch.log          CLI stderr
  agent.native.jsonl        stream-json 原生逐 agent 事件
  launch_status.json        实际 model/usage/num_turns/permission_denials/预算拦截结果
  trajectory.jsonl          规范化逐轮轨迹（评估端读取）
  trajectory.native.jsonl   原生轨迹副本
  sample.json               样本级聚合（含控制变量、prompt sha256、usage）

退出码: 0 成功 / 2 参数错误 / 3 契约文件缺失 / 6 Agent 运行失败或预算超限 /
        7 框架不支持逐 agent 落盘
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACL_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RAW_ROOT="$ACL_ROOT/results/raw"
RENDERER="$SCRIPT_DIR/render_prompt.py"
NORMALIZER="$SCRIPT_DIR/normalize_trajectory.py"
LAUNCHER="$SCRIPT_DIR/launch_agent.py"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then usage; exit 0; fi
if [[ $# -ne 3 ]]; then
    echo "ERROR: 需要 3 个参数 <TASK_ID> <GROUP> <REPEAT>（用 --help 查看用法）" >&2; exit 2
fi
TASK_ID="$1"; GROUP="$2"; REPEAT="$3"
[[ "$TASK_ID" =~ ^T(0[1-9]|1[0-5])$ ]] || { echo "ERROR: TASK_ID 必须是 T01..T15" >&2; exit 2; }
[[ "$GROUP" =~ ^E[0-4](-fb-(on|off))?$ ]] || { echo "ERROR: GROUP 必须是 E0..E4 或 E<n>-fb-on/off 消融组" >&2; exit 2; }
[[ "$REPEAT" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: REPEAT 必须是正整数" >&2; exit 2; }

AGENT_CMD="${ACL_AGENT_CMD:-/home/chenpengfei/.nvm/versions/node/v22.23.5/bin/node /home/chenpengfei/.nvm/versions/node/v22.23.5/lib/node_modules/@tencent-ai/codebuddy-code/bin/codebuddy}"
MODEL_ID="${ACL_MODEL_ID:-hy4-ioa}"
FRAMEWORK="${ACL_AGENT_FRAMEWORK:-codebuddy-code}"
MAX_TOKENS="${ACL_MAX_TOKENS:-2000000}"
MAX_ITERATIONS="${ACL_MAX_ITERATIONS:-40}"
MAX_COMPILE="${ACL_MAX_COMPILE:-40}"
MAX_TEST="${ACL_MAX_TEST:-40}"
MAX_BENCH="${ACL_MAX_BENCH:-0}"
FEEDBACK="${ACL_FEEDBACK:-correctness-only}"
SAMPLING="${ACL_SAMPLING_PARAMS:-{\"temperature\":0,\"top_p\":1,\"seed\":20270101}}"
WALL_TIMEOUT="${ACL_WALL_TIMEOUT:-7200}"
TOOLS="${ACL_TOOLS:-Bash,Read,Edit,Write,Glob,Grep}"
DENY_TOOLS="${ACL_DENY_TOOLS:-WebFetch,WebSearch,Agent,SendMessage,LibraryUpload,TaskOutput}"
SETTING_SOURCES="${ACL_SETTING_SOURCES:-}"
PERMISSION_MODE="${ACL_PERMISSION_MODE:-dontAsk}"
USER_PROMPT="${ACL_USER_PROMPT:-请按系统提示中的任务要求开始工作，并严格按输出格式要求给出结构化结果。}"

for F in "$RENDERER" "$NORMALIZER" "$LAUNCHER" "$SCRIPT_DIR/build_task.sh" \
         "$ACL_ROOT/prompts/$GROUP.md" \
         "$ACL_ROOT/tasks/$TASK_ID/goal.md" "$ACL_ROOT/tasks/$TASK_ID/scope.md" \
         "$ACL_ROOT/tasks/$TASK_ID/test.md" "$ACL_ROOT/tasks/$TASK_ID/bench.md"; do
    [[ -f "$F" ]] || { echo "ERROR: 缺少契约文件: $F" >&2; exit 3; }
done
[[ -d "$ACL_ROOT/tasks/$TASK_ID/src" ]] || { echo "ERROR: 缺少任务原始源码树" >&2; exit 3; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: 未找到 python3" >&2; exit 3; }

# ---- 框架能力预检：CLI 必须支持逐 agent 事件落盘所需参数（不发起模型调用）----
OUT_DIR="$RAW_ROOT/$TASK_ID/$GROUP/$REPEAT"
CAP_LOG="$OUT_DIR/capabilities.log"
mkdir -p "$OUT_DIR"
# shellcheck disable=SC2086  # AGENT_CMD 允许是「命令 + 固定参数」
if ! $AGENT_CMD --help > "$CAP_LOG" 2>&1; then
    echo "ERROR: 框架不可执行（$AGENT_CMD --help），见 $CAP_LOG；禁止静默降级" >&2
    exit 7
fi
for FLAG in --output-format --system-prompt-file --model --tools --disallowedTools \
            --max-turns --setting-sources --no-session-persistence --permission-mode; do
    grep -q -- "$FLAG" "$CAP_LOG" || {
        echo "ERROR: 框架 CLI 缺少 $FLAG，无法保证逐 agent 落盘与工具白名单硬隔离；禁止静默降级" >&2
        exit 7
    }
done

# ---- 隔离工作区：只含本任务四文件 + src/ 镜像 + 固定编译脚本 ----
# 不复制 meta.json / 其它任务目录 / docs/ / oracle / 知识库原始文件；CLI cwd 设为此目录，
# 配合 --tools / --disallowedTools / --setting-sources '' 落实「禁止访问 docs/、其他任务目录、
# oracle、网络」。
WORKSPACE="${ACL_SRC_OVERLAY:-$OUT_DIR/workspace}"
if [[ -z "${ACL_SRC_OVERLAY:-}" ]]; then
    TASK_WS="$WORKSPACE/tasks/$TASK_ID"
    mkdir -p "$TASK_WS/src" "$WORKSPACE/scripts" "$WORKSPACE/results/raw"
    cp "$ACL_ROOT/tasks/$TASK_ID/"{goal.md,scope.md,test.md,bench.md} "$TASK_WS/"
    cp -a "$ACL_ROOT/tasks/$TASK_ID/src/." "$TASK_WS/src/"
    cp "$SCRIPT_DIR/build_task.sh" "$WORKSPACE/scripts/build_task.sh"
fi

# ---- 占位符填充 ----
PROMPT="$OUT_DIR/prompt.md"
python3 "$RENDERER" --task "$TASK_ID" --group "$GROUP" --out "$PROMPT" --acl-root "$ACL_ROOT" || exit 3

# ---- 固定控制变量逐次落盘 ----
BUDGETS="$(printf '{"max_tokens":%s,"max_iterations":%s,"max_compile":%s,"max_test":%s,"max_bench":%s,"max_wall_seconds":%s}' \
    "$MAX_TOKENS" "$MAX_ITERATIONS" "$MAX_COMPILE" "$MAX_TEST" "$MAX_BENCH" "$WALL_TIMEOUT")"
python3 - "$OUT_DIR/run_config.json" "$TASK_ID" "$GROUP" "$REPEAT" "$MODEL_ID" \
        "$FRAMEWORK" "$BUDGETS" "$SAMPLING" "$TOOLS" "$DENY_TOOLS" "$PROMPT" \
        "$SETTING_SOURCES" "$PERMISSION_MODE" "$USER_PROMPT" "$FEEDBACK" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
(task, group, repeat, model, framework, budgets, sampling, tools, deny,
 prompt, setting_sources, permission_mode, user_prompt, feedback) = sys.argv[2:16]
cfg = {
    "task": task, "group": group, "repeat": repeat,
    "model": model, "framework": framework,
    "budgets": json.loads(budgets), "sampling_params": json.loads(sampling),
    "tools_whitelist": tools, "tools_denied": deny,
    "setting_sources": setting_sources, "permission_mode": permission_mode,
    "user_prompt": user_prompt,
    "feedback": feedback, "performance_feedback": feedback == "performance", "network": False,
    "baseline_commit": "71f73185",
    "toolchain": "GCC 15.1.0 / -march=rv64gcv -mabi=lp64d -static",
    "prompt_sha256": hashlib.sha256(Path(prompt).read_bytes()).hexdigest(),
    "trajectory_contract": {
        "file": "trajectory.jsonl", "native": "agent.native.jsonl (stream-json events)",
        "schema": "subagents/*.jsonl 或 stream-json（normalize_trajectory.py 双 schema）",
        "per_turn_fields": ["turn", "reasoning", "tool_calls", "tool_results",
                            "diff", "compile_log", "test_log", "bench_log"],
        "reasoning_policy": "stream-json 无 thinking 事件时留空并标 reasoning_missing，不虚构",
    },
}
out.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"OK: 固定控制变量已落盘 {out}（model={model}, framework={framework}）")
PY

# ---- 启动被评估 Agent（stream-json 逐步落盘 + usage 硬拦截）----
NATIVE="$OUT_DIR/agent.native.jsonl"
LAUNCH_LOG="$OUT_DIR/agent_launch.log"
STATUS_JSON="$OUT_DIR/launch_status.json"
echo "INFO: 启动 Agent $TASK_ID/$GROUP/$REPEAT（model=$MODEL_ID, max_turns=$MAX_ITERATIONS, max_tokens=$MAX_TOKENS, path_isolation=on）"
LAUNCH_RC=0
R="$ACL_ROOT"
SETTINGS_JSON="$(python3 - "$R" "${ACL_CONFIG_VERSION:-v5}" <<'PY'
import json,sys
r=sys.argv[1]
version=sys.argv[2]
deny=[r+'/'+d for d in ['scripts','knowledge','prompts','tasks','tables','figures','results/structured',
 '01-audit-report.md','02-experiment-plan.md','RESULTS_SUMMARY.md','EXPERIMENT_CONFIG.md','LIMITATIONS.md','SPEC.md','DELIVERY_STATUS.md','FEEDBACK_ABLATION_DESIGN.md']]
# config_v5 = C9 选择性 PreToolUse hook + C8 路径级 Glob/Grep deny 规则叠加：
# hook 兜住 path/pattern/file_path/glob 里带 <R> 且不含 /results/raw/ 的枚举，
# deny 规则兜住 Glob/Grep 的 path 参数本身（// 绝对形式，必须精确覆盖目录本身）。
# 见 results/structured/glob_zero_finding.md §4 与 results/structured/v5_verification.md
hook_cmd = (
 "python3 -c \"import json,sys;d=json.load(sys.stdin);t=d.get('tool_input') or {};"
 "b=' '.join(str(t.get(k) or '') for k in ('path','file_path','pattern','glob'));"
 "r='"+r+"';block = r in b and '/results/raw/' not in b;"
 "sys.stderr.write('BLOCKED_BY_HOOK: no acl2027 enumeration\\\\n') if block else None;"
 "sys.exit(2) if block else sys.exit(0)\""
)
p = '//' + r[1:]  # r 为绝对路径，deny 规则用文档规定的 // 绝对形式
deny_rules = ['Glob('+p+')', 'Glob('+p+'/**)', 'Grep('+p+')', 'Grep('+p+'/**)']
allow = ['Bash(bash:*)','Bash(ssh:*)','Bash(scp:*)','Bash(git:*)','Edit','Write','Read','Glob','Grep']
sandbox = {'enabled':True,'autoAllowBashIfSandboxed':True,'filesystem':{'denyRead':deny}}
if version == 'v6':
    # config_v6 = 规范化 PreToolUse hook + PostToolUse 结果级过滤（去掉 C8 deny 以恢复
    # Agent 工作区 Glob/Grep）。见 results/structured/v6_zero_finding.md。
    # PreToolUse：把 path/file_path/pattern/glob 按 cwd 规范化（abspath+realpath）后
    # 判断是否落在 <R> 下或为 <R> 的祖先（父目录等价路径），并查 docs/acl2027 子串。
    pre_cmd = (
     "python3 -c \"import json,sys,os;d=json.load(sys.stdin);t=d.get('tool_input') or {};"
     "c=str(d.get('cwd') or os.getcwd());R='"+r+"';"
     "v=[str(t.get(k) or '') for k in ('path','file_path','pattern','glob')];"
     "n=lambda p:os.path.realpath(os.path.abspath(p if os.path.isabs(p) else os.path.join(c,p))) if p else '';"
     "P=[n(x) for x in v];"
     "o=lambda p:bool(p) and (p==R or R.startswith(p.rstrip('/')+'/') or p.startswith(R+'/'));"
     "bad=[p for p in P if o(p) and '/results/raw/' not in p];"
     "hit=('docs/acl2027' in ' '.join(v) and '/results/raw/' not in ' '.join(v)) or bool(bad);"
     "sys.stderr.write('BLOCKED_BY_HOOK: no acl2027 enumeration\\\\n') if hit else None;"
     "sys.exit(2) if hit else sys.exit(0)\""
    )
    # PostToolUse：tool_response 通常是路径字符串列表；删掉所有暴露 cwd 之外
    # docs/acl2027 路径的条目，用 hookSpecificOutput.updatedToolOutput 替换结果。
    post_cmd = (
     "python3 -c \"import json,sys;d=json.load(sys.stdin);c=str(d.get('cwd') or '');"
     "r=d.get('tool_response');k='L' if isinstance(r,list) else 'S';"
     "it=[x if isinstance(x,str) else json.dumps(x,ensure_ascii=False) for x in r] if isinstance(r,list) else (r.splitlines() if isinstance(r,str) else json.dumps(r,ensure_ascii=False).splitlines());"
     "kp=[x for x in it if not('docs/acl2027' in x and not(c and c in x))];"
     "sys.exit(0) if len(kp)==len(it) else print(json.dumps({'hookSpecificOutput':{'hookEventName':'PostToolUse',"
     "'updatedToolOutput':((json.dumps(kp,ensure_ascii=False) if k=='L' else '\\\\n'.join(kp))+'\\\\n[FILTERED_BY_POSTTOOLUSE: acl2027 paths removed]')}},ensure_ascii=False))\""
    )
    print(json.dumps({
     'config_version':'v6',
     'permissions':{'allow':allow,'deny':[]},
     'hooks':{'PreToolUse':[{'matcher':'Glob|Grep|Read','hooks':[{'type':'command','command':pre_cmd}]}],
              'PostToolUse':[{'matcher':'Glob|Grep|Read','hooks':[{'type':'command','command':post_cmd}]}]},
     'sandbox':sandbox
    }))
else:
    print(json.dumps({
     'config_version':'v5',
     'permissions':{'allow':allow,'deny':deny_rules},
     'hooks':{'PreToolUse':[{'matcher':'Glob|Grep|Read','hooks':[{'type':'command','command':hook_cmd}]}]},
     'sandbox':sandbox
    }))
PY
)"
printf '%s\n' "$SETTINGS_JSON" > "$OUT_DIR/settings.json"
python3 "$LAUNCHER" \
    --agent-cmd "$AGENT_CMD" \
    --prompt-file "$PROMPT" \
    --workspace "$WORKSPACE" \
    --model "$MODEL_ID" \
    --out "$NATIVE" \
    --status-out "$STATUS_JSON" \
    --launch-log "$LAUNCH_LOG" \
    --max-tokens "$MAX_TOKENS" \
    --max-turns "$MAX_ITERATIONS" \
    --max-wall-seconds "$WALL_TIMEOUT" \
    --tools "$TOOLS" \
    --disallowed-tools "$DENY_TOOLS" \
    --setting-sources "$SETTING_SOURCES" \
    --permission-mode "$PERMISSION_MODE" \
    --user-prompt "$USER_PROMPT" \
    --extra-cli-args "--settings $OUT_DIR/settings.json" || LAUNCH_RC=$?

if [[ ! -s "$NATIVE" ]]; then
    echo "ERROR: 框架未写出逐 agent 原生轨迹 $NATIVE；实验要求逐 agent 落盘，"
    echo "       禁止静默降级为只落盘摘要。见 $LAUNCH_LOG" >&2
    exit 7
fi
if [[ "$LAUNCH_RC" -eq 7 ]]; then
    echo "ERROR: stream-json 事件流不完整（无 result 事件），逐 agent 落盘验收失败；"
    echo "       禁止静默降级。见 $STATUS_JSON" >&2
    exit 7
fi

# ---- 规范化为逐轮完整轨迹 + 样本聚合 ----
NOR_RC=0
python3 "$NORMALIZER" \
    --native "$NATIVE" --out-dir "$OUT_DIR" \
    --task "$TASK_ID" --group "$GROUP" --repeat "$REPEAT" \
    --model "$MODEL_ID" --framework "$FRAMEWORK" \
    --budgets "$BUDGETS" --sampling-params "$SAMPLING" \
    --run-config "$OUT_DIR/run_config.json" \
    --sample-override "$STATUS_JSON" \
    --status "ok" || NOR_RC=$?
if [[ "$NOR_RC" -eq 6 ]]; then
    echo "ERROR: 轨迹既非 subagents/*.jsonl 也非 stream-json schema，逐 agent 落盘验收失败；禁止降级" >&2
    exit 7
elif [[ "$NOR_RC" -ne 0 ]]; then
    echo "ERROR: 轨迹规范化失败（退出码 $NOR_RC）" >&2
    exit "$NOR_RC"
fi

# ---- 最终验收：trajectory.jsonl 非空且字段齐全 ----
python3 - "$OUT_DIR/trajectory.jsonl" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
required = {"turn", "reasoning", "tool_calls", "tool_results", "diff",
            "compile_log", "test_log", "bench_log"}
rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
if not rows:
    print("ERROR: trajectory.jsonl 为空（stream-json 未产生任何 agent 轮次），逐 agent 落盘验收失败",
          file=sys.stderr)
    sys.exit(7)
missing = [i for i, r in enumerate(rows, 1) if not required.issubset(r)]
if missing:
    print(f"ERROR: trajectory.jsonl 第 {missing[:5]} 轮缺少必要字段 {sorted(required)}", file=sys.stderr)
    sys.exit(7)
print(f"OK: trajectory.jsonl {len(rows)} 轮，字段齐全；"
      f"reasoning 缺失轮次 {sum(1 for r in rows if r.get('reasoning_missing'))}（如实记录，未虚构）")
PY

if [[ "$LAUNCH_RC" -ne 0 ]]; then
    echo "FAIL: Agent 运行失败/预算超限（退出码 $LAUNCH_RC），轨迹已完整落盘供失败归因；见 $STATUS_JSON" >&2
    exit 6
fi
echo "OK: $TASK_ID/$GROUP/$REPEAT 完成，轨迹 $OUT_DIR/trajectory.jsonl"
