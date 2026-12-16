#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""被评估 Agent 的无头启动器 + 逐 agent 轨迹落盘 + 预算硬拦截（可独立执行）。

调用本机实际可用的 CodeBuddy CLI：
  <v22 node> <codebuddy bin> -p --output-format stream-json \
      --system-prompt-file <prompt.md> --model <id> --tools <白名单> \
      --disallowedTools <黑名单> --max-turns <n> --setting-sources '' \
      --no-session-persistence --permission-mode <mode> "<固定用户消息>"

stdout 的 stream-json 事件逐行原样落盘到 --out（agent.native.jsonl）；
同时用 usage_update / result.usage 累计 token 做 --max-tokens 硬拦截：
超限立即终止 CLI 进程组并写 launch_status.json（status=budget_exceeded），绝不静默忽略。
框架不支持逐 agent 事件落盘时 --out 为空/缺 result 事件，由 run_agent.sh 明确报错退出（7）。

输出: --out（原生轨迹）、--status-out（launch_status.json）、--launch-log（stderr）
"""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

EXIT_OK = 0
EXIT_ARG = 2
EXIT_FRAMEWORK = 7

DEFAULT_CMD = ("/home/chenpengfei/.nvm/versions/node/v22.23.5/bin/node "
               "/home/chenpengfei/.nvm/versions/node/v22.23.5/lib/node_modules/"
               "@tencent-ai/codebuddy-code/bin/codebuddy")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent-cmd", default=os.environ.get("ACL_AGENT_CMD", DEFAULT_CMD))
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="agent.native.jsonl")
    ap.add_argument("--status-out", required=True, help="launch_status.json")
    ap.add_argument("--launch-log", required=True)
    ap.add_argument("--max-tokens", type=int, default=2000000)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--max-wall-seconds", type=int, default=7200)
    ap.add_argument("--tools", default="Bash,Read,Edit,Write,Glob,Grep")
    ap.add_argument("--disallowed-tools", default="WebFetch,WebSearch,Agent,SendMessage,LibraryUpload,TaskOutput")
    ap.add_argument("--setting-sources", default="", help="空串 = 排除 user/project 设置，防泄漏")
    ap.add_argument("--permission-mode", default="bypassPermissions")
    ap.add_argument("--user-prompt",
                    default="请按系统提示中的任务要求开始工作，并严格按输出格式要求给出结构化结果。")
    ap.add_argument("--extra-cli-args", default="",
                    help="追加到 --user-prompt 之前的额外 CLI 参数字符串（shlex 解析）")
    return ap.parse_args()


def usage_of(rec):
    """从 usage_update / result 事件提取 (input_tokens, output_tokens)。"""
    if rec.get("type") == "result":
        u = rec.get("usage") or {}
        return int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0)
    meta = rec.get("_meta") or {}
    tu = meta.get("codebuddy.ai/turnUsage") or {}
    total = (tu.get("total") or {}).get("usage") or {}
    sc = (meta.get("codebuddy.ai/sessionCost") or {}).get("total") or {}
    scu = sc.get("usage") or {}
    return (int(total.get("input_tokens") or scu.get("inputTokens") or 0),
            int(total.get("output_tokens") or scu.get("outputTokens") or 0))


def main():
    a = parse_args()
    for p in (a.prompt_file, a.workspace):
        if not Path(p).exists():
            print(f"ERROR: 路径不存在: {p}", file=sys.stderr)
            return EXIT_ARG
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    status_path = Path(a.status_out)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    Path(a.launch_log).parent.mkdir(parents=True, exist_ok=True)

    cmd = shlex.split(a.agent_cmd) + [
        "-p", "--output-format", "stream-json",
        "--system-prompt-file", a.prompt_file,
        "--model", a.model,
        "--tools", a.tools,
        "--disallowedTools", a.disallowed_tools,
        "--max-turns", str(a.max_turns),
        "--setting-sources", a.setting_sources,
        "--no-session-persistence",
        "--permission-mode", a.permission_mode,
    ] + shlex.split(a.extra_cli_args or "") + [
        a.user_prompt,
    ]
    status = {
        "status": "ok", "model": a.model, "framework": "codebuddy-code",
        "cli_args": cmd, "cwd": a.workspace,
        "budgets": {"max_tokens": a.max_tokens, "max_turns": a.max_turns,
                    "max_wall_seconds": a.max_wall_seconds},
        "prompt_tokens": 0, "completion_tokens": 0, "usage": {},
        "num_turns": 0, "permission_denials": [], "duration_ms": 0,
        "returncode": None, "events": 0, "assistant_events": 0, "result_events": 0,
    }
    started = time.monotonic()
    proc = None
    kill_reason = None
    try:
        with Path(a.launch_log).open("w", encoding="utf-8") as errlog, out.open("w", encoding="utf-8") as native:
            errlog.write("# launch_agent.py CLI 命令\n" + " ".join(shlex.quote(c) for c in cmd) + "\n")
            errlog.flush()
            proc = subprocess.Popen(cmd, cwd=a.workspace, stdout=subprocess.PIPE,
                                    stderr=errlog, text=True, bufsize=1,
                                    start_new_session=True)
            for line in proc.stdout:
                native.write(line)
                native.flush()
                status["events"] += 1
                stripped = line.strip()
                if stripped:
                    try:
                        rec = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("type") == "assistant":
                        status["assistant_events"] += 1
                    if rec.get("type") == "result":
                        status["result_events"] += 1
                        status["usage"] = rec.get("usage") or {}
                        status["num_turns"] = int(rec.get("num_turns") or 0)
                        status["permission_denials"] = rec.get("permission_denials") or []
                        status["duration_ms"] = int(rec.get("duration_ms") or 0)
                        if rec.get("is_error"):
                            status["status"] = "framework_error"
                        model = rec.get("model") or ((rec.get("message") or {}).get("model"))
                        if model:
                            status["model"] = model
                    inp, outp = usage_of(rec)
                    status["prompt_tokens"] = max(status["prompt_tokens"], inp)
                    status["completion_tokens"] = max(status["completion_tokens"], outp)
                    # token 预算硬拦截（CLI 无 --max-tokens，用 usage 事件做）
                    if status["prompt_tokens"] + status["completion_tokens"] > a.max_tokens:
                        kill_reason = "budget_exceeded"
                    if time.monotonic() - started > a.max_wall_seconds:
                        kill_reason = "wall_timeout"
                    if kill_reason:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        except (ProcessLookupError, PermissionError):
                            proc.terminate()
                        break
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                proc.wait()
            status["returncode"] = proc.returncode
    except OSError as exc:
        print(f"ERROR: 框架启动失败: {exc}", file=sys.stderr)
        status["status"] = "framework_error"
        status["returncode"] = -1

    if status["permission_denials"]:
        status["status"] = "privilege_violation"
    if kill_reason == "budget_exceeded":
        status["status"] = "budget_exceeded"
    elif kill_reason == "wall_timeout":
        status["status"] = "timeout"
    elif status["status"] == "ok" and status["returncode"] not in (0, None):
        status["status"] = "framework_error"
    if status["result_events"] == 0:
        status["status"] = status["status"] if status["status"] != "ok" else "no_result_event"
        print(f"WARN: stream-json 无 result 事件（assistant 事件 {status['assistant_events']}），"
              f"逐 agent 落盘完整性由 run_agent.sh 验收", file=sys.stderr)

    status["prompt_tokens"] = int(status["usage"].get("input_tokens") or status["prompt_tokens"])
    status["completion_tokens"] = int(status["usage"].get("output_tokens") or status["completion_tokens"])
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"OK: 原生轨迹 {out}（{status['events']} 事件），状态 {status['status']}，"
          f"tokens {status['prompt_tokens']}+{status['completion_tokens']}，"
          f"num_turns={status['num_turns']}")
    if status["status"] != "ok":
        return EXIT_FRAMEWORK if status["status"] in ("no_result_event",) else 6
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
