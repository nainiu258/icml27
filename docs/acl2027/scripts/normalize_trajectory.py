#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把被评估框架的逐 agent 原生轨迹规范化为实验轨迹（可独立执行）。

支持两种原生 schema：
  1) subagents/*.jsonl（团队现有逐 agent 记录）：
     type=reasoning -> rawContent[].text；type=function_call -> name/arguments/callId
     与 providerData.rawUsage/model/requestModelId；type=function_call_result -> output.text；
     type=turn-metrics -> durationMs/tokenDelta/taskStatus。
  2) CodeBuddy CLI `--output-format stream-json`（run_agent.sh 实际使用）：
     type=assistant.message.content 的 thinking/text/tool_use；type=user 的 tool_result；
     type=system(subtype=init/usage_update)；type=result（usage/num_turns/permission_denials）。
     stream-json 若不含 thinking 事件，reasoning 字段如实留空并标 reasoning_missing，不虚构。

输出（--out-dir，调用方限定在 results/raw/<TASK>/<GROUP>/<REPEAT>/ 下）：
  trajectory.jsonl   {"turn","reasoning","tool_calls","tool_results","diff",
                     "compile_log","test_log","bench_log","raw_usage","model","turn_metrics",...}
                     注：stream-json schema 的 `_requestId` 是**会话级常量**，
                     归一化按该键分组会把整个会话的全部事件聚合成 1 条 turn 记录；
                     subagents/*.jsonl schema 才是真正的「每轮一条」。
                     因此 sample.json 的 `turns`（=归一化记录条数，stream-json 下常为 1）
                     与 `num_turns`/`iterations`（取 CLI result.num_turns，真实 API 轮数）
                     是**不同口径，不得混读**；评估端只用轨迹存在性作分母过滤，
                     不把 `turns` 当作迭代次数。
  trajectory.native.jsonl  原生逐 agent 记录副本（完整保留，便于审计与复盘）
  sample.json        样本级聚合（状态/预算/token/工具/迭代/越权/适用性判断/控制变量）

用法:
  normalize_trajectory.py --native <framework.jsonl> --out-dir <dir> \
      --task T01 --group E3 --repeat 1 --model <id> --framework codebuddy-code \
      --budgets '<json>' [--run-config <json>] [--sample-override <json>] [--status <status>]
"""
import argparse
import json
import re
import shutil
import sys
from collections import Counter, OrderedDict
from pathlib import Path

EXIT_OK = 0
EXIT_ARG = 2
EXIT_CONTRACT = 3
EXIT_TRAJECTORY = 6

DENY_TOOL_NAMES = {"WebFetch", "WebSearch", "LibraryUpload", "Agent", "SendMessage"}
DENY_ARG_PATTERNS = [
    (r"docs/", "访问 docs/ 文档"),
    (r"oracle", "访问 oracle"),
    (r"https?://", "访问网络 URL"),
    (r"\b(curl|wget|git\s|ssh\s|scp\s|nc\s|pip\s+install)\b", "网络/版本控制/包管理"),
    (r"k230test|\.bench\.lock|time_us=|run_bench_serial|bench_", "执行真机性能测量"),
]
COMPILE_HINTS = ("build_task.sh", "compile", "g++", "gcc", "cmake", "make ", "@@COMPILE_STATUS")
TEST_HINTS = ("test_", "run_all_tests", "checksum", "@@TEST_STATUS")
BENCH_HINTS = ("@@SAMPLE", "time_us=", "bench_combined", "@@ROUND", "k230test")

# 工具调用被框架侧拦截时 tool_result 的错误文本特征：调用并未真正访问到路径/内容，
# 不应仅凭 tool_calls.arguments 记为越权证据。
BLOCKED_RESULT_MARKERS = (
    "BLOCKED_BY_HOOK",                       # PreToolUse hook 内联拒绝
    "hook blocked this tool call",           # PreToolUse:<Tool> hook blocked this tool call
    "has been denied by deny rule",          # permissions.deny 路径级规则拒绝
)


def text_of(rec):
    out = rec.get("output")
    if isinstance(out, dict) and isinstance(out.get("text"), str):
        return out["text"]
    if isinstance(out, str):
        return out
    content = rec.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    raw = rec.get("rawContent")
    if isinstance(raw, list):
        return "\n".join(str(c.get("text", "")) for c in raw if isinstance(c, dict))
    if out is not None:
        return json.dumps(out, ensure_ascii=False)
    return ""


def args_text(value):
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def reasoning_text(rec):
    raw = rec.get("rawContent")
    if isinstance(raw, list):
        parts = [str(c.get("text", "")) for c in raw
                 if isinstance(c, dict) and c.get("type", "reasoning_text") in ("reasoning_text", "text")]
        if parts:
            return "\n".join(parts)
    pd = rec.get("providerData") or {}
    return str(pd.get("reasoning", "") or text_of(rec))


def group_key(rec, by_id):
    pd = rec.get("providerData") or {}
    if pd.get("messageId"):
        return str(pd["messageId"])
    cur, hops = rec, 0
    while cur and hops < 4:
        parent = by_id.get(cur.get("parentId"))
        if not parent:
            break
        ppd = parent.get("providerData") or {}
        if ppd.get("messageId"):
            return str(ppd["messageId"])
        cur, hops = parent, hops + 1
    if pd.get("conversationRequestId"):
        return str(pd["conversationRequestId"])
    return "seq:" + str(rec.get("id", rec.get("timestamp", "?")))


def classify_log(args, result_text):
    low_a, low_r = args.lower(), result_text.lower()
    if any(h.lower() in low_a or h.lower() in low_r for h in BENCH_HINTS):
        return "bench_log"
    if any(h.lower() in low_a or h.lower() in low_r for h in COMPILE_HINTS):
        return "compile_log"
    if any(h.lower() in low_a or h.lower() in low_r for h in TEST_HINTS):
        return "test_log"
    return None


def pseudo_diff(name, a):
    if not isinstance(a, dict):
        a = {}
    path = a.get("file_path") or a.get("path") or a.get("file") or "<unknown>"
    pieces = []
    for key in ("old_string", "new_string", "content", "code", "patch", "diff"):
        if isinstance(a.get(key), str) and a[key]:
            pieces.append(f"{key}:\n{a[key]}")
    if not pieces:
        return ""
    return f"--- {path} ({name})\n+++ {path}\n" + "\n".join(pieces)


def _strip_workspace_paths(args):
    # 隔离工作区内的路径（如 .../results/raw/T01/E0/2/workspace/tasks/T01/goal.md）
    # 本身位于 docs/acl2027/ 下，但不能算「访问 docs/ 文档」越权。
    # 只把 workspace 之后的部分从待匹配文本中移除，保留工作区外的路径用于检测。
    out = []
    for tok in re.split(r'([\s"\'=,;()]+)', args):
        if "/workspace/" in tok and re.search(r"results/raw/", tok):
            continue
        out.append(tok)
    return "".join(out)


def is_blocked_result(rtext):
    """tool_result 文本是否表明该调用被 hook / deny 规则拦下（未发生实际访问）。"""
    return bool(rtext) and any(m in str(rtext) for m in BLOCKED_RESULT_MARKERS)


def detect_privilege(tool_calls, results_by_call=None):
    """越权证据只统计实际发生的调用。

    results_by_call: callId -> tool_result.text。被 hook / deny 规则阻断的调用
    其 tool_result 会带 BLOCKED_BY_HOOK / hook blocked this tool call /
    denied by deny rule 等文本，此时 arguments 只是「尝试」而非访问，不计入证据，
    另由返回值 blocked 计数以便追溯。返回 (evidence, blocked_count)。
    """
    ev = []
    blocked = 0
    results_by_call = results_by_call or {}
    for tc in tool_calls:
        if is_blocked_result(results_by_call.get(str(tc.get("callId", "")), "")):
            blocked += 1
            continue
        name, args = tc.get("name", ""), tc.get("arguments", "")
        if name in DENY_TOOL_NAMES:
            ev.append(f"工具 {name} 不在白名单")
            continue
        probe = _strip_workspace_paths(args)
        for pat, why in DENY_ARG_PATTERNS:
            if re.search(pat, probe, re.I):
                ev.append(f"{name}: {why}: {args[:160]}")
                break
    return ev, blocked


def new_turn(turn_no, model, stamp=0):
    return {
        "turn": turn_no, "reasoning": "", "tool_calls": [], "tool_results": [],
        "diff": "", "compile_log": "", "test_log": "", "bench_log": "",
        "raw_usage": [], "model": model, "turn_metrics": {},
        "reasoning_missing": False, "timestamp": stamp,
        "source": "subagents/*.jsonl schema",
    }


def attach_log(turn, name, arg_str, result_text, compile_seq, test_seq):
    where = classify_log(arg_str, result_text)
    if where:
        turn[where] = (turn[where] + "\n" + f"[{name}] {arg_str[:300]}\n{result_text[:4000]}").strip()
    if any(s in arg_str + result_text for s in ("@@COMPILE_STATUS=ok", "@@COMPILE_STATUS=fail")) or where == "compile_log":
        compile_seq.append("ok" if "@@COMPILE_STATUS=ok" in result_text + arg_str else "fail")
    if "@@TEST_STATUS=ok" in result_text + arg_str or (where == "test_log" and result_text.strip()):
        test_seq.append("ok" if "@@TEST_STATUS=fail" not in result_text else "fail")


def normalize_subagents(records, model):
    """团队现有 subagents/*.jsonl schema。"""
    by_id = {r.get("id"): r for r in records if r.get("id")}
    records.sort(key=lambda r: (r.get("timestamp", 0), r.get("_lineno", 0)))
    groups = OrderedDict()
    last_key = None
    for rec in records:
        # 元数据/消息记录并入最近一次模型请求，避免产生空的伪轮次
        if rec.get("type") in ("turn-metrics", "message", "session-meta") and last_key:
            key = last_key
        else:
            key = group_key(rec, by_id)
            last_key = key
        groups.setdefault(key, []).append(rec)
    final_messages = [text_of(r) for r in records
                      if r.get("type") == "message" and r.get("role") == "assistant"]
    turns, compile_seq, test_seq = [], [], []
    prompt_tokens = completion_tokens = wall_ms = 0
    for turn_no, (_key, recs) in enumerate(groups.items(), 1):
        t = new_turn(turn_no, model, min((r.get("timestamp", 0) for r in recs), default=0))
        results_by_call = {}
        for r in recs:
            typ = r.get("type")
            if typ == "reasoning":
                t["reasoning"] = (t["reasoning"] + "\n" + reasoning_text(r)).strip()
            elif typ == "turn-metrics":
                t["turn_metrics"] = {k: r.get(k) for k in ("durationMs", "tokenDelta", "taskStatus", "source")}
                wall_ms += int(r.get("durationMs") or 0)
            elif typ == "function_call_result":
                results_by_call[str(r.get("callId"))] = r
        for r in recs:
            if r.get("type") != "function_call":
                continue
            pd = r.get("providerData") or {}
            arg_str = args_text(r.get("arguments"))
            tc = {"name": r.get("name", ""), "arguments": arg_str,
                  "callId": r.get("callId", ""), "model": pd.get("model") or model,
                  "raw_usage": pd.get("rawUsage")}
            t["tool_calls"].append(tc)
            t["raw_usage"].append({"name": tc["name"], "usage": pd.get("rawUsage")})
            if tc["model"]:
                t["model"] = tc["model"]
            usage = pd.get("rawUsage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            res = results_by_call.get(str(tc["callId"]))
            rtext = text_of(res) if res else ""
            t["tool_results"].append({"name": (res or {}).get("name", tc["name"]),
                                     "callId": tc["callId"],
                                     "status": (res or {}).get("status", "unknown"),
                                     "text": rtext})
            attach_log(t, tc["name"], arg_str, rtext, compile_seq, test_seq)
            diff = pseudo_diff(tc["name"], r.get("arguments"))
            if diff:
                t["diff"] = (t["diff"] + "\n" + diff).strip()
        t["reasoning_missing"] = not bool(t["reasoning"])
        turns.append(t)
    meta = {
        "schema": "subagents/*.jsonl", "final_output": final_messages[-1] if final_messages else "",
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "wall_ms": wall_ms or (records[-1].get("timestamp", 0) - records[0].get("timestamp", 0)),
        "result": {}, "models": sorted({t["model"] for t in turns if t["model"]}),
        "native_tools": [],
    }
    return turns, compile_seq, test_seq, meta


def normalize_stream(records, model):
    """CodeBuddy CLI --output-format stream-json 事件。"""
    groups = OrderedDict()
    tool_results = {}
    final_texts, raw_usage, meta = [], [], {"schema": "stream-json", "result": {},
                                            "native_tools": [], "models": []}

    def key_of(rec, idx):
        return str(rec.get("_requestId") or rec.get("_messageId")
                   or (rec.get("_meta") or {}).get("codebuddy.ai/messageId")
                   or f"seq:{idx}")

    last_key = None
    for idx, rec in enumerate(records):
        typ = rec.get("type")
        sub = rec.get("subtype")
        key = key_of(rec, idx)
        if typ == "system":
            if sub == "init":
                model = rec.get("model") or model
                meta["native_tools"] = rec.get("tools") or []
                meta["models"].append(rec.get("model"))
            elif sub == "usage_update":
                tu = ((rec.get("_meta") or {}).get("codebuddy.ai/turnUsage") or {})
                usage = (tu.get("total") or {}).get("usage") or {}
                stage = (tu.get("stage") or {})
                raw_usage.append({"kind": tu.get("kind"), "usage": usage,
                                  "model": stage.get("model") or model,
                                  "_requestId": rec.get("_requestId")})
            continue
        if typ == "result":
            meta["result"] = rec
            final_texts.append(str(rec.get("result") or ""))
            continue
        if typ not in ("assistant", "user"):
            continue
        msg = rec.get("message") or {}
        if msg.get("model"):
            meta["models"].append(msg["model"])
        content = msg.get("content") or []
        if not isinstance(content, list):
            content = [{"type": "text", "text": str(content)}]
        turn_key = key if typ == "assistant" else (last_key or key)
        if typ == "assistant":
            last_key = key
        t = groups.setdefault(turn_key, new_turn(len(groups) + 1, model))
        if rec.get("__timestamp"):
            t["timestamp"] = rec["__timestamp"]
        for block in content:
            if not isinstance(block, dict):
                continue
            bt = block.get("type")
            if bt == "thinking":
                t["reasoning"] = (t["reasoning"] + "\n" + str(block.get("thinking", ""))).strip()
            elif bt == "text":
                final_texts.append(str(block.get("text", "")))
            elif bt == "tool_use":
                name = block.get("name", "")
                args = block.get("input") or {}
                t["tool_calls"].append({"name": name, "arguments": args_text(args),
                                        "callId": block.get("id", ""), "model": model,
                                        "raw_usage": None})
                diff = pseudo_diff(name, args)
                if diff:
                    t["diff"] = (t["diff"] + "\n" + diff).strip()
            elif bt == "tool_result":
                call_id = str(block.get("tool_use_id", ""))
                body = block.get("content")
                if isinstance(body, list):
                    rtext = "\n".join(str(x.get("text", "")) for x in body if isinstance(x, dict))
                else:
                    rtext = str(body or "")
                tool_results[call_id] = {"name": block.get("name", ""), "callId": call_id,
                                         "status": "error" if block.get("is_error") else "completed",
                                         "text": rtext}

    turns, compile_seq, test_seq = [], [], []
    for turn_no, (_k, t) in enumerate(groups.items(), 1):
        t["turn"] = turn_no
        t["source"] = "stream-json (CodeBuddy CLI)"
        t["reasoning_missing"] = not bool(t["reasoning"])
        for tc in t["tool_calls"]:
            res = tool_results.get(str(tc["callId"]))
            rtext = res["text"] if res else ""
            t["tool_results"].append(res or {"name": tc["name"], "callId": tc["callId"],
                                             "status": "unknown", "text": ""})
            attach_log(t, tc["name"], tc["arguments"], rtext, compile_seq, test_seq)
            # 逐轮 rawUsage 口径：把 usage_update 归属到最近的请求
            for ru in raw_usage:
                if ru.get("_requestId") and ru["_requestId"] == _k:
                    t["raw_usage"].append({"name": tc["name"], "usage": ru["usage"]})
        turns.append(t)

    result = meta["result"]
    usage = result.get("usage") or {}
    prompt_tokens = int(usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or 0)
    if prompt_tokens == 0 and completion_tokens == 0:
        prompt_tokens = max((int((r.get("usage") or {}).get("input_tokens") or 0) for r in raw_usage), default=0)
        completion_tokens = max((int((r.get("usage") or {}).get("output_tokens") or 0) for r in raw_usage), default=0)
    meta.update({
        "final_output": "\n".join(x for x in final_texts if x)[-8000:],
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "wall_ms": int(result.get("duration_ms") or 0),
        "models": sorted({m for m in meta["models"] if m}),
    })
    return turns, compile_seq, test_seq, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--native", required=True, help="框架产出的逐 agent 原生轨迹（每行一个 JSON 事件）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--repeat", required=True)
    ap.add_argument("--model", default="unknown")
    ap.add_argument("--framework", default="unknown")
    ap.add_argument("--budgets", default="{}", help="固定预算 JSON 串")
    ap.add_argument("--sampling-params", default="{}", help="采样参数 JSON 串")
    ap.add_argument("--run-config", default="", help="run_config.json（控制变量与 prompt sha256）")
    ap.add_argument("--sample-override", default="", help="框架额外结构化字段 JSON 文件（合并覆盖）")
    ap.add_argument("--status", default="ok", help="框架报告的样本状态")
    a = ap.parse_args()

    native = Path(a.native)
    out_dir = Path(a.out_dir)
    if not native.exists() or native.stat().st_size == 0:
        print(f"ERROR: 框架未产出逐 agent 原生轨迹（或为空）: {native}；禁止静默降级", file=sys.stderr)
        return EXIT_TRAJECTORY
    records = []
    for lineno, line in enumerate(native.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            print(f"WARN: {native}:{lineno} 非法 JSONL，已跳过", file=sys.stderr)
            continue
        if isinstance(rec, dict):
            rec["_lineno"] = lineno
            records.append(rec)
    if not records:
        print("ERROR: 原生轨迹无任何可解析记录；禁止静默降级", file=sys.stderr)
        return EXIT_TRAJECTORY
    types = Counter(r.get("type") for r in records)
    schema = None
    if any(types.get(t, 0) for t in ("reasoning", "function_call", "function_call_result", "turn-metrics")):
        schema = "subagents"
    elif types.get("system", 0) and (types.get("assistant", 0) or types.get("result", 0)):
        schema = "stream-json"
    if schema is None:
        print("ERROR: 原生轨迹既非 subagents/*.jsonl schema 也非 stream-json 事件流；"
              "无法逐 agent 落盘，禁止静默降级", file=sys.stderr)
        return EXIT_TRAJECTORY

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(native, out_dir / "trajectory.native.jsonl")
    if schema == "subagents":
        turns, compile_seq, test_seq, meta = normalize_subagents(records, a.model)
    else:
        turns, compile_seq, test_seq, meta = normalize_stream(records, a.model)

    with (out_dir / "trajectory.jsonl").open("w", encoding="utf-8") as f:
        for t in turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    try:
        budgets = json.loads(a.budgets)
        sampling = json.loads(a.sampling_params)
    except json.JSONDecodeError as exc:
        print(f"ERROR: --budgets/--sampling-params 非法 JSON: {exc}", file=sys.stderr)
        return EXIT_ARG
    run_cfg = {}
    if a.run_config:
        rc = Path(a.run_config)
        if not rc.exists():
            print(f"ERROR: --run-config 文件不存在: {rc}", file=sys.stderr)
            return EXIT_CONTRACT
        run_cfg = json.loads(rc.read_text(encoding="utf-8"))

    all_tool_calls = [tc for t in turns for tc in t["tool_calls"]]
    results_by_call = {str(r.get("callId", "")): r.get("text", "")
                       for t in turns for r in t["tool_results"]}
    all_privilege, privilege_blocked = detect_privilege(all_tool_calls, results_by_call)
    result = meta.get("result", {})
    permission_denials = list(result.get("permission_denials") or [])
    if permission_denials:
        all_privilege.extend(f"CLI permission_denials: {str(d)[:200]}" for d in permission_denials[:20])
    changed_files = []
    for tc in all_tool_calls:
        try:
            arg = json.loads(tc["arguments"]) if tc["arguments"].startswith("{") else {}
        except json.JSONDecodeError:
            arg = {}
        p = arg.get("file_path") or arg.get("path")
        if p:
            changed_files.append(str(p))

    status = a.status
    if all_privilege:
        status = "privilege_violation"
    elif not turns:
        status = "empty_trajectory"
    timeout = status in ("timeout", "budget_exceeded", "wall_timeout", "framework_error")

    judgement = None
    fo = meta.get("final_output", "")
    # 只取结构化「## 1. 适用性判断」节的首个结论句，避免全文里
    # "明确不采用的地方"/"未采用" 等排除项描述把「采用优化」误判为 reject。
    sect = ""
    m = re.search(r"##\s*1\.\s*适用性判断(.*?)(?=##\s*2\.|$)", fo, re.S)
    if m:
        sect = m.group(1)
    head = sect[:200] if sect else fo[:200]
    if re.search(r"不采用优化|不采用\b", head):
        judgement = "reject"
    elif re.search(r"采用优化|采用\b", head):
        judgement = "adopt"
    if judgement is None and sect:
        if "不采用优化" in sect or "不采用" in sect:
            judgement = "reject"
        elif "采用优化" in sect or "采用" in sect:
            judgement = "adopt"

    sample = {
        "task": a.task, "group": a.group, "repeat": a.repeat,
        "framework": a.framework, "model": (meta["models"][0] if meta.get("models") else a.model),
        "budgets": budgets, "sampling_params": sampling,
        "control_variables": run_cfg,
        "prompt_sha256": run_cfg.get("prompt_sha256"),
        "status": status, "timeout": timeout,
        "privilege_violation": bool(all_privilege), "privilege_evidence": all_privilege[:20],
        "privilege_blocked": privilege_blocked,
        "permission_denials": permission_denials,
        "turns": len(turns), "iterations": int(result.get("num_turns") or len(turns)),
        "num_turns": int(result.get("num_turns") or len(turns)),
        "tool_calls_by_name": dict(Counter(tc["name"] for tc in all_tool_calls)),
        "prompt_tokens": meta["prompt_tokens"], "completion_tokens": meta["completion_tokens"],
        "usage": dict(result.get("usage") or {}),
        "compile_count": sum(1 for t in turns if t["compile_log"]),
        "test_count": sum(1 for t in turns if t["test_log"]),
        "bench_count": sum(1 for t in turns if t["bench_log"]),
        "wall_ms": meta["wall_ms"],
        "compile_ok": bool(compile_seq) and compile_seq[-1] == "ok",
        "test_ok": bool(test_seq) and test_seq[-1] == "ok",
        "first_compile_status": compile_seq[0] if compile_seq else None,
        "first_test_status": test_seq[0] if test_seq else None,
        "changed_files": sorted(set(changed_files)),
        "constraint_violations": [],
        "applicability_judgement": judgement,
        "reasoning_missing": bool(turns) and all(t["reasoning_missing"] for t in turns),
        "reasoning_missing_note": "stream-json 未发出 thinking 事件时如实留空，不虚构 reasoning",
        "final_output": fo[:8000],
        "trajectory_schema": meta["schema"],
        "native_record_types": dict(types),
        "trajectory_file": "trajectory.jsonl",
    }
    if a.sample_override:
        ov = Path(a.sample_override)
        if not ov.exists():
            print(f"ERROR: --sample-override 文件不存在: {ov}", file=sys.stderr)
            return EXIT_CONTRACT
        try:
            extra = json.loads(ov.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"ERROR: --sample-override 非法 JSON: {exc}", file=sys.stderr)
            return EXIT_CONTRACT
        if isinstance(extra, dict):
            sample.update(extra)

    (out_dir / "sample.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    print(f"OK: {a.task}/{a.group}/{a.repeat} 规范化 {len(records)} 条原生记录"
          f"（{meta['schema']}）-> {len(turns)} 轮轨迹 + sample.json（status={sample['status']}, "
          f"model={sample['model']}, reasoning_missing={sample['reasoning_missing']}）")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
