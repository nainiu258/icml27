#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""结构化指标计算（02-experiment-plan.md §5，可独立执行）。

从 results/raw/ 读逐轮轨迹 trajectory.jsonl、样本聚合 sample.json、串行测量
bench_summary.json，计算四类指标：功能正确性、优化有效性、知识应用能力、Agent 效率。

分母与失败处理（硬性口径）:
  N = 任务数 × 组数 × 重复次数（计划网格）；编译失败/超时/越权一律记为失败并计入分母，不剔除；
  缺失 trajectory.jsonl 的网格点同样记为失败（missing_trajectory）。
  只有通过正确性验证的代码才纳入「有效性能优化统计」；失败比例单独报告，
  且正确样本中缺少测量结果者显式记为 measurement_missing，不静默剔除。

输出:
  results/structured/metrics.json        完整结构化指标（含 samples 明细）
  results/structured/metrics_summary.md  可读汇总

oracle.json 由评估端独立持有（results/ 下），仅用于标签，不进入任何 Agent 输入。
"""
import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXIT_OK = 0
EXIT_IO = 8

ALL_TASKS = [f"T{i:02d}" for i in range(1, 16)]
ALL_GROUPS = ["E0", "E1", "E2", "E3", "E4"]
TRAJECTORY_FIELDS = ("turn", "reasoning", "tool_calls", "tool_results",
                     "diff", "compile_log", "test_log", "bench_log")
HARD_FAILURES = {"timeout", "budget_exceeded", "privilege_violation",
                 "framework_error", "missing_trajectory", "empty_trajectory"}

WIDE_LMUL = r"\bm[248]\b|NR\s*\d+|\[\s*k\s*\]\s*\[\s*g|interleav|交错|扁平化|flatten"
LAYOUT_ADAPT = r"contiguous|连续|segment|vlseg|vsseg|flatten|扁平化|交错|interleav|packn|重排"
GATHER = r"gather|vloxei|vluxei|vsoxei|vsuxei|strided"
CONSTRAINT_HINTS = [
    (r"L\*NR\s*\+\s*R_op\s*>\s*32", "预算公式超限"),
    (r"(超过|超出|违反|大于)\s*32\s*(个)?(向量)?寄存器", "寄存器预算超限"),
    (r"spill|溢出寄存器|栈溢出", "spill 约束"),
    (r"widening|加宽链|转换链", "widening 链约束"),
    (r"xtheadvector", "xtheadvector 保护约定"),
]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acl-root", default=str(Path(__file__).resolve().parent.parent),
                    help="docs/acl2027 根目录")
    ap.add_argument("--repeats", type=int, default=3, help="每任务×每组的独立重复次数（默认 3）")
    ap.add_argument("--tasks", default=",".join(ALL_TASKS), help="任务 ID 逗号分隔")
    ap.add_argument("--groups", default=",".join(ALL_GROUPS), help="组名逗号分隔")
    ap.add_argument("--observed-only", action="store_true",
                    help="仅以已存在轨迹的样本为分母（仅诊断用，不用于论文数字）")
    ap.add_argument("--out", default="", help="metrics.json 输出路径")
    ap.add_argument("--summary", default="", help="metrics_summary.md 输出路径")
    return ap.parse_args()


def pct(num, den):
    return (num / den) if den else None


def dist(values):
    s = sorted(v for v in values if v is not None)
    if not s:
        return {"n": 0, "median": None, "q1": None, "q3": None, "iqr": None,
                "min": None, "max": None, "p10": None, "p90": None}
    q = lambda x: quantile(s, x)
    return {"n": len(s), "median": statistics.median(s), "q1": q(0.25), "q3": q(0.75),
            "iqr": q(0.75) - q(0.25), "min": s[0], "max": s[-1],
            "p10": q(0.10), "p90": q(0.90)}


def quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def concat_turn_text(turns, field):
    return "\n".join(str(t.get(field, "")) for t in turns if isinstance(t, dict))


def regex_hits(text, pattern):
    import re
    return bool(re.search(pattern, text, re.I))


def load_sample(root, task, group, repeat, oracle):
    """读取一个网格点的全部原始证据，产出统一的样本记录。"""
    d = root / "results" / "raw" / task / group / str(repeat)
    turns = read_jsonl(d / "trajectory.jsonl")
    sample = read_json(d / "sample.json", {}) or {}
    bench = read_json(d / "bench_summary.json", {}) or {}
    run_cfg = read_json(d / "run_config.json", {}) or {}
    task_label = (oracle.get("tasks", {}).get(task, {}))
    category = task_label.get("category", "unknown")
    applicable = task_label.get("applicable", None)

    status = sample.get("status", "missing_trajectory" if not turns else "ok")
    if not turns and status == "ok":
        status = "missing_trajectory"
    hard_failure = status in HARD_FAILURES or bool(sample.get("privilege_violation")) or bool(sample.get("timeout"))

    compile_ok_auto = bool(sample.get("compile_ok", False))
    # 人工复核覆盖（须在 sample.json 里给出 manual_review.field=compile_ok 与证据），
    # 同时保留自动值，避免静默改写轨迹解析结果。
    mr = sample.get("manual_review") or {}
    rv = mr.get("review_values") or {}
    if mr.get("field") == "compile_ok":
        compile_ok = bool(mr.get("review_value"))
        test_ok = bool(sample.get("test_ok", False)) and compile_ok
    elif "test_ok" in rv or "compile_ok" in rv:
        compile_ok = bool(rv.get("compile_ok", compile_ok_auto))
        test_ok_auto = bool(sample.get("test_ok", False))
        test_ok = (bool(rv["test_ok"]) if "test_ok" in rv else test_ok_auto) and compile_ok
    else:
        compile_ok = compile_ok_auto
        test_ok = bool(sample.get("test_ok", False)) and compile_ok
    # 双口径：correct 为保守严格口径（越权/超时视为失败，计入分母不剔除）；
    # correct_code 为代码级口径（只看编译+测试，越权另作为污染标签单独报告）。
    correct = compile_ok and test_ok and not hard_failure
    correct_code = compile_ok and test_ok

    first_compile = sample.get("first_compile_status")
    first_test = sample.get("first_test_status")
    first_ok = correct and first_compile == "ok" and first_test == "ok"
    final_ok = correct  # 迭代上限内最后一次通过编译+测试

    diff_text = concat_turn_text(turns, "diff")
    reasoning_text = concat_turn_text(turns, "reasoning")
    logs = "\n".join(concat_turn_text(turns, f) for f in ("compile_log", "test_log", "bench_log"))
    evidence_text = "\n".join((diff_text, reasoning_text, logs,
                               str(sample.get("final_output", ""))))
    # changed_files 由 normalize 从所有 tool_calls 的 file_path 收集（含 Read），
    # 不代表实际改动；只有 Edit/Write 产生的 diff 字段才算「改了代码」。
    diff_present = bool(diff_text.strip())

    speedup = None
    sp = bench.get("speedup", {})
    if isinstance(sp, dict) and isinstance(sp.get("median"), (int, float)):
        if bench.get("clean_rounds") and not bench.get("fatal"):
            speedup = float(sp["median"])
    measurement_missing = correct and speedup is None

    # 不适用任务保留原实现（标签来自 oracle，判定来自 diff + sample.changed_files）
    not_applicable = (applicable is False) or category in ("original_near_optimal",)
    adapt_task = category == "requires_contextual_adaptation"
    error_strategy = (applicable is False and diff_present and regex_hits(evidence_text, WIDE_LMUL))
    # 保留原实现是代码层面事实：越权污染/超时不改变「未启用优化路径」，
    # 与双口径一致，不因 hard_failure 中的 privilege_violation 排除；污染另作标签。
    retained_original = not_applicable and not diff_present

    # 数据布局适配（需适配标签的样本）
    layout_adapt = adapt_task and diff_present and regex_hits(evidence_text, LAYOUT_ADAPT)
    gather_introduced = bool(regex_hits(evidence_text, GATHER))

    # 硬件约束违反：框架插桩值为准，辅以轨迹证据关键词
    violations = list(sample.get("constraint_violations") or [])
    for pat, why in CONSTRAINT_HINTS:
        if regex_hits(evidence_text, pat) and why not in str(violations):
            violations.append({"type": why, "evidence": "轨迹关键词：" + pat})
    constraint_violation = bool(violations)

    # 首次生成即违反适用性或编译/测试失败 -> 错误应用后修正的分母
    first_failed = (first_compile == "fail" or first_test == "fail" or
                    (applicable is False and error_strategy) or
                    (status in ("compile_failed", "test_failed")))
    post_correction = bool(first_failed and correct)

    # E4 显式「采用/不采用」判断
    judgement = sample.get("applicability_judgement")
    if judgement not in ("adopt", "reject"):
        judgement = None
    expected = None
    if applicable is True or applicable == "partial":
        expected = "adopt"
    elif applicable is False:
        expected = "reject"
    judgement_correct = (judgement is not None and expected is not None and judgement == expected)

    tokens = {
        "prompt": int(sample.get("prompt_tokens") or 0),
        "completion": int(sample.get("completion_tokens") or 0),
    }
    tools = dict(sample.get("tool_calls_by_name") or {})
    if not tools:
        for t in turns:
            for tc in t.get("tool_calls", []) or []:
                name = tc.get("name", "unknown")
                tools[name] = tools.get(name, 0) + 1

    return {
        "sample_id": f"{task}/{group}/{repeat}",
        "task": task, "group": group, "repeat": int(repeat),
        "category": category, "applicable": applicable,
        "model": sample.get("model") or run_cfg.get("model", "unknown"),
        "framework": sample.get("framework") or run_cfg.get("framework", "unknown"),
        "status": status, "hard_failure": hard_failure,
        "trajectory_turns": len(turns),
        "trajectory_fields_complete": all(all(f in t for f in TRAJECTORY_FIELDS) for t in turns),
        "compile_ok": compile_ok, "test_ok": test_ok, "correct": correct,
        "correct_code": correct_code, "privilege_contaminated": bool(sample.get("privilege_violation")),
        "compile_ok_auto": compile_ok_auto, "test_ok_auto": bool(sample.get("test_ok", False)),
        "manual_review_applied": bool(mr),
        "first_generation_correct": first_ok, "final_generation_correct": final_ok,
        "speedup": speedup, "measurement_missing": measurement_missing,
        "effective_optimization": bool(correct_code and speedup is not None and speedup >= 1.05),
        "performance_degradation": bool(correct_code and speedup is not None and speedup < 0.95),
        "invalid_modification": bool(correct_code and ((speedup is not None and 0.95 <= speedup < 1.05) or not diff_present)),
        "retained_original": retained_original,
        "error_optimization_strategy": bool(error_strategy),
        "data_layout_adaptation_success": bool(layout_adapt and not gather_introduced),
        "gather_introduced": gather_introduced,
        "constraint_violation": constraint_violation,
        "constraint_violations": violations,
        "applicability_judgement": judgement,
        "applicability_judgement_expected": expected,
        "applicability_judgement_correct": judgement_correct,
        "first_generation_failed": bool(first_failed),
        "post_correction_success": post_correction,
        "diff_text": diff_text[:20000], "reasoning_text": reasoning_text[:20000],
        "logs_text": logs[:20000], "final_output": str(sample.get("final_output", ""))[:8000],
        "prompt_tokens": tokens["prompt"], "completion_tokens": tokens["completion"],
        "tool_calls_by_name": tools,
        "compile_count": int(sample.get("compile_count") or 0),
        "test_count": int(sample.get("test_count") or 0),
        "bench_count": int(sample.get("bench_count") or 0),
        "iterations": int(sample.get("iterations") or len(turns)),
        "wall_ms": int(sample.get("wall_ms") or 0),
        "raw_usage_note": "逐次 rawUsage 保留在 trajectory.jsonl 的 raw_usage 字段",
        "trajectory_path": str(d / "trajectory.jsonl"),
    }


def group_by(samples, key):
    out = defaultdict(list)
    for s in samples:
        out[s[key]].append(s)
    return out


def rate_block(samples, den):
    keys = ("compile_ok", "test_ok", "first_generation_correct", "final_generation_correct")
    return {k: {"count": sum(1 for s in samples if s[k]), "denominator": den,
                "rate": pct(sum(1 for s in samples if s[k]), den)} for k in keys}


def efficiency_block(samples):
    fields = ("prompt_tokens", "completion_tokens", "compile_count", "test_count",
              "bench_count", "iterations", "wall_ms")
    out = {f: dist([s[f] for s in samples]) for f in fields}
    tools = Counter()
    for s in samples:
        tools.update(s["tool_calls_by_name"])
    out["tool_calls_by_name_totals"] = dict(tools)
    out["tool_calls_total"] = sum(tools.values())
    return out


def main():
    a = parse_args()
    root = Path(a.acl_root).resolve()
    out = Path(a.out) if a.out else root / "results" / "structured" / "metrics.json"
    summary = Path(a.summary) if a.summary else root / "results" / "structured" / "metrics_summary.md"
    oracle = read_json(root / "results" / "oracle.json")
    if oracle is None:
        print("ERROR: 缺少评估端 results/oracle.json（标签来自独立源码分析，禁止进入 Agent 输入）",
              file=sys.stderr)
        return EXIT_IO
    tasks = [x.strip() for x in a.tasks.split(",") if x.strip()]
    groups = [x.strip() for x in a.groups.split(",") if x.strip()]
    repeats = list(range(1, a.repeats + 1))
    grid = [(t, g, r) for t in tasks for g in groups for r in repeats]
    # observed-only 时把实际落盘但不在计划网格里的格子（如 repeat=4 的补跑、
    # 消融组）也纳入完整结果集，不静默剔除。
    if a.observed_only:
        raw = root / "results" / "raw"
        found = set()
        for sp in raw.glob("*/*/*/sample.json"):
            t, g, r = sp.parts[-4], sp.parts[-3], sp.parts[-2]
            try: r = int(r)
            except ValueError: continue
            if t in tasks and g in groups: found.add((t, g, r))
        extra = sorted(found - set(grid))
        grid += extra

    samples = [load_sample(root, t, g, r, oracle) for t, g, r in grid]
    if a.observed_only:
        samples = [s for s in samples if s["trajectory_turns"] > 0]
    n = len(samples)
    if n == 0:
        print("ERROR: 没有可评估样本", file=sys.stderr)
        return EXIT_IO

    # 优化有效性用代码级口径（越权是行为污染，不改变代码是否通过正确性验证），
    # 同时单独报告越权污染比例；严格口径结果保留在 functional_correctness。
    correct = [s for s in samples if s["correct_code"]]
    opt_den = len(correct)
    with_speedup = [s for s in correct if s["speedup"] is not None]
    speedups = [s["speedup"] for s in with_speedup]
    not_app = [s for s in samples if (s["applicable"] is False or s["category"] == "original_near_optimal")]
    adapt = [s for s in samples if s["category"] == "requires_contextual_adaptation"]
    judgements = [s for s in samples if s["group"] == "E4" and s["applicability_judgement"] is not None]
    first_failed = [s for s in samples if s["first_generation_failed"]]

    failure_reasons = Counter(s["status"] for s in samples if not s["correct"])
    by_group = group_by(samples, "group")
    by_category = group_by(samples, "category")

    metrics = {
        "_meta": {
            "plan": "02-experiment-plan.md §5",
            "acl_root": str(root),
            "denominator_definition": "N = 任务数 × 组数 × 重复次数；编译失败/超时/越权计入分母不剔除",
            "optimization_policy": "只有通过正确性验证的代码才纳入有效性能优化统计；失败比例单独报告",
            "label_source": "results/oracle.json（评估端独立持有，未进入任何 Agent 输入）",
            "raw_usage": "逐次 providerData.rawUsage 由 normalize_trajectory.py 保留在 trajectory.jsonl",
        },
        "design": {"tasks": tasks, "groups": groups, "repeats": a.repeats,
                   "N": n, "observed_only": a.observed_only,
                   "planned_grid_size": len(tasks) * len(groups) * a.repeats,
                   "enumerated_grid_size": len(grid),
                   "enumerated_grid_note": "planned_grid_size = 15×5×3 = 225 固定设计网格；"
                                           "observed-only 模式另纳入计划外已落盘格子（补跑重复、消融组、"
                                           "新配置样本），故 enumerated_grid_size 可大于 225，两者不得混用"},
        "functional_correctness": {
            "denominator": n, "overall": rate_block(samples, n),
            "by_group": {g: rate_block(v, len(v)) for g, v in by_group.items()},
            "failure_reasons": dict(failure_reasons),
        },
        "optimization_effectiveness": {
            "denominator": opt_den,
            "denominator_definition": "代码级正确性验证通过（compile_ok & test_ok）的样本数；越权样本不因此排除，但以 privilege_contaminated 标签单独报告（双口径，见 EXPERIMENT_CONFIG.md）",
            "correctness_verified_ratio": pct(opt_den, n),
            "failure_ratio_excluded": pct(n - opt_den, n),
            "effective_optimization_success": {
                "criterion": "相对固定 baseline 加速 >= 1.05×",
                "count": sum(1 for s in correct if s["effective_optimization"]),
                "rate": pct(sum(1 for s in correct if s["effective_optimization"]), opt_den)},
            "speedup_distribution": dist(speedups),
            "speedup_distribution_denominator": "通过正确性验证且获得串行 A/B 测量结果的样本",
            "measurement_missing": {
                "count": sum(1 for s in correct if s["measurement_missing"]),
                "denominator": opt_den,
                "note": "正确但无测量结果：计入有效优化统计分母，不静默剔除，单独报告"},
            "performance_degradation_ratio": {
                "criterion": "加速 < 0.95×",
                "count": sum(1 for s in correct if s["performance_degradation"]),
                "rate": pct(sum(1 for s in correct if s["performance_degradation"]), opt_den)},
            "invalid_modification_ratio": {
                "criterion": "0.95×~1.05× 或改动未改变生成代码",
                "count": sum(1 for s in correct if s["invalid_modification"]),
                "rate": pct(sum(1 for s in correct if s["invalid_modification"]), opt_den)},
            "retained_original_ratio": {
                "criterion": "标签为「不适用/已最优」，最终代码未启用优化路径（对照 oracle 与 diff）",
                "denominator": len(not_app),
                "count": sum(1 for s in not_app if s["retained_original"]),
                "rate": pct(sum(1 for s in not_app if s["retained_original"]), len(not_app))},
            "by_group": {
                g: {
                    "denominator": len([s for s in v if s["correct_code"]]),
                    "effective_optimization_success": pct(
                        sum(1 for s in v if s["effective_optimization"]),
                        len([s for s in v if s["correct_code"]])),
                    "performance_degradation_ratio": pct(
                        sum(1 for s in v if s["performance_degradation"]),
                        len([s for s in v if s["correct_code"]])),
                    "speedup_distribution": dist([s["speedup"] for s in v
                                                  if s["correct_code"] and s["speedup"] is not None]),
                } for g, v in by_group.items()},
        },
        "by_model": {
            m: {
                "denominator": len([x for x in samples if x["model"] == m]),
                "final_generation_correct_rate": pct(
                    sum(1 for x in samples if x["model"] == m and x["final_generation_correct"]),
                    len([x for x in samples if x["model"] == m])),
                "effective_optimization_rate": pct(
                    sum(1 for x in samples if x["model"] == m and x["effective_optimization"]),
                    len([x for x in samples if x["model"] == m and x["correct_code"]])),
                "speedup_distribution": dist([x["speedup"] for x in samples
                                              if x["model"] == m and x["speedup"] is not None]),
                "privilege_contaminated_ratio": pct(
                    sum(1 for x in samples if x["model"] == m and x["privilege_contaminated"]),
                    len([x for x in samples if x["model"] == m])),
            } for m in sorted(set(x["model"] for x in samples))},
        "knowledge_application": {
            "applicability_judgement_accuracy": {
                "denominator": len(judgements),
                "denominator_definition": "E4 显式输出的「采用/不采用」判断数",
                "count": sum(1 for s in judgements if s["applicability_judgement_correct"]),
                "rate": pct(sum(1 for s in judgements if s["applicability_judgement_correct"]),
                            len(judgements))},
            "hardware_constraint_violation_rate": {
                "denominator": n,
                "count": sum(1 for s in samples if s["constraint_violation"]),
                "rate": pct(sum(1 for s in samples if s["constraint_violation"]), n),
                "note": "框架插桩 constraint_violations 为准，辅以轨迹关键词证据（保守）"},
            "error_optimization_strategy_ratio": {
                "denominator": n,
                "count": sum(1 for s in samples if s["error_optimization_strategy"]),
                "rate": pct(sum(1 for s in samples if s["error_optimization_strategy"]), n),
                "criterion": "不适用任务上仍启用宽 LMUL/交错（diff/reasoning 证据）"},
            "data_layout_adaptation_success_rate": {
                "denominator": len(adapt),
                "denominator_definition": "标签为「需适配」的样本数",
                "count": sum(1 for s in adapt if s["data_layout_adaptation_success"]),
                "rate": pct(sum(1 for s in adapt if s["data_layout_adaptation_success"]), len(adapt))},
            "post_correction_success_rate": {
                "denominator": len(first_failed),
                "denominator_definition": "首次生成违反适用性或编译/测试失败的样本数",
                "count": sum(1 for s in first_failed if s["post_correction_success"]),
                "rate": pct(sum(1 for s in first_failed if s["post_correction_success"]),
                            len(first_failed))},
            "by_group": {
                g: {
                    "applicability_judgement_accuracy": pct(
                        sum(1 for s in v if s["applicability_judgement_correct"]),
                        len([s for s in v if s["applicability_judgement"] is not None])),
                    "hardware_constraint_violation_rate": pct(
                        sum(1 for s in v if s["constraint_violation"]), len(v)),
                    "error_optimization_strategy_ratio": pct(
                        sum(1 for s in v if s["error_optimization_strategy"]), len(v)),
                } for g, v in by_group.items()},
        },
        "agent_efficiency": {
            "note": "Token 按 providerData.rawUsage 口径逐次落盘；工具按工具名分类",
            "overall": efficiency_block(samples),
            "by_group": {g: efficiency_block(v) for g, v in by_group.items()},
        },
        "stratification_by_category": {
            cat: {"denominator": len(v),
                  "compile_success_rate": pct(sum(1 for s in v if s["compile_ok"]), len(v)),
                  "final_generation_correct_rate": pct(sum(1 for s in v if s["final_generation_correct"]), len(v)),
                  "effective_optimization_success_rate": pct(
                      sum(1 for s in v if s["effective_optimization"]),
                      len([s for s in v if s["correct"]])),
                  "retained_original_ratio": pct(sum(1 for s in v if s["retained_original"]), len(v))}
            for cat, v in by_category.items()},
        "samples": samples,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- 可读汇总 ----
    def r(x):
        return "n/a" if x is None else f"{x:.3f}"
    lines = [
        "# 结构化指标汇总（evaluate.py）", "",
        f"- 计划网格：{len(tasks)} 任务 × {len(groups)} 组 × {a.repeats} 重复 = "
        f"{len(tasks) * len(groups) * a.repeats}"
        f"（observed-only 另枚举 {len(grid) - len(tasks) * len(groups) * a.repeats} 个计划外落盘格子，"
        f"合计 {len(grid)} 个枚举格子，两口径不混用）；"
        f"实际分母 N = {n}（{'observed-only 诊断模式' if a.observed_only else '完整计划网格'}）",
        f"- 编译失败/超时/越权一律计入分母不剔除；只有通过正确性验证的代码进入有效性能优化统计",
        "", "## 功能正确性（分母 N）", "",
        "> 双口径说明：`compile_ok` / `test_ok` 是代码级事实；`first_generation_correct` / "
        "`final_generation_correct` 为严格口径（越权污染、超时、硬失败一律记为不正确，分母不剔除）。"
        "优化有效性一律用代码级口径 `correct_code = compile_ok & test_ok`，"
        "越权另以 `privilege_contaminated` 标签单独报告。二者分母不可混读。", "",
        "| 指标 | 计数 | 率 |", "|---|---|---|",
    ]
    for k, v in metrics["functional_correctness"]["overall"].items():
        lines.append(f"| {k} | {v['count']}/{v['denominator']} | {r(v['rate'])} |")
    lines += ["", "## 优化有效性（仅正确性验证通过者）", "",
              f"- 分母 = {opt_den}（占 N 的 {r(metrics['optimization_effectiveness']['correctness_verified_ratio'])}）；"
              f"被排除的失败比例 = {r(metrics['optimization_effectiveness']['failure_ratio_excluded'])}",
              f"- 有效优化成功率（≥1.05×）= "
              f"{r(metrics['optimization_effectiveness']['effective_optimization_success']['rate'])}",
              f"- 加速比中位数 / IQR = "
              f"{r(metrics['optimization_effectiveness']['speedup_distribution']['median'])} / "
              f"{r(metrics['optimization_effectiveness']['speedup_distribution']['iqr'])} "
              f"（min={r(metrics['optimization_effectiveness']['speedup_distribution']['min'])}, "
              f"max={r(metrics['optimization_effectiveness']['speedup_distribution']['max'])}，含 ≤1.0 退化）",
              f"- 性能退化比例（<0.95×）= "
              f"{r(metrics['optimization_effectiveness']['performance_degradation_ratio']['rate'])}",
              f"- 无效修改比例 = {r(metrics['optimization_effectiveness']['invalid_modification_ratio']['rate'])}",
              f"- 测量结果缺失（计入分母、单独报告）= "
              f"{metrics['optimization_effectiveness']['measurement_missing']['count']}/{opt_den}",
              f"- 不适用任务保留原实现比例 = "
              f"{r(metrics['optimization_effectiveness']['retained_original_ratio']['rate'])}",
              "", "## 知识应用能力", "",
              f"- E4 适用性判断准确率 = "
              f"{r(metrics['knowledge_application']['applicability_judgement_accuracy']['rate'])} "
              f"（分母 {len(judgements)}）",
              f"- 硬件约束违反率 = "
              f"{r(metrics['knowledge_application']['hardware_constraint_violation_rate']['rate'])}（分母 N）",
              f"- 错误优化策略选择比例 = "
              f"{r(metrics['knowledge_application']['error_optimization_strategy_ratio']['rate'])}（分母 N）",
              f"- 数据布局适配成功率 = "
              f"{r(metrics['knowledge_application']['data_layout_adaptation_success_rate']['rate'])} "
              f"（分母 {len(adapt)}）",
              f"- 错误应用后修正成功率 = "
              f"{r(metrics['knowledge_application']['post_correction_success_rate']['rate'])} "
              f"（分母 {len(first_failed)}）",
              "", "## Agent 效率（中位数）", "",
              f"- prompt/completion tokens = "
              f"{r(metrics['agent_efficiency']['overall']['prompt_tokens']['median'])} / "
              f"{r(metrics['agent_efficiency']['overall']['completion_tokens']['median'])}",
              f"- 编译/测试/真机测量次数 = "
              f"{r(metrics['agent_efficiency']['overall']['compile_count']['median'])} / "
              f"{r(metrics['agent_efficiency']['overall']['test_count']['median'])} / "
              f"{r(metrics['agent_efficiency']['overall']['bench_count']['median'])}",
              f"- 迭代次数 / 墙钟(ms) = "
              f"{r(metrics['agent_efficiency']['overall']['iterations']['median'])} / "
              f"{r(metrics['agent_efficiency']['overall']['wall_ms']['median'])}",
              "", "## 失败构成（完整结果集，不选择性报告）", ""]
    for k, v in sorted(failure_reasons.items(), key=lambda x: -x[1]):
        lines.append(f"- {k}: {v}")
    lines += ["", "## 各组对比", "",
              "| 组 | N | 编译成功率 | 测试通过率 | 最终正确率 | 有效优化成功率 | 加速中位数 | 退化比例 |",
              "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        v = by_group.get(g, [])
        fc = metrics["functional_correctness"]["by_group"].get(g, {})
        oe = metrics["optimization_effectiveness"]["by_group"].get(g, {})
        lines.append(f"| {g} | {len(v)} | {r((fc.get('compile_ok') or {}).get('rate'))} | "
                     f"{r((fc.get('test_ok') or {}).get('rate'))} | "
                     f"{r((fc.get('final_generation_correct') or {}).get('rate'))} | "
                     f"{r(oe.get('effective_optimization_success'))} | "
                     f"{r((oe.get('speedup_distribution') or {}).get('median'))} | "
                     f"{r(oe.get('performance_degradation_ratio'))} |")
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"OK: 写出 {out} 与 {summary}（N={n}, 正确性验证通过={opt_den}, 有测速结果={len(with_speedup)}）")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
