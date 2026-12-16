#!/usr/bin/env python3
"""生成 15 个任务族的覆盖表（从落盘轨迹自动统计，可复现）。"""
import json
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["T%02d" % i for i in range(1, 16)]


def main():
    cov = collections.defaultdict(lambda: {"samples": 0, "groups": set(), "measured": 0,
                                           "correct": 0, "judge": collections.Counter()})
    for p in (ROOT / "results/raw").glob("*/*/*/sample.json"):
        d = p.parts
        t, g = d[-4], d[-3]
        s = json.loads(p.read_text(encoding="utf-8"))
        c = cov[t]
        c["samples"] += 1
        c["groups"].add(g)
        bench = p.parent / "bench_summary.json"
        if bench.is_file():
            try:
                if (json.loads(bench.read_text(encoding="utf-8")).get("speedup") or {}).get("median"):
                    c["measured"] += 1
            except Exception:
                pass
        if s.get("correct_code") or (s.get("compile_ok") and s.get("test_ok")):
            c["correct"] += 1
        if s.get("applicability_judgement"):
            c["judge"][s["applicability_judgement"]] += 1
    L = ["# 15 个任务族覆盖表", "",
         "由 `scripts/coverage_table.py` 从落盘轨迹自动生成；"
         "「有测速」= 存在 `bench_summary.json` 且 `speedup.median` 非空。", "",
         "| 任务 | 样本数 | 组 | 代码级正确性 | 有测速 | 适用性判断 |", "|---|---|---|---|---|---|"]
    for t in TASKS:
        c = cov[t]
        L.append(f"| {t} | {c['samples']} | {','.join(sorted(c['groups'])) or '-'} | {c['correct']} | "
                 f"{c['measured']} | {dict(c['judge']) or '-'} |")
    L += ["", f"覆盖族数：{sum(1 for t in TASKS if cov[t]['samples'] > 0)}/15；"
          f"总样本 {sum(c['samples'] for c in cov.values())}；"
          f"总测速 {sum(c['measured'] for c in cov.values())}。"]
    (ROOT / "tables/task_coverage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("OK: tables/task_coverage.md")


if __name__ == "__main__":
    main()
