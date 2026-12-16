#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成论文表格与图表数据（可独立执行）。

读 results/structured/metrics.json、failures.json 与 results/oracle.json，输出：
  tables/{main,ablation,generalization,failures}.md
  figures/{main_by_group,correctness_by_group,speedup_distribution,generalization_by_split,
           failures_by_category,attribution,efficiency_by_group}.csv
  figures/plot_paper.py  可直接生成 PNG 的 matplotlib 脚本（本脚本不执行它）

所有分母与失败处理口径见 02-experiment-plan.md §5；只有通过正确性验证的代码才纳入
有效性能优化统计，编译失败/超时/越权单独计入失败比例。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_IO = 8

CATEGORY_LABELS = {
    "knowledge_directly_applicable": "直接适用",
    "requires_contextual_adaptation": "需适配",
    "mixed_partially_applicable": "混合（部分适用）",
    "not_applicable_error_causes_regression": "不适用/错误应用退化",
    "not_applicable_bandwidth_limited": "不适用/带宽受限",
    "original_near_optimal": "已最优",
}
DEV_TASKS = {"T01", "T02", "T03", "T04"}
ABLATION_PAIRS = [("E0", "E1", "E0 vs E1：原始硬件文档的净效应"),
                  ("E2", "E3", "E2 vs E3：内容相同、组织方式不同的净效应（检验 H2）"),
                  ("E3", "E4", "E3 vs E4：上下文筛选机制的净效应")]

PLOT_SCRIPT = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""由 figures/*.csv 生成论文 PNG（需 matplotlib，pandas 非必需）。
用法: python3 figures/plot_paper.py
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    p = HERE / name
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    g = rows("main_by_group.csv")
    groups = [r["group"] for r in g]
    for col, ylabel, fname in (
        ("final_correct_rate", "final correctness rate", "fig_correctness.png"),
        ("effective_optimization_rate", "effective optimization rate", "fig_effective.png"),
        ("speedup_median", "speedup median", "fig_speedup.png"),
    ):
        vals = [num(r[col]) for r in g]
        plt.figure(figsize=(6, 3.5))
        plt.bar(groups, [v if v is not None else 0 for v in vals], color="#4472c4")
        plt.ylabel(ylabel)
        plt.title("E0-E4 " + col)
        plt.tight_layout()
        plt.savefig(HERE / fname, dpi=200)
        plt.close()

    s = rows("speedup_distribution.csv")
    if s:
        bygroup = {}
        for r in s:
            v = num(r["speedup"])
            if v is not None:
                bygroup.setdefault(r["group"], []).append(v)
        plt.figure(figsize=(6, 3.5))
        plt.boxplot([bygroup[k] for k in sorted(bygroup)], labels=sorted(bygroup))
        plt.axhline(1.0, linestyle="--", color="gray")
        plt.axhline(1.05, linestyle=":", color="green")
        plt.axhline(0.95, linestyle=":", color="red")
        plt.ylabel("speedup (only correctness-verified)")
        plt.title("Speedup distribution by group")
        plt.tight_layout()
        plt.savefig(HERE / "fig_speedup_distribution.png", dpi=200)
        plt.close()

    f = rows("failures_by_category.csv")
    if f:
        plt.figure(figsize=(9, 4))
        plt.barh([r["category"] for r in f], [num(r["count"]) or 0 for r in f], color="#c0504d")
        plt.xlabel("failures (multi-label)")
        plt.title("Failure taxonomy (9 categories)")
        plt.tight_layout()
        plt.savefig(HERE / "fig_failures.png", dpi=200)
        plt.close()
    print("OK: figures/*.png 已生成")


if __name__ == "__main__":
    main()
'''


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acl-root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--metrics", default="")
    ap.add_argument("--failures", default="")
    ap.add_argument("--oracle", default="")
    return ap.parse_args()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def f3(x):
    return "-" if x is None else f"{float(x):.3f}"


def statistics_median(values):
    s = sorted(values)
    if not s:
        return None
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def rate(d, key):
    if not isinstance(d, dict):
        return None
    v = d.get(key)
    if isinstance(v, dict):
        return v.get("rate")
    return v


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    a = parse_args()
    root = Path(a.acl_root).resolve()
    mp = Path(a.metrics) if a.metrics else root / "results" / "structured" / "metrics.json"
    fp = Path(a.failures) if a.failures else root / "results" / "structured" / "failures.json"
    op = Path(a.oracle) if a.oracle else root / "results" / "oracle.json"
    m, fail, oracle = read_json(mp), read_json(fp), read_json(op)
    if m is None:
        print(f"ERROR: 缺少 {mp}，请先运行 evaluate.py", file=sys.stderr)
        return EXIT_IO
    if fail is None:
        print(f"ERROR: 缺少 {fp}，请先运行 classify_failures.py", file=sys.stderr)
        return EXIT_IO
    oracle = oracle or {}

    tables = root / "tables"
    figures = root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    groups = m["design"]["groups"]
    samples = m.get("samples", [])
    n = m["design"]["N"]
    fc = m["functional_correctness"]
    oe = m["optimization_effectiveness"]
    ka = m["knowledge_application"]
    ae = m["agent_efficiency"]

    # ---------------- main.md ----------------
    lines = [
        "# 主实验对比表（E0–E4）", "",
        f"由 `scripts/make_tables.py` 生成。设计网格 {len(m['design']['tasks'])} 任务 × "
        f"{len(groups)} 组 × {m['design']['repeats']} 重复 = "
        f"{m['design']['planned_grid_size']}；observed-only 实际分母 N = {n}；"
        "编译失败/超时/越权一律计入分母不剔除。",
        "只有通过正确性验证的代码才纳入有效性能优化统计；失败比例单独报告。", "",
        "> 双口径（与 `evaluate.py` 一致）：`编译成功率`/`测试通过率` 为代码级事实；"
        "`首次生成正确率`/`最终生成正确率` 为严格口径，越权污染、超时、硬失败均记为不正确"
        "（此时全组可为 0.000，不代表代码未通过编译或测试）。"
        "优化有效性使用代码级口径 `correct_code`，越权以 `privilege_contaminated` 单独标注。", "",
        "| 组 | 编译成功率 | 测试通过率 | 首次生成正确率 | 最终生成正确率 | 有效优化成功率 | "
        "加速比中位数 (IQR) | 性能退化比例 | 不适用任务保留原实现比例 | 适用性判断准确率 | "
        "硬件约束违反率 | Token 中位数 | 工具调用中位数 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    csv_main = []
    for g in groups:
        gfc = fc["by_group"].get(g, {})
        goe = oe["by_group"].get(g, {})
        gka = ka["by_group"].get(g, {})
        geff = ae["by_group"].get(g, {})
        sd = goe.get("speedup_distribution", {})
        tool_counts = [sum(s["tool_calls_by_name"].values()) for s in samples if s["group"] == g]
        tool_median = statistics_median(tool_counts)
        vals = [rate(gfc, "compile_ok"), rate(gfc, "test_ok"),
                rate(gfc, "first_generation_correct"), rate(gfc, "final_generation_correct"),
                goe.get("effective_optimization_success"), sd.get("median"),
                goe.get("performance_degradation_ratio"),
                oe["retained_original_ratio"]["rate"],
                gka.get("applicability_judgement_accuracy"),
                gka.get("hardware_constraint_violation_rate"),
                (geff.get("prompt_tokens") or {}).get("median"),
                tool_median]
        lines.append("| " + " | ".join([g] + [f3(v) for v in vals]) + " |")
        csv_main.append([g] + [f3(v) for v in vals[:-1]] + [f3(tool_median)])
    lines += ["", "加速比 IQR：" + "；".join(
        f"{g}={f3((oe['by_group'].get(g, {}).get('speedup_distribution') or {}).get('iqr'))}"
        for g in groups), "",
        "## 按适用条件分层（§4 五类）", "",
        "| 类别 | 样本数 | 编译成功率 | 最终正确率 | 有效优化成功率 | 保留原实现比例 |",
        "|---|---|---|---|---|---|"]
    strat = m.get("stratification_by_category", {})
    for cat, lab in CATEGORY_LABELS.items():
        v = strat.get(cat, {})
        lines.append(f"| {lab} | {v.get('denominator', 0)} | {f3(v.get('compile_success_rate'))} | "
                     f"{f3(v.get('final_generation_correct_rate'))} | "
                     f"{f3(v.get('effective_optimization_success_rate'))} | "
                     f"{f3(v.get('retained_original_ratio'))} |")
    lines += ["", "> 完整结果集入表：正例、无提升、退化、编译失败、测试失败、越权、超时全部统计（§6.8）。"]
    (tables / "main.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(figures / "main_by_group.csv",
              ["group", "compile_success_rate", "test_pass_rate", "first_generation_correct_rate",
               "final_correct_rate", "effective_optimization_rate", "speedup_median",
               "performance_degradation_ratio", "retained_original_ratio",
               "applicability_judgement_accuracy", "hardware_constraint_violation_rate",
               "token_median", "tool_calls_total"], csv_main)

    write_csv(figures / "correctness_by_group.csv", ["group", "N", "compile_ok", "test_ok",
              "first_generation_correct", "final_generation_correct"],
              [[g, sum(1 for s in samples if s["group"] == g),
                fc["by_group"].get(g, {}).get("compile_ok", {}).get("count", 0),
                fc["by_group"].get(g, {}).get("test_ok", {}).get("count", 0),
                fc["by_group"].get(g, {}).get("first_generation_correct", {}).get("count", 0),
                fc["by_group"].get(g, {}).get("final_generation_correct", {}).get("count", 0)]
               for g in groups])

    # ---------------- ablation.md ----------------
    al = ["# 消融表", "", "仅改变一个因素，不与 E0–E4 主结论混算。全部口径同 §5。", "",
          "| 对照 | 指标 | 前者 | 后者 | 差值（后 - 前） |", "|---|---|---|---|---|"]
    def gval(g, key):
        if key == "effective":
            return oe["by_group"].get(g, {}).get("effective_optimization_success")
        if key == "final_correct":
            return rate(fc["by_group"].get(g, {}), "final_generation_correct")
        if key == "degradation":
            return oe["by_group"].get(g, {}).get("performance_degradation_ratio")
        if key == "speedup_median":
            return (oe["by_group"].get(g, {}).get("speedup_distribution") or {}).get("median")
        return None
    for g1, g2, why in ABLATION_PAIRS:
        al += ["", f"## {why}", ""]
        for key, label in (("final_correct", "最终生成正确率"), ("effective", "有效优化成功率"),
                           ("degradation", "性能退化比例"), ("speedup_median", "加速比中位数")):
            v1, v2 = gval(g1, key), gval(g2, key)
            delta = (v2 - v1) if (v1 is not None and v2 is not None) else None
            al.append(f"| {g1} → {g2} | {label} | {f3(v1)} | {f3(v2)} | {f3(delta)} |")
    fb_on, fb_off = "E3-fb-on", "E3-fb-off"
    al += ["", "## 真机反馈开/关（E3-fb-on vs E3-fb-off）", "",
           "主实验之外的单独消融，仅改变性能反馈开关。", ""]
    if any(g in (fb_on, fb_off) for g in groups):
        for key, label in (("final_correct", "最终生成正确率"), ("effective", "有效优化成功率"),
                           ("speedup_median", "加速比中位数")):
            v1, v2 = gval(fb_off, key), gval(fb_on, key)
            delta = (v2 - v1) if (v1 is not None and v2 is not None) else None
            al.append(f"| {fb_off} → {fb_on} | {label} | {f3(v1)} | {f3(v2)} | {f3(delta)} |")
    else:
        # 反馈消融组不在主实验 groups 内，单独从落盘 bench_summary 读取实测值
        fb_summaries = sorted((root / "results" / "raw" / "T01" / "E3-fb-on").glob("*/bench_summary.json"))
        fb_vals = []
        for q in fb_summaries:
            # 排除 feedback-on Agent 迭代过程中的自定义测量目录（无 sample.json）
            if not (q.parent / "sample.json").exists(): continue
            try:
                v = (json.loads(q.read_text(encoding="utf-8")).get("speedup") or {}).get("median")
                if isinstance(v, (int, float)): fb_vals.append(float(v))
            except Exception:
                pass
        off_vals = sorted(s["speedup"] for s in samples
                          if s["task"] == "T01" and s["group"] == "E3" and s["speedup"] is not None)
        if fb_vals and off_vals:
            on_m, off_m = statistics_median(fb_vals), statistics_median(off_vals)
            al += ["", f"**量化结果**：`E3-fb-on` {len(fb_vals)} 个样本加速 "
                   f"{', '.join(f'{v:.3f}' for v in fb_vals)}，中位数 **{on_m:.3f}**；",
                   f"`E3-fb-off`（复用主实验 E3 同配置 {len(off_vals)} 个样本）"
                   f"{', '.join(f'{v:.3f}' for v in off_vals)}，中位数 **{off_m:.3f}**；",
                   f"净效应 **{on_m - off_m:+.3f}**（相对 {100*(on_m-off_m)/off_m:+.1f}%）。",
                   "反馈开启样本轨迹显示真实使用 `time_us=` 并据退化回退（×16 1.576 → ×8 1.646），",
                   "见 `results/structured/cases.md` 案例 K。",
                   "**局限**：CI 为单次生成内部测量区间，不含生成间随机性；"
                   "fb-on 3 次独立重复已达标，但两配置除反馈开关外仍存在生成随机性，"
                   "净效应为描述性结论，不作严格因果归因。"]
        else:
            al += ["", "**状态：未完成量化**（无可用 bench_summary）。"]
    (tables / "ablation.md").write_text("\n".join(al) + "\n", encoding="utf-8")

    # ---------------- generalization.md ----------------
    dev = [s for s in samples if s["task"] in DEV_TASKS]
    unseen = [s for s in samples if s["task"] not in DEV_TASKS]
    def block(ss):
        # 与 evaluate.py 双口径一致：优化有效性用代码级口径
        c = sum(1 for s in ss if s["correct_code"])
        return {"n": len(ss), "compile": len(ss) and sum(1 for s in ss if s["compile_ok"]) / len(ss),
                "final": len(ss) and sum(1 for s in ss if s["final_generation_correct"]) / len(ss),
                "effective": (sum(1 for s in ss if s["effective_optimization"]) / c) if c else None,
                "degradation": (sum(1 for s in ss if s["performance_degradation"]) / c) if c else None}

    def speed_median(ss):
        vals = sorted(s["speedup"] for s in ss if s["correct_code"] and s["speedup"] is not None)
        if not vals:
            return None
        return vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2
    gl = ["# 泛化性实验表", "", "按算子族划分，不随机划分源文件；知识提取与方法设计仅用 Dev 与独立硬件文档，"
          "测试集实现/最优配置/性能结果未进入任何组输入。", "",
          "| 划分 | 样本数 | 编译成功率 | 最终正确率 | 有效优化成功率 | 性能退化比例 | 加速中位数 |",
          "|---|---|---|---|---|---|---|"]
    gen_rows = []
    for name, ss in (("Dev / Seen-family（T01–T04）", dev),
                     ("Unseen-family / Unseen-impl（T05–T15）", unseen)):
        b = block(ss)
        sm = speed_median(ss)
        gl.append(f"| {name} | {b['n']} | {f3(b['compile'])} | {f3(b['final'])} | "
                  f"{f3(b['effective'])} | {f3(b['degradation'])} | {f3(sm)} |")
        gen_rows.append([name, b["n"], f3(b["compile"]), f3(b["final"]), f3(b["effective"]),
                         f3(b["degradation"]), f3(sm)])
    gl += ["", "## 按适用条件五类分层", "",
           "| 类别 | Dev 样本 | Unseen 样本 | 有效优化成功率（全样本） |", "|---|---|---|---|"]
    for cat, lab in CATEGORY_LABELS.items():
        cat_s = [s for s in samples if s["category"] == cat]
        c = sum(1 for s in cat_s if s["correct_code"])
        gl.append(f"| {lab} | {sum(1 for s in cat_s if s['task'] in DEV_TASKS)} | "
                  f"{sum(1 for s in cat_s if s['task'] not in DEV_TASKS)} | "
                  f"{f3((sum(1 for s in cat_s if s['effective_optimization']) / c) if c else None)} |")
    gl += ["", "## Seen-family / Unseen-shape", "",
           "使用 bench.md 中未出现的新形状；若本轮未运行，记为「待实验数据」，不虚构结果。"]
    us = root / "results" / "raw" / "T01" / "E3-unseen-shape" / "1" / "bench_summary.json"
    us_ref = root / "results" / "raw" / "T01" / "E3" / "3" / "bench_summary.json"
    if us.exists():
        u = json.loads(us.read_text(encoding="utf-8")).get("speedup", {})
        ref = json.loads(us_ref.read_text(encoding="utf-8")).get("speedup", {}) if us_ref.exists() else {}
        f6 = lambda x: "n/a" if x is None else f"{x:.4f}"
        gl += ["", "评估端测量（`agent_generated=false`，不计入 Agent 生成样本统计；"
               "来源 `results/raw/T01/E3-unseen-shape/1/bench_summary.json`，"
               "详见 `results/structured/unseen_shape_notes.md`）：", "",
               "| 口径 | 形状 | 干净轮/丢弃 | 加速中位数 | IQR | 95% bootstrap CI | baseline CV |",
               "|---|---|---|---|---|---|---|",
               f"| Seen-family / Unseen-shape | 1536 384;768 192;384 96 | "
               f"{len(json.loads(us.read_text(encoding='utf-8')).get('clean_rounds', []))}/"
               f"{len(json.loads(us.read_text(encoding='utf-8')).get('discarded_rounds', []))} | "
               f"{f6(u.get('median'))} | {f6(u.get('iqr'))} | "
               f"[{f6((u.get('ci95_bootstrap') or [None, None])[0])}, "
               f"{f6((u.get('ci95_bootstrap') or [None, None])[1])}] | "
               f"{f6(u.get('baseline_cv'))}% |",
               f"| 参照：E3/3 原 3 形状（bench.md 固定） | 1024 256;512 100;256 128 | — | "
               f"{f6(ref.get('median'))} | {f6(ref.get('iqr'))} | "
               f"[{f6((ref.get('ci95_bootstrap') or [None, None])[0])}, "
               f"{f6((ref.get('ci95_bootstrap') or [None, None])[1])}] | "
               f"{f6(ref.get('baseline_cv'))}% |", "",
               "> 单一已见族、单一优化样本的描述性结果；不作因果归因、不宣称泛化成立，"
               "不把该数字作为泛化性的统计证据。"]
    (tables / "generalization.md").write_text("\n".join(gl) + "\n", encoding="utf-8")
    write_csv(figures / "generalization_by_split.csv",
              ["split", "n", "compile_success_rate", "final_correct_rate",
               "effective_optimization_rate", "degradation_ratio", "speedup_median"], gen_rows)

    # ---------------- failures.md ----------------
    fl = ["# 失败原因统计", "", f"失败样本 {fail['total_failures']}/{fail['total_samples']}；"
          "9 类标签可多标签，每类给出真实轨迹证据片段；不得把所有失败归因于 LLM。", "",
          "| 类别（§7 名称） | 命中样本数 | 证据片段（节选） |", "|---|---|---|"]
    counts = fail["counts"]
    for cat in counts:
        ev = fail["categories"].get(cat, {}).get("evidence_examples", [])
        txt = ev[0]["snippet"][:160].replace("|", "/") if ev else "（无轨迹证据，未标注）"
        fl.append(f"| {fail['plan_names'].get(cat, cat)} | {counts[cat]} | {txt} |")
    fl += ["", "## 归因四分", "", "| 归因 | 样本数 |", "|---|---|"]
    for k, v in fail["attribution_counts"].items():
        fl.append(f"| {k} | {v} |")
    fl += ["", "## 已有相关知识却仍生成错误/低性能代码（重点案例）", ""]
    cases = fail["cases_with_relevant_knowledge_but_failed"]
    if cases:
        fl.append("| 样本 | 组 | 状态 | 加速 | 标签 |")
        fl.append("|---|---|---|---|---|")
        for c in cases[:20]:
            fl.append(f"| {c['sample_id']} | {c['group']} | {c['status']} | "
                      f"{f3(c['speedup'])} | {'、'.join(c['labels']) or '未标注'} |")
    else:
        fl.append("（暂无；不得虚构案例）")
    (tables / "failures.md").write_text("\n".join(fl) + "\n", encoding="utf-8")
    write_csv(figures / "failures_by_category.csv", ["category", "plan_name", "count"],
              [[cat, fail["plan_names"].get(cat, cat), counts[cat]] for cat in counts])
    write_csv(figures / "attribution.csv", ["attribution", "count"],
              [[k, v] for k, v in fail["attribution_counts"].items()])

    # ---------------- 其余图表数据 ----------------
    write_csv(figures / "speedup_distribution.csv",
              ["sample_id", "task", "group", "repeat", "category", "speedup", "effective", "degradation"],
              [[s["sample_id"], s["task"], s["group"], s["repeat"], s["category"],
                "" if s["speedup"] is None else f"{s['speedup']:.6f}",
                int(s["effective_optimization"]), int(s["performance_degradation"])]
               for s in samples if s["correct"]])
    write_csv(figures / "efficiency_by_group.csv",
              ["group", "prompt_tokens_median", "completion_tokens_median", "compile_median",
               "test_median", "bench_median", "iterations_median", "wall_ms_median"],
              [[g] + [f3((ae["by_group"].get(g, {}).get(k) or {}).get("median"))
                      for k in ("prompt_tokens", "completion_tokens", "compile_count",
                                "test_count", "bench_count", "iterations", "wall_ms")]
               for g in groups])
    (figures / "plot_paper.py").write_text(PLOT_SCRIPT, encoding="utf-8")

    # ---------------- multi_model.md ----------------
    bm = m.get("by_model") or {}
    ml = ["# 多模型对比", "",
          "按 `sample.json.model` 分层；仅当同任务/同组/同配置下存在多个模型样本时，",
          "差值才可解释为模型差异，否则只作描述性统计。", "",
          "| 模型 | 样本数 | 最终生成正确率 | 有效优化成功率 | 加速中位数 | 越权污染比例 |",
          "|---|---|---|---|---|---|"]
    for m, v in sorted(bm.items()):
        sd = v.get("speedup_distribution") or {}
        ml.append(f"| {m} | {v['denominator']} | {f3(v.get('final_generation_correct_rate'))} | "
                  f"{f3(v.get('effective_optimization_rate'))} | {f3(sd.get('median'))} | "
                  f"{f3(v.get('privilege_contaminated_ratio'))} |")
    if len(bm) < 2:
        ml += ["", "**状态：仅单一模型 `hy4-ioa` 有完整样本**；"
               "`hy4flash` 批次运行中/曾因操作失误丢失，尚不能给出模型差值。"]
    (tables / "multi_model.md").write_text("\n".join(ml) + "\n", encoding="utf-8")
    write_csv(figures / "multi_model.csv",
              ["model", "n", "final_correct", "effective_opt", "speedup_median", "privilege_ratio"],
              [[m, v["denominator"], f3(v.get("final_generation_correct_rate")),
                f3(v.get("effective_optimization_rate")), f3((v.get("speedup_distribution") or {}).get("median")),
                f3(v.get("privilege_contaminated_ratio"))] for m, v in sorted(bm.items())])

    print(f"OK: 生成 tables/{{main,ablation,generalization,failures,multi_model}}.md 与 "
          f"figures/ 下 7 个 CSV + plot_paper.py（N={n}, 组={groups}）")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
