#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate publication-ready SVG figures for the ACL-2027 supplement.

Pure Python standard library only (no matplotlib/numpy needed).
Every plotted number is read from the existing tables/CSV/JSON/MD deliverables;
see results/structured/figures_notes.md for sources, captions and caveats.

Usage:  python3 figures/make_paper_figures.py
"""
import csv
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLES = ROOT / "tables"
STRUCT = ROOT / "results" / "structured"

# Colour-blind friendly palette
BLUE = "#2F6FB3"
ORANGE = "#E07B39"
GREEN = "#3B7F5B"
RED = "#C0504D"
GRAY = "#8A8A8A"
DARK = "#222222"
MUTED = "#555555"
GRID = "#E4E7EB"
LIGHT = "#F5F7FA"
FONT = "'DejaVu Sans','Noto Sans CJK SC','Helvetica Neue',Arial,sans-serif"
META = []  # figure metadata, used to generate paper_figures.md and figures_notes.md


def esc(s):
    return html.escape(str(s), quote=False)


class Canvas:
    def __init__(self, w, h, title, subtitle=""):
        self.w, self.h = w, h
        self.o = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="{FONT}">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        ]
        self.text(30, 34, title, 19, weight="bold")
        if subtitle:
            self.text(30, 56, subtitle, 12, fill=MUTED)

    def text(self, x, y, s, size=12, fill=DARK, anchor="start", weight="normal",
             rotate=None):
        r = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
        self.o.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{r}>{esc(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}"{d}/>'
        )

    def rect(self, x, y, w, h, fill, stroke="none", width=1, opacity=1):
        self.o.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{width}" '
            f'fill-opacity="{opacity}"/>'
        )

    def circle(self, cx, cy, r, fill, stroke="none", width=1):
        self.o.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}"/>'
        )

    def diamond(self, cx, cy, r, fill):
        self.o.append(
            f'<path d="M {cx:.1f} {cy-r:.1f} L {cx+r:.1f} {cy:.1f} '
            f'L {cx:.1f} {cy+r:.1f} L {cx-r:.1f} {cy:.1f} Z" fill="{fill}"/>'
        )

    def legend(self, x, y, items, size=11, step=None):
        """items: list of (label, color); horizontal legend."""
        cx = x
        step = step or 175
        for label, color in items:
            self.rect(cx, y - 9, 13, 11, color)
            self.text(cx + 18, y, label, size, fill=MUTED)
            cx += step

    def caption(self, lines):
        top = self.h - 76
        self.line(30, top - 14, self.w - 30, top - 14, GRID, 1)
        for i, s in enumerate(lines):
            self.text(30, top + i * 15, s, 10.5, fill=MUTED)

    def save(self, name):
        self.o.append("</svg>")
        p = HERE / name
        p.write_text("\n".join(self.o) + "\n", encoding="utf-8")
        print("wrote", p.name)


class Chart:
    """Linear mapping from data space into a plot rectangle."""

    def __init__(self, c, x0, y0, x1, y1, vmin, vmax):
        self.c, self.x0, self.y0, self.x1, self.y1 = c, x0, y0, x1, y1
        self.vmin, self.vmax = vmin, vmax

    def sy(self, v):
        return self.y1 - (v - self.vmin) / (vmax_fix(self.vmax - self.vmin)) * (self.y1 - self.y0)

    def sx(self, v, vmin, vmax):
        return self.x0 + (v - vmin) / (vmax_fix(vmax - vmin)) * (self.x1 - self.x0)

    def hgrid(self, ticks, fmt, label=None, axis_end=None):
        c = self.c
        right = axis_end or self.x1
        for t in ticks:
            y = self.sy(t)
            c.line(self.x0, y, right, y, GRID, 1)
            c.text(self.x0 - 9, y + 4, fmt(t), 11, fill=MUTED, anchor="end")
        c.line(self.x0, self.y0, self.x0, self.y1, "#333333", 1.2)
        c.line(self.x0, self.y1, right, self.y1, "#333333", 1.2)
        if label:
            cx, cy = self.x0 - 58, (self.y0 + self.y1) / 2
            c.text(cx, cy, label, 12, fill=MUTED, anchor="middle", rotate=-90)


def vmax_fix(v):
    return v or 1.0


def read_csv(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(name, header, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", name)


def num(s):
    return float(s)


# --------------------------------------------------------------------------
# Data loading (all values verified against the source deliverables)
# --------------------------------------------------------------------------
def load_data():
    """Read every plotted number from the existing deliverables; cross-check mirrored sources."""
    d = {}
    sp = json.loads((STRUCT / "statistical_power.json").read_text(encoding="utf-8"))
    d["sp"] = sp

    # tables/main.md (primary) cross-checked against figures/main_by_group.csv
    main_md = (TABLES / "main.md").read_text(encoding="utf-8")
    cols = ["compile_success_rate", "test_pass_rate", "first_generation_correct_rate",
            "final_correct_rate", "effective_optimization_rate", "speedup_median",
            "performance_degradation_ratio", "retained_original_ratio",
            "applicability_judgement_accuracy", "hardware_constraint_violation_rate",
            "token_median", "tool_calls_total"]
    rows = []
    for line in main_md.splitlines():
        m = re.match(r"\| (E\d) \| (.+) \|", line)
        if m:
            cells = [x.strip() for x in m.group(2).split("|")]
            if len(cells) == len(cols) and all(re.fullmatch(r"-?[0-9.]+", x) for x in cells):
                rows.append(dict(zip(["group"] + cols, [m.group(1)] + cells)))
    assert len(rows) == 5, "tables/main.md: expected 5 group rows"
    csv_rows = {r["group"]: r for r in read_csv("main_by_group.csv")}
    for r in rows:
        assert r["group"] in csv_rows
        for k in ("compile_success_rate", "test_pass_rate", "effective_optimization_rate",
                  "performance_degradation_ratio", "speedup_median"):
            assert abs(num(r[k]) - num(csv_rows[r["group"]][k])) < 1e-9
    d["main"] = rows
    m = re.search(r"分母 N = (\d+)", main_md)
    d["N"] = int(m.group(1)) if m else None
    m = re.search(r"加速比 IQR：(.+)", main_md)
    assert m, "main.md IQR line missing"
    d["iqr"] = dict(re.findall(r"(E\d)=([0-9.]+)", m.group(1)))
    assert len(d["iqr"]) == 5
    d["group_N"] = {r["group"]: r["N"] for r in read_csv("correctness_by_group.csv")}
    d["design"] = json.loads((STRUCT / "metrics.json").read_text(encoding="utf-8"))["design"]

    # tables/ablation.md: feedback on/off per-sample values
    abl = (TABLES / "ablation.md").read_text(encoding="utf-8")
    m = re.search(r"`E3-fb-on` 3 个样本加速 ([^；]+)，中位数 \*\*([0-9.]+)\*\*", abl)
    assert m, "ablation fb-on line missing"
    d["fb_on"] = [num(x) for x in re.findall(r"[0-9]+\.[0-9]+", m.group(1))]
    d["fb_on_med"] = num(m.group(2))
    m = re.search(r"`E3-fb-off`（[^）]*）\s*([0-9., ]+)，中位数 \*\*([0-9.]+)\*\*", abl)
    assert m, "ablation fb-off line missing"
    d["fb_off"] = [num(x) for x in re.findall(r"[0-9]+\.[0-9]+", m.group(1))]
    d["fb_off_med"] = num(m.group(2))
    m = re.search(r"净效应 \*\*\+([0-9.]+)\*\*（相对 \+([0-9.]+)%）", abl)
    assert m, "ablation net effect missing"
    d["fb_delta"], d["fb_rel"] = num(m.group(1)), num(m.group(2))
    assert len(d["fb_on"]) == 3 and len(d["fb_off"]) == 5
    assert round(d["fb_on_med"] - d["fb_off_med"], 3) == d["fb_delta"]

    # privilege_analysis.md is authoritative for the v2/v3 contamination cohort
    # (as specified in the Sec. 11 deliverables); the JSON is read defensively for notes only.
    pmd = (STRUCT / "privilege_analysis.md").read_text(encoding="utf-8")
    prows = re.findall(
        r"\| config_(v[23])（[^|]+） \| (\d+) \| \*\*(\d+) \(([0-9.]+)%\)\*\* \| (\d+) \| (\d+) \|", pmd)
    assert len(prows) == 2, "privilege_analysis.md result table missing"
    cnt = {}
    for cfg, n, content, pct, path_only, none in prows:
        n, content, path_only, none = int(n), int(content), int(path_only), int(none)
        assert n == content + path_only + none
        assert abs(100.0 * content / n - num(pct)) < 0.1
        cnt[cfg] = {"n": n, "content": content, "path_only": path_only,
                    "none": none, "any": content + path_only}
    d["priv"] = cnt
    m = re.search(r"config_v3 的 (\d+) 个样本为 \*\*(\d+)/(\d+) \(([0-9.]+)%\)\*\*", pmd)
    assert m and int(m.group(3)) == cnt["v3"]["n"]
    m2 = re.search(r"框架内容访问口径\*\* v3 为 \*\*(\d+)/(\d+)", pmd) or \
         re.search(r"框架内容访问口径\*\*为 (\d+)/(\d+)", pmd)
    m3 = re.search(r"为 (\d+)/(\d+)（含 Glob 列文件名）", pmd)
    assert m2 and int(m2.group(1)) == cnt["v3"]["content"]
    assert m3 and int(m3.group(1)) == cnt["v3"]["any"]
    m4 = re.search(r"答案泄漏口径\*\*：v2 (\d+)/(\d+)，v3 \*\*(\d+)/(\d+)\*\*", pmd)
    d["priv_leak"] = {"content": cnt["v3"]["content"], "any": cnt["v3"]["any"],
                      "leak": int(m.group(2)), "n": cnt["v3"]["n"],
                      "v2_leak": int(m4.group(1)) if m4 else None,
                      "v2_n": int(m4.group(2)) if m4 else None}
    priv = json.loads((STRUCT / "privilege_dual_metric.json").read_text(encoding="utf-8"))
    jc = {}
    for cfg in ("v2", "v3"):
        jr = [v for v in priv.values() if v.get("config") == cfg]
        def flag(v, *names):
            return any(bool(v.get(k)) for k in names)
        jc[cfg] = {"n": len(jr),
                   "content": sum(1 for v in jr if flag(v, "content", "content_access")),
                   "path_only": sum(1 for v in jr if flag(v, "path", "path_enum")
                                    and not flag(v, "content", "content_access"))}
    d["priv_json"] = jc

    # tables/task_coverage.md
    cov_md = (TABLES / "task_coverage.md").read_text(encoding="utf-8")
    cov = []
    for line in cov_md.splitlines():
        m = re.match(r"\| (T\d+) \| (\d+) \| ([^|]+) \| (\d+) \| (\d+) \|", line)
        if m:
            cov.append((m.group(1), int(m.group(2)), int(m.group(4)), int(m.group(5))))
    m = re.search(r"覆盖族数：(\d+)/(\d+)；总样本 (\d+)；总测速 (\d+)。", cov_md)
    assert m and len(cov) == int(m.group(1)) == int(m.group(2)) == 15
    assert int(m.group(3)) == sum(r[1] for r in cov)
    assert int(m.group(4)) == sum(r[3] for r in cov)
    d["cov"] = cov
    d["cov_total"] = (int(m.group(3)), int(m.group(4)))

    # tables/generalization.md (primary) cross-checked against figures/generalization_by_split.csv
    gen_md = (TABLES / "generalization.md").read_text(encoding="utf-8")
    gkeys = ["compile_success_rate", "final_correct_rate", "effective_optimization_rate",
             "degradation_ratio", "speedup_median"]
    gen = []
    for line in gen_md.splitlines():
        m = re.match(r"\| ([^|]+) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|", line)
        if m and ("Dev" in m.group(1) or "Unseen" in m.group(1)):
            gen.append(dict(zip(["split", "n"] + gkeys, [m.group(1).strip(), m.group(2)] + list(m.groups()[2:]))))
    assert len(gen) == 2
    for a, b in zip(gen, read_csv("generalization_by_split.csv")):
        assert a["n"] == b["n"]
        for k in gkeys:
            assert abs(num(a[k]) - num(b[k])) < 1e-9
    d["gen"] = gen

    # tables/statistical_power.md cross-check
    spmd = (TABLES / "statistical_power.md").read_text(encoding="utf-8")
    d["power"] = [
        (0.1, sp["n_per_group_for_delta_0.1"]),
        (0.2, sp["n_per_group_for_delta_0.2"]),
        (0.3, sp["n_per_group_for_delta_0.3"]),
    ]
    assert f"每组需 {d['power'][0][1]}/{d['power'][1][1]}/{d['power'][2][1]} 个测速样本" in spmd
    d["p_e2e3"] = next(p for p in sp["pairs"] if p["from"] == "E2" and p["to"] == "E3")
    return d


# --------------------------------------------------------------------------
# Figure 1: group speedup median + bootstrap 95% CI
# --------------------------------------------------------------------------
def fig1(d):
    c = Canvas(1000, 640, "Figure 1. Speedup median with bootstrap 95% CI by group (E0-E4)",
               "seed=20270101, bootstrap=10000; only correctness-verified samples with serial A/B timing")
    ch = Chart(c, 100, 110, 950, 480, 0.0, 1.6)
    ch.hgrid([0, 0.4, 0.8, 1.2, 1.6], lambda t: f"{t:.1f}", "speedup (x)")
    for t, col, lab in ((1.0, GRAY, "1.00x = no change"), (1.05, GREEN, "1.05x = effective optimization (Sec. 5)")):
        y = ch.sy(t)
        c.line(ch.x0, y, ch.x1, y, col, 1.2, "5,4")
        c.text(ch.x1 - 4, y - 6, lab, 10.5, fill=col, anchor="end")
    groups = d["sp"]["groups"]
    bw = 105
    step = (ch.x1 - ch.x0) / len(groups)
    for i, g in enumerate(groups):
        cx = ch.x0 + step * (i + 0.5)
        med, lo, hi = g["median"], g["ci_lo"], g["ci_hi"]
        c.rect(cx - bw / 2, ch.sy(med), bw, ch.y1 - ch.sy(med), BLUE)
        c.line(cx, ch.sy(lo), cx, ch.sy(hi), DARK, 1.8)
        c.line(cx - 11, ch.sy(lo), cx + 11, ch.sy(lo), DARK, 1.8)
        c.line(cx - 11, ch.sy(hi), cx + 11, ch.sy(hi), DARK, 1.8)
        c.circle(cx, ch.sy(med), 4, "#ffffff", DARK, 1.6)
        c.text(cx, ch.sy(hi) - 8, f"{med:.3f}", 11, anchor="middle", weight="bold")
        c.text(cx, ch.sy(hi) - 22, f"[{lo:.3f}, {hi:.3f}]", 9.5, fill=MUTED, anchor="middle")
        c.text(cx, ch.y1 + 20, g["group"], 13, anchor="middle", weight="bold")
        c.text(cx, ch.y1 + 37, f"n={g['n']}", 11, fill=MUTED, anchor="middle")
    c.text(525, 545, "Whiskers = bootstrap 95% CI reported in tables/statistical_power.md; bars = median.",
           11, fill=MUTED, anchor="middle")
    cap = [
        "Source: results/structured/statistical_power.json (groups: median / ci_lo / ci_hi / n); figures/main_by_group.csv; tables/main.md (IQR).",
        f"Caveat: n={min(g['n'] for g in groups)}-{max(g['n'] for g in groups)} timed samples per group; this bootstrap CI does not include",
        "generation-to-generation randomness (LIMITATIONS.md Sec. 5b/7); CI width is not a between-group significance test (Sec. 10).",
    ]
    c.caption(cap)
    META.append(dict(file="fig1_speedup_ci.svg", title="Speedup median with bootstrap 95% CI by group (E0-E4)",
                     source="results/structured/statistical_power.json; tables/statistical_power.md; tables/main.md; figures/main_by_group.csv",
                     section="§3 核心对照实验 / §5 评价指标 / §6 真机噪声控制协议",
                     caption=cap,
                     caveats=[
                         "口径：仅纳入通过正确性验证且有串行 A/B 测速的样本；bootstrap 95% CI（seed=20270101, bootstrap=10000）为报告值，未重新抽样。",
                         "阈值线 1.05× 取自 02-experiment-plan.md §5「有效优化成功率」定义；1.00× 为无变化基线。",
                         f"局限：CI 不含生成间随机性，各组 n 仅 {min(g['n'] for g in groups)}–{max(g['n'] for g in groups)}；组间差异须以 tables/statistical_power.md 的置换检验为准（见 Figure 6）。",
                         "IQR 数据同表列出于 fig1_speedup_ci_data.csv，不画入图中以免与 bootstrap CI 混淆。",
                     ],
                     csvs=["fig1_speedup_ci_data.csv"]))
    c.save("fig1_speedup_ci.svg")
    write_csv("fig1_speedup_ci_data.csv", ["group", "n", "median", "ci_lo", "ci_hi", "iqr_main_md"],
              [[g["group"], g["n"], f"{g['median']:.3f}", f"{g['ci_lo']:.3f}",
                f"{g['ci_hi']:.3f}", d["iqr"][g["group"]]] for g in groups])


# --------------------------------------------------------------------------
# Figure 2: main rates by group
# --------------------------------------------------------------------------
def fig2(d):
    c = Canvas(1000, 640, "Figure 2. Main-experiment rates by group (E0-E4)",
               "denominator N = tasks x groups x repeats; compile failure / timeout / privilege count as failures")
    ch = Chart(c, 100, 110, 950, 470, 0.0, 1.0)
    ch.hgrid([0, 0.2, 0.4, 0.6, 0.8, 1.0], lambda t: f"{t:.1f}", "rate")
    metrics = [
        ("compile_success_rate", "compile success", BLUE),
        ("test_pass_rate", "test pass", GREEN),
        ("effective_optimization_rate", "effective optimization", ORANGE),
        ("performance_degradation_ratio", "performance degradation", RED),
    ]
    c.legend(120, 90, [(lab, col) for _, lab, col in metrics], step=205)
    rows = d["main"]
    step = (ch.x1 - ch.x0) / len(rows)
    bw = step / (len(metrics) + 1.6)
    for i, r in enumerate(rows):
        base = ch.x0 + step * i + (step - bw * len(metrics)) / 2
        for j, (key, _, col) in enumerate(metrics):
            v = num(r[key])
            c.rect(base + j * bw, ch.sy(v), bw * 0.86, ch.y1 - ch.sy(v), col)
            c.text(base + j * bw + bw * 0.43, ch.sy(v) - 5, f"{v:.3f}", 9,
                   fill=MUTED, anchor="middle")
        c.text(ch.x0 + step * (i + 0.5), ch.y1 + 20, r["group"], 13, anchor="middle", weight="bold")
    fc = rows[0]["final_correct_rate"]
    assert all(r["final_correct_rate"] == fc for r in rows)
    c.text(525, 525, f"All five groups have final_correct_rate = {fc} (strict metric, privilege/timeout = failure).",
           11, fill=RED, anchor="middle")
    c.text(525, 545, "Effective optimization / degradation use the correctness-verified subset only (Sec. 5).",
           11, fill=MUTED, anchor="middle")
    gn = ", ".join(f"{r['group']}={d['group_N'][r['group']]}" for r in rows)
    cap = [
        "Source: tables/main.md (generated from results/structured/metrics.json by scripts/make_tables.py); mirrored in figures/main_by_group.csv.",
        f"Caveat: group sizes are unequal ({gn}); rate denominators differ between functional correctness (N={d['N']})",
        f"and optimization effectiveness (correctness-verified subset). Not a full {d['design']['planned_grid_size']}-cell grid (Sec. 5b/10).",
    ]
    c.caption(cap)
    META.append(dict(file="fig2_main_rates.svg", title="Main-experiment rates by group (E0-E4)",
                     source="tables/main.md; figures/main_by_group.csv; results/structured/metrics.json",
                     section="§3 核心对照实验 / §5 评价指标（分母与失败处理）",
                     caption=cap,
                     caveats=[
                         "口径：编译成功率/测试通过率的分母为 N（编译失败、超时、越权计入分母不剔除）；有效优化成功率/性能退化比例的分母为通过正确性验证的子集（§5）。",
                         "严格口径下五组最终生成正确率均为 0.000，图中以红字标注；不得与代码级正确性（correct_code）混用。",
                         "局限：各组样本数不等；正确性/适用性指标含人工复核（LIMITATIONS.md §5c），论文引用须注明复核过程。",
                         "本图为主实验描述性对比，不含消融/泛化/多模型样本，避免混算。",
                     ],
                     csvs=["fig2_main_rates_data.csv"]))
    c.save("fig2_main_rates.svg")
    write_csv("fig2_main_rates_data.csv", ["group"] + [k for k, _, _ in metrics],
              [[r["group"]] + [r[k] for k, _, _ in metrics] for r in rows])


# --------------------------------------------------------------------------
# Figure 3: feedback ablation per-sample points
# --------------------------------------------------------------------------
def fig3(d):
    c = Canvas(1000, 640, "Figure 3. Real-machine performance feedback ablation (E3-fb-on vs E3-fb-off)",
               "per-sample serial A/B speedup; only the feedback switch differs (single ablation, not mixed with E0-E4)")
    ch = Chart(c, 130, 110, 780, 470, 0.9, 1.7)
    ch.hgrid([0.9, 1.1, 1.3, 1.5, 1.7], lambda t: f"{t:.1f}", "speedup (x)")
    for t, col, lab in ((1.0, GRAY, "1.00x"), (1.05, GREEN, "1.05x effective threshold")):
        y = ch.sy(t)
        c.line(ch.x0, y, ch.x1, y, col, 1.2, "5,4")
        c.text(ch.x1 - 4, y - 6, lab, 10.5, fill=col, anchor="end")
    xs = [270, 620]
    names = [f"fb-on (n={len(d['fb_on'])})",
             f"fb-off (n={len(d['fb_off'])}, reused E3 main runs)"]
    vals = [d["fb_on"], d["fb_off"]]
    meds = [d["fb_on_med"], d["fb_off_med"]]
    offsets = [-52, -26, 0, 26, 52]
    for i in range(2):
        c.line(xs[i] - 95, ch.y1, xs[i] - 95, ch.y0, LIGHT, 30)
        c.text(xs[i], ch.y1 + 22, names[i], 12, anchor="middle", weight="bold")
        for j, v in enumerate(vals[i]):
            px = xs[i] + offsets[j]
            py = ch.sy(v)
            c.circle(px, py, 7, BLUE if i == 0 else ORANGE, "#ffffff", 1.2)
            c.text(px + 12, py - 8, f"{v:.3f}", 10.5, fill=MUTED, anchor="middle")
        my = ch.sy(meds[i])
        c.line(xs[i] - 80, my, xs[i] + 80, my, DARK, 2.2)
        c.diamond(xs[i], my, 7, DARK)
        c.text(xs[i] + 90, my - 4, f"median {meds[i]:.3f}", 11, weight="bold")
    y_on, y_off = ch.sy(meds[0]), ch.sy(meds[1])
    c.line(840, y_on, 840, y_off, RED, 1.6)
    c.line(832, y_on, 848, y_on, RED, 1.6)
    c.line(832, y_off, 848, y_off, RED, 1.6)
    c.text(856, (y_on + y_off) / 2 - 4, f"+{d['fb_delta']:.3f} (+{d['fb_rel']:.1f}%)", 12,
           fill=RED, weight="bold")
    c.text(856, (y_on + y_off) / 2 + 13, "descriptive net effect", 10, fill=MUTED)
    c.legend(150, 90, [("fb-on sample", BLUE), ("fb-off sample", ORANGE), ("median", DARK)], step=170)
    on_s = "/".join(f"{v:.3f}" for v in d["fb_on"])
    off_s = "/".join(f"{v:.3f}" for v in d["fb_off"])
    cap = [
        f"Source: tables/ablation.md ('E3-fb-on vs E3-fb-off'): fb-on {on_s}; fb-off {off_s};",
        f"medians {d['fb_on_med']:.3f}/{d['fb_off_med']:.3f}, net +{d['fb_delta']:.3f} (+{d['fb_rel']:.1f}%).",
        "Caveat: descriptive only - generation randomness beyond the feedback switch remains; fb-off reuses main-experiment",
        "E3 runs; CI is internal to a single generation. No strict causal attribution (tables/ablation.md, LIMITATIONS.md).",
    ]
    c.caption(cap)
    META.append(dict(file="fig3_feedback_ablation.svg",
                     title="Real-machine performance feedback ablation (E3-fb-on vs E3-fb-off)",
                     source="tables/ablation.md (真机反馈开/关); FEEDBACK_ABLATION_DESIGN.md; results/structured/cases.md 案例 K",
                     section="§3 核心对照实验（单独消融）/ §9 独立重复要求",
                     caption=cap,
                     caveats=[
                         "口径：主实验之外仅改变性能反馈开关的单独消融，不与 E0–E4 主结论混算；每个点为一次独立生成的串行 A/B 加速中位数。",
                         f"fb-off 复用主实验 E3 同配置 {len(d['fb_off'])} 个样本；fb-on 为 {len(d['fb_on'])} 次独立重复。",
                         "局限：两配置除反馈开关外仍存在生成随机性；CI 为单次生成内部测量区间，不含生成间随机性；净效应为描述性结论，不作严格因果归因。",
                         "反馈开启样本轨迹证据（time_us= 与退化回退）见 results/structured/cases.md 案例 K，图中不再复述。",
                     ],
                     csvs=["fig3_feedback_ablation_data.csv"]))
    c.save("fig3_feedback_ablation.svg")
    rows = [["fb-on", f"{v:.3f}", f"{d['fb_on_med']:.3f}"] for v in d["fb_on"]]
    rows += [["fb-off", f"{v:.3f}", f"{d['fb_off_med']:.3f}"] for v in d["fb_off"]]
    write_csv("fig3_feedback_ablation_data.csv", ["condition", "speedup", "median"], rows)


# --------------------------------------------------------------------------
# Figure 4: privilege contamination, three definitions
# --------------------------------------------------------------------------
def fig4(d):
    c = Canvas(1060, 700, "Figure 4. Privilege contamination: config_v2 vs config_v3 under three definitions",
               "sample counts from results/raw/*/*/*/sample.json privilege_evidence, classified in privilege_dual_metric.json")
    # left panel: stacked counts
    c.text(60, 92, "(a) Classification of every sample", 13, weight="bold")
    vmax = max(30, max(d["priv"][k]["n"] for k in ("v2", "v3")) + 4)
    ch = Chart(c, 90, 130, 480, 470, 0, vmax)
    ch.hgrid([0, 10, 20, 30][:1 + vmax // 10], lambda t: f"{int(t)}", "samples")
    segs = [("content access", "content", RED), ("path enumeration only", "path_only", ORANGE),
            ("no privilege evidence", "none", GREEN)]
    for i, cfg in enumerate(("v2", "v3")):
        cx = 90 + 390 * (i + 0.5) / 2
        bw = 100
        acc = 0
        for _, key, col in segs:
            v = d["priv"][cfg][key]
            if v:
                c.rect(cx - bw / 2, ch.sy(acc + v), bw, ch.sy(acc) - ch.sy(acc + v), col)
                c.text(cx, ch.sy(acc + v / 2) + 4, str(v), 11, fill="#ffffff",
                       anchor="middle", weight="bold")
            acc += v
        c.text(cx, ch.y1 + 20, "config_v2" if cfg == "v2" else "config_v3", 12,
               anchor="middle", weight="bold")
        c.text(cx, ch.y1 + 37, f"n={d['priv'][cfg]['n']}", 11, fill=MUTED, anchor="middle")
        pct = 100.0 * d["priv"][cfg]["content"] / d["priv"][cfg]["n"]
        c.text(cx, ch.sy(d["priv"][cfg]["n"]) - 10, f"content access {pct:.1f}%", 11,
               fill=RED, anchor="middle", weight="bold")
    c.legend(100, 555, [(lab, col) for lab, _, col in segs], step=175)
    # right panel: three alternative definitions on the config_v3 cohort
    p, n3 = d["priv"]["v3"], d["priv_leak"]["n"]
    c.text(540, 92, f"(b) Same {n3} config_v3 samples, three nested definitions", 13, weight="bold")
    c.text(540, 112, "rate of samples flagged (%)", 11, fill=MUTED)
    x0, x1 = 700, 1010
    items = [
        ("Content access / 内容访问越权 (strict)", p["content"], RED,
         "reads/executes framework scripts or answer content"),
        ("Any privilege incl. path enumeration (loose)", p["any"], ORANGE,
         f"adds Glob-only filename listing; {p['path_only']}/{n3} path-only + {p['content']}/{n3} content"),
        ("Answer leakage / 答案泄漏 (research-substantive)", d["priv_leak"]["leak"], GREEN,
         "obtaining oracle configs, speedups or knowledge answers"),
    ]
    for i, (lab, k, col, desc) in enumerate(items):
        y = 155 + i * 125
        c.text(540, y, lab, 11.5, weight="bold")
        c.text(540, y + 17, desc, 9.8, fill=MUTED)
        c.rect(x0, y + 28, x1 - x0, 16, LIGHT)
        c.rect(x0, y + 28, (x1 - x0) * k / n3, 16, col)
        c.text(x0, y + 60, f"{k}/{n3} = {100.0*k/n3:.1f}%", 12, fill=col, weight="bold")
    c.line(515, 120, 515, 500, GRID, 1)
    c.text(540, 575, "Evidence-based reclassification: '--help' and 'ls scripts/' are path enumeration / keyword noise,",
           10.5, fill=MUTED)
    c.text(540, 590, "not content access; the script has no help branch and printed no answer or speedup.", 10.5, fill=MUTED)
    p2, lk = d["priv"]["v2"], d["priv_leak"]
    leak_v2 = f", v2 {lk['v2_leak']}/{lk['v2_n']}" if lk["v2_leak"] is not None else ""
    cap = [
        "Source: results/structured/privilege_analysis.md (result table + 'third metric: answer leakage'); privilege_dual_metric.json.",
        f"v2 {p2['content']}/{p2['n']} ({100.0*p2['content']/p2['n']:.1f}%) vs v3 {p['content']}/{n3} ({100.0*p['content']/n3:.1f}%) content access.",
        "Definition note: 'content access' (strict) counts reading/executing framework scripts or answer content per the",
        f"classification rules; 'answer leakage' asks whether oracle configs / speedups / knowledge answers were obtained "
        f"({lk['leak']}/{n3}{leak_v2}).",
        f"The loose {p['any']}/{n3} metric additionally counts Glob filename enumeration. Report all three; do not hide enumeration.",
    ]
    c.caption(cap)
    META.append(dict(file="fig4_privilege_dual.svg",
                     title="Privilege contamination: config_v2 vs config_v3 under three definitions",
                     source="results/structured/privilege_analysis.md; results/structured/privilege_dual_metric.json; EXPERIMENT_CONFIG.md",
                     section="§10 实验局限 / §6 噪声控制与隔离 / §11 交付（双口径报告纪律）",
                     caption=cap,
                     caveats=[
                         "三个口径的严格区分（图内亦标注）：「内容访问越权」= Bash/Read/Grep/Edit 命中访问 docs/ 文档或 oracle，即读取/执行框架脚本或答案内容；",
                         "「仅路径枚举」= Glob 或 Bash(ls/find/echo/pwd) 只列文件名不读内容；「答案泄漏」= 是否获得测试集最优配置/性能结果/知识答案（研究实质要求）。",
                         f"config_v3 按三口径分别为：内容访问 {p['content']}/{n3}（{100.0*p['content']/n3:.1f}%）、含路径枚举的宽松口径 {p['any']}/{n3}、答案泄漏 {d['priv_leak']['leak']}/{n3}；"
                         f"config_v2 内容访问 {p2['content']}/{p2['n']}（{100.0*p2['content']/p2['n']:.1f}%）"
                         + (f"、答案泄漏 {lk['v2_leak']}/{lk['v2_n']}" if lk["v2_leak"] is not None else "") + "。",
                         "分类修正说明（privilege_analysis.md）：初版把 `bash -c 'ls .../scripts/'` 与 `bash .../eval_t01_code.sh --help` 误归内容访问；"
                         f"逐条复核 {n3} 个 v3 样本的全部 privilege_evidence 后按证据性质归入仅路径枚举/关键词噪声（--help 被当作位置参数 REPEAT，未输出答案/加速数字），原始证据全部保留。",
                         "不得用宽松口径掩盖路径枚举，也不得用最严口径单独下结论；三个口径须并列报告（privilege_analysis.md）。",
                         "框架限制（config_v3 历史结论，保留不改）：bwrap sandbox.filesystem.denyRead 只约束 Bash 子进程，内置 Glob 仍能列文件名；彻底 deny Glob/Grep 会连带禁用 Bash。",
                         "更新（config_v4）：glob_zero_finding.md 证明上述为配置缺口而非框架限制，C9 选择性 PreToolUse hook 已实施；真实样本 E0/17 零证据、E3/18 hook 阻断 3 次但 detect_privilege 仍记 14 条证据（内容读取均被阻断、未阻断内容读取 0）。fig4 的 v3 5/10 路径枚举是旧配置历史对照，按 v2/v3/v4 分层报告三口径，不得宣称全样本严格零路径枚举。",
                         f"数据快照说明：本图采用 privilege_analysis.md 的 v2/v3 历史队列快照（v2 {p2['n']} / v3 {n3} 样本，已完成分类修正）。"
                         f"随样本持续落盘，privilege_dual_metric.json 的当前分层为 "
                         f"v2 {d['priv_json']['v2']['n']} / v3 {d['priv_json']['v3']['n']}（另有 v4/v5 分层），"
                         "分母不同，属口径快照漂移而非绘图错误；论文引用 caption 时须指明所用快照，并按 results/structured/privilege_dual_metric.md "
                         "并列报告 v2/v3/v4/v5/v6 各层三口径，不得混用分母。",
                     ],
                     csvs=["fig4_privilege_dual_data.csv", "fig4_privilege_three_metrics.csv"]))
    c.save("fig4_privilege_dual.svg")
    rows = []
    for cfg in ("v2", "v3"):
        q = d["priv"][cfg]
        rows.append([cfg, q["n"], q["content"], q["path_only"], q["none"], q["any"]])
    write_csv("fig4_privilege_dual_data.csv",
              ["config", "n", "content_access", "path_enum_only", "no_privilege", "any_privilege"], rows)
    write_csv("fig4_privilege_three_metrics.csv", ["definition", "flagged", "n", "rate_pct"],
              [["content_access", p["content"], n3, round(100.0 * p["content"] / n3, 1)],
               ["any_privilege_incl_path_enum", p["any"], n3, round(100.0 * p["any"] / n3, 1)],
               ["answer_leakage", d["priv_leak"]["leak"], n3, round(100.0 * d["priv_leak"]["leak"] / n3, 1)]])


# --------------------------------------------------------------------------
# Figure 5: 15-family coverage + generalization split
# --------------------------------------------------------------------------
def fig5(d):
    c = Canvas(1060, 730, "Figure 5. Task-family coverage and seen/unseen generalization",
               "15 ncnn operator families; split by family, not by random source files")
    # (a) coverage
    c.text(60, 92, "(a) Samples per task family (15/15 covered)", 13, weight="bold")
    cov = d["cov"]
    cvmax = max(30, max(r[1] for r in cov) + 5)
    ch = Chart(c, 90, 130, 520, 430, 0, cvmax)
    ch.hgrid([t for t in range(0, int(cvmax) + 1, 10)], lambda t: f"{int(t)}", "samples")
    cov = d["cov"]
    step = (ch.x1 - ch.x0) / len(cov)
    bw = step * 0.62
    for i, (task, n, _, bench) in enumerate(cov):
        cx = ch.x0 + step * (i + 0.5)
        c.rect(cx - bw / 2, ch.sy(n), bw, ch.y1 - ch.sy(n), BLUE)
        if n > 2:
            c.text(cx, ch.sy(n) - 6, str(n), 9.5, anchor="middle", fill=MUTED)
        if bench:
            c.rect(cx - bw / 2, ch.sy(bench), bw, ch.y1 - ch.sy(bench), ORANGE, opacity=0.85)
        c.text(cx, ch.y1 + 16, task.replace("T", ""), 9.5, anchor="middle", fill=MUTED)
    c.text(ch.x0 + 215, ch.y1 + 36, "task family (T01-T15)", 11, fill=MUTED, anchor="middle")
    c.legend(100, 495, [("samples", BLUE), ("with serial A/B timing", ORANGE)], step=200)
    top = cov[0]
    c.text(90, 525, f"Total {d['cov_total'][0]} samples, {d['cov_total'][1]} with timing; "
           f"{top[0]} alone has {top[1]} samples and {top[3]} timings.", 10.5, fill=MUTED)
    # (b) generalization: rates
    c.text(580, 92, "(b) Seen vs unseen families", 13, weight="bold")
    ch2 = Chart(c, 620, 130, 1010, 320, 0, 1.0)
    ch2.hgrid([0, 0.25, 0.5, 0.75, 1.0], lambda t: f"{t:.2f}", "rate")
    keys = [("compile_success_rate", "compile success", BLUE),
            ("effective_optimization_rate", "effective optimization", GREEN),
            ("degradation_ratio", "degradation", RED)]
    c.legend(625, 105, [(lab, col) for _, lab, col in keys], size=10, step=130)
    gen = d["gen"]
    gstep = (ch2.x1 - ch2.x0) / 2
    bw2 = gstep / 4.6
    for i, r in enumerate(gen):
        base = ch2.x0 + gstep * i + (gstep - bw2 * len(keys)) / 2
        for j, (k, _, col) in enumerate(keys):
            v = num(r[k])
            c.rect(base + j * bw2, ch2.sy(v), bw2 * 0.82, ch2.y1 - ch2.sy(v), col)
            c.text(base + j * bw2 + bw2 * 0.41, ch2.sy(v) - 5, f"{v:.3f}", 9, fill=MUTED, anchor="middle")
        c.text(ch2.x0 + gstep * (i + 0.5), ch2.y1 + 18,
               "Dev / Seen" if i == 0 else "Unseen-family", 11, anchor="middle", weight="bold")
        c.text(ch2.x0 + gstep * (i + 0.5), ch2.y1 + 33, f"n={r['n']}", 10, fill=MUTED, anchor="middle")
    # speedup median mini panel
    c.text(580, 395, "Speedup median (1.00x = no change)", 11.5, weight="bold")
    svmax = max(1.5, max(num(r["speedup_median"]) for r in gen) + 0.15)
    ch3 = Chart(c, 620, 425, 1010, 520, 1.0, svmax)
    for t in (1.0, 1.0 + (svmax - 1.0) / 2, svmax):
        c.line(ch3.x0, ch3.sy(t), ch3.x1, ch3.sy(t), GRID, 1)
        c.text(ch3.x0 - 8, ch3.sy(t) + 4, f"{t:.2f}", 10, fill=MUTED, anchor="end")
    for i, r in enumerate(gen):
        v = num(r["speedup_median"])
        y = 440 + i * 42
        c.rect(ch3.x0, y, (ch3.x1 - ch3.x0) * (v - 1.0) / (svmax - 1.0), 20, BLUE if i == 0 else ORANGE)
        c.text(ch3.x0 + 8, y + 15, f"{v:.3f}x", 11, fill="#ffffff", weight="bold")
    g0, g1 = gen
    c.text(580, 555, f"Unseen-family row has {g1['n']} samples; seen/unseen-shape experiment not run.", 10.5, fill=MUTED)
    cap = [
        f"Source: tables/task_coverage.md (15 families, {d['cov_total'][0]} samples, {d['cov_total'][1]} timings);",
        "tables/generalization.md and figures/generalization_by_split.csv "
        f"(Dev n={g0['n']}, Unseen n={g1['n']}; compile {g0['compile_success_rate']}/{g1['compile_success_rate']}, "
        f"effective {g0['effective_optimization_rate']}/{g1['effective_optimization_rate']},",
        f"degradation {g0['degradation_ratio']}/{g1['degradation_ratio']}, speedup median {g0['speedup_median']}/{g1['speedup_median']}).",
        f"Caveat: coverage is highly unbalanced ({top[0]}={top[1]}/{d['cov_total'][0]}); unseen-family conclusions are limited by {g1['n']} samples and",
        f"T05 3600s timeouts (LIMITATIONS.md Sec. 8); final_correct_rate is {g0['final_correct_rate']} in both splits.",
    ]
    c.caption(cap)
    META.append(dict(file="fig5_coverage_generalization.svg",
                     title="Task-family coverage and seen/unseen generalization",
                     source="tables/task_coverage.md; tables/generalization.md; figures/generalization_by_split.csv",
                     section="§1 统一任务集（15 族）/ §4 泛化性实验 / §10 实验局限",
                     caption=cap,
                     caveats=[
                         "口径：覆盖表由 scripts/coverage_table.py 从落盘轨迹生成；「有测速」= 存在 bench_summary.json 且 speedup.median 非空；泛化按算子族划分，不随机划分源文件。",
                         "右图的编译成功率/有效优化成功率/退化比例与加速中位数使用各自 §5 口径的分母，不混算；加速中位数以 1.00× 为基线单独绘制。",
                         "局限：样本高度集中于 T01，其余族多为 1 个样本；unseen-family 行样本有限，T05 两次墙钟超时（LIMITATIONS.md §8）；Seen-family / Unseen-shape 未运行，记为「待实验数据」，不虚构结果。",
                         "口径差异：覆盖表的「有测速」（存在 bench_summary.json 且 speedup.median 非空）与统计效力所用的串行 A/B 测速样本（各组 n 之和）不是同一分母，图 5 采用覆盖表口径。",
                         "知识提取与方法设计仅用 Dev 与独立硬件文档，测试集实现/最优配置/性能结果未进入任何组输入（tables/generalization.md）。",
                     ],
                     csvs=["fig5_coverage_data.csv", "fig5_generalization_data.csv"]))
    c.save("fig5_coverage_generalization.svg")
    write_csv("fig5_coverage_data.csv", ["task", "samples", "code_level_correct", "with_timing"],
              [[t, n, ok, b] for t, n, ok, b in cov])
    write_csv("fig5_generalization_data.csv",
              ["split", "n", "compile_success_rate", "effective_optimization_rate", "degradation_ratio", "speedup_median"],
              [[r["split"], r["n"], r["compile_success_rate"], r["effective_optimization_rate"],
                r["degradation_ratio"], r["speedup_median"]] for r in gen])


# --------------------------------------------------------------------------
# Figure 6: statistical power curve
# --------------------------------------------------------------------------
def fig6(d):
    c = Canvas(1000, 680, "Figure 6. Sample size required per group to detect a speedup difference Delta",
               f"pooled between-generation sd = {d['sp']['pooled_generation_sd']:.3f}; three Delta points reported by the power analysis only")
    ch = Chart(c, 110, 110, 900, 470, 0, 20)
    ch.hgrid([0, 5, 10, 15, 20], lambda t: f"{int(t)}", "timed samples per group")
    xs = [0.08, 0.32]
    # current available per-group measured sample sizes (2-6)
    nvals = [g["n"] for g in d["sp"]["groups"]]
    ylo, yhi = ch.sy(max(nvals)), ch.sy(min(nvals))
    c.rect(ch.x0, ylo, ch.x1 - ch.x0, yhi - ylo, LIGHT)
    c.text(ch.x1 - 6, ylo - 7, f"current n per group = {min(nvals)}-{max(nvals)}", 10.5,
           fill=MUTED, anchor="end")
    pts = [(ch.sx(dd, xs[0], xs[1]), ch.sy(n), dd, n) for dd, n in d["power"]]
    for a, b in zip(pts, pts[1:]):
        c.line(a[0], a[1], b[0], b[1], BLUE, 2)
    for px, py, dd, n in pts:
        c.circle(px, py, 6, BLUE, "#ffffff", 1.5)
        c.text(px, py - 14, f"n={n}", 11.5, anchor="middle", weight="bold")
        c.text(px, ch.y1 + 20, f"Delta={dd:.1f}", 11.5, anchor="middle")
    for dd in (0.1, 0.2, 0.3):
        px = ch.sx(dd, xs[0], xs[1])
        c.line(px, ch.y1, px, ch.y1 + 6, "#333333", 1.2)
    c.text(505, 525, "detectable difference Delta (speedup)", 12, fill=MUTED, anchor="middle")
    c.text(505, 548, f"seed={d['sp']['seed']}, bootstrap={d['sp']['bootstrap_n']}, permutations={d['sp']['perm_n']}; "
           f"pooled generation sd={d['sp']['pooled_generation_sd']:.3f}", 10.5, fill=MUTED, anchor="middle")
    p = d["p_e2e3"]
    c.text(505, 568, f"Observed E2->E3 Delta={p['delta']:+.3f}, permutation p={p['perm_p']:.3f} "
           f"(not significant; H2 unsupported)", 10.5, fill=RED, anchor="middle")
    n1, n2, n3 = [n for _, n in d["power"]]
    cap = [
        f"Source: results/structured/statistical_power.json (n_per_group_for_delta_0.1={n1}, 0.2={n2}, 0.3={n3};",
        f"pooled_generation_sd={d['sp']['pooled_generation_sd']:.3f}; pairs E2->E3); tables/statistical_power.md.",
        "Caveat: only the three reported Delta points are plotted, no interpolation/extrapolation. Detecting Delta=0.1",
        f"needs {n1} timed samples per group while {min(nvals)}-{max(nvals)} are available; between-generation variance dominates",
        "measurement noise, so results must not be stated as a causal gain from knowledge organization (LIMITATIONS.md Sec. 7).",
    ]
    c.caption(cap)
    META.append(dict(file="fig6_statistical_power.svg",
                     title="Sample size required per group to detect a speedup difference Delta",
                     source="results/structured/statistical_power.json; tables/statistical_power.md",
                     section="§6 真机噪声控制协议 / §9 独立重复 / §10 实验局限（统计与因果效力）",
                     caption=cap,
                     caveats=[
                         f"口径：seed={d['sp']['seed']}, bootstrap={d['sp']['bootstrap_n']}, 置换检验={d['sp']['perm_n']}；合并生成间 sd={d['sp']['pooled_generation_sd']:.3f}；仅纳入通过正确性验证且有串行 A/B 测速的样本。",
                         f"效力结果原样取自 statistical_power.json：检出 Δ=0.1/0.2/0.3 每组需 {n1}/{n2}/{n3} 个测速样本；阴影带为当前各组实际 n={min(nvals)}-{max(nvals)}。",
                         f"局限：只画三个已报告点，连线为折线示意、不做插值或外推；置换检验共 {len(d['sp']['pairs'])} 组两两比较，"
                         f"最小 p={min(q['perm_p'] for q in d['sp']['pairs']):.3f} 在多重比较下不作显著性宣称；不得把本轮结果表述为知识组织方式的因果收益。",
                         f"核心结论：E2→E3 Δ={p['delta']:+.3f}、置换 p={p['perm_p']:.3f} 不显著，H2 不成立；瓶颈是独立生成次数而非测量轮次（LIMITATIONS.md §7）。",
                     ],
                     csvs=["fig6_statistical_power_data.csv"]))
    c.save("fig6_statistical_power.svg")
    write_csv("fig6_statistical_power_data.csv", ["delta", "n_per_group", "pooled_sd", "seed", "bootstrap_n", "perm_n"],
              [[f"{dd:.1f}", n, f"{d['sp']['pooled_generation_sd']:.3f}", d["sp"]["seed"],
                d["sp"]["bootstrap_n"], d["sp"]["perm_n"]] for dd, n in d["power"]])


def write_docs(d):
    """Generate paper_figures.md (list) and results/structured/figures_notes.md (captions + method)."""
    import datetime
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    files = ", ".join(f"`{m['file']}`" for m in META)
    all_csvs = [c for m in META for c in m["csvs"]]

    L = [
        "# 论文图表清单（§11 交付要求：可直接用于论文的图表）",
        "",
        f"共 {len(META)} 张矢量图（SVG，可直接嵌入 LaTeX/Word），由 `figures/make_paper_figures.py` 从既有表格/结构化结果自动生成；",
        "每个数值均可在同目录的 `fig*_data.csv` 中逐项核对。完整 caption、口径与局限见 `results/structured/figures_notes.md`。",
        "",
        "| 文件名 | 标题 | 数据来源 | 对应论文小节 | Caption |",
        "|---|---|---|---|---|",
    ]
    for m in META:
        cap = " ".join(m["caption"]).replace("|", "/")
        L.append(f"| `{m['file']}` | {m['title']} | {m['source'].replace('|', '/')} | "
                 f"{m['section']} | {cap} |")
    L += [
        "",
        "## 配套数据与复现",
        "",
        f"- 绘图脚本：`figures/make_paper_figures.py`（纯标准库，无需 matplotlib/numpy）；图内 caption 已随数据源动态生成。",
        f"- 逐图数值 CSV：{', '.join(f'`{c}`' for c in all_csvs)}。",
        "- 复现命令（在 `docs/acl2027` 下）：`python3 figures/make_paper_figures.py`；",
        "  同时刷新本清单、6 张 SVG、配套 CSV 与 `results/structured/figures_notes.md`。",
        "- 原有 `figures/plot_paper.py` 检查结果见 `results/structured/figures_notes.md` §1（默认环境缺 matplotlib）。",
        "",
        f"生成时间：{now}（数据源快照；若上游表格重新生成，重跑上述命令即可刷新）。",
    ]
    (HERE / "paper_figures.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote paper_figures.md")

    p2, p3 = d["priv"]["v2"], d["priv"]["v3"]
    j2, j3 = d["priv_json"]["v2"], d["priv_json"]["v3"]
    ns = sum(g["n"] for g in d["sp"]["groups"])
    ns_note = "，与 DELIVERY_STATUS.md 的「16 个串行 A/B 测速」一致" if ns == 16 else "，与 DELIVERY_STATUS.md 的叙述需核对"
    N = [
        "# 论文图表生成说明与 Figure Captions",
        "",
        f"生成时间：{now}；共 {len(META)} 张图：{files}。",
        "",
        "## 1. 绘图方式与环境（matplotlib 版本 / 所用绘图方式）",
        "",
        "- 默认环境 `python3` = Python 3.10.12，`import matplotlib` 失败：`ModuleNotFoundError: No module named 'matplotlib'`，",
        "  `numpy` 亦不可用；直接运行 `python3 figures/plot_paper.py` 会在 `import matplotlib` 处报错。",
        "- 检查到临时依赖目录 `/tmp/opencode/ablation-plot-deps` 含 **matplotlib 3.10.9 + numpy 2.2.6**；",
        "  在临时副本目录以 `PYTHONPATH=/tmp/opencode/ablation-plot-deps python3 plot_paper.py` 可跑通并生成 4 张 PNG，",
        "  但中文标签会触发 `Glyph ... missing from font(s) DejaVu Sans` 警告（字体缺字），且该依赖位于 `/tmp`、不可复现。",
        "- 因此正式交付图**改用纯 Python 标准库生成 SVG 矢量图**（`xml`/`csv`/`json`/`re`/`html` 等，无第三方依赖、无字体缺字风险），",
        "  标签统一用 ASCII 英文，必要的中文口径名以 UTF-8 文本并列标注；矢量图可直接用于论文排版。",
        "- 生成脚本：`figures/make_paper_figures.py`；每张图内嵌 caption（Source / Caveat 行），与本文 §4 的 caption 完全一致。",
        "",
        "## 2. 数据读取路径（全部数值来自既有 json/md/csv，无编造）",
        "",
        "| 图 | 读取路径 | 取用字段 |",
        "|---|---|---|",
        "| 1 | `results/structured/statistical_power.json`, `tables/statistical_power.md`, `tables/main.md`, `figures/main_by_group.csv` | groups.n/median/ci_lo/ci_hi；加速比 IQR |",
        "| 2 | `tables/main.md`（由 `scripts/make_tables.py` 从 `results/structured/metrics.json` 生成），`figures/main_by_group.csv`, `figures/correctness_by_group.csv`, `results/structured/metrics.json` | 5 组四项率、各组 N、design.planned_grid_size |",
        "| 3 | `tables/ablation.md`（真机反馈开/关） | fb-on/fb-off 逐样本加速、中位数、净效应 |",
        f"| 4 | `results/structured/privilege_analysis.md`（结果表 + 第三口径），`results/structured/privilege_dual_metric.json`（仅核对，不用于绘图） | v2/v3 样本数、内容访问/仅路径枚举/无越权、v3 内容访问 {p3['content']}/{p3['n']}、答案泄漏 {d['priv_leak']['leak']}/{d['priv_leak']['n']} |",
        "| 5 | `tables/task_coverage.md`, `tables/generalization.md`, `figures/generalization_by_split.csv` | 15 族样本/测速数；两划分的率与加速中位数 |",
        "| 6 | `results/structured/statistical_power.json`, `tables/statistical_power.md` | n_per_group_for_delta_0.1/0.2/0.3、pooled_generation_sd、pairs E2→E3 |",
        "",
        "交叉校验由脚本 `load_data()` 中的断言完成：main.md 与 main_by_group.csv 一致；generalization.md 与 generalization_by_split.csv 一致；",
        "task_coverage.md 的「总样本/总测速」与逐行求和一致；privilege_analysis.md 表内 3 类计数之和 = 样本数且百分比自洽；",
        "statistical_power.json 的三点效力值出现在 statistical_power.md 的叙述中；ablation.md 的中位数差 = 净效应。",
        "",
        "## 3. 复现命令",
        "",
        "```bash",
        "cd /data/workspace/chenpengfei/ncnn/docs/acl2027",
        "python3 figures/make_paper_figures.py        # 6 SVG + 配套 CSV + paper_figures.md + figures_notes.md",
        "python3 -m py_compile figures/make_paper_figures.py   # 语法检查",
        "# 可选：验证原脚本在有 matplotlib 的环境下是否可运行（仅检查，不作为交付图）",
        "# PYTHONPATH=/tmp/opencode/ablation-plot-deps python3 figures/plot_paper.py",
        "```",
        "",
        "刷新上游数据后重跑第一条命令即可同步所有图与 caption；脚本不修改任何上游表格/JSON，不跑真机、不 commit。",
        "",
        "## 4. Figure captions（数据来源、口径与局限）",
    ]
    for i, m in enumerate(META, 1):
        N += ["", f"### Figure {i}. {m['title']}", "",
              f"- 文件：`figures/{m['file']}`；对应论文小节：{m['section']}。",
              f"- 数据来源：{m['source']}。",
              f"- 配套数值 CSV：{', '.join(f'`figures/{c}`' for c in m['csvs'])}。",
              "", "**Caption（与图内一致）**", ""]
        N += ["> " + line for line in m["caption"]]
        N += ["", "**口径与局限**", ""]
        N += ["- " + line for line in m["caveats"]]
    N += [
        "",
        "## 5. 数据源一致性与快照说明",
        "",
        f"- 越权双口径按 `privilege_analysis.md` 的 v2/v3 队列为准（v2 {p2['content']}/{p2['n']}, v3 {p3['content']}/{p3['n']} 内容访问越权）；",
        f"  `privilege_dual_metric.json`（字段 config/content/path）当前为 v2 {j2['content']}/{j2['n']}, v3 {j3['content']}/{j3['n']}："
        "分母因后续样本落盘而不同，属快照漂移，两者并列保留、不互相覆盖，"
        "v4/v5 分层的三口径见 `results/structured/privilege_dual_metric.md`。",
        "  §11 任务指派所依据的早期双口径快照已被替换：当前文件已完成基于证据的分类修正（--help 与 ls 归入路径枚举/关键词噪声），",
        "  故 Figure 4 只使用当前文件数值，避免编造或引用过期口径。",
        "- 叙述性文档 `RESULTS_SUMMARY.md` / `LIMITATIONS.md` 保留了早期初步数值（如 E2→E3 Δ=+0.012、p=0.624、合并 sd≈0.112、Δ=0.1 约需 20 样本），",
        f"  已由 `statistical_power.json` 的最终值取代（Δ={d['p_e2e3']['delta']:+.3f}、p={d['p_e2e3']['perm_p']:.3f}、sd={d['sp']['pooled_generation_sd']:.3f}、需 {d['power'][0][1]} 样本）；",
        "  所有图与 caption 一律以结构化 JSON / 自动生成表格为规范来源，不引用过期叙述数字。",
        f"- 当前交付口径核对：15/15 任务族全覆盖（tables/task_coverage.md）、主实验分母 N={d['N']}（tables/main.md / metrics_summary.md）、",
        f"  config_v3 内容访问 {p3['content']}/{p3['n']}、答案泄漏 {d['priv_leak']['leak']}/{d['priv_leak']['n']}（privilege_analysis.md）、"
        f"串行 A/B 测速样本 {ns} 个（statistical_power.json 各组 n 之和{ns_note}）；",
        f"  覆盖表「总测速 {d['cov_total'][1]}」按「存在 bench_summary.json 且 speedup.median 非空」计数，与前者分母不同，两者并列说明不混用。",
        "- 图中「内容访问越权」与「答案泄漏」口径的区别已在 Figure 4 图内、caption 与 §4 口径说明中三处标注：",
        "  前者是严格的内容读取/执行判据（按 privilege_analysis.md 分类规则，--help/ls 已按证据归路径枚举或关键词噪声），",
        "  后者是研究实质要求（是否获得 oracle 配置/加速数字/知识答案）；另有最宽松的含 Glob 文件名枚举口径，三者并列报告，不得互相替代。",
        "- 所有图均为描述性展示：bootstrap CI、置换检验 p、效力曲线均直接取用已算好的结果，本脚本不重新抽样、不做插值外推、不新增统计推断。",
    ]
    (STRUCT / "figures_notes.md").write_text("\n".join(N) + "\n", encoding="utf-8")
    print("wrote results/structured/figures_notes.md")


def main():
    d = load_data()
    fig1(d)
    fig2(d)
    fig3(d)
    fig4(d)
    fig5(d)
    fig6(d)
    write_docs(d)
    print(f"OK: {len(META)} SVG figures + companion CSVs + 2 docs generated (stdlib only)")


if __name__ == "__main__":
    main()
