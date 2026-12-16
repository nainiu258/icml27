#!/usr/bin/env python3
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
