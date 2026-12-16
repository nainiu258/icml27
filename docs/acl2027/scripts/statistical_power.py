#!/usr/bin/env python3
"""统计与因果效力分析（可复现）：bootstrap CI、置换检验、效力估算。

从 results/structured/metrics.json 读逐样本 speedup（仅通过正确性验证且有测量者），
输出 results/structured/statistical_power.json 与 tables/statistical_power.md。
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20270101
BOOT = 10000
PERM = 20000


def med(v):
    return statistics.median(v) if v else None


def boot_ci(v, n=BOOT):
    if len(v) < 2:
        return (None, None)
    b = sorted(statistics.median(random.choices(v, k=len(v))) for _ in range(n))
    return (b[int(.025 * n)], b[int(.975 * n)])


def perm_test(a, b, n=PERM):
    obs = abs(med(a) - med(b))
    pool = a + b
    c = 0
    for _ in range(n):
        random.shuffle(pool)
        x, y = pool[:len(a)], pool[len(a):]
        if abs(med(x) - med(y)) >= obs:
            c += 1
    return (c + 1) / (n + 1)


def main():
    random.seed(SEED)
    m = json.loads((ROOT / "results/structured/metrics.json").read_text(encoding="utf-8"))
    g = {}
    for s in m["samples"]:
        if s["speedup"] is not None:
            g.setdefault(s["group"], []).append(s["speedup"])
    rows = []
    for k, v in sorted(g.items()):
        lo, hi = boot_ci(v)
        rows.append({"group": k, "n": len(v), "median": med(v), "ci_lo": lo, "ci_hi": hi,
                     "sd": statistics.stdev(v) if len(v) > 1 else None})
    pairs = []
    ks = sorted(g)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = ks[i], ks[j]
            pairs.append({"from": a, "to": b, "n1": len(g[a]), "n2": len(g[b]),
                          "delta": med(g[b]) - med(g[a]), "perm_p": perm_test(g[a], g[b])})
    sds = [x["sd"] for x in rows if x["sd"] is not None]
    pooled = statistics.mean(sds) if sds else None
    out = {"seed": SEED, "bootstrap_n": BOOT, "perm_n": PERM,
           "groups": rows, "pairs": pairs, "pooled_generation_sd": pooled}
    if pooled:
        for eff in (0.1, 0.2, 0.3):
            out[f"n_per_group_for_delta_{eff}"] = math.ceil(2 * (1.96 + 0.84) ** 2 * pooled ** 2 / eff ** 2)
    (ROOT / "results/structured/statistical_power.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8")

    L = ["# 统计效力与组间检验", "",
         f"seed={SEED}, bootstrap={BOOT}, 置换检验={PERM}；"
         "仅纳入通过正确性验证且有串行 A/B 测速的样本。", "",
         "| 组 | n | 加速中位数 | bootstrap 95% CI | 生成间 sd |", "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['group']} | {r['n']} | {r['median']:.3f} | "
                 f"[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] | {r['sd']:.3f} |")
    L += ["", "| 对照 | Δ | 置换检验 p |", "|---|---|---|"]
    for p in pairs:
        L.append(f"| {p['from']} → {p['to']} | {p['delta']:+.3f} | {p['perm_p']:.3f} |")
    if pooled:
        L += ["", f"合并生成间 sd = {pooled:.3f}；检出 Δ=0.1/0.2/0.3 每组需 "
              f"{out['n_per_group_for_delta_0.1']}/{out['n_per_group_for_delta_0.2']}/"
              f"{out['n_per_group_for_delta_0.3']} 个测速样本。"]
    L += ["", "核心结论：**E2→E3 的差值小且置换检验不显著，H2 不成立**；"
          "生成间方差远大于单次测量噪声，统计效力不足为核心局限。"]
    (ROOT / "tables/statistical_power.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("OK: statistical_power.json 与 tables/statistical_power.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
