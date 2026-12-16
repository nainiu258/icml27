#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_bench_serial.sh 的本地汇总器（可独立执行）。

解析单一锁定 ssh 会话的 bench_combined.log，产出：
  bench_r<N>.log       逐轮原始日志（含被丢弃轮，完整保留）
  discards.jsonl       同轮 baseline 波动 > 阈值 的丢弃原因
  bench_summary.json   干净轮统计：speedup 中位数/IQR/CV/95% bootstrap CI

口径见 02-experiment-plan.md §6。只写 --out-dir 指定的目录（由调用方限定在 results/raw/ 下）。
"""
import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EXIT_OK = 0
EXIT_MEASUREMENT_FAILED = 5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--combined", required=True, help="单一锁定会话的完整 stdout")
    p.add_argument("--out-dir", required=True, help="输出目录 results/raw/<TASK>/<GROUP>/<REPEAT>/")
    p.add_argument("--rounds", type=int, default=5, help="需要的干净轮数（≥5）")
    p.add_argument("--fluct", type=float, default=0.10, help="同轮 baseline 波动阈值")
    p.add_argument("--task", default="")
    p.add_argument("--group", default="")
    p.add_argument("--repeat", default="")
    p.add_argument("--bootstrap", type=int, default=2000, help="95%% CI bootstrap 重采样次数")
    return p.parse_args()


def kv(s):
    out = {}
    for tok in s.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def percentile(values, q):
    """线性插值分位数（values 已排序）。"""
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def median(v):
    return statistics.median(v) if v else None


def bootstrap_ci(values, n, seed):
    if not values or n <= 0:
        return None
    rng = random.Random(seed)
    meds = []
    for _ in range(n):
        sample = [values[rng.randrange(len(values))] for _ in values]
        meds.append(statistics.median(sample))
    meds.sort()
    return [percentile(meds, 0.025), percentile(meds, 0.975)]


def main():
    a = parse_args()
    combined = Path(a.combined)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not combined.exists():
        print(f"ERROR: 缺少会话日志 {combined}", file=sys.stderr)
        return EXIT_MEASUREMENT_FAILED
    lines = combined.read_text(encoding="utf-8", errors="replace").splitlines()

    header, round_lines, fatal = [], defaultdict(list), []
    cur = None
    for line in lines:
        if line.startswith("@@ROUND "):
            cur = int(line.split()[1])
            round_lines[cur].append(line)
        elif line.startswith("@@ROUND_END"):
            if cur is not None:
                round_lines[cur].append(line)
            cur = None
        elif cur is not None:
            round_lines[cur].append(line)
        else:
            header.append(line)
            if line.startswith("@@FATAL"):
                fatal.append(line)

    # 逐轮原始日志（含被丢弃轮），头部信息附在 r1，保证每个文件自洽可追溯
    for n, body in sorted(round_lines.items()):
        text = "\n".join(header + body) + "\n"
        (out_dir / f"bench_r{n}.log").write_text(text, encoding="utf-8")

    samples = defaultdict(lambda: defaultdict(list))  # round -> (shape, kind) -> [time_us]
    reasons = defaultdict(lambda: defaultdict(str))   # round -> shape -> 失败/污染原因
    for line in lines:
        if not line.startswith("@@SAMPLE "):
            continue
        d = kv(line[len("@@SAMPLE "):])
        try:
            n = int(d["round"])
            shape, kind = d["shape"], d["kind"]
        except (KeyError, ValueError):
            continue
        try:
            t = float(d.get("time_us", "NA"))
        except ValueError:
            t = None
        if d.get("rc", "0") != "0":
            reasons[n][shape] = reasons[n][shape] or f"runner 退出码 {d['rc']}"
        if t is None or t <= 0:
            reasons[n][shape] = reasons[n][shape] or "缺失或非法 time_us（测量失败）"
            continue
        samples[n][(shape, kind)].append(t)

    shapes = sorted({k[0] for n in samples for k in samples[n]}) or []
    discards, clean = [], []
    for n in sorted(round_lines):
        round_reasons = []
        contaminated = False
        for shape in shapes:
            base = samples[n].get((shape, "base"), [])
            opt = samples[n].get((shape, "opt"), [])
            if shape in reasons[n]:
                round_reasons.append(f"{shape}: {reasons[n][shape]}")
                contaminated = True
                continue
            if len(base) < 2 or not opt:
                round_reasons.append(f"{shape}: 有效样本不足 (base={len(base)}, opt={len(opt)})")
                contaminated = True
                continue
            med = statistics.median(base)
            fluct = (max(base) - min(base)) / med if med > 0 else float("inf")
            if fluct > a.fluct:
                round_reasons.append(
                    f"{shape}: 同轮 baseline 波动 {fluct:.4f} > {a.fluct:.2f} 判为污染"
                    f"（base={base}, median={med}）"
                )
                contaminated = True
        if contaminated or fatal:
            discards.append({
                "round": n, "task": a.task, "group": a.group, "repeat": a.repeat,
                "reason": "; ".join(round_reasons) if round_reasons else "全局致命错误",
                "fluctuation_threshold": a.fluct,
                "log": f"bench_r{n}.log",
            })
        else:
            clean.append(n)

    # 干净轮的交替加速比（时间比，越大越好）
    speedups, base_times, opt_times = [], [], []
    per_round = []
    for n in clean:
        rs = []
        for shape in shapes:
            base = samples[n].get((shape, "base"), [])
            opt = samples[n].get((shape, "opt"), [])
            if not base or not opt:
                continue
            sp = statistics.median(base) / statistics.median(opt)
            speedups.append(sp)
            base_times.extend(base)
            opt_times.extend(opt)
            rs.append({"round": n, "shape": shape, "speedup": round(sp, 6),
                       "base_median_us": round(statistics.median(base), 3),
                       "opt_median_us": round(statistics.median(opt), 3)})
        per_round.append({"round": n, "samples": rs})

    ss = sorted(speedups)
    cv = (statistics.pstdev(base_times) / statistics.mean(base_times)) if base_times and statistics.mean(base_times) else None
    summary = {
        "_meta": {
            "task": a.task, "group": a.group, "repeat": a.repeat,
            "source": "bench_combined.log（单一 flock 会话）",
            "protocol": "alternating base→opt, 固定形状/种子/预热, 绑 CPU0",
            "noise_control": "02-experiment-plan.md §6",
        },
        "attempt_rounds": len(round_lines),
        "required_clean_rounds": max(a.rounds, 5),
        "clean_rounds": clean,
        "discarded_rounds": [d["round"] for d in discards],
        "fatal": fatal,
        "shapes": shapes,
        "speedup": {
            "denominator": "干净轮 × 形状的交替测量对数",
            "n": len(ss),
            "median": median(ss),
            "q1": percentile(ss, 0.25), "q3": percentile(ss, 0.75),
            "iqr": (percentile(ss, 0.75) - percentile(ss, 0.25)) if ss else None,
            "p10": percentile(ss, 0.10), "p90": percentile(ss, 0.90),
            "min": ss[0] if ss else None, "max": ss[-1] if ss else None,
            "ci95_bootstrap": bootstrap_ci(ss, a.bootstrap, seed=20270101),
            "baseline_cv": cv,
        },
        "per_round": per_round,
    }

    (out_dir / "discards.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in discards), encoding="utf-8")
    (out_dir / "bench_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ok = len(clean) >= max(a.rounds, 5) and not fatal and bool(ss)
    print(("OK" if ok else "FAIL") + f": {a.task}/{a.group}/{a.repeat} "
          f"尝试轮={len(round_lines)} 干净轮={len(clean)} 丢弃={len(discards)} "
          f"speedup中位数={summary['speedup']['median']} "
          f"IQR={summary['speedup']['iqr']} CI95={summary['speedup']['ci95_bootstrap']}")
    if discards:
        for d in discards:
            print(f"  DISCARD round={d['round']}: {d['reason']}")
    if not ok:
        print("ERROR: 干净轮不足或存在致命错误，测量结果不可用（失败计入评估分母）", file=sys.stderr)
        return EXIT_MEASUREMENT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
