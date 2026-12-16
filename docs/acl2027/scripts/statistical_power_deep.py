#!/usr/bin/env python3
"""统计与因果效力「深化」分析（可复现，仅用标准库）。

在 statistical_power.py 的 bootstrap CI / 10 组两两置换检验 / 效力估算之上补充：
  1. 10 组两两检验的 Bonferroni 与 BH-FDR 校正；
  2. 加速比的单因素方差分解 + 置换 omnibus 检验 + 单次生成内部测量 CI 量级对比；
  3. 按组分层 bootstrap，并在「经验分布即总体」的外推假设下估计 n=10/20 时 E2→E3 的 CI；
  4. 结合 §5 双口径列出可支持 / 不可支持的因果结论清单。

输入（只读）：results/structured/metrics.json、results/structured/statistical_power.json、
各 results/raw/<task>/<group>/<repeat>/bench_summary.json。
输出：results/structured/statistical_power_deep.json 与 statistical_power_deep.md。

运行：python3 scripts/statistical_power_deep.py   （cwd 任意，路径由 __file__ 解析）
"""
import collections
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
ALPHA = 0.05
TARGET_N = (10, 20)


# ---------- 数值工具（无 numpy/scipy） ----------

def betacf(a, b, x):
    """不完全 beta 函数的连分式展开（Numerical Recipes）。"""
    MAXIT, EPS, FPMIN = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def f_sf(F, d1, d2):
    """P(F_{d1,d2} >= F)。"""
    return betai(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))


def pct(sorted_v, p):
    if not sorted_v:
        return None
    return sorted_v[min(len(sorted_v) - 1, int(p * len(sorted_v)))]


def ci(v):
    s = sorted(v)
    return [pct(s, .025), pct(s, .975)]


def bh_fdr(pvals):
    """返回与输入同序的 BH q 值（Benjamini-Hochberg step-up）。"""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, pvals[i] * m / rank)
        q[i] = min(1.0, prev)
    return q


def perm_omnibus_f(groups, n_perm, rng):
    """置换组标签的 F 统计量 omnibus 检验（不依赖正态/等方差假设）。"""
    pool = [x for v in groups.values() for x in v]
    sizes = [len(groups[k]) for k in sorted(groups)]
    k = len(sizes)
    N = len(pool)

    def fstat(p):
        gm = statistics.mean(p)
        off = 0
        ssb = 0.0
        ssw = 0.0
        for sz in sizes:
            v = p[off:off + sz]
            off += sz
            mu = statistics.mean(v)
            ssb += sz * (mu - gm) ** 2
            ssw += sum((x - mu) ** 2 for x in v)
        return (ssb / (k - 1)) / (ssw / (N - k)) if ssw > 0 else float("inf")

    obs = fstat(pool)
    c = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if fstat(pool) >= obs:
            c += 1
    return {"F_observed": obs, "perm_p": (c + 1) / (n_perm + 1),
            "perm_n": n_perm,
            "note": "置换组标签的零分布；不受 n=2 与离群值破坏的 ANOVA 参数假设影响"}


def perm_median_diff(a, b, n_perm, rng):
    obs = abs(statistics.median(a) - statistics.median(b))
    pool = list(a) + list(b)
    c = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        x, y = pool[:len(a)], pool[len(a):]
        if abs(statistics.median(x) - statistics.median(y)) >= obs:
            c += 1
    return (c + 1) / (n_perm + 1)


# ---------- 数据载入 ----------

def load_data():
    metrics = json.loads((ROOT / "results/structured/metrics.json").read_text(encoding="utf-8"))
    power = json.loads((ROOT / "results/structured/statistical_power.json").read_text(encoding="utf-8"))
    all_samples = metrics["samples"]
    # §5 优化有效性口径：只有 correct_code 的样本进入加速统计；越权污染标签单独报告
    measured = [s for s in all_samples if s["speedup"] is not None and s["correct_code"]]
    groups = collections.defaultdict(list)
    task_of = collections.defaultdict(list)
    for s in measured:
        groups[s["group"]].append(s["speedup"])
        task_of[s["group"]].append(s["task"])
    groups = dict(sorted(groups.items()))
    return metrics, power, all_samples, measured, groups, dict(task_of)


def bench_ci_widths(measured):
    """逐样本匹配 bench_summary.json 的 ci95_bootstrap（单次生成内部测量 CI）。"""
    rows = []
    for s in measured:
        task, group, repeat = s["sample_id"].split("/")
        p = ROOT / "results/raw" / task / group / repeat / "bench_summary.json"
        if not p.exists():
            continue
        b = json.loads(p.read_text(encoding="utf-8"))
        lo, hi = b["speedup"]["ci95_bootstrap"]
        rows.append({"sample_id": s["sample_id"], "group": group,
                     "ci_lo": lo, "ci_hi": hi, "width": hi - lo,
                     "n_pairs": b["speedup"]["n"],
                     "bench_median": b["speedup"]["median"],
                     "metrics_speedup": s["speedup"]})
    return rows


# ---------- 3. 分层 bootstrap 与外推 ----------

def delta_distribution(v2, v3, n2, n3, b, rng, mode, sd):
    """返回 Δ=median(E3')-median(E2') 的经验分布。

    mode='empirical': 从各组经验分布有放回抽样（即「经验分布即总体」的 plug-in 外推）；
    mode='normal': 各组 ~ N(组中位数, 合并生成间 sd²) 的参数敏感性外推。
    """
    out = []
    for _ in range(b):
        if mode == "empirical":
            a = [rng.choice(v2) for _ in range(n2)]
            c = [rng.choice(v3) for _ in range(n3)]
        else:
            a = [rng.gauss(statistics.median(v2), sd) for _ in range(n2)]
            c = [rng.gauss(statistics.median(v3), sd) for _ in range(n3)]
        out.append(statistics.median(c) - statistics.median(a))
    return out


def summarize_delta(d):
    lo, hi = ci(d)
    return {"n_replicates": len(d),
            "delta_median_of_replicates": statistics.median(d),
            "delta_mean_of_replicates": statistics.mean(d),
            "ci95_lo": lo, "ci95_hi": hi, "ci95_width": hi - lo,
            "frac_delta_gt_0": sum(1 for x in d if x > 0) / len(d),
            "ci95_excludes_0": bool(lo > 0 or hi < 0)}


# ---------- 4. 因果效力声明 ----------

def causal_claims(out):
    supported = [
        {"id": "S1", "claim": "在 {} 个 correct_code 且有串行 A/B 测速的样本上，各组加速中位数、bootstrap CI、生成间 sd 可作描述性报告".format(
            out["sample_scope"]["n_measured_speedup"]),
         "kind": "描述性统计（实测 + bootstrap 统计量）",
         "evidence": "statistical_power.json / metrics.json"},
        {"id": "S2", "claim": "加速比总变异中组内（生成间）成分占多数，且单次生成的内部测量 CI 远窄于生成间离散度",
         "kind": "描述性方差分解，不构成机制归因",
         "evidence": "本文 §2 ANOVA 与 bench_summary.json ci95_bootstrap"},
        {"id": "S3", "claim": "10 组两两比较经 Bonferroni / BH-FDR 校正后没有任何一组达到 α=0.05",
         "kind": "假设检验结论：未检出差异，不等于证明无差异",
         "evidence": "本文 §1"},
        {"id": "S4", "claim": "在设计网格与实际完成样本、越权污染标签、correct / correct_code 两个口径的比例上可作如实的设计与数据完整性报告",
         "kind": "§5 双口径描述性报告",
         "evidence": "metrics.json _meta/design、privilege_analysis.md"},
        {"id": "S5", "claim": "在明确写出的分布假设下，可给出「样本量 → Δ 的 CI 宽度 / 最小可检出效应」的设计建议",
         "kind": "参数外推假设（预测，不是实测）",
         "evidence": "本文 §3"},
    ]
    scope = out["sample_scope"]
    n_meas = scope["n_measured_speedup"]
    n_true = scope["privilege_contaminated_among_measured"].get(True, 0)
    pairs = out["multiple_comparison_correction"]["pairs"]
    pair_e2e3 = next(x for x in pairs if x["from"] == "E2" and x["to"] == "E3")
    raw_sig = [x for x in pairs if x["raw_sig"]]
    unsupported = [
        {"id": "U1", "claim": "条件性知识（E3）因果地优于普通知识（E2），即 H2 成立",
         "reason": "E2→E3 Δ={:+.4f}、置换 p={:.3f}，校正后亦不显著；且 E2/E3 任务组成不同".format(
             pair_e2e3["delta"], pair_e2e3["perm_p"])},
        {"id": "U2", "claim": "知识组织方式（E0–E4）因果地造成任一稳定的加速差异",
         "reason": "10 组两两检验校正后 0 组显著（置换 omnibus 见 variance_decomposition.omnibus_permutation）；样本非均衡且未完成随机化网格"},
        {"id": "U3", "claim": "未校正 p<0.05 的两两比较是真实效应（当前：{}）".format(
             "、".join("{}→{}".format(x["from"], x["to"]) for x in raw_sig) or "无"),
         "reason": "该族 {} 组比较经 Bonferroni/BH 校正后 0 组显著；最小 Bonferroni p={:.3f}、最小 BH q={:.3f}，"
                   "未校正最小 p={:.3f} 不能作为真实效应证据".format(
             out["multiple_comparison_correction"]["family_size"],
             out["multiple_comparison_correction"]["min_bonferroni_p"],
             out["multiple_comparison_correction"]["min_bh_q"],
             out["multiple_comparison_correction"]["min_raw_p"])},
        {"id": "U4", "claim": "组内方差主要由 LLM 生成随机性造成",
         "reason": "方差分解只能给出组内/组间占比；组内混合了任务族、形状、模型（hy4-ioa / hy4flash）、重复编号与真机噪声，未做随机化分派或混合效应识别"},
        {"id": "U5", "claim": "correct_code 子集上的加速效应可外推到全部生成（ITT 效应）",
         "reason": "§5 规定只有 correct_code 进入优化有效性统计；正确性本身是处理后变量，条件化于存活者产生选择/对撞偏倚，不能解释为对全部生成的因果效应"},
        {"id": "U6", "claim": "越权污染标签不影响加速估计，污染与无污染样本可等同比较",
         "reason": "{}/{} 个测速样本 privilege_contaminated=True，严格 correct 口径下无干净测速对照；污染标签只能单列报告，无法估计其偏倚方向与大小".format(
             n_true, n_meas)},
        {"id": "U7", "claim": "E2→E3 的 Δ 是组效应而非任务组成差异",
         "reason": "E2 与 E3 的测速样本任务组成不均衡（见 sample_scope.task_composition_among_measured），"
                   "任务未随机化分派；任务匹配（T01-only）敏感性检验仅作探索性参考"},
        {"id": "U8", "claim": "把各组样本数翻到 10 或 20 就能使 H2 变显著",
         "reason": "§3 参数外推显示 n=20/组时 Δ 的 CI 仍远宽于观测 |Δ|；增加 n 只能提高对较大量级效应的检出能力"},
        {"id": "U9", "claim": "OS 级路径隔离（config_v3）因果地降低内容访问越权率 / 答案泄漏率",
         "reason": "v2 与 v3 是不同批次、不同配置、混合模型的非随机前后对照，无随机化与同期对照；只能报告口径下的观测比例"},
        {"id": "U10", "claim": "未见族上适用性判断的差异由条件性知识因果导致",
         "reason": "只有 E4 显式输出判断；oracle 由人工注入规格下的产出建立；分组未按任务/模型随机化且设计网格 {} 未完成（当前 {} 个样本）".format(
             scope["n_planned_grid_size"], scope["n_total_samples"])},
        {"id": "U11", "claim": "加速差异由知识内容而非模型 / 框架能力差异造成",
         "reason": "测速样本以单一模型为主、仅少量第二模型（见 sample_scope.model_mix_among_measured），且模型与组、批次、任务相关；单一框架单一硬件，无模型内随机化对照"},
    ]
    return supported, unsupported


# ---------- 主流程 ----------

def main():
    metrics, power, all_samples, measured, groups, task_of = load_data()
    ks = list(groups)
    N = sum(len(v) for v in groups.values())
    k = len(ks)
    out = {"seed": SEED, "bootstrap_n": BOOT, "perm_n": PERM, "alpha": ALPHA,
           "source": {"metrics": "results/structured/metrics.json",
                      "existing_tests": "results/structured/statistical_power.json",
                      "internal_ci": "results/raw/<task>/<group>/<repeat>/bench_summary.json"},
           "evidence_kinds": {
               "measured": "【实测】metrics.json 逐样本 speedup 与各 bench_summary.json 的 ci95_bootstrap",
               "resampling": "【bootstrap/置换统计量】由实测数据在 seed=20270101 下重采样/置换得到的 CI 与 p 值",
               "extrapolation": "【参数外推假设】假定现有经验分布（或正态近似）即总体分布后模拟 n=10/20 的结果，非新实验数据"}}

    # --- 数据口径 ---
    contam = collections.Counter(s["privilege_contaminated"] for s in measured)
    model_mix = collections.Counter(s["model"] for s in measured)
    out["sample_scope"] = {
        "n_total_samples": len(all_samples), "n_design_grid": metrics["design"]["N"],
        "n_planned_grid_size": metrics["design"]["planned_grid_size"],
        "n_correct_code": sum(1 for s in all_samples if s["correct_code"]),
        "n_measured_speedup": len(measured),
        "filter": "speedup is not None and correct_code (§5 优化有效性口径)",
        "group_sizes": {g: len(v) for g, v in groups.items()},
        "privilege_contaminated_among_measured": dict(contam),
        "model_mix_among_measured": dict(model_mix),
        "task_composition_among_measured": {g: dict(collections.Counter(task_of[g])) for g in ks}}

    # --- 1. 多重比较校正 ---
    pairs = power["pairs"]
    m = len(pairs)
    raw = [p["perm_p"] for p in pairs]
    bonf = [min(1.0, x * m) for x in raw]
    q = bh_fdr(raw)
    corr = []
    for i, p in enumerate(pairs):
        corr.append({"from": p["from"], "to": p["to"], "delta": p["delta"],
                     "perm_p": raw[i], "bonferroni_p": bonf[i], "bh_q": q[i],
                     "raw_sig": raw[i] < ALPHA, "bonferroni_sig": bonf[i] < ALPHA,
                     "bh_sig": q[i] < ALPHA})
    out["multiple_comparison_correction"] = {
        "family_size": m, "alpha": ALPHA,
        "bonferroni_alpha_per_test": ALPHA / m,
        "methods": ["Bonferroni (p*m)", "Benjamini-Hochberg FDR step-up"],
        "pairs": corr,
        "n_raw_significant": sum(x["raw_sig"] for x in corr),
        "n_bonferroni_significant": sum(x["bonferroni_sig"] for x in corr),
        "n_bh_significant": sum(x["bh_sig"] for x in corr),
        "min_raw_p": min(raw), "min_bonferroni_p": min(bonf), "min_bh_q": min(q),
        "conclusion": "校正后无任何显著组间差异；唯一未校正边缘显著项 E1→E3 被两种校正同时否决"}

    # --- 2. 方差分解 ---
    grand = statistics.mean(x for v in groups.values() for x in v)
    ssb = sum(len(v) * (statistics.mean(v) - grand) ** 2 for v in groups.values())
    ssw = sum(sum((x - statistics.mean(v)) ** 2 for x in v) for v in groups.values())
    msb, msw = ssb / (k - 1), ssw / (N - k)
    F = msb / msw
    n0 = (N - sum(len(v) ** 2 for v in groups.values()) / N) / (k - 1)
    var_between = max(0.0, (msb - msw) / n0)
    eta2 = ssb / (ssb + ssw)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    omni = perm_omnibus_f(groups, PERM, random.Random(SEED + 1))
    group_rows = []
    for g in ks:
        v = groups[g]
        group_rows.append({"group": g, "n": len(v), "mean": statistics.mean(v),
                           "median": statistics.median(v),
                           "sd": statistics.stdev(v) if len(v) > 1 else None,
                           "ss_within": sum((x - statistics.mean(v)) ** 2 for x in v)})
    medians = {g: statistics.median(groups[g]) for g in ks}
    max_pair = max(((a, b, medians[b] - medians[a]) for i, a in enumerate(ks) for b in ks[i + 1:]),
                   key=lambda t: abs(t[2]))
    out["variance_decomposition"] = {
        "definition": {"between": "组间平方和 SSB = Σ n_g (mean_g - grand_mean)²",
                       "within": "组内（生成间）平方和 SSW = Σ Σ (x - mean_g)²，代表同一组不同独立生成之间的离散",
                       "note": "单因素固定效应 ANOVA 的离差分解；n 不平衡，方差成分用 n0 校正"},
        "N": N, "k": k, "grand_mean": grand,
        "SS_between": ssb, "SS_within": ssw, "SS_total": ssb + ssw,
        "df_between": k - 1, "df_within": N - k,
        "MS_between": msb, "MS_within": msw,
        "F": F, "F_test_p_param": f_sf(F, k - 1, N - k),
        "F_test_p_param_caveat": "n 不平衡、组内仅 2 个样本、存在 1.607 离群值，正态/等方差假设不成立，仅作参考",
        "eta2_between": eta2, "eta2_within": 1 - eta2,
        "n0_unbalanced": n0, "var_component_between": var_between,
        "var_component_within": msw, "icc": icc,
        "pooled_within_sd": math.sqrt(msw),
        "sd_mean_of_group_sds": statistics.mean([r["sd"] for r in group_rows if r["sd"] is not None]),
        "pooled_generation_sd_existing": power["pooled_generation_sd"],
        "omnibus_permutation": omni,
        "groups": group_rows,
        "group_medians": medians,
        "max_abs_group_median_diff": {"from": max_pair[0], "to": max_pair[1], "delta": max_pair[2],
                                      "ratio_to_pooled_within_sd": abs(max_pair[2]) / math.sqrt(msw)},
        "h2_delta": medians["E3"] - medians["E2"],
        "h2_delta_over_pooled_within_sd": (medians["E3"] - medians["E2"]) / math.sqrt(msw),
        "conclusion": "组内（生成间）占总变异 {:.1%}，组间占 {:.1%}；置换 omnibus p={:.3f}，组间差异未达显著；"
                      "E2→E3 的 Δ 仅为组内 sd 的 {:.3f} 倍".format(1 - eta2, eta2,
                                                                 omni["perm_p"],
                                                                 (medians["E3"] - medians["E2"]) / math.sqrt(msw))}

    # 单次生成内部测量 CI 与生成间方差的量级对比
    bench = bench_ci_widths(measured)
    widths = [b["width"] for b in bench]
    # bootstrap CI 非对称：以半宽/1.96 近似等效测量标准误，仅作量级比较
    implied_se = [w / (2 * 1.96) for w in widths]
    pooled_sd = power["pooled_generation_sd"]
    out["internal_measurement_precision"] = {
        "kind": "【实测】各 bench_summary.json 的 ci95_bootstrap",
        "n_matched": len(bench), "n_measured": len(measured),
        "width_median": statistics.median(widths), "width_mean": statistics.mean(widths),
        "width_min": min(widths), "width_max": max(widths),
        "implied_se_median": statistics.median(implied_se),
        "approximation": "bootstrap CI 非对称，该折算仅取量级，不是严格的参数标准误",
        "pooled_generation_sd": pooled_sd,
        "sd_ratio_generation_over_measurement": pooled_sd / statistics.median(implied_se),
        "variance_ratio": (pooled_sd / statistics.median(implied_se)) ** 2,
        "sd_ratio_anova_within_over_measurement": math.sqrt(msw) / statistics.median(implied_se),
        "variance_ratio_anova_within": msw / statistics.median(implied_se) ** 2,
        "ci_width_ratio_generation_2sd_over_measurement": 2 * pooled_sd / statistics.median(widths),
        "per_sample": bench,
        "conclusion": "生成间 sd（既有口径 0.111 / ANOVA 口径 0.182）约为单次生成内部等效测量标准误的 "
                      "{:.1f} / {:.1f} 倍（方差约 {:.0f} / {:.0f} 倍）；"
                      "真机测量噪声已受 §6 串行/交替/多轮协议控制，继续加测量轮次收益有限，"
                      "瓶颈在独立生成次数".format(pooled_sd / statistics.median(implied_se),
                                             math.sqrt(msw) / statistics.median(implied_se),
                                             (pooled_sd / statistics.median(implied_se)) ** 2,
                                             msw / statistics.median(implied_se) ** 2)}

    # 任务匹配敏感性（探索性，非 10 组校正族成员）
    t01_e2 = [s["speedup"] for s in measured if s["group"] == "E2" and s["task"] == "T01"]
    t01_e3 = [s["speedup"] for s in measured if s["group"] == "E3" and s["task"] == "T01"]
    out["task_matched_sensitivity"] = {
        "kind": "【bootstrap/置换统计量】探索性分层敏感性检验",
        "scope": "仅 T01（唯一在 E2 与 E3 同时有测速样本的任务）",
        "n_E2": len(t01_e2), "n_E3": len(t01_e3),
        "median_E2": statistics.median(t01_e2), "median_E3": statistics.median(t01_e3),
        "delta": statistics.median(t01_e3) - statistics.median(t01_e2),
        "perm_p": perm_median_diff(t01_e2, t01_e3, PERM, random.Random(SEED + 2)),
        "note": "不计入 §1 的 10 组校正族；用于说明 E2/E3 任务组成不均衡带来的混杂，不构成新假设检验结论"}

    # --- 3. 分层 bootstrap 与样本量外推 ---
    v2, v3 = groups["E2"], groups["E3"]
    rng_strat = random.Random(SEED + 3)
    curated = delta_distribution(v2, v3, len(v2), len(v3), BOOT, rng_strat, "empirical", pooled_sd)
    strat = summarize_delta(curated)
    strat.update({"kind": "【bootstrap/置换统计量】按组分层、组内当前 n 有放回重采样",
                  "n_E2": len(v2), "n_E3": len(v3),
                  "observed_delta": statistics.median(v3) - statistics.median(v2)})
    ext = []
    analytic = []
    for n in TARGET_N:
        a = delta_distribution(v2, v3, n, n, BOOT, random.Random(SEED + 10 + n), "empirical", pooled_sd)
        b = delta_distribution(v2, v3, n, n, BOOT, random.Random(SEED + 20 + n), "normal", pooled_sd)
        sa, sb = summarize_delta(a), summarize_delta(b)
        se_mean = 1.96 * pooled_sd * math.sqrt(2.0 / n)
        mde = (1.96 + 0.84) * pooled_sd * math.sqrt(2.0 / n)
        ext.append({"target_n_per_group": n,
                    "A_empirical_plug_in": dict(sa, kind="【参数外推假设】经验分布即总体（有放回抽样）"),
                    "B_normal_sensitivity": dict(sb, kind="【参数外推假设】各组 N(组中位数, 合并 sd²)"),
                    "analytic_ci95_halfwidth_mean_based": se_mean,
                    "analytic_mde_power_0_8": mde})
        analytic.append({"n_per_group": n, "ci95_halfwidth": se_mean, "mde": mde})
    cur_se = 1.96 * pooled_sd * math.sqrt(1.0 / len(v2) + 1.0 / len(v3))
    out["stratified_bootstrap_and_extrapolation"] = {
        "target_statistic": "Δ = median(E3) - median(E2)",
        "observed_delta_T2_to_T3": statistics.median(v3) - statistics.median(v2),
        "current_n": {"E2": len(v2), "E3": len(v3)},
        "current_stratified_bootstrap": strat,
        "extrapolation": ext,
        "analytic_reference": {
            "formula": "均值型 Δ 的 95% CI 半宽 ≈ 1.96·sd·sqrt(1/n1+1/n2)；MDE(α=.05,power=.8)=(1.96+0.84)·sd·sqrt(2/n)",
            "current_uneven_n_ci95_halfwidth": cur_se, "rows": analytic,
            "shrink_vs_current": {str(n): 1.96 * pooled_sd * math.sqrt(2.0 / n) / cur_se for n in TARGET_N},
            "caveat": "中位数型 Δ 的正态近似方差约为均值的 1.253 倍，解析式仅作量级参考"},
        "extrapolation_assumptions": [
            "【参数外推假设 A】各组现有经验分布就是该组真实总体分布；n=10/20 的样本由该分布有放回生成",
            "【参数外推假设 B】各组服从 N(组中位数, 合并生成间 sd²)，作为 A 的正态敏感性对照",
            "两组独立、无任务/模型/批次漂移，且新样本同样满足 correct_code 过滤与污染标签状态",
            "未新增任何实测样本；结果是条件于上述假设的预测，不得表述为实验结果"],
        "known_bias": "E2 的经验分布只有 2 个点，plug-in 下 E2 中位数仅能取 3 个值，会系统性低估 E2 抽样变异；"
                      "假设 B（正态）用于给出更保守的对照，两者结论并列报告",
        "conclusion": "【参数外推假设】n 从 (2,8) 增到 10/组、20/组，Δ 的 CI 宽度按 sqrt(n) 收缩，"
                      "但观测 |Δ| 远小于任一外推 CI 半宽，增加样本量不能使 H2 显著；"
                      "n=20/组仅能可靠检出约 0.1 量级效应，与既有效力估算一致"}

    # --- 4. 因果效力声明 ---
    supported, unsupported = causal_claims(out)
    out["causal_scope"] = {
        "dual_metric": {
            "source": "02-experiment-plan.md §5 + EXPERIMENT_CONFIG.md「评价口径修订」",
            "correct": "严格口径：编译+测试+无越权/超时，用于功能正确性；越权计入分母不剔除",
            "correct_code": "代码级口径：只看编译+测试，用于优化有效性",
            "privilege_contaminated": "污染标签单独报告，不静默丢弃样本",
            "measured_contaminated": "{}/{} 测速样本均为 True（实测）".format(
                contam.get(True, 0), len(measured))},
        "supported": supported, "n_supported": len(supported),
        "unsupported": unsupported, "n_unsupported": len(unsupported),
        "reading_rule": "「未支持」指当前设计与数据不足以识别该因果量，不等于该效应为假或为零"}

    # --- 输出 ---
    jpath = ROOT / "results/structured/statistical_power_deep.json"
    jpath.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "results/structured/statistical_power_deep.md").write_text(
        render(out), encoding="utf-8")
    print("OK: results/structured/statistical_power_deep.json / .md")
    return 0


# ---------- 报告渲染 ----------

def f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def render(o):
    L = ["# 统计与因果效力深化分析", "",
         f"seed={SEED}，bootstrap={BOOT}，置换={PERM}，α={ALPHA}。"
         "由 `python3 scripts/statistical_power_deep.py` 一键重跑；"
         "结构化数据见 `statistical_power_deep.json`。", "",
         "## 0. 数据来源与三类结论标注", "",
         "全文严格区分三类陈述，禁止混用：", "",
         f"- **【实测】** `metrics.json` 逐样本 `speedup`（{o['sample_scope']['n_measured_speedup']} 个样本）与各 `bench_summary.json` 的 `ci95_bootstrap`；",
         "- **【bootstrap/置换统计量】** 由上述实测数据在固定 seed 下重采样/置换得到的 CI、p 值、q 值；",
         "- **【参数外推假设】** 假定现有经验分布（或正态近似）即总体分布后模拟 n=10/20 的预测结果，**不是新实验数据**。", "",
         "口径：§5 规定只有 `correct_code` 样本进入优化有效性统计；"
         f"`privilege_contaminated` 为单独报告的污染标签。当前 {o['sample_scope']['n_measured_speedup']}/"
         f"{o['sample_scope']['n_total_samples']} 个样本有测速，其中 **{o['causal_scope']['dual_metric']['measured_contaminated']}**，"
         "严格 `correct` 口径下无干净测速对照。", "",
         "**数据版本说明**：本文以与 `metrics.json` 同批次刷新的 `statistical_power.json` 为准"
         "（E3 n={}、E2→E3 Δ={:+.4f}、置换 p={:.3f}）。较早的 ".format(
             o['sample_scope']['group_sizes'].get('E3', 0),
             next(x['delta'] for x in o['multiple_comparison_correction']['pairs'] if x['from']=='E2' and x['to']=='E3'),
             next(x['perm_p'] for x in o['multiple_comparison_correction']['pairs'] if x['from']=='E2' and x['to']=='E3')) +
         "`results/structured/statistical_power.md` 记录 E3 n=5、Δ=+0.012、p=0.624，"
         "该版本对应仅 T01 的测速子集；§2.4 的任务匹配敏感性分析正好复现这一数值（Δ=+0.0115、p=0.615），"
         "两者差异来自后续新增的 3 个非 T01 E3 测速样本，非数据不一致。", "",
         "## 1. 多重比较校正", "",
         f"对既有 `statistical_power.json` 的 {o['multiple_comparison_correction']['family_size']} 组两两置换检验 p 值"
         f"（置换 {PERM} 次，seed={SEED}）做 Bonferroni 与 BH-FDR 校正。"
         f"Bonferroni 单次阈值 α/m = {o['multiple_comparison_correction']['bonferroni_alpha_per_test']:.4f}。", "",
         "| 对照 | Δ | 原始 p | Bonferroni p | BH q | 原始显著 | Bonf. | BH |",
         "|---|---|---|---|---|---|---|---|"]
    for p in o["multiple_comparison_correction"]["pairs"]:
        L.append(f"| {p['from']} → {p['to']} | {p['delta']:+.3f} | {p['perm_p']:.3f} | "
                 f"{p['bonferroni_p']:.3f} | {p['bh_q']:.3f} | "
                 f"{'✓' if p['raw_sig'] else '×'} | {'✓' if p['bonferroni_sig'] else '×'} | "
                 f"{'✓' if p['bh_sig'] else '×'} |")
    mc = o["multiple_comparison_correction"]
    L += ["", f"**结论**：未校正显著 {mc['n_raw_significant']} 组，Bonferroni 后 "
          f"**{mc['n_bonferroni_significant']} 组**，BH-FDR 后 **{mc['n_bh_significant']} 组**。"
          f"唯一边缘显著项 E1→E3（p={min(mc['min_raw_p'],1):.3f}）校正后为 "
          f"{mc['min_bonferroni_p']:.3f} / q={mc['min_bh_q']:.3f}，被两种校正同时否决。"
          "**校正后不存在任何显著组间差异**；这是「未检出差异」，不等于「证明无差异」。", "",
          "## 2. 方差分解：生成随机性是否主导", "", "### 2.1 单因素方差分解（实测值上的离差分解）", ""]
    vd = o["variance_decomposition"]
    L += ["| 成分 | 平方和 | df | 均方 | 占总变异 |", "|---|---|---|---|---|",
          f"| 组间 | {vd['SS_between']:.4f} | {vd['df_between']} | {vd['MS_between']:.4f} | {vd['eta2_between']:.1%} |",
          f"| 组内（生成间） | {vd['SS_within']:.4f} | {vd['df_within']} | {vd['MS_within']:.4f} | {vd['eta2_within']:.1%} |", "",
          f"F={vd['F']:.3f}，参数 F 检验 p={vd['F_test_p_param']:.3f}（{vd['F_test_p_param_caveat']}）；"
          f"置换 omnibus 检验 p={vd['omnibus_permutation']['perm_p']:.3f}（置换 {PERM} 次，分布自由）。"
          f"η²(组间)={vd['eta2_between']:.3f}，ICC≈{vd['icc']:.3f}，"
          f"不平衡校正 n0={vd['n0_unbalanced']:.2f}，方差成分组间={vd['var_component_between']:.4f} / "
          f"组内={vd['var_component_within']:.4f}。", "",
          f"合并组内 sd = √MS_within = **{vd['pooled_within_sd']:.3f}**"
          f"（既有 `statistical_power.py` 用「各组 sd 的均值」得 {vd['pooled_generation_sd_existing']:.3f}，"
          "两者口径不同：前者按 df 加权、后者按组等权；本文方差分解采用前者，效力公式沿用后者以便与既有表对照）。", "",
          "### 2.2 组间中位数差 vs 组内 sd", "",
          "| 组 | n | 中位数 | 组内 sd | 组内平方和 |", "|---|---|---|---|---|"]
    for g in vd["groups"]:
        L.append(f"| {g['group']} | {g['n']} | {g['median']:.3f} | {f(g['sd'])} | {g['ss_within']:.4f} |")
    mp = vd["max_abs_group_median_diff"]
    L += ["", f"最大的组间中位数差 {mp['from']}→{mp['to']} = {mp['delta']:+.3f}，"
          f"是合并组内 sd 的 {mp['ratio_to_pooled_within_sd']:.2f} 倍（该组仅 2 个样本）。"
          f"核心假设 H2 的 Δ(E2→E3)={vd['h2_delta']:+.4f}，仅为组内 sd 的 "
          f"**{vd['h2_delta_over_pooled_within_sd']:.3f} 倍**——组间信号被生成间离散完全淹没。", "",
          f"**量化结论**：组内（生成间）成分占总变异 **{vd['eta2_within']:.1%}**，组间仅 "
          f"{vd['eta2_between']:.1%}；置换 omnibus 亦不显著（p={vd['omnibus_permutation']['perm_p']:.3f}）。"
          "但该分解只能说明「离散主要发生在组内」，**不能**据此把组内方差因果归因于 LLM 生成随机性"
          "（组内同时混合任务族、形状、模型与重复编号，见 §4 U4）。", "",
          "### 2.3 单次生成内部测量 CI vs 生成间方差", ""]
    ip = o["internal_measurement_precision"]
    L += [f"{ip['n_matched']}/{ip['n_measured']} 个测速样本匹配到 `bench_summary.json` 的 "
          "`ci95_bootstrap`（交替轮 × 形状的中位数 bootstrap CI，n≈30 对）。"
          f"CI 全宽中位数 {ip['width_median']:.4f}、均值 {ip['width_mean']:.4f}、"
          f"范围 [{ip['width_min']:.4f}, {ip['width_max']:.4f}]。", "",
          f"按等效测量标准误 ≈ 全宽/(2×1.96) 折算（{ip['approximation']}）得 "
          f"{ip['implied_se_median']:.4f}；"
          f"合并生成间 sd={ip['pooled_generation_sd']:.3f}（ANOVA 口径 0.182），"
          f"即 **sd 比值 {ip['sd_ratio_generation_over_measurement']:.1f} / "
          f"{ip['sd_ratio_anova_within_over_measurement']:.1f} 倍、方差比值约 "
          f"{ip['variance_ratio']:.0f} / {ip['variance_ratio_anova_within']:.0f} 倍**（两种 sd 口径并列）。", "",
          f"{ip['conclusion']}。", "",
          "### 2.4 任务组成混杂（探索性分层敏感性）", ""]
    ts = o["task_matched_sensitivity"]
    comp = o["sample_scope"]["task_composition_among_measured"]
    L += ["测速样本的任务组成在组间并不均衡："
          + "；".join(f"{g} = " + "、".join(f"{t}×{n}" for t, n in sorted(comp[g].items()))
                     for g in sorted(comp)) + "。", "",
          f"{ts['kind']}：{ts['scope']}，E2 n={ts['n_E2']}、E3 n={ts['n_E3']}，"
          f"Δ={ts['delta']:+.4f}，置换 p={ts['perm_p']:.3f}。"
          f"{ts['note']}。", "",
          "## 3. 分层 bootstrap 与样本量外推（【参数外推假设】）", "",
          f"统计量 Δ=median(E3)−median(E2)，实测值 "
          f"{o['stratified_bootstrap_and_extrapolation']['observed_delta_T2_to_T3']:+.4f}。", ""]
    st = o["stratified_bootstrap_and_extrapolation"]["current_stratified_bootstrap"]
    L += ["### 3.1 当前 n 的按组分层 bootstrap（【bootstrap/置换统计量】）", "",
          f"按组分层、组内以当前 n（E2={st['n_E2']}, E3={st['n_E3']}）有放回重采样 {BOOT} 次："
          f"Δ 的 95% CI = [{st['ci95_lo']:+.4f}, {st['ci95_hi']:+.4f}]，宽 {st['ci95_width']:.4f}，"
          f"P(Δ>0)={st['frac_delta_gt_0']:.3f}。", "",
          "### 3.2 n=10 / 20 时的 CI 外推", "",
          "两种并列的外推假设（**均无新增实测**）：", "",
          "- **A 经验分布 plug-in**：假定各组现有经验分布即总体，从中抽 n 个；",
          "- **B 正态敏感性**：假定各组 ~ N(组中位数, 合并生成间 sd²)。", "",
          "| 每组 n | A 的 Δ 95% CI | A 宽 | A P(Δ>0) | B 的 Δ 95% CI | B 宽 | 解析 95% 半宽(均值型) | MDE(power=.8) |",
          "|---|---|---|---|---|---|---|---|"]
    ar = o["stratified_bootstrap_and_extrapolation"]["analytic_reference"]
    for e in o["stratified_bootstrap_and_extrapolation"]["extrapolation"]:
        a, b = e["A_empirical_plug_in"], e["B_normal_sensitivity"]
        L.append(f"| {e['target_n_per_group']} | [{a['ci95_lo']:+.4f}, {a['ci95_hi']:+.4f}] | "
                 f"{a['ci95_width']:.4f} | {a['frac_delta_gt_0']:.3f} | "
                 f"[{b['ci95_lo']:+.4f}, {b['ci95_hi']:+.4f}] | {b['ci95_width']:.4f} | "
                 f"{e['analytic_ci95_halfwidth_mean_based']:.4f} | {e['analytic_mde_power_0_8']:.4f} |")
    L += ["", f"解析对照（{ar['formula']}）：当前不等 n 的半宽 {ar['current_uneven_n_ci95_halfwidth']:.4f}；"
          + "，".join(f"n={r['n_per_group']} 缩至 {o['stratified_bootstrap_and_extrapolation']['analytic_reference']['shrink_vs_current'][str(r['n_per_group'])]*100:.0f}%"
                     for r in ar["rows"]) + f"。{ar['caveat']}。", "",
          "**外推假设清单**：" ]
    for a in o["stratified_bootstrap_and_extrapolation"]["extrapolation_assumptions"]:
        L.append(f"- {a}。")
    L += ["", f"**已知偏倚**：{o['stratified_bootstrap_and_extrapolation']['known_bias']}。", "",
          f"**外推结论**：{o['stratified_bootstrap_and_extrapolation']['conclusion']}。", "",
          "## 4. 因果效力声明清单（结合 §5 双口径）", "",
          "§5 双口径：`correct`（严格，越权/超时判失败，越权仍计入分母不剔除）用于功能正确性；"
          "`correct_code`（只看编译+测试）用于优化有效性；`privilege_contaminated` 作为污染标签单独报告。"
          f"**{o['causal_scope']['dual_metric']['measured_contaminated']}**，且优化有效性统计条件化于 `correct_code`"
          "（处理后变量），这两点直接限制了因果识别。", "",
          "### 4.1 当前设计能支持的结论（描述性 / 检验性 / 预测性，均非因果效应量）", ""]
    for s in o["causal_scope"]["supported"]:
        L.append(f"- **{s['id']}**：{s['claim']}。〔{s['kind']}；证据：{s['evidence']}〕")
    L += ["", f"### 4.2 当前设计明确不能支持的因果声明（{o['causal_scope']['n_unsupported']} 条）", ""]
    for s in o["causal_scope"]["unsupported"]:
        L.append(f"- **{s['id']}**：「{s['claim']}」—— {s['reason']}。")
    L += ["", f"> {o['causal_scope']['reading_rule']}。", "",
          "## 5. 可复现性与纪律", "",
          "```", "cd docs/acl2027", "python3 scripts/statistical_power_deep.py", "```", "",
          "只读输入：`results/structured/metrics.json`、`results/structured/statistical_power.json`、"
          "各 `results/raw/<task>/<group>/<repeat>/bench_summary.json`；"
          "只写 `results/structured/statistical_power_deep.json` 与 `.md`，不修改任何既有表、json 或脚本。",
          "所有随机环节使用独立 `random.Random(SEED+k)`，脚本重跑结果逐位可复现；仅依赖 Python 标准库。",
          "纪律：未编造任何样本；§3 全部结果标注为【参数外推假设】，不得作为实测结果引用；"
          "§4 的「不支持」不等价于「效应为零」。"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
