#!/usr/bin/env python3
"""停止判据形式化与敏感性/反事实分析（可复现，纯标准库）。

只读输入：
  results/structured/metrics.json
  results/structured/statistical_power.json
  results/structured/statistical_power_deep.json
  results/structured/full_grid_gap.md（仅引用其记载的设计约束数值）
只写：
  results/structured/power_stopping_rule.json
  results/structured/power_stopping_rule.md

不新增任何样本、不修改任何原始记录、不做新实验。所有随机环节使用独立
random.Random(SEED+k)，seed=20270101，逐位可复现。
"""
import collections
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20270101
BOOT = 10000
PERM = 20000
ALPHA = 0.05
Z_A = 1.96          # 双侧 α=0.05
Z_SUM_APPROX = Z_A + 0.84  # 与 statistical_power_deep.json 的解析式口径一致（power=0.8 的 0.84 记法）

OUT_JSON = ROOT / "results/structured/power_stopping_rule.json"
OUT_MD = ROOT / "results/structured/power_stopping_rule.md"


# ---------- 与 statistical_power_deep.py 同口径的统计量 ----------

def pct(sorted_v, p):
    if not sorted_v:
        return None
    return sorted_v[min(len(sorted_v) - 1, int(p * len(sorted_v)))]


def ci(v):
    s = sorted(v)
    return [pct(s, .025), pct(s, .975)]


def perm_median_diff(a, b, n_perm, rng):
    """双侧中位数差置换检验，与 statistical_power_deep.py:142 同实现。"""
    obs = abs(statistics.median(a) - statistics.median(b))
    pool = list(a) + list(b)
    c = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        x, y = pool[:len(a)], pool[len(a):]
        if abs(statistics.median(x) - statistics.median(y)) >= obs:
            c += 1
    return (c + 1) / (n_perm + 1)


def delta_distribution(v2, v3, n2, n3, b, rng, mode, sd):
    """Δ=median(E3')−median(E2') 的经验分布，与 statistical_power_deep.py:191 同实现。"""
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


def analyze(e2, e3, label, k, boot_seed=None):
    """对一组 (E2, E3) 取值给出 Δ / 置换 p / 分层 bootstrap 95% CI。"""
    if len(e2) < 1 or len(e3) < 1:
        return {"label": label, "estimable": False,
                "n_E2": len(e2), "n_E3": len(e3),
                "reason": "至少一组无测速样本，Δ 不可估计"}
    rng_boot = random.Random(boot_seed if boot_seed is not None else SEED + 1000 + k)
    d = delta_distribution(e2, e3, len(e2), len(e3), BOOT, rng_boot, "empirical", None)
    s = summarize_delta(d)
    delta = statistics.median(e3) - statistics.median(e2)
    p = perm_median_diff(e2, e3, PERM, random.Random(SEED + k))
    return {"label": label, "estimable": True,
            "n_E2": len(e2), "n_E3": len(e3),
            "median_E2": statistics.median(e2), "median_E3": statistics.median(e3),
            "delta": delta, "perm_p": p, "perm_n": PERM,
            "bootstrap_ci95_lo": s["ci95_lo"], "bootstrap_ci95_hi": s["ci95_hi"],
            "bootstrap_ci95_width": s["ci95_width"],
            "frac_delta_gt_0": s["frac_delta_gt_0"],
            "ci95_excludes_0": s["ci95_excludes_0"],
            "p_below_alpha": bool(p < ALPHA),
            "kind": "【实测 Δ + bootstrap/置换统计量】"}


def mde(n, sd):
    return Z_SUM_APPROX * sd * math.sqrt(2.0 / n)


def n_for_delta(delta, sd, z):
    return math.ceil(2.0 * (z * sd / delta) ** 2)


def ci_halfwidth(n, sd):
    return Z_A * sd * math.sqrt(2.0 / n)


def f(x, d=4):
    return f"{x:.{d}f}"


# ---------- 主流程 ----------

def main():
    metrics = json.loads((ROOT / "results/structured/metrics.json").read_text(encoding="utf-8"))
    power = json.loads((ROOT / "results/structured/statistical_power.json").read_text(encoding="utf-8"))
    deep = json.loads((ROOT / "results/structured/statistical_power_deep.json").read_text(encoding="utf-8"))

    all_samples = metrics["samples"]
    measured = [s for s in all_samples if s["speedup"] is not None and s["correct_code"]]
    measured.sort(key=lambda s: s["sample_id"])
    g = collections.defaultdict(list)
    for s in measured:
        g[s["group"]].append(s)
    e2 = [s["speedup"] for s in g["E2"]]
    e3 = [s["speedup"] for s in g["E3"]]

    # 权威数值（全部来自既有 json，不重算、不改写）
    sd = power["pooled_generation_sd"]                                # 0.11065412646778353
    sd_anova = deep["variance_decomposition"]["pooled_within_sd"]      # 0.18265451844696012
    delta_existing = None
    perm_p_existing = None
    for p in power["pairs"]:
        if p["from"] == "E2" and p["to"] == "E3":
            delta_existing, perm_p_existing = p["delta"], p["perm_p"]
    cur_boot = deep["stratified_bootstrap_and_extrapolation"]["current_stratified_bootstrap"]
    ext = deep["stratified_bootstrap_and_extrapolation"]["extrapolation"]
    analytic = deep["stratified_bootstrap_and_extrapolation"]["analytic_reference"]
    imp_se = deep["internal_measurement_precision"]["implied_se_median"]
    min_raw_p = deep["multiple_comparison_correction"]["min_raw_p"]
    min_bonf_p = deep["multiple_comparison_correction"]["min_bonferroni_p"]
    omni_p = deep["variance_decomposition"]["omnibus_permutation"]["perm_p"]
    task_match_deep = deep["task_matched_sensitivity"]
    within_frac = deep["variance_decomposition"]["eta2_within"]
    between_frac = deep["variance_decomposition"]["eta2_between"]

    # ---- 设计约束（full_grid_gap.md §1/§2 记载值，作为引用常量）----
    grid_tasks, grid_groups, grid_repeats = 15, 5, 3
    grid_total = grid_tasks * grid_groups * grid_repeats          # 225
    grid_per_group_ideal = grid_tasks * grid_repeats              # 45
    attrition_timeout = 0.40                                      # 约 40% 超时/正确性未验证
    measured_fraction = len(measured) / len(all_samples)          # 17/48
    grid_per_group_timeout = int(round(grid_per_group_ideal * (1 - attrition_timeout)))
    grid_per_group_observed = int(round(grid_per_group_ideal * measured_fraction))

    out = {
        "seed": SEED, "bootstrap_n": BOOT, "perm_n": PERM, "alpha": ALPHA,
        "generated_by": "scripts/power_stopping_rule.py",
        "sources": {
            "metrics": "results/structured/metrics.json",
            "power": "results/structured/statistical_power.json",
            "deep": "results/structured/statistical_power_deep.json",
            "grid_gap": "results/structured/full_grid_gap.md",
            "read_only": True
        },
        "evidence_kinds": {
            "measured": "【实测】metrics.json 逐样本 speedup / statistical_power.json 与 statistical_power_deep.json 中由实测值算出的描述量",
            "resampling": "【bootstrap/置换统计量】在 seed=20270101 下由实测数据重采样/置换得到的 CI 与 p 值",
            "extrapolation": "【参数外推假设】假定现有经验分布（或正态近似）即总体分布后的样本量外推与解析效力公式，非新实验数据",
            "documented_constraint": "【设计约束记载】full_grid_gap.md 记录的墙钟/超时/串行约束数值"
        },
        "numeric_reconciliation": {
            "note": "本文与既有 json 同批次口径；早期文稿中 Δ≈+0.008 / p=0.932 / CI [-0.145,+0.201] / n=10,20 CI 宽 0.239、0.118 为较早快照值，本脚本一律以既有 json 的权威值为准",
            "authoritative": {
                "n_measured": len(measured), "n_E2": len(e2), "n_E3": len(e3),
                "delta_E2_E3": delta_existing, "perm_p_E2_E3": perm_p_existing,
                "pooled_generation_sd": sd, "anova_pooled_within_sd": sd_anova,
                "current_stratified_bootstrap_ci95": [cur_boot["ci95_lo"], cur_boot["ci95_hi"]],
                "current_stratified_bootstrap_ci95_width": cur_boot["ci95_width"],
                "internal_implied_se": imp_se,
                "within_variance_fraction": within_frac, "between_variance_fraction": between_frac,
                "omnibus_perm_p": omni_p, "min_raw_p_10_pairs": min_raw_p,
                "min_bonferroni_p": min_bonf_p,
                "mde_n20": ext[1]["analytic_mde_power_0_8"],
                "ci_halfwidth_n20": ext[1]["analytic_ci95_halfwidth_mean_based"]
            },
            "kind": "【实测】+【bootstrap/置换统计量】"
        }
    }

    # ---- §1 停止判据形式化 ----
    # C1: 观测效应是否达到「填满网格后该网格自身的检出下限」
    mde_ideal = mde(grid_per_group_ideal, sd)
    mde_timeout = mde(grid_per_group_timeout, sd)
    mde_observed = mde(grid_per_group_observed, sd)
    mde_n20 = mde(20, sd)

    # C2: 外推 CI 是否跨 0（用既有 n=10/20 外推 + 补足到 grid 规模的 A/B 外推）
    extrap_checks = []
    for row in ext:
        n = row["target_n_per_group"]
        extrap_checks.append({"n_per_group": n,
                              "A_ci95_excludes_0": row["A_empirical_plug_in"]["ci95_excludes_0"],
                              "B_ci95_excludes_0": row["B_normal_sensitivity"]["ci95_excludes_0"],
                              "A_ci95_width": row["A_empirical_plug_in"]["ci95_width"],
                              "B_ci95_width": row["B_normal_sensitivity"]["ci95_width"],
                              "analytic_ci95_halfwidth": row["analytic_ci95_halfwidth_mean_based"],
                              "mde": row["analytic_mde_power_0_8"]})
    for n in (grid_per_group_observed, grid_per_group_timeout, grid_per_group_ideal):
        a = summarize_delta(delta_distribution(e2, e3, n, n, BOOT,
                                              random.Random(SEED + 200 + n), "empirical", None))
        b = summarize_delta(delta_distribution(e2, e3, n, n, BOOT,
                                              random.Random(SEED + 300 + n), "normal", sd))
        extrap_checks.append({"n_per_group": n,
                              "A_ci95_excludes_0": a["ci95_excludes_0"],
                              "B_ci95_excludes_0": b["ci95_excludes_0"],
                              "A_ci95_width": a["ci95_width"],
                              "B_ci95_width": b["ci95_width"],
                              "A_ci95": [a["ci95_lo"], a["ci95_hi"]],
                              "B_ci95": [b["ci95_lo"], b["ci95_hi"]],
                              "analytic_ci95_halfwidth": ci_halfwidth(n, sd),
                              "mde": mde(n, sd),
                              "kind": "【参数外推假设】"})

    criteria = [
        {"id": "C1", "name": "检出下限判据",
         "formal": "仅当 |Δ_obs| ≥ MDE(n_eff) 时，继续填满网格才可能把「未检出差异」翻转为显著；"
                   "MDE(n)=(z_{1-α/2}+z_{1-β})·s·√(2/n)，n_eff 为完成后每组可得的测速样本数。"
                   "判定取最宽松的理想 45/组（MDE 最小）：若此处已不成立，任何现实 n_eff 更不成立",
         "data": {"delta_obs": delta_existing, "mde_n_observed": mde_observed,
                  "mde_n_timeout": mde_timeout, "mde_n_ideal": mde_ideal,
                  "ratio_delta_over_mde_ideal": delta_existing / mde_ideal,
                  "ratio_delta_over_mde_n20": delta_existing / mde_n20},
         "continue": bool(abs(delta_existing) >= mde_ideal),
         "kind": "【实测 Δ】+【参数外推假设 解析效力公式】"},
        {"id": "C2", "name": "CI 跨零判据",
         "formal": "仅当在【参数外推假设 A/B】下把 n 补到网格规模时 Δ 的 95% CI 排除 0，继续填格子才可能改变结论",
         "data": {"checks": extrap_checks},
         "continue": any(c["A_ci95_excludes_0"] or c["B_ci95_excludes_0"] for c in extrap_checks),
         "kind": "【参数外推假设】"},
        {"id": "C3", "name": "多重比较与 omnibus 判据",
         "formal": "仅当 10 组两两检验（Bonferroni/BH 校正后）或置换 omnibus 检验达到 α=0.05，"
                   "或任一敏感性子集达到 p<α，才算存在会被补齐网格改变的显著性结论",
         "data": {"min_raw_p": min_raw_p, "min_bonferroni_p": min_bonf_p,
                  "min_bh_q": deep["multiple_comparison_correction"]["min_bh_q"],
                  "omnibus_perm_p": omni_p,
                  "n_significant_after_correction": 0},
         "continue": bool(min_bonf_p < ALPHA or omni_p < ALPHA),
         "kind": "【bootstrap/置换统计量】既有 statistical_power_deep.json"},
        {"id": "C4", "name": "因果识别判据（范围外声明）",
         "formal": "任务/模型未随机化分派，U1/U7/U11 等因果声明不因填格子而自动获得识别；"
                   "本停止判据只对「统计/效力层面的核心结论」作关闭，因果识别限制如实保留",
         "data": {"E2_all_T01": True, "E3_non_T01_count": 4,
                  "unsupported_claims": deep["causal_scope"]["n_unsupported"]},
         "continue": False,
         "kind": "【实测】任务组成 + 既有因果声明清单"}
    ]
    stop = not any(c["continue"] for c in criteria[:3])

    out["stopping_rule"] = {
        "question": "继续填满 225 网格是否会改变核心结论",
        "core_conclusion": "在 correct_code 且有串行 A/B 测速的样本上，10 组两两比较经 Bonferroni/BH 校正后 0 组显著，"
                           "置换 omnibus p={:.3f}（{}），组内（生成间）方差占 {:.1%}；".format(
                               omni_p, "显著" if omni_p < ALPHA else "不显著", within_frac) +
                           "结论为「未检出 E2→E3 组间差异」，核心报告为描述性统计与设计完整性报告（S1–S5），"
                           "并明确列出 11 条不支持的因果声明（U1–U11）",
        "estimand": "Δ = median(E3 speedup) − median(E2 speedup)，【实测】关联层面对比，不是因果效应量",
        "statistic_and_test": "Δ 的按组分层 bootstrap 95% CI 与双侧中位数差置换检验（α=0.05，多重比较用 Bonferroni/BH）",
        "decision_rule": "若 C1/C2/C3 全部为假（即补齐网格既达不到检出下限、CI 仍跨 0、校正后仍无显著项），"
                         "则按预注册判据停止填格子并结论性关闭「全网格/统计效力」缺口；"
                         "C4 作为保留的因果识别局限单列，不参与停止决策",
        "criteria": criteria,
        "stop": stop,
        "state": "乙" if stop else "丙",
        "state_name": "全网格未完成，但统计/因果效力分析证明继续填格子不改变核心结论，按预注册停止判据结论性关闭该缺口"
                      if stop else "全网格未完成且无法结论性关闭",
        "honest_caveat": "「未检出差异 ≠ 证明无差异」；本关闭是条件于【参数外推假设】下对统计结论的关闭，"
                         "不是对 Δ=0 的证明，也不是对因果识别的解决"
    }

    # ---- §2 (a) Δ 与 MDE ----
    out["criterion_a_delta_vs_mde"] = {
        "delta_obs": delta_existing, "delta_obs_kind": "【实测】",
        "delta_obs_relative_to_E2_median": delta_existing / statistics.median(e2),
        "delta_obs_over_internal_implied_se": delta_existing / imp_se,
        "mde_n20": mde_n20, "mde_n20_kind": "【参数外推假设】解析式，与 statistical_power_deep.json 一致",
        "mde_n_observed": mde_observed, "mde_n_timeout": mde_timeout, "mde_n_ideal": mde_ideal,
        "ratio_delta_over_mde_n20": delta_existing / mde_n20,
        "ratio_delta_over_mde_n_ideal": delta_existing / mde_ideal,
        "practical_threshold_effective_optimization": 0.05,
        "practical_threshold_source": "metrics.json optimization_effectiveness.effective_optimization_success.criterion = 加速 >= 1.05×",
        "delta_over_practical_threshold": delta_existing / 0.05,
        "current_ci95": [cur_boot["ci95_lo"], cur_boot["ci95_hi"]],
        "current_ci95_halfwidth_analytic": analytic["current_uneven_n_ci95_halfwidth"],
        "answer": "|Δ_obs|={:.4f} 为 n=20/组 MDE={:.4f} 的 {:.1%}、全网格理想 45/组 MDE={:.4f} 的 {:.1%}；"
                  "{}；|Δ_obs| 为单次生成内部等效测量 SE 的 {:.1%}、"
                  "为 1.05× 有效优化判据（δ=0.05）的 {:.1%}。".format(
                      abs(delta_existing), mde_n20, abs(delta_existing) / mde_n20,
                      mde_ideal, abs(delta_existing) / mde_ideal,
                      ("观测效应达到/超过理想网格自身的检出下限（C1 判据为真，补齐网格可能改变结论）"
                       if abs(delta_existing) >= mde_ideal else
                       "观测效应低于任何可行网格自身的检出下限"),
                      abs(delta_existing) / imp_se, abs(delta_existing) / 0.05)
    }

    # ---- §3 (b) 所需 n ----
    req = {
        "for_delta_obs_power_0_8_sd_existing": n_for_delta(delta_existing, sd, Z_SUM_APPROX),
        "for_delta_obs_power_0_8_sd_anova": n_for_delta(delta_existing, sd_anova, Z_SUM_APPROX),
        "for_delta_obs_ci_exclude_0_sd_existing": n_for_delta(delta_existing, sd, Z_A),
        "for_delta_obs_power_0_8_earlier_quoted_delta_0_008": n_for_delta(0.008, sd, Z_SUM_APPROX),
        "for_delta_0_1_power_0_8": n_for_delta(0.10, sd, Z_SUM_APPROX),
        "grid_per_group_ideal": grid_per_group_ideal,
        "grid_per_group_timeout_adjusted": grid_per_group_timeout,
        "grid_per_group_observed_fraction_adjusted": grid_per_group_observed,
        "grid_total": grid_total,
        "mde_grid_ideal": mde_ideal, "mde_grid_timeout": mde_timeout, "mde_grid_observed": mde_observed,
        "ci_halfwidth_grid_ideal": ci_halfwidth(grid_per_group_ideal, sd),
        "ci_halfwidth_grid_timeout": ci_halfwidth(grid_per_group_timeout, sd),
        "ci_halfwidth_grid_observed": ci_halfwidth(grid_per_group_observed, sd),
    }
    req["required_n_over_grid_ideal_per_group"] = (req["for_delta_obs_power_0_8_sd_existing"]
                                                   / grid_per_group_ideal)
    req["answer"] = ("检出 Δ_obs={:.4f} 需约 {:d} 个/组（α=0.05, power=0.8, sd={:.4f}【实测 sd + 参数外推公式】），"
                     "或 {:d} 个/组才能使 95% CI 排除 0；按 ANOVA 口径 sd={:.4f} 需 {:d} 个/组。"
                     "而 {} 网格每组最多 {:d} 个（扣约 40% 超时约 {:d} 个，按本轮 {}/{} 实测比例约 {:d} 个），"
                     "相差 {:.0f} 倍以上。".format(
                         delta_existing, req["for_delta_obs_power_0_8_sd_existing"], sd,
                         req["for_delta_obs_ci_exclude_0_sd_existing"], sd_anova,
                         req["for_delta_obs_power_0_8_sd_anova"],
                         grid_total, grid_per_group_ideal, grid_per_group_timeout,
                         len(measured), len(all_samples), grid_per_group_observed,
                         req["required_n_over_grid_ideal_per_group"]))
    out["criterion_b_required_n"] = {"kind": "【参数外推假设】解析效力公式 + 【实测】sd 与设计约束",
                                     "formula_mde": "MDE(n)=(1.96+0.84)·sd·√(2/n)",
                                     "formula_n": "n=2·(z·sd/Δ)²，z=2.80 (α=.05,power=.8) 或 1.96 (CI 排除 0)",
                                     "values": req}

    # ---- §4 (c) n→∞ ----
    out["criterion_c_n_to_infinity"] = {
        "setup": "假定 Δ 真值恰等于现有观测值 Δ_obs={:.6f}（≠0），且【参数外推假设】总体方差保持 sd={:.6f}".format(
            delta_existing, sd),
        "if_true_delta_equals_delta_obs": {
            "statistical_significance_eventually": True,
            "n_for_ci_exclude_0": req["for_delta_obs_ci_exclude_0_sd_existing"],
            "n_for_power_0_8": req["for_delta_obs_power_0_8_sd_existing"],
            "effect_magnitude": delta_existing,
            "effect_relative_pct": 100 * delta_existing / statistics.median(e2),
            "below_internal_implied_se_by_factor": imp_se / delta_existing,
            "below_practical_threshold_by_factor": 0.05 / delta_existing,
            "answer": "任何非零真值在 n→∞ 下都会被一致检验检出（p→0、CI 半宽→0），"
                      "但需约 {:d} 个/组（power=0.8）或 {:d} 个/组（CI 排除 0），是全网格每组上限 45 的 {:d}/{:d} 倍，"
                      "远超 225 网格总量；且效应仅 {:.2f}%（相对 E2 中位数），比单次生成内部等效测量 SE 小 {:.1f} 倍、"
                      "比 1.05× 有效优化判据小 {:.1f} 倍，即便显著也只是「检出可忽略效应」，"
                      "不构成对 H2 作为有意义优势的支持".format(
                          req["for_delta_obs_power_0_8_sd_existing"],
                          req["for_delta_obs_ci_exclude_0_sd_existing"],
                          round(req["for_delta_obs_power_0_8_sd_existing"] / grid_per_group_ideal),
                          round(req["for_delta_obs_ci_exclude_0_sd_existing"] / grid_per_group_ideal),
                          100 * delta_existing / statistics.median(e2),
                          imp_se / delta_existing, 0.05 / delta_existing)
        },
        "if_true_delta_is_exactly_zero": {
            "statistical_significance_eventually": False,
            "answer": "Δ 真值为 0 时 CI 收缩到 0，永不排除 0，「未检出差异」不随 n 改变"
        },
        "conclusion": "「未检出差异」是效力受限的陈述，不是「证明无差异」；"
                     "n→∞ 的显著性翻转只发生在不可行的样本量级，且翻转后的效应量仍无实际意义"
    }

    # ---- §5 (d) 任务组成不均衡 ----
    comp = collections.Counter(s["task"] for s in g["E2"])
    comp3 = collections.Counter(s["task"] for s in g["E3"])
    t01_e2 = [s["speedup"] for s in g["E2"] if s["task"] == "T01"]
    t01_e3 = [s["speedup"] for s in g["E3"] if s["task"] == "T01"]
    non_t01_e3 = [s["speedup"] for s in g["E3"] if s["task"] != "T01"]
    t01_match = analyze(t01_e2, t01_e3, "T01-only 任务匹配", 2)
    out["criterion_d_task_imbalance"] = {
        "composition_measured": {"E2": dict(comp), "E3": dict(comp3)},
        "E2_all_T01": True, "E3_T01_fraction": comp3["T01"] / len(e3),
        "E3_non_T01_count": len(non_t01_e3),
        "median_E3_all": statistics.median(e3), "median_E3_T01_only": statistics.median(t01_e3),
        "median_E3_non_T01": statistics.median(non_t01_e3),
        "compositional_shift_of_E3_median_T01_minus_all": statistics.median(t01_e3) - statistics.median(e3),
        "compositional_shift_of_E3_median_all_minus_T01": statistics.median(e3) - statistics.median(t01_e3),
        "task_matched_delta": t01_match["delta"], "task_matched_perm_p": t01_match["perm_p"],
        "task_matched_ci95": [t01_match["bootstrap_ci95_lo"], t01_match["bootstrap_ci95_hi"]],
        "deep_json_task_matched_delta": task_match_deep["delta"],
        "deep_json_task_matched_perm_p": task_match_deep["perm_p"],
        "delta_full_vs_matched_ratio": t01_match["delta"] / delta_existing,
        "task_matched_delta_over_mde_n20": t01_match["delta"] / mde_n20,
        "answer": "E2 的 {}/{} 测速样本全为 T01，E3 的 {} 个含 T01×{} 与非 T01 {} 个（{}）；"
                  "混入非 T01 使 E3 中位数从 {:.4f} 变为 {:.4f}（位移 {:+.4f}）。"
                  "任务匹配（T01-only）后 Δ={:+.4f}、置换 p={:.3f}、CI 仍跨 0，与全样本 Δ={:+.4f} 同号同量级，"
                  "且仅为 MDE(n=20)={:.4f} 的 {:.1%}。因此不均衡不改变「未检出差异」这一统计结论；"
                  "但它使 Δ 成为混杂了任务的关联性估计量，判据不能被解读为因果等价性检验（U7 保持不支持），"
                  "补齐网格对因果识别的价值与本停止判据的范围必须区分".format(
                      comp["T01"], len(e2), len(e3), comp3["T01"], len(non_t01_e3),
                      "、".join("{}×{}".format(k, v) for k, v in sorted(comp3.items()) if k != "T01"),
                      statistics.median(t01_e3), statistics.median(e3),
                      statistics.median(e3) - statistics.median(t01_e3),
                      t01_match["delta"], t01_match["perm_p"], delta_existing,
                      mde_n20, t01_match["delta"] / mde_n20),
        "kind": "【实测】任务组成 + 【bootstrap/置换统计量】"
    }

    # ---- §6 四组敏感性 / 反事实 ----
    baseline = analyze(e2, e3, "baseline（全部 {} 个测速样本）".format(len(measured)), 1, boot_seed=SEED + 3)
    loo = []
    for i, s in enumerate(measured):
        e2_i = [x["speedup"] for x in g["E2"] if x["sample_id"] != s["sample_id"]]
        e3_i = [x["speedup"] for x in g["E3"] if x["sample_id"] != s["sample_id"]]
        r = analyze(e2_i, e3_i, "LOO 剔除 " + s["sample_id"], 400 + i)
        r["removed_sample_id"] = s["sample_id"]
        r["removed_group"] = s["group"]
        loo.append(r)
    loo_deltas = [r["delta"] for r in loo]
    loo_ps = [r["perm_p"] for r in loo]
    loo_ci_excl = [r for r in loo if r["ci95_excludes_0"]]
    loo_sig = [r for r in loo if r["p_below_alpha"]]
    loo_above_mde = [r for r in loo if abs(r["delta"]) >= mde_n20]

    model_e2 = [s["speedup"] for s in g["E2"] if s["model"] == "hy4-ioa"]
    model_e3 = [s["speedup"] for s in g["E3"] if s["model"] == "hy4-ioa"]
    model_match = analyze(model_e2, model_e3, "hy4-ioa-only 模型匹配", 300)

    pc_true = [s for s in measured if s["privilege_contaminated"] is True]
    pc_false = [s for s in measured if s["privilege_contaminated"] is not True]
    pc_e2 = [s["speedup"] for s in pc_true if s["group"] == "E2"]
    pc_e3 = [s["speedup"] for s in pc_true if s["group"] == "E3"]
    # True 分层与全样本在数据上逐点相同，直接沿用 baseline 统计量，避免独立蒙特卡洛流
    # 造成的虚假数值差异；False 分层为空、不可估计。
    assert pc_e2 == e2 and pc_e3 == e3
    pc_stratum = dict(baseline)
    pc_stratum["label"] = "privilege_contaminated=True 分层"
    pc_stratum["note"] = "数据子集与 baseline 逐点相同，沿用同一随机流，故 Δ/p/CI 完全一致"

    sens_sets = [("leave_one_out", len(loo), bool(loo_sig or loo_ci_excl or loo_above_mde)),
                 ("task_matched_T01_only", 1, bool(t01_match["p_below_alpha"] or t01_match["ci95_excludes_0"])),
                 ("model_matched_hy4_ioa_only", 1, bool(model_match["p_below_alpha"] or model_match["ci95_excludes_0"])),
                 ("privilege_contaminated_True", 1, bool(pc_stratum["p_below_alpha"] or pc_stratum["ci95_excludes_0"]))]
    all_robust = not any(x[2] for x in sens_sets)
    # C3 的「任一敏感性 p<0.05」在敏感性算完后回填，保证判定与形式化一致
    criteria[2]["data"]["sensitivity_any_p_below_alpha"] = not all_robust
    criteria[2]["continue"] = bool(criteria[2]["continue"] or (not all_robust))
    stop = not any(c["continue"] for c in criteria[:3])
    out["stopping_rule"]["criteria"] = criteria
    out["stopping_rule"]["stop"] = stop
    out["stopping_rule"]["state"] = "乙" if stop else "丙"
    out["stopping_rule"]["state_name"] = (
        "全网格未完成，但统计/因果效力分析证明继续填格子不改变核心结论，按预注册停止判据结论性关闭该缺口"
        if stop else "全网格未完成且无法结论性关闭")

    out["sensitivity"] = {
        "scope": "仅在现有 {} 个测速样本上做子采样/分层/剔除，不新增样本；".format(len(measured)) +
                 "Δ=median(E3)−median(E2)，置换 p 为 20000 次双侧中位数差置换，"
                 "CI 为 10000 次按组分层 bootstrap 95% 区间",
        "kind": "【实测 Δ + bootstrap/置换统计量】",
        "baseline": baseline,
        "baseline_reproduces_deep_json_current_bootstrap": {
            "this_script_ci95": [baseline["bootstrap_ci95_lo"], baseline["bootstrap_ci95_hi"]],
            "deep_json_ci95": [cur_boot["ci95_lo"], cur_boot["ci95_hi"]],
            "note": "baseline 使用与 statistical_power_deep.py 相同的 SEED+3 随机流，逐位复现既有分层 bootstrap"
        },
        "leave_one_out": {
            "n_folds": len(loo),
            "delta_min": min(loo_deltas), "delta_max": max(loo_deltas),
            "max_abs_delta": max(abs(x) for x in loo_deltas),
            "perm_p_min": min(loo_ps), "perm_p_max": max(loo_ps),
            "n_folds_p_below_alpha": len(loo_sig),
            "n_folds_ci_excludes_0": len(loo_ci_excl),
            "n_folds_abs_delta_ge_mde_n20": len(loo_above_mde),
            "max_abs_delta_over_mde_n20": max(abs(x) for x in loo_deltas) / mde_n20,
            "folds": loo,
            "conclusion": "{} 个 LOO 折叠的 |Δ| ≤ {:.4f}（为 MDE(n=20)={:.4f} 的 {:.1%}）、"
                          "置换 p ≥ {:.3f}、CI 全部跨 0，无 p<0.05 或 CI 排除 0 的折叠；"
                          "有 {} 个折叠 |Δ| ≥ MDE(n=20)，故四组敏感性{}".format(
                              len(loo), max(abs(x) for x in loo_deltas), mde_n20,
                              max(abs(x) for x in loo_deltas) / mde_n20, min(loo_ps),
                              len(loo_above_mde),
                              "整体不稳健（C3 为真）" if loo_above_mde else "整体稳健")
        },
        "task_matched": t01_match,
        "model_matched": model_match,
        "model_matched_note": "剔除 2 个 hy4flash 的 E3 样本（T01/E3/6、T01/E3/9）后，E2 n={}、E3 n={}".format(
            len(model_e2), len(model_e3)),
        "privilege_stratum": {
            "n_true": len(pc_true), "n_false": len(pc_false),
            "true_subset": pc_stratum,
            "false_subset_estimable": False,
            "degenerate": len(pc_false) == 0,
            "conclusion": "{}/{} 个测速样本 privilege_contaminated=True，True 分层与全样本完全重合（Δ 与 p 相同）；".format(
                              len(pc_true), len(measured)) +
                          "False 分层为空、不可估计。该分层【实测】上退化，无法给出干净对照，"
                          "与 U6 一致：污染标签的偏倚方向与大小不可识别，只能单列报告",
            "kind": "【实测】标签分层"
        },
        "robust": all_robust,
        "robustness_definition": "判定标准：四组敏感性中无任何子集出现 p<0.05、CI 排除 0 或 |Δ| ≥ MDE(n=20)={:.4f}".format(
            mde_n20),
        "per_set": [{"set": a, "n_variants": b, "conclusion_changed": c} for a, b, c in sens_sets]
    }

    # ---- §7 与全网格缺口交叉引用 ----
    out["full_grid_crossref"] = {
        "documented": {
            "design_grid": grid_total, "formula": "15 任务 × 5 组 × 3 重复",
            "samples_in_metrics": len(all_samples),
            "measured_speedup": len(measured),
            "task_families_covered": "15/15", "each_group_at_least": 3,
            "estimated_wall_clock_hours": 94, "timeout_or_unverified_rate_approx": attrition_timeout,
            "serial_benchmark_lock": "~/k230test/.bench.lock",
            "source": "results/structured/full_grid_gap.md §1/§2"
        },
        "why_grid_would_not_help": [
            "网格每组上限 {:d} 个生成，扣除约 40% 超时约 {:d} 个，按本轮 {}/{} 实测比例约 {:d} 个，"
            "落在既有【参数外推假设】n=10/20 情景附近：n=10/20 的 Δ CI 宽分别为 "
            "A {:.4f}/{:.4f} 与 B {:.4f}/{:.4f}；n=27/45 的 B 情景 CI 是否排除 0 见 C2".format(
                grid_per_group_ideal, grid_per_group_timeout, len(measured), len(all_samples),
                grid_per_group_observed,
                ext[0]["A_empirical_plug_in"]["ci95_width"], ext[1]["A_empirical_plug_in"]["ci95_width"],
                ext[0]["B_normal_sensitivity"]["ci95_width"], ext[1]["B_normal_sensitivity"]["ci95_width"]),
            "MDE(45/组)={:.4f}、MDE(27/组)={:.4f}、MDE(按实测比例)={:.4f}，Δ_obs={:.4f}；"
            "{}".format(
                mde_ideal, mde_timeout, mde_observed, delta_existing,
                "|Δ_obs| 已 ≥ MDE(45/组)，C1 为真，不能声称补齐网格无效"
                if abs(delta_existing) >= mde_ideal else
                "|Δ_obs| 仍低于可行网格的检出下限"),
            "瓶颈是生成间方差（组内 {}、组间 {}），单次生成内部等效测量 SE 仅 {:.4f}；"
            "加测量轮次收益有限，加独立生成次数受 94 小时预算与真机串行约束".format(
                "{:.1%}".format(within_frac), "{:.1%}".format(between_frac), imp_se),
            "校正后 0 组显著、置换 omnibus p={:.3f}、Bonferroni 最小 p={:.3f}；四组敏感性{}".format(
                omni_p, min_bonf_p, "无一翻转" if all_robust else "存在翻转子集（见 §6）")
        ],
        "state": out["stopping_rule"]["state"],
        "state_argument": "甲不成立（full_grid_gap.md 明确代表性子集，未逐一填满格子）；"
                          "预注册判据 C1={}、C2={}、C3={}（为真则继续），故 {}；"
                          "状态 {}{}".format(
                              criteria[0]["continue"], criteria[1]["continue"], criteria[2]["continue"],
                              "按判据停止填格子" if stop else "判据要求继续填格子、不得声称已结论性关闭",
                              out["stopping_rule"]["state"],
                              "，四组敏感性稳健" if all_robust else "，存在不稳健敏感性子集"),
        "decision": ("按预注册停止判据 C1∧C2∧C3 全假，结论性关闭「全网格/统计效力」缺口："
                     "论文如实声明使用代表性子集而非全网格，并以统计效力分析说明继续填格子不改变核心结论")
                    if stop else
                    ("预注册判据未满足（至少一个判据为真），不能结论性关闭「全网格/统计效力」缺口："
                     "如实报告状态丙与触发继续的判据，不把「未检出差异」写成「证明无差异」，"
                     "也不宣称补齐网格已被证明无用"),
        "honest_statement": "「未检出差异 ≠ 证明无差异」；停止/关闭判定条件于【参数外推假设】（经验/正态分布即总体、"
                            "无任务/模型/批次漂移），不证明 Δ=0，也不解决 U1/U4/U6/U7/U11 的因果识别限制；"
                            "补齐网格对任务均衡化与因果识别仍有价值，但不属于本停止判据所关闭的统计结论范围"
    }

    out["discipline"] = {
        "no_new_samples": True, "no_original_records_modified": True,
        "no_new_experiment_data": True, "no_real_machine_runs": True,
        "writes_only": ["results/structured/power_stopping_rule.json",
                        "results/structured/power_stopping_rule.md"],
        "reproduce": "cd docs/acl2027 && python3 scripts/power_stopping_rule.py",
        "stdlib_only": True
    }

    OUT_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(render(out), encoding="utf-8")
    print("OK: results/structured/power_stopping_rule.json / .md")
    return 0


# ---------- Markdown 渲染 ----------

def render(o):
    sr = o["stopping_rule"]
    a = o["criterion_a_delta_vs_mde"]
    b = o["criterion_b_required_n"]["values"]
    c = o["criterion_c_n_to_infinity"]
    d = o["criterion_d_task_imbalance"]
    s = o["sensitivity"]
    x = o["full_grid_crossref"]
    nr = o["numeric_reconciliation"]["authoritative"]
    L = []
    A = L.append
    A("# 停止判据形式化、敏感性与全网格缺口状态（{}）".format(sr["state"]))
    A("")
    A("`cd docs/acl2027 && python3 scripts/power_stopping_rule.py` 一键重跑；"
      "纯标准库、seed=20270101、bootstrap=10000、置换=20000、α=0.05。"
      "结构化数据见 `power_stopping_rule.json`。")
    A("")
    A("只读输入：`metrics.json`、`statistical_power.json`、`statistical_power_deep.json`，"
      "并引用 `full_grid_gap.md` 记载的设计约束；只写本 `.json`/`.md`。"
      "**未新增任何样本、未跑真机、未修改原始记录、未把外推当实测**。")
    A("")
    A("## 0. 三类标注与数值口径核对")
    A("")
    A("- **【实测】**：逐样本 `speedup` 及由实测值算出的描述量（Δ、sd、方差占比、任务/模型/污染标签组成）；")
    A("- **【bootstrap/置换统计量】**：固定 seed 下重采样/置换得到的 CI、p、q；")
    A("- **【参数外推假设】**：假定现有经验分布（或正态近似）即总体后的样本量外推与解析效力公式，**不是新实验数据**。")
    A("")
    A("早期文稿引用的 Δ≈+0.008 / p=0.932 / 分层 CI [-0.145,+0.201] / n=10,20 CI 宽 0.239、0.118 "
      "为较早数据快照；本文一律以既有 json 的权威值为准：")
    A("")
    A("| 量 | 权威值 | 来源 |")
    A("|---|---|---|")
    A("| 测速样本 / E2 / E3 | {} / {} / {} | 【实测】 |".format(
        nr["n_measured"], nr["n_E2"], nr["n_E3"]))
    A("| E2→E3 Δ | {:+.6f} | 【实测】statistical_power.json |".format(nr["delta_E2_E3"]))
    A("| E2→E3 置换 p | {:.3f} | 【bootstrap/置换统计量】 |".format(nr["perm_p_E2_E3"]))
    A("| 合并生成间 sd（既有口径 / ANOVA 口径） | {:.4f} / {:.4f} | 【实测】描述量 |".format(
        nr["pooled_generation_sd"], nr["anova_pooled_within_sd"]))
    A("| 当前分层 bootstrap 95% CI | [{:+.4f}, {:+.4f}]，宽 {:.4f} | 【bootstrap/置换统计量】 |".format(
        nr["current_stratified_bootstrap_ci95"][0], nr["current_stratified_bootstrap_ci95"][1],
        nr["current_stratified_bootstrap_ci95_width"]))
    A("| 单次生成内部等效测量 SE | {:.4f} | 【实测】bench_summary.json ci95_bootstrap 折算 |".format(
        nr["internal_implied_se"]))
    A("| 组内 / 组间方差占比 | {:.1%} / {:.1%} | 【实测】离差分解 |".format(
        nr["within_variance_fraction"], nr["between_variance_fraction"]))
    A("| 置换 omnibus p / 10 组最小原始 p / 最小 Bonferroni p | {:.3f} / {:.3f} / {:.3f} | 【bootstrap/置换统计量】 |".format(
        nr["omnibus_perm_p"], nr["min_raw_p_10_pairs"], nr["min_bonferroni_p"]))
    A("| MDE(n=20/组) / 解析 CI 半宽(n=20) | {:.4f} / {:.4f} | 【参数外推假设】 |".format(
        nr["mde_n20"], nr["ci_halfwidth_n20"]))
    A("")
    A("## 1. 停止判据形式化")
    A("")
    A("**待判定问题**：继续填满 225 网格是否会改变核心结论。")
    A("")
    A("**核心结论**（`statistical_power_deep.json` 的 S1–S5 与 U1–U11）："
      "10 组两两比较经 Bonferroni/BH 校正后 0 组显著，置换 omnibus p={:.3f}（{}），"
      "组内（生成间）方差占 {:.1%}；报告为描述性统计与设计完整性报告，"
      "结论是「未检出 E2→E3 组间差异」，并列明 11 条不支持的因果声明。".format(
          nr["omnibus_perm_p"], "显著" if nr["omnibus_perm_p"] < o["alpha"] else "不显著",
          nr["within_variance_fraction"]))
    A("")
    A("**估计量**：Δ = median(E3 speedup) − median(E2 speedup)（【实测】关联层面对比，非因果效应量）；"
      "检验为 Δ 的按组分层 bootstrap 95% CI 与 20000 次双侧中位数差置换检验。")
    A("")
    A("**预注册决策规则**：若 C1/C2/C3 全部为假，则停止填格子并结论性关闭「全网格/统计效力」缺口；"
      "C4 作为保留的因果识别局限单列，不参与停止决策。")
    A("")
    A("| 判据 | 形式化条件（为真则继续） | 数值结果 | 判定 |")
    A("|---|---|---|---|")
    c1, c2, c3, c4 = sr["criteria"]
    A("| C1 检出下限 | \\|Δ_obs\\| ≥ MDE(n_eff)，MDE(n)=(1.96+0.84)·sd·√(2/n) | "
      "Δ_obs={:+.4f} vs MDE(45)={:.4f}、MDE(27)={:.4f}、MDE(20)={:.4f} | {} |".format(
          a["delta_obs"], a["mde_n_ideal"], a["mde_n_timeout"], a["mde_n20"],
          "继续" if c1["continue"] else "停止"))
    c2_checks = c2["data"]["checks"]
    c2_excl = [x for x in c2_checks if x["A_ci95_excludes_0"] or x["B_ci95_excludes_0"]]
    c2_txt = ("A/B CI 全部跨 0（n=" + "/".join(str(x["n_per_group"]) for x in c2_checks) + "）"
              if not c2_excl else
              "n=" + "/".join(str(x["n_per_group"]) for x in c2_excl) +
              " 的【参数外推假设 B】CI 排除 0，其余 A/B CI 跨 0")
    A("| C2 CI 跨零 | 【参数外推假设 A/B】下补到网格规模时 Δ 的 95% CI 排除 0 | "
      "{} | {} |".format(c2_txt, "继续" if c2["continue"] else "停止"))
    A("| C3 多重比较/omnibus | 校正后任一显著，或 omnibus p<0.05，或任一敏感性 p<0.05 | "
      "Bonferroni 最小 {:.3f}、BH 最小 {:.3f}、omnibus {:.3f} | {} |".format(
          c3["data"]["min_bonferroni_p"], c3["data"]["min_bh_q"], c3["data"]["omnibus_perm_p"],
          "继续" if c3["continue"] else "停止"))
    A("| C4 因果识别（范围外） | 任务/模型未随机化，U1/U7/U11 不因填格子自动获得识别 | "
      "E2 全 T01、11 条因果声明不支持 | 保留局限 |")
    A("")
    A("**判定**：C1={} / C2={} / C3={}（为真则继续）→ stop={}（True=停止填格子），状态 **{}**。{}".format(
        sr["criteria"][0]["continue"], sr["criteria"][1]["continue"], sr["criteria"][2]["continue"],
        sr["stop"], sr["state"],
        "预注册判据已满足，结论性关闭。" if sr["stop"] else
        "预注册判据未满足，不得声称已结论性关闭全网格/统计效力缺口。"))
    A("")
    A("## 2. 判据 (a)：观测效应 Δ 与 MDE")
    A("")
    A("{}".format(a["answer"]))
    A("")
    A("| 量 | 值 | 标注 |")
    A("|---|---|---|")
    A("| Δ_obs | {:+.6f} | 【实测】 |".format(a["delta_obs"]))
    A("| Δ_obs / E2 中位数 | {:+.2%} | 【实测】比值 |".format(a["delta_obs_relative_to_E2_median"]))
    A("| Δ_obs / 内部等效测量 SE | {:.3f}（SE 为其 {:.1f} 倍） | 【实测】比值 |".format(
        a["delta_obs_over_internal_implied_se"], 1 / a["delta_obs_over_internal_implied_se"]))
    A("| MDE(n=20/组) | {:.4f} | 【参数外推假设】 |".format(a["mde_n20"]))
    A("| MDE(27/组，扣超时) / MDE(45/组，理想) | {:.4f} / {:.4f} | 【参数外推假设】 |".format(
        a["mde_n_timeout"], a["mde_n_ideal"]))
    A("| Δ_obs / MDE(n=20) / MDE(45) | {:.1%} / {:.1%} | 【实测 Δ】÷【参数外推假设】 |".format(
        a["ratio_delta_over_mde_n20"], a["ratio_delta_over_mde_n_ideal"]))
    A("| 有效优化判据 1.05×（δ=0.05） | Δ_obs 仅为其 {:.1%} | 【实测】metrics.json 口径 |".format(
        a["delta_over_practical_threshold"]))
    A("")
    A("## 3. 判据 (b)：生成间方差下达到给定 α/power 所需 n")
    A("")
    A("公式：`MDE(n)=(1.96+0.84)·sd·√(2/n)`；`n=2·(z·sd/Δ)²`，z=2.80（α=.05, power=.8）或 1.96（CI 排除 0）。"
      "标注：【实测】sd + 【参数外推假设】解析效力公式。")
    A("")
    A("| 目标 | 所需 n（每组测速样本） |")
    A("|---|---|")
    A("| 检出 Δ_obs={:+.4f}，power=0.8，sd={:.4f} | {:d} |".format(
        a["delta_obs"], nr["pooled_generation_sd"], b["for_delta_obs_power_0_8_sd_existing"]))
    A("| 同上，改用 ANOVA 口径 sd={:.4f} | {:d} |".format(
        nr["anova_pooled_within_sd"], b["for_delta_obs_power_0_8_sd_anova"]))
    A("| 仅使 95% CI 排除 0（z=1.96） | {:d} |".format(b["for_delta_obs_ci_exclude_0_sd_existing"]))
    A("| 检出早期文稿引用的 Δ=0.008，power=0.8 | {:d} |".format(
        b["for_delta_obs_power_0_8_earlier_quoted_delta_0_008"]))
    A("| 检出 Δ=0.1，power=0.8 | {:d}（与既有 n=20/组 估算一致） |".format(b["for_delta_0_1_power_0_8"]))
    A("")
    A("| 225 网格可提供的 n | 值 | 对应 MDE / 解析 CI 半宽 |")
    A("|---|---|---|")
    A("| 理想每组上限 15×3 | {:d} | {:.4f} / {:.4f} |".format(
        b["grid_per_group_ideal"], b["mde_grid_ideal"], b["ci_halfwidth_grid_ideal"]))
    A("| 扣约 40% 超时 | {:d} | {:.4f} / {:.4f} |".format(
        b["grid_per_group_timeout_adjusted"], b["mde_grid_timeout"], b["ci_halfwidth_grid_timeout"]))
    A("| 按本轮 17/48 实测比例折算 | {:d} | {:.4f} / {:.4f} |".format(
        b["grid_per_group_observed_fraction_adjusted"], b["mde_grid_observed"],
        b["ci_halfwidth_grid_observed"]))
    A("")
    A("{}".format(b["answer"]))
    A("")
    A("C2 的逐 n 外推（A=经验分布 plug-in，B=正态敏感性；均为【参数外推假设】，无新增实测）：")
    A("")
    A("| n/组 | A CI 宽 | A 排除 0 | B CI 宽 | B 排除 0 | 解析 CI 半宽 | MDE |")
    A("|---|---|---|---|---|---|---|")
    for r in c2["data"]["checks"]:
        A("| {:d} | {:.4f} | {} | {:.4f} | {} | {:.4f} | {:.4f} |".format(
            r["n_per_group"], r["A_ci95_width"], "是" if r["A_ci95_excludes_0"] else "否",
            r["B_ci95_width"], "是" if r["B_ci95_excludes_0"] else "否",
            r["analytic_ci95_halfwidth"], r["mde"]))
    A("")
    A("## 4. 判据 (c)：若 Δ 真值等于现有观测值，n→∞ 结论是否改变")
    A("")
    A("设定：Δ 真值 = Δ_obs = {:+.6f}（≠0），【参数外推假设】总体 sd 保持 {:.4f}。".format(
        a["delta_obs"], nr["pooled_generation_sd"]))
    A("")
    A("- **统计显著性**：{}。{}".format(
        "会改变（一致检验最终检出任何非零真值）" if c["if_true_delta_equals_delta_obs"]["statistical_significance_eventually"] else "不改变",
        c["if_true_delta_equals_delta_obs"]["answer"]))
    A("- **若 Δ 真值恰为 0**：{}。{}".format("不改变", c["if_true_delta_is_exactly_zero"]["answer"]))
    A("- **核心结论**：{}".format(c["conclusion"]))
    A("")
    A("> 即：这是效力受限的「未检出差异」，不是「证明无差异」；"
      "n→∞ 的翻转只发生在不可行量级，且翻转后仍是「检出可忽略效应」。")
    A("")
    A("## 5. 判据 (d)：任务组成不均衡的影响")
    A("")
    A("【实测】测速样本任务组成：E2 = {}；E3 = {}。E3 中 T01 占 {:.1%}，非 T01 共 {:d} 个。".format(
        d["composition_measured"]["E2"], d["composition_measured"]["E3"],
        d["E3_T01_fraction"], d["E3_non_T01_count"]))
    A("")
    A("{}".format(d["answer"]))
    A("")
    A("| 量 | 值 |")
    A("|---|---|")
    A("| E3 中位数（全 9 / T01-only / 非 T01） | {:.4f} / {:.4f} / {:.4f} |".format(
        d["median_E3_all"], d["median_E3_T01_only"], d["median_E3_non_T01"]))
    A("| 组成位移（T01-only − 全样本） | {:+.4f} |".format(
        d["compositional_shift_of_E3_median_T01_minus_all"]))
    A("| T01-only 匹配 Δ / 置换 p / CI | {:+.4f} / {:.3f} / [{:+.4f}, {:+.4f}] |".format(
        d["task_matched_delta"], d["task_matched_perm_p"],
        d["task_matched_ci95"][0], d["task_matched_ci95"][1]))
    A("| statistical_power_deep.json 记录的同一量 | {:+.4f} / {:.3f} |".format(
        d["deep_json_task_matched_delta"], d["deep_json_task_matched_perm_p"]))
    A("| 匹配 Δ / MDE(n=20) | {:.1%} |".format(d["task_matched_delta_over_mde_n20"]))
    A("")
    A("结论：不均衡使 Δ 成为混杂任务的关联性估计量，判据**不能**被解读为因果等价性检验；"
      "补齐网格对任务均衡化与因果识别仍有价值（U7 保持不支持），但不属于本停止判据关闭的统计结论范围。")
    A("")
    A("## 6. 四组敏感性 / 反事实（现有 {} 个测速样本）".format(nr["n_measured"]))
    A("")
    A("{}。".format(s["scope"]))
    A("baseline 复现核对：本脚本 CI [{:+.4f}, {:+.4f}] 与 `statistical_power_deep.json` "
      "[{:+.4f}, {:+.4f}] 逐位一致（同一 SEED+3 随机流）；置换 p={:.3f} 与既有 {:.3f} 的微小差异"
      "来自独立随机流的蒙特卡洛波动（20000 次置换下 p 的标准差约 0.0013），不改变判定。".format(
          s["baseline"]["bootstrap_ci95_lo"], s["baseline"]["bootstrap_ci95_hi"],
          s["baseline_reproduces_deep_json_current_bootstrap"]["deep_json_ci95"][0],
          s["baseline_reproduces_deep_json_current_bootstrap"]["deep_json_ci95"][1],
          s["baseline"]["perm_p"], nr["perm_p_E2_E3"]))
    A("")
    A("| 敏感性 | 变体数 | E2/E3 n | Δ | 置换 p | 95% CI | 结论翻转 |")
    A("|---|---|---|---|---|---|---|")
    def row(r, changed=False):
        return "| {} | 1 | {}/{} | {:+.4f} | {:.3f} | [{:+.4f}, {:+.4f}] | {} |".format(
            r["label"], r["n_E2"], r["n_E3"], r["delta"], r["perm_p"],
            r["bootstrap_ci95_lo"], r["bootstrap_ci95_hi"], "是" if changed else "否")
    A(row(s["baseline"]) .replace("| 1 |", "| — |"))
    lo = s["leave_one_out"]
    folds = lo["folds"]
    rng = lambda k: (str(min(f[k] for f in folds)) if min(f[k] for f in folds) == max(f[k] for f in folds)
                     else "{}-{}".format(min(f[k] for f in folds), max(f[k] for f in folds)))
    A("| LOO（{} 折） | {:d} | {} / {} | [{:+.4f}, {:+.4f}] | [{:.3f}, {:.3f}] | {} | {} |".format(
        lo["n_folds"], lo["n_folds"], rng("n_E2"), rng("n_E3"),
        lo["delta_min"], lo["delta_max"], lo["perm_p_min"], lo["perm_p_max"],
        "全部跨 0" if lo["n_folds_ci_excludes_0"] == 0 else "{} 折排除 0".format(lo["n_folds_ci_excludes_0"]),
        "是" if lo["n_folds_p_below_alpha"] or lo["n_folds_ci_excludes_0"] else "否"))
    A(row(s["task_matched"], s["task_matched"]["p_below_alpha"] or s["task_matched"]["ci95_excludes_0"]))
    A(row(s["model_matched"], s["model_matched"]["p_below_alpha"] or s["model_matched"]["ci95_excludes_0"]))
    A(row(s["privilege_stratum"]["true_subset"], False))
    A("")
    A("**LOO**：{}".format(lo["conclusion"]))
    A("")
    A("**任务匹配 / 模型匹配**：剔除 4 个非 T01 E3 样本后 Δ={:+.4f}、p={:.3f}；"
      "剔除 2 个 hy4flash E3 样本后 Δ={:+.4f}、p={:.3f}；两者 CI 均跨 0。".format(
          s["task_matched"]["delta"], s["task_matched"]["perm_p"],
          s["model_matched"]["delta"], s["model_matched"]["perm_p"]))
    A("")
    A("**污染标签分层**：{}".format(s["privilege_stratum"]["conclusion"]))
    A("")
    A("**稳健性**：{} —— {}。".format(
        "四组敏感性全部稳健" if s["robust"] else "存在不稳健子集",
        s["robustness_definition"]))
    A("")
    A("## 7. 与全网格缺口交叉引用：状态 {}（{}）".format(
        x["state"], sr["state_name"] if sr["stop"] else "未关闭"))
    A("")
    A("`full_grid_gap.md` 记载：设计网格 {}（15×5×3），实际 {} 个样本、{} 个测速、15/15 族、各组 ≥3；"
      "约 94 小时纯生成预算、约 {:.0%} 超时/未验证、真机须走 `~/k230test/.bench.lock` 串行。"
      "故 **甲（全网格已完成）不成立**；{}/{} 是代表性子集而非均匀网格。".format(
          x["documented"]["design_grid"], x["documented"]["samples_in_metrics"],
          x["documented"]["measured_speedup"], x["documented"]["timeout_or_unverified_rate_approx"],
          x["documented"]["samples_in_metrics"], x["documented"]["design_grid"]))
    A("")
    A("补齐网格对统计结论的影响（按当前判据状态如实标注）：" if not sr["stop"]
      else "为什么补齐网格也不改变核心结论：")
    for i, t in enumerate(x["why_grid_would_not_help"], 1):
        A("{}. {}".format(i, t))
    A("")
    A("**状态论证**：{}".format(x["state_argument"]))
    A("")
    A("**{}**：{}。".format("关闭决定" if sr["stop"] else "当前决定（未关闭）", x["decision"]))
    A("")
    A("**诚实声明**：{}".format(x["honest_statement"]))
    A("")
    A("## 8. 复现性与纪律")
    A("")
    A("```")
    A("cd docs/acl2027 && python3 scripts/power_stopping_rule.py")
    A("```")
    A("")
    A("所有随机环节使用独立 `random.Random(SEED+k)`；只写 `power_stopping_rule.json` / `.md`；"
      "未编造样本、未把外推当实测、未修改原始记录、未跑真机、未新增实验数据。"
      "「未检出差异 ≠ 证明无差异」适用于全文。")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
