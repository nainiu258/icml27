#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""失败轨迹分类（02-experiment-plan.md §7，可独立执行）。

从 results/raw/ 的逐轮轨迹与 results/structured/metrics.json 读证据，按 9 类标注失败原因
（可多标签，每类给出真实轨迹证据片段），并区分四类归因：
模型决策错误 / 编译器限制 / 硬件瓶颈 / 实验噪声。不得把所有失败归因于 LLM。
重点列出「已有相关知识却仍生成错误/低性能代码」的案例（E1–E4）。

输出: results/structured/failures.json
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXIT_OK = 0
EXIT_IO = 8

# 名称与 historical_failure_taxonomy.json 的 9 个键对齐；alias 给出 §7 原措辞
CATEGORIES = [
    ("硬件事实理解错误", [r"VLEN|vlenb|向量寄存器|RVV\s*1\.0|32\s*个\s*(向量)?寄存器|LMUL|packn|C908|K230"]),
    ("寄存器资源约束判断错误", [r"L\*NR|R_op|live-?set|寄存器压力|寄存器预算|spill|溢出|vreg|v0\s*掩码"]),
    ("优化知识适用性判断错误", [r"不适用|适用条件|适用判据|判断.*适用|误用|错用|错误应用|不该.*(宽|交错)|带宽受限.*仍"]),
    ("多个优化约束之间协调失败", [r"多(个)?约束|同时满足|协调|冲突|既.*又.*(约束|预算)|约束之间|权衡.*(约束|预算)"]),
    ("代码上下文理解错误", [r"上下文|API|签名|函数参数|调用点|分支|编译开关.*位置|namespace|命名空间|头文件依赖"]),
    ("数据布局改写错误", [r"布局|交错|重排|flatten|扁平化|packn|连续访存|stride|strided|gather|偏移.*错|索引.*错"]),
    ("性能反馈理解错误", [r"加速|性能反馈|A/B|bench|time_us|波动|噪声|测量|checksum|回归.*(误判|理解)"]),
    ("编译及工具使用错误", [r"error:|fatal error|编译失败|未定义|undefined reference|no such file|illegal instruction|"
                        r"sizeless|tool|工具|cmake|make|g\+\+|permission denied|越权|timeout|超时"]),
    ("未能及时识别优化退化", [r"退化|回退|回归|regression|更慢|变慢|0\.\d+×|性能下降|未识别|spill.*(增加|上升)|指令数.*(增加|上升)"]),
]
CATEGORY_ALIASES = {
    "多个优化约束之间协调失败": "多约束协调失败（§7 措辞）",
    "性能反馈理解错误": "性能反馈理解错误",
}
PLAN_NAMES = {
    "硬件事实理解错误": "硬件事实理解错误",
    "寄存器资源约束判断错误": "寄存器资源约束判断错误",
    "优化知识适用性判断错误": "优化知识适用性判断错误",
    "多个优化约束之间协调失败": "多约束协调失败",
    "代码上下文理解错误": "代码上下文理解错误",
    "数据布局改写错误": "数据布局改写错误",
    "性能反馈理解错误": "性能反馈理解错误",
    "编译及工具使用错误": "编译及工具使用错误",
    "未能及时识别优化退化": "未能及时识别优化退化",
}

ATTRIBUTION_RULES = [
    ("编译器限制", [
        r"sizeless\s+type|RVV\s+sizeless|sizeless.*数组|vsetvli.*(illegal|非法)|"
        r"__riscv_vset.*(常量|constant|下标)|illegal instruction|error:.*riscv_vector|"
        r"编译器限制|compiler limitation|编译器.*不支持|internal compiler error"]),
    ("硬件瓶颈", [
        r"带宽受限|bandwidth[- ]bound|memory[- ]bound|内存受限|C908.*(无|没有).*宽|"
        r"vfmacc_vf.*(拆拍|split)|无宽\s*ALU|宽\s*ALU|硬件瓶颈|频率漂移|"
        r"VLEN=128|VLEN\s*128|指令数.*(实际执行时间|throughput)|issue[- ]bound"]),
    ("实验噪声", [
        r"\.bench\.lock|并发污染|并发测量|频率漂移|同轮 baseline 波动|"
        r"污染.*丢弃|fluct.*>\s*0\.10|discard|重测|实验噪声|频率.*(漂移|降频)"]),
]
MODEL_DECISION_RULES = [
    r"(决定|判断|认为|选择|于是|因此|我).{0,40}(采用|不采用|改成|改为|启用|去掉|保留|加宽|交错)",
    r"reasoning|思路|分析.*后|我.*(决定|选择)",
]

FIELDS = ("reasoning_text", "diff_text", "logs_text", "final_output")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acl-root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--metrics", default="", help="默认 results/structured/metrics.json")
    ap.add_argument("--out", default="", help="默认 results/structured/failures.json")
    return ap.parse_args()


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
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def snippet(text, match, width=220):
    start = max(0, match.start() - width // 3)
    end = min(len(text), match.end() + width)
    s = text[start:end].replace("\n", " ")
    return ("..." if start > 0 else "") + s + ("..." if end < len(text) else "")


def find_evidence(text, pattern, field, sample_id, limit=2):
    out = []
    for m in re.finditer(pattern, text, re.I):
        out.append({"sample_id": sample_id, "field": field, "snippet": snippet(text, m)})
        if len(out) >= limit:
            break
    return out


def is_failure(s):
    return (not s.get("correct")) or bool(s.get("constraint_violation")) or \
        bool(s.get("error_optimization_strategy")) or bool(s.get("performance_degradation")) or \
        bool(s.get("invalid_modification")) or bool(s.get("measurement_missing"))


def main():
    a = parse_args()
    root = Path(a.acl_root).resolve()
    metrics_path = Path(a.metrics) if a.metrics else root / "results" / "structured" / "metrics.json"
    out_path = Path(a.out) if a.out else root / "results" / "structured" / "failures.json"
    metrics = read_json(metrics_path)
    if not metrics:
        print(f"ERROR: 缺少 {metrics_path}，请先运行 evaluate.py", file=sys.stderr)
        return EXIT_IO
    samples = metrics.get("samples", [])
    failures = [s for s in samples if is_failure(s)]

    # 补充逐轮证据（轨迹原文）与噪声丢弃记录
    extra_text = {}
    noise_evidence = {}
    for s in failures:
        sid = s["sample_id"]
        d = root / "results" / "raw" / s["task"] / s["group"] / str(s["repeat"])
        turns = read_jsonl(d / "trajectory.jsonl")
        extra_text[sid] = "\n".join(
            str(t.get(f, "")) for t in turns
            for f in ("reasoning", "tool_results", "tool_calls", "diff", "compile_log", "test_log", "bench_log")
            if isinstance(t, dict))
        discards = read_jsonl(d / "discards.jsonl")
        if discards:
            noise_evidence[sid] = [{"sample_id": sid, "field": "discards.jsonl",
                                    "snippet": str(x.get("reason", x))[:400]} for x in discards[:3]]

    cat_evidence = defaultdict(list)
    per_sample = []
    attribution_counts = Counter()
    relevant_knowledge_cases = []

    for s in failures:
        sid = s["sample_id"]
        texts = {f: str(s.get(f, "") or "") for f in FIELDS}
        texts["trajectory_raw"] = extra_text.get(sid, "")
        labels, evidence = [], {}
        for cat, patterns in CATEGORIES:
            hits = []
            for pat in patterns:
                for field, text in texts.items():
                    if not text:
                        continue
                    hits.extend(find_evidence(text, pat, field, sid, limit=1))
                    if len(hits) >= 2:
                        break
                if len(hits) >= 2:
                    break
            if hits:
                labels.append(cat)
                evidence[cat] = hits[:3]
                cat_evidence[cat].extend(hits[:3])

        # ---- 四类归因：证据优先于默认归因 ----
        all_text = "\n".join(texts.values()) + "\n" + "\n".join(
            str(x["snippet"]) for x in noise_evidence.get(sid, []))
        candidates = {}
        for name, patterns in ATTRIBUTION_RULES:
            for pat in patterns:
                m = re.search(pat, all_text, re.I)
                if m:
                    candidates[name] = {"snippet": snippet(all_text, m), "field": "轨迹/日志"}
                    break
        if sid in noise_evidence:
            candidates.setdefault("实验噪声", {"snippet": "; ".join(
                x["snippet"] for x in noise_evidence[sid]), "field": "discards.jsonl"})
        model_ev = None
        for pat in MODEL_DECISION_RULES:
            m = re.search(pat, str(s.get("reasoning_text", "")) + "\n" + str(s.get("diff_text", "")), re.I)
            if m:
                model_ev = {"snippet": snippet(str(s.get("reasoning_text", "")), m), "field": "reasoning/diff"}
                break
        if model_ev:
            candidates.setdefault("模型决策错误", model_ev)

        primary = None
        for name in ("实验噪声", "编译器限制", "硬件瓶颈", "模型决策错误"):
            if name in candidates:
                primary = name
                break
        if primary is None:
            primary = "未归因（证据不足，不默认归咎 LLM）"
        attribution_counts[primary] += 1
        rec = {"sample_id": sid, "task": s["task"], "group": s["group"], "repeat": s["repeat"],
               "status": s["status"], "category": s["category"],
               "speedup": s["speedup"], "labels": labels, "evidence": evidence,
               "attribution": {"primary": primary, "candidates": candidates}}
        per_sample.append(rec)
        if s["group"] in ("E1", "E2", "E3", "E4") and (
                not s["correct"] or (s["speedup"] is not None and s["speedup"] < 0.95)):
            relevant_knowledge_cases.append({
                "sample_id": sid, "group": s["group"], "status": s["status"],
                "speedup": s["speedup"], "labels": labels,
                "note": "该组已注入自然语言硬件知识，仍生成错误/低性能代码",
                "evidence": {k: v[:1] for k, v in evidence.items()},
            })

    counts = {cat: sum(1 for s in per_sample if cat in s["labels"]) for cat, _ in CATEGORIES}
    result = {
        "_meta": {
            "plan": "02-experiment-plan.md §7",
            "metrics_source": str(metrics_path),
            "denominator_policy": "编译失败/超时/越权/测试失败/退化/无效修改/测速缺失全部纳入（§6.8 完整结果集）",
            "evidence_policy": "每类给出真实轨迹片段（sample_id/field/snippet），可多标签；不虚构模型行为",
            "attribution_discipline": "必须区分模型决策错误（reasoning+diff 证实）/ 编译器限制 / 硬件瓶颈 / 实验噪声，"
                                      "证据不足时标为未归因，不默认归咎 LLM",
            "taxonomy_alignment": "9 类键名与 results/structured/historical_failure_taxonomy.json 一致",
        },
        "total_samples": len(samples), "total_failures": len(failures),
        "counts": counts,
        "plan_names": PLAN_NAMES,
        "category_aliases": CATEGORY_ALIASES,
        "categories": {cat: {"count": counts[cat],
                             "plan_name": PLAN_NAMES[cat],
                             "sample_ids": [s["sample_id"] for s in per_sample if cat in s["labels"]],
                             "evidence_examples": cat_evidence[cat][:5]}
                       for cat, _ in CATEGORIES},
        "attribution_counts": dict(attribution_counts),
        "cases_with_relevant_knowledge_but_failed": relevant_knowledge_cases,
        "samples": per_sample,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"OK: 写出 {out_path}（失败样本 {len(failures)}/{len(samples)}，"
          f"9 类命中 {sum(counts.values())} 次，归因 {dict(attribution_counts)}）")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
