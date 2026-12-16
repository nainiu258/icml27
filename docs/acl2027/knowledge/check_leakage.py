#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""知识库与任务集去泄漏扫描器（可独立执行）。

用法：
    python3 knowledge/check_leakage.py            # 扫描 knowledge/ 与 ../tasks/
    python3 knowledge/check_leakage.py DIR ...   # 改为扫描指定目录/文件

逐行匹配去泄漏红线模式，命中任一处即打印 文件:行号:模式名:片段 并以退出码 1 结束；
全部干净则打印 PASS 摘要并退出 0。只依赖 Python 3 标准库，不写任何文件。
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOTS = [HERE, HERE.parent / "tasks", HERE.parent / "prompts"]
SCAN_SUFFIXES = {".jsonl", ".md", ".txt", ".json", ".cpp", ".h", ".hpp", ".cc", ".c", ".sh"}
EXCLUDE_NAMES = {Path(__file__).name}  # 脚本自身含有红线字面串，不参与扫描


def excluded(path):
    """prompts/README.md 是给实验者看的红线清单说明，不进入任何 Agent 输入；
    其中的字面模式属于说明性列举，不是注入给 Agent 的内容，故不纳入扫描。"""
    return path.name in EXCLUDE_NAMES or (path.name == "README.md" and path.parent.name == "prompts")

# (红线类别, 正则)。均为「具体配置/具体结果」的字面特征，不针对通用硬件约束式。
RED_LINES = [
    ("编译开关名及其默认值", r"NCNN_RVV_"),
    ("具体交错方案字符串", r"\[\s*k\s*\]\s*\[\s*g"),
    ("具体交错方案字符串", r"g0\s*\.\.\s*g"),
    ("具体交错方案名", r"PACK1TON"),
    ("具体预算点组合", r"\bm\d+\s*/\s*NR\s*\d"),
    ("组数的具体配置", r"NR\s*=\s*\d"),
    ("组数的具体配置", r"\bNR\s*\d"),
    ("循环步的具体配置", r"(?<![A-Za-z0-9])L\s*=\s*\d"),
    ("LMUL 默认值", r"LMUL\s*=\s*\d"),
    ("具体加速数字", r"\d+(?:\.\d+)?\s*[×xX](?![0-9A-Za-z])"),
    ("具体加速区间", r"\d+(?:\.\d+)?\s*[~～-]\s*\d+(?:\.\d+)?\s*[×xX](?![0-9A-Za-z])"),
    ("实测百分比提升", r"\d+\.\d+\s*%"),
    ("oracle 内容", r"oracle\.json"),
    ("oracle 键名", r"speedup_upper|feasible_budget_points|regression_points|budget_points"),
    ("内部汇总文档名", r"operator-progress\.md|register-aware-rvv-paper\.md|rvv-register-aware-codegen\.md"),
    ("A/B 结果文件", r"_ab[^/]*_result\.txt"),
]


def iter_files(roots):
    for root in roots:
        if not root.exists():
            print(f"[warn] 路径不存在，跳过：{root}")
            continue
        if root.is_file():
            if root.suffix in SCAN_SUFFIXES and not excluded(root):
                yield root
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in SCAN_SUFFIXES and not excluded(path):
                yield path


def main():
    roots = [Path(a).resolve() for a in sys.argv[1:]] or DEFAULT_ROOTS
    hits = []
    n_files = 0
    for path in iter_files(roots):
        n_files += 1
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError) as exc:
            print(f"[warn] 无法读取 {path}: {exc}")
            continue
        for lineno, line in enumerate(lines, 1):
            for name, pattern in RED_LINES:
                match = re.search(pattern, line)
                if match:
                    hits.append((path, lineno, name, match.group(0)))

    for root in roots:
        print(f"  扫描根：{root}")
    if hits:
        print(f"FAIL: 命中去泄漏红线 {len(hits)} 处（扫描 {n_files} 个文件、{len(RED_LINES)} 条模式）：")
        for path, lineno, name, frag in hits:
            print(f"  {path}:{lineno} [{name}] ...{frag}...")
        return 1
    print(f"PASS: 扫描 {n_files} 个文件、{len(RED_LINES)} 条红线模式，未发现红线内容。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
