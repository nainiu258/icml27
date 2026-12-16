#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""填充 prompts/<GROUP>.md 的 6 个占位符（可独立执行）。

用法:
  render_prompt.py --task T01 --group E3 --out <path>/prompt.md

填充规则见 prompts/README.md §1：
  {TASK_ID} 目录名；{GOAL}/{SCOPE}/{TEST}/{BENCH} 为 tasks/<ID>/ 下四个 md 全文；
  {KNOWLEDGE}: E0 空；E1 K-doc.jsonl；E2 K-plain.jsonl；E3 K-cond.jsonl；
               E4 K-cond.jsonl 全部 text + K-adapt.md 全文（筛选流程段）。
知识条目按文件顺序取每行 JSON 的 text 字段，换行拼接。

只写 --out 指定文件（调用方限定在 results/raw/ 下），不修改 prompts/ 或 tasks/。
"""
import argparse
import json
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_CONTRACT = 3

PLACEHOLDERS = ["{TASK_ID}", "{GOAL}", "{SCOPE}", "{TEST}", "{BENCH}", "{KNOWLEDGE}"]
GROUPS = {
    "E0": [],
    "E1": ["K-doc.jsonl"],
    "E2": ["K-plain.jsonl"],
    "E3": ["K-cond.jsonl"],
    "E4": ["K-cond.jsonl", "K-adapt.md"],
    # 反馈消融组：知识段与 E3 完全相同，仅 prompt 第 5 节反馈设置不同
    "E3-fb-on": ["K-cond.jsonl"],
    "E3-fb-off": ["K-cond.jsonl"],
}


def load_jsonl_text(path):
    texts = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno} 非法 JSONL: {exc}") from exc
        if "text" not in obj:
            raise ValueError(f"{path}:{lineno} 缺少 text 字段")
        texts.append(str(obj["text"]))
    return "\n".join(texts)


def build_knowledge(root, group):
    parts = []
    for name in GROUPS[group]:
        path = root / "knowledge" / name
        if not path.exists():
            raise FileNotFoundError(f"缺少知识文件: {path}")
        if path.suffix == ".jsonl":
            parts.append(load_jsonl_text(path))
        else:
            parts.append(path.read_text(encoding="utf-8"))
    return "\n".join(p for p in parts if p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="T01..T15")
    ap.add_argument("--group", required=True, choices=sorted(GROUPS))
    ap.add_argument("--out", required=True, help="渲染后的 prompt 输出路径")
    ap.add_argument("--acl-root", default=str(Path(__file__).resolve().parent.parent),
                    help="docs/acl2027 根目录")
    a = ap.parse_args()

    root = Path(a.acl_root).resolve()
    task_dir = root / "tasks" / a.task
    tpl = root / "prompts" / f"{a.group}.md"
    if not tpl.exists():
        print(f"ERROR: 缺少 prompt 模板 {tpl}", file=sys.stderr)
        return EXIT_CONTRACT
    text = tpl.read_text(encoding="utf-8")
    missing = [p for p in PLACEHOLDERS if p not in text]
    if missing:
        print(f"ERROR: {tpl} 缺少占位符 {missing}", file=sys.stderr)
        return EXIT_CONTRACT

    values = {"{TASK_ID}": a.task}
    for ph, fname in (("{GOAL}", "goal.md"), ("{SCOPE}", "scope.md"),
                      ("{TEST}", "test.md"), ("{BENCH}", "bench.md")):
        path = task_dir / fname
        if not path.exists():
            print(f"ERROR: 缺少任务信息文件 {path}", file=sys.stderr)
            return EXIT_CONTRACT
        values[ph] = path.read_text(encoding="utf-8")
    try:
        values["{KNOWLEDGE}"] = build_knowledge(root, a.group)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_CONTRACT

    for ph, val in values.items():
        text = text.replace(ph, val)

    # 去泄漏静态护栏：渲染后的 prompt 不得携带 oracle / 内部汇总文档 / 其他任务目录
    forbidden = ["oracle.json", "operator-progress.md", "register-aware-rvv-paper.md",
                 "rvv-register-aware-codegen.md"]
    hits = [f for f in forbidden if f in text]
    if hits:
        print(f"ERROR: 渲染后的 prompt 命中去泄漏红线 {hits}，拒绝启动 Agent", file=sys.stderr)
        return EXIT_CONTRACT

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"OK: 已渲染 {a.group}/{a.task} prompt -> {out} "
          f"（知识段 {len(values['{KNOWLEDGE}'])} 字符，占位符 {len(PLACEHOLDERS)} 个）")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
