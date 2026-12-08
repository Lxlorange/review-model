# -*- coding: utf-8 -*-
"""确定性格式检查的命令行入口。规则实现在 core/format_rules.py。

    python -m projects.tools.format_check --path x.docx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects/reviewagent/src"))

from core.document import load  # noqa: E402
from core import format_rules  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="确定性格式检查")
    parser.add_argument("--path", required=True)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    doc = load(args.path)
    findings = format_rules.run(doc)
    print(f"{doc.source}  字符 {len(doc.text)}  块 {len(doc.blocks)}  "
          f"降级 {doc.degraded}")
    print(f"确定性规则命中 {len(findings)} 条\n")
    for item in findings[:40]:
        print(f"  [{item.char_start}] {item.skill:26} {item.problem[:56]}")
        print(f"      原文：{item.original_text[:70]!r}")
    if len(findings) > 40:
        print(f"  ... 另 {len(findings) - 40} 条")
    if args.json:
        Path(args.json).write_text(
            json.dumps([f.to_dict() for f in findings], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"\n已写 {args.json}")


if __name__ == "__main__":
    main()