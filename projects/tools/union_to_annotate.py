# -*- coding: utf-8 -*-
"""把并集清单转成标注器能读的 manifest。

    python -m projects.tools.union_to_annotate --run data/runs/sat15
    python -m projects.tools.annotator --manifest data/runs/sat15/annotate/manifest.json

并集只是多轮去重的结果，原始文本在任一轮的 work 目录里。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="并集清单转标注器 manifest")
    parser.add_argument("--run", required=True, help="含 union.jsonl 与 round_XX 的目录")
    parser.add_argument("--out", default="", help="输出目录，默认 <run>/annotate")
    args = parser.parse_args()

    run_dir = ROOT / args.run if not Path(args.run).is_absolute() else Path(args.run)
    union_path = run_dir / "union.jsonl"
    if not union_path.is_file():
        raise SystemExit(f"缺少 {union_path}；先跑 recluster")

    out_dir = (ROOT / args.out if args.out and not Path(args.out).is_absolute()
               else Path(args.out) if args.out else run_dir / "annotate")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in union_path.open(encoding="utf-8") if line.strip()]
    print(f"并集 {len(rows)} 条")

    # 找每篇文档的解析文本：从任意一轮的 work 目录取
    # union.jsonl 可能在 recalc/ 之类子目录里，向上一级找 round_XX
    rounds = sorted(p for p in run_dir.glob("round_*") if (p / "work").is_dir())
    if not rounds and (run_dir.parent / "round_01").is_dir():
        run_dir = run_dir.parent
        rounds = sorted(p for p in run_dir.glob("round_*") if (p / "work").is_dir())
    if not rounds:
        raise SystemExit("找不到 round_XX/work，无法定位原文")

    by_doc: dict[str, list[dict]] = {}
    for row in rows:
        by_doc.setdefault(row["doc_id"], []).append(row)

    items = []
    for doc_id, doc_rows in sorted(by_doc.items()):
        # 解析文本：任一含该文档的 work 目录
        text_path = ""
        for rd in rounds:
            candidate = rd / "work" / doc_id / f"{doc_id}.md"
            if candidate.is_file():
                text_path = candidate
                break
        if not text_path:
            print(f"  警告：{doc_id} 找不到解析文本，跳过")
            continue

        findings = []
        for row in sorted(doc_rows, key=lambda r: r["char_start"]):
            findings.append({
                # 标注器读英文键；同时保留中文键便于人工阅读
                "original_text": row.get("original_text") or "",
                "problem": row.get("problem") or "",
                "suggestion": row.get("suggestion") or "",
                "判断": "违规",
                "所处位置": "",
                "问题原文": row.get("original_text") or "",
                "存在的问题": row.get("problem") or "",
                "修改建议": row.get("suggestion") or "",
                "规则依据": row.get("rule") or "",
                "skill_used": row.get("skill") or "",
                "char_offset": row.get("char_start"),
                "char_end": row.get("char_end"),
                # 并集独有的信息：出现在几轮里
                "agreement": row.get("agreement") or "",
                "rounds": row.get("rounds") or [],
                "source": row.get("source") or "",
            })

        findings_path = out_dir / f"{doc_id}.json"
        findings_path.write_text(json.dumps({
            "source": doc_id,
            "stats": {"union_rows": len(findings)},
            "findings": findings,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        items.append({
            "index": len(items) + 1,
            "input": str(text_path),
            "input_name": f"{doc_id}.docx",
            "parsed_text": str(text_path),
            "findings": str(findings_path),
            "status": "ok",
        })
        print(f"  {doc_id}: {len(findings)} 条")

    manifest = {
        "created_at": "",
        "tool": "union_to_annotate",
        "use_model": True,
        "count": len(items),
        "ok": len(items),
        "items": items,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"\nmanifest: {manifest_path}")
    print(f"启动：python -m projects.tools.annotator --manifest {manifest_path}")


if __name__ == "__main__":
    main()