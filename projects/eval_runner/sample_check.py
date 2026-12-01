# -*- coding: utf-8 -*-
"""按 Skill 与问题类别排序历史运行，生成人工抽检清单。

python -m projects.eval_runner.sample_check \
  --run data/runs/eval/dsv4f/reviewagent/20261201-114852 \
  --out data/runs/eval/dsv4f/sample_check.jsonl --limit 20
"""

import argparse
import json
import random
from pathlib import Path


def load_jobs(root: Path) -> list[dict]:
    stamps = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not stamps:
        raise SystemExit(f"没有运行目录: {root}")
    latest = stamps[-1]
    jobs = [json.loads(p.read_text(encoding="utf-8")) for p in latest.glob("*/*.job.json")]
    print(f"{root.name}: 使用 {latest.name}，{len(jobs)} 份文档", flush=True)
    return jobs


def main():
    parser = argparse.ArgumentParser(description="生成人工抽检清单")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    jobs = load_jobs(Path(args.run))
    rows = []
    for job in jobs:
        path = (job.get("work_dir") or "")
        text = ""
        if path:
            uploads = Path(path) / "uploads"
            files = list(uploads.glob("*.txt")) if uploads.is_dir() else []
            if files:
                text = files[0].read_text(encoding="utf-8")
        for finding in job.get("findings") or []:
            offset = finding.get("char_offset")
            start = max(0, offset - 300) if isinstance(offset, int) else 0
            end = start + 900
            rows.append({
                "doc_id": job.get("doc_id"),
                "skill_used": finding.get("skill_used"),
                "chapter": finding.get("chapter"),
                "rule_ref": finding.get("rule_ref"),
                "source": finding.get("source"),
                "review_confidence": finding.get("review_confidence"),
                "original_text": finding.get("original_text"),
                "problem": finding.get("problem"),
                "suggestion": finding.get("suggestion"),
                "context": text[start:end],
                "verdict": "",
                "note": "",
            })
    random.seed(args.seed)
    sample = random.sample(rows, min(args.limit, len(rows)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in sample:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"抽检 {len(sample)}/{len(rows)} 条 -> {out}", flush=True)


if __name__ == "__main__":
    main()