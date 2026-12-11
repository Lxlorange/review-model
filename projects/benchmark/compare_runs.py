# -*- coding: utf-8 -*-
"""对比两次运行的成本与结果差异。

python -m projects.benchmark.compare_runs \
  --a data/runs/eval/lora/reviewagent_baseline/baseline \
  --b data/runs/eval/lora/reviewagent/pipeline
"""

import argparse
import json
import statistics
from pathlib import Path

from projects.benchmark.documents import load_jobs


def load(root: Path) -> dict:
    """取 root 下最新的 stamp 目录，避免多次运行混在一起。"""
    if list(root.glob("*/*.job.json")):
        selected = root
    else:
        stamps = sorted(path for path in root.glob("*") if list(path.glob("*/*.job.json")))
        if not stamps:
            raise SystemExit(f"没有找到 *.job.json: {root}")
        selected = stamps[-1]
    jobs = load_jobs(selected)
    print(f"使用 {selected}，{len(jobs)} 份文档", flush=True)
    return {"jobs": jobs, "path": str(selected)}


def cost(jobs: dict) -> dict:
    prompts = [int((job.get("usage") or {}).get("prompt_tokens") or 0) for job in jobs.values()]
    completes = [int((job.get("usage") or {}).get("completion_tokens") or 0) for job in jobs.values()]
    latencies = [float(job.get("latency_s") or 0) for job in jobs.values()]
    return {
        "documents": len(jobs),
        "prompt_tokens": sum(prompts),
        "completion_tokens": sum(completes),
        "total_tokens": sum(prompts) + sum(completes),
        "mean_prompt_tokens": statistics.mean(prompts) if prompts else 0,
        "mean_latency_s": statistics.mean(latencies) if latencies else 0,
        "failures": sum(1 for job in jobs.values() if not job.get("parsed")),
    }


def findings_of(job: dict) -> list[dict]:
    return [item for item in (job.get("findings") or []) if isinstance(item, dict)]


def text_key(item: dict) -> tuple:
    return (
        str(item.get("chapter") or "").strip(),
        str(item.get("original_text") or "").strip(),
        str(item.get("problem") or "").strip()[:40],
    )


def overlap(a: dict, b: dict) -> dict:
    common = set(a) & set(b)
    a_only = set(a) - set(b)
    b_only = set(b) - set(a)
    return {
        "documents": len(common),
        "a_findings": sum(len(findings_of(a[doc])) for doc in common),
        "b_findings": sum(len(findings_of(b[doc])) for doc in common),
        "shared": sum(len({text_key(x) for x in findings_of(a[doc])}
                          & {text_key(x) for x in findings_of(b[doc])}) for doc in common),
        "a_only_docs": len(a_only), "b_only_docs": len(b_only),
        "a_median_findings": statistics.median([len(findings_of(a[d])) for d in common]) if common else 0,
        "b_median_findings": statistics.median([len(findings_of(b[d])) for d in common]) if common else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="对比两次审查运行")
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    a, b = load(Path(args.a)), load(Path(args.b))
    result = {
        "a": a["path"], "b": b["path"],
        "cost_a": cost(a["jobs"]), "cost_b": cost(b["jobs"]),
        "overlap": overlap(a["jobs"], b["jobs"]),
    }
    ca, cb = result["cost_a"], result["cost_b"]
    if ca["total_tokens"]:
        result["token_ratio_b_over_a"] = cb["total_tokens"] / ca["total_tokens"]
    if ca["mean_latency_s"]:
        result["latency_ratio_b_over_a"] = cb["mean_latency_s"] / ca["mean_latency_s"]
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()