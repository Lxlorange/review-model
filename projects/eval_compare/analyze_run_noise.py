# -*- coding: utf-8 -*-
"""用历史 production 多次运行估计 run-to-run 噪声。

    cd projects/eval_compare
    python analyze_run_noise.py --limit 100
    python analyze_run_noise.py --out ../data/runs/eval/compare/run_noise.json

历史结果在 data/inputs/prod_review/tasks/runs/<doc>_runN_trajectory.json，
findings 从 report_save 的工具参数里取。
"""

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import compare

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT.parents[1]
DEFAULT_RUNS = ROOT / "data/inputs/prod_review/tasks/runs"


def load_findings(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for step in data.get("trajectory") or []:
        if step.get("tool_name") != "report_save":
            continue
        args = step.get("tool_arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if isinstance(args, dict):
            out.extend(args.get("findings") or [])
    return [compare._normalize_finding(f) for f in out if isinstance(f, dict)]


def collect(runs_dir, limit=0):
    docs = defaultdict(dict)
    for path in sorted(Path(runs_dir).glob("*_run*_trajectory.json")):
        m = re.match(r"(.+)_run(\d+)_trajectory\.json$", path.name)
        if not m:
            continue
        docs[m.group(1)][int(m.group(2))] = path
    items = sorted(docs.items())
    return items[:limit] if limit else items


def pair_metrics(fs_a, fs_b, threshold, mode):
    matched = compare.match_findings(fs_a, fs_b, threshold, mode)
    precision = len(matched) / len(fs_b) if fs_b else 0.0
    recall = len(matched) / len(fs_a) if fs_a else 0.0
    return precision, recall, compare._f1(precision, recall)


def summarize(pairs):
    if not pairs:
        return {}
    return {
        "pairs": len(pairs),
        "precision_mean": round(statistics.mean(p[0] for p in pairs), 4),
        "precision_median": round(statistics.median(p[0] for p in pairs), 4),
        "recall_mean": round(statistics.mean(p[1] for p in pairs), 4),
        "recall_median": round(statistics.median(p[1] for p in pairs), 4),
        "f1_mean": round(statistics.mean(p[2] for p in pairs), 4),
        "f1_median": round(statistics.median(p[2] for p in pairs), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="历史 production 多次运行的噪声估计")
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    docs = collect(args.runs_dir, args.limit)
    by_mode = {"text": [], "hybrid": [], "key": []}
    doc_pairs = 0
    for doc_id, runs in docs:
        findings = [(i, load_findings(runs[i])) for i in sorted(runs)]
        findings = [(i, fs) for i, fs in findings if fs]
        if len(findings) < 2:
            continue
        doc_pairs += 1
        for a in range(len(findings)):
            for b in range(a + 1, len(findings)):
                for mode in by_mode:
                    by_mode[mode].append(
                        pair_metrics(findings[a][1], findings[b][1], args.threshold, mode)
                    )

    result = {
        "docs": doc_pairs,
        "threshold": args.threshold,
        "modes": {mode: summarize(pairs) for mode, pairs in by_mode.items()},
    }
    print(f"docs with >=2 nonempty runs: {doc_pairs}")
    print(f"{'mode':8s} {'pairs':>6s} {'P_mean':>7s} {'R_mean':>7s} {'F1_mean':>8s} {'F1_med':>7s}")
    for mode, stats in result["modes"].items():
        print(f"{mode:8s} {stats.get('pairs', 0):6d} "
              f"{stats.get('precision_mean', 0):7.3f} {stats.get('recall_mean', 0):7.3f} "
              f"{stats.get('f1_mean', 0):8.3f} {stats.get('f1_median', 0):7.3f}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"json -> {out}")


if __name__ == "__main__":
    main()
