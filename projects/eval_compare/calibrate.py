# -*- coding: utf-8 -*-
"""多轮运行共识与噪声底，用于校准集。

    cd projects/eval_compare
    python calibrate.py \
      --run-dir ../../data/runs/eval/qwen/<stamp1>/qwen3.8-27b \
      --run-dir ../../data/runs/eval/qwen/<stamp2>/qwen3.8-27b \
      --run-dir ../../data/runs/eval/qwen/<stamp3>/qwen3.8-27b \
      --candidate-dir ../../data/runs/eval/production/<stamp>/production \
      --limit 20

输出：每篇的 stable/union 共识、run-to-run 噪声底、候选模型对 stable/union 的 P/R/F1。
"""

import argparse
import json
import statistics
from pathlib import Path

import compare

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT.parents[1]
DEFAULT_SPLIT = ROOT / "data/inputs/prod_review/splits/train_306.jsonl"
DEFAULT_OUT = ROOT / "data/runs/eval/compare/calibration"


def load_docs(split_path, limit=0, only_doc=""):
    rows = [json.loads(line) for line in Path(split_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if only_doc:
        rows = [r for r in rows if r.get("doc_id") == only_doc]
    return rows[:limit] if limit else rows


def load_run(model_dir, doc_id):
    path = Path(model_dir) / f"{doc_id}.job.json"
    if not path.is_file():
        return []
    return compare.parse_job(path)[0]


def _rep(members):
    def score(f):
        return sum(1 for k in ("chapter", "quote", "problem", "suggestion") if str(f.get(k) or "").strip())
    return max(members, key=lambda f: (score(f), len(str(f.get("problem") or ""))))


def cluster_runs(runs, threshold, mode):
    clusters = []
    for run_idx, findings in enumerate(runs):
        for f in findings:
            best, best_score = None, 0.0
            for ci, c in enumerate(clusters):
                if run_idx in c["runs"]:
                    continue
                s = compare._score(c["rep"], f, threshold, mode)
                if s > best_score:
                    best, best_score = ci, s
            if best is not None and best_score >= threshold:
                c = clusters[best]
                c["members"].append(f)
                c["runs"].add(run_idx)
                c["rep"] = _rep(c["members"])
            else:
                clusters.append({"members": [f], "runs": {run_idx}, "rep": f})
    return clusters


def summarize(pairs):
    if not pairs:
        return {}
    return {
        "pairs": len(pairs),
        "precision_mean": round(statistics.mean(x[0] for x in pairs), 4),
        "recall_mean": round(statistics.mean(x[1] for x in pairs), 4),
        "f1_mean": round(statistics.mean(x[2] for x in pairs), 4),
    }


def evaluate_candidate(candidate, reference, threshold, mode):
    if not candidate or not reference:
        return {}
    matched = compare.match_findings(reference, candidate, threshold, mode)
    precision = len(matched) / len(candidate)
    recall = len(matched) / len(reference)
    return {
        "candidate": len(candidate),
        "reference": len(reference),
        "matched": len(matched),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(compare._f1(precision, recall), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="多轮运行共识 / 噪声底 / 候选对比")
    parser.add_argument("--run-dir", action="append", required=True,
                        help="同一模型的运行目录，可重复；每个目录含 <doc_id>.job.json")
    parser.add_argument("--candidate-dir", default="", help="候选模型运行目录（可选）")
    parser.add_argument("--split", default=str(DEFAULT_SPLIT))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--doc", default="")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--match-mode", choices=("hybrid", "key", "text"), default="hybrid")
    parser.add_argument("--stable-min", type=int, default=2,
                        help="K 轮中出现至少几次算 stable；默认 2")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    rows = load_docs(args.split, args.limit, args.doc)
    noise_text, noise_hybrid = [], []
    per_doc = []
    stable_counts, union_counts = [], []

    for row in rows:
        doc_id = row["doc_id"]
        runs = [load_run(d, doc_id) for d in args.run_dir]
        runs = [r for r in runs if r]
        if len(runs) < 2:
            continue

        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                for mode, bucket in (("text", noise_text), ("hybrid", noise_hybrid)):
                    m = compare.match_findings(runs[i], runs[j], args.threshold, mode)
                    p = len(m) / len(runs[j])
                    r = len(m) / len(runs[i])
                    bucket.append((p, r, compare._f1(p, r)))

        clusters = cluster_runs(runs, args.threshold, args.match_mode)
        stable = [c["rep"] for c in clusters if len(c["runs"]) >= args.stable_min]
        union = [c["rep"] for c in clusters]
        stable_counts.append(len(stable))
        union_counts.append(len(union))

        item = {"doc_id": doc_id, "runs": len(runs), "stable": len(stable), "union": len(union)}
        if args.candidate_dir:
            cand = load_run(args.candidate_dir, doc_id)
            item["candidate_vs_stable"] = evaluate_candidate(cand, stable, args.threshold, args.match_mode)
            item["candidate_vs_union"] = evaluate_candidate(cand, union, args.threshold, args.match_mode)
        per_doc.append(item)

    result = {
        "docs": len(per_doc),
        "runs_per_doc": len(args.run_dir),
        "threshold": args.threshold,
        "match_mode": args.match_mode,
        "noise_text": summarize(noise_text),
        "noise_hybrid": summarize(noise_hybrid),
        "stable_mean": round(statistics.mean(stable_counts), 2) if stable_counts else 0,
        "union_mean": round(statistics.mean(union_counts), 2) if union_counts else 0,
        "per_doc": per_doc,
    }
    for label in ("candidate_vs_stable", "candidate_vs_union"):
        vals = [d[label] for d in per_doc if d.get(label)]
        if vals:
            result[f"{label}_mean"] = {
                k: round(statistics.mean(v[k] for v in vals), 4)
                for k in ("precision", "recall", "f1")
            }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_doc"}, ensure_ascii=False, indent=2))
    print(f"json -> {out / 'calibration.json'}")


if __name__ == "__main__":
    main()
