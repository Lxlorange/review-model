"""Recompute paired L1 repair scores from saved semantic judgments."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .common import read_jsonl, write_json
from .metrics import counts, repair_metrics, sum_repairs


def compare(evaluated):
    models = ("base", "lora")
    indexed = {}
    for model in models:
        rows = evaluated[model]
        indexed[model] = {row["sample_id"]: row for row in rows}
        if not rows or len(indexed[model]) != len(rows):
            raise ValueError(f"{model}: missing records or duplicate sample_id")
    base, lora = (indexed[m] for m in models)
    if base.keys() != lora.keys():
        raise ValueError("Base and LoRA sample_id sets differ")
    identities = {(r["run_id"], r["judge_id"]) for rows in evaluated.values() for r in rows}
    if len(identities) != 1:
        raise ValueError("records must share the same run and judge")
    run_id, judge_id = identities.pop()
    groups = {m: defaultdict(list) for m in models}
    excluded = {}
    for key, left in base.items():
        right = lora[key]
        if (left["gt_findings"], left["meta"]) != (right["gt_findings"], right["meta"]):
            raise ValueError(f"{key}: inconsistent GT or metadata")
        if left["judge_status"] != "ok" or right["judge_status"] != "ok":
            excluded[key] = {m: indexed[m][key]["judge_status"] for m in models}
            continue
        skill = left["meta"].get("skill_id") or "unknown"
        for model in models:
            c = counts(indexed[model][key])
            groups[model][skill].append(repair_metrics(c["g"], c["p"], c["M"], c["A"]))
    def summarize(rows):
        return {"samples": len(rows), **sum_repairs(rows)}
    return {"primary_metric": "repair_f1", "run_id": run_id, "judge_id": judge_id,
            "total_samples": len(base), "paired_samples": len(base) - len(excluded),
            "paired": {m: summarize([r for rows in groups[m].values() for r in rows]) for m in models},
            "by_skill": {m: {k: summarize(v) for k, v in sorted(groups[m].items())} for m in models},
            "status_counts": {m: dict(Counter(r["judge_status"] for r in evaluated[m])) for m in models},
            "by_prompt_length": {m: length_groups(evaluated[m]) for m in models},
            "excluded": excluded}


def length_groups(rows):
    groups = defaultdict(Counter)
    for row in rows:
        n = row.get("prompt_tokens")
        band = "unknown" if n is None else "<=8k" if n <= 8192 else "8k-16k" if n <= 16384 else ">16k"
        groups[band][row["judge_status"]] += 1
    return dict(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    evaluated = {m: read_jsonl(directory / f"evaluate_{m}.jsonl") for m in ("base", "lora")}
    result = compare(evaluated)
    target = directory / "repair_scores.json"
    write_json(target, result)
    print(target)
    for model, scores in result["paired"].items():
        print(model, scores)


if __name__ == "__main__":
    main()
