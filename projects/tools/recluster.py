# -*- coding: utf-8 -*-
"""用已跑完的轮次重算饱和曲线，不调用任何 API。

    python -m projects.tools.recluster --run data/runs/saturation
    python -m projects.tools.recluster --run data/runs/saturation_one --out data/runs/saturation_one/recalc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects/tools"))

from union_saturation_lib import cluster_rounds  # noqa: E402


def collect(round_dir: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for path in sorted((round_dir / "outputs").glob("*.jsonl")):
        findings = []
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            for item in row["prediction_json"].get("findings") or []:
                findings.append(item)
        out[path.stem] = findings
    return out


def main():
    parser = argparse.ArgumentParser(description="重算饱和曲线")
    parser.add_argument("--run", required=True, help="含 round_XX 的目录")
    parser.add_argument("--out", default="", help="输出目录，默认写回 --run")
    parser.add_argument("--judge", action="store_true", help="用裁判模型做语义去重")
    args = parser.parse_args()

    run_root = ROOT / args.run if not Path(args.run).is_absolute() else Path(args.run)
    out_root = (ROOT / args.out if args.out and not Path(args.out).is_absolute()
                else Path(args.out) if args.out else run_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rounds = sorted(p for p in run_root.glob("round_*")
                    if (p / "outputs").is_dir())
    if not rounds:
        raise SystemExit(f"{run_root} 下没有 round_XX/outputs")

    runs = [collect(directory) for directory in rounds]
    judge = None
    if args.judge:
        from semantic_judge import Judge
        judge = Judge()
        print(f"语义去重：裁判模型 {judge.model}", flush=True)
    curve, rows = cluster_rounds(runs, ROOT, judge=judge)
    if judge is not None:
        judge.finish()

    print(f"轮数 {len(runs)}")
    print(f"{'N':>3}{'并集':>8}{'新增':>7}{'增幅':>8}")
    for point in curve:
        growth = point.get("growth")
        print(f"{point['n']:>3}{point['union']:>8}{point['added']:>7}"
              f"{('' if growth is None else f'{growth:+.1%}'):>8}")

    (out_root / "saturation.json").write_text(
        json.dumps({"rounds": len(runs), "curve": curve,
                    "union_total": curve[-1]["union"] if curve else 0},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out_root / "union.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    from collections import Counter
    dist = Counter(int(r["agreement"].split("/")[0]) for r in rows)
    print(f"\n并集 {len(rows)} 条")
    print("按出现轮数：", dict(sorted(dist.items(), reverse=True)))
    print(f"明细 {out_root / 'union.jsonl'}")


if __name__ == "__main__":
    main()