# -*- coding: utf-8 -*-
"""并集饱和试验：同一批输入跑 N 轮，按「位置 + Skill」聚类看并集增长。

    python -m projects.tools.saturation --rounds 8 --out data/runs/saturation

每轮调用 `projects.reviewagent.review`，输出到 `<out>/round_XX/`，
最后汇总到 `<out>/saturation.json` 与 `union.jsonl`。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "projects/tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "projects/tools"))


def load_env(path: Path) -> None:
    import os
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def run_round(index: int, inputs: Path, out_root: Path, extra: list[str]) -> dict:
    target = out_root / f"round_{index:02d}"
    if (target / "outputs").is_dir() and list((target / "outputs").glob("*.jsonl")):
        print(f"  第 {index} 轮已存在，跳过", flush=True)
        return {"round": index, "reused": True}
    cmd = [sys.executable, "-m", "projects.reviewagent.review",
           "--input", str(inputs), "--out", str(target)] + extra
    started = time.perf_counter()
    print(f"  第 {index} 轮开始", flush=True)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                            text=True, encoding="utf-8", errors="replace", env=env)
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        print(f"  第 {index} 轮失败：{result.stderr[-400:]}", flush=True)
        return {"round": index, "status": "failed", "error": result.stderr[-400:]}
    tail = [l for l in (result.stdout or "").splitlines()
            if "分段" in l or "完成" in l]
    for line in tail[-4:]:
        print(f"    {line.strip()}", flush=True)
    return {"round": index, "status": "ok", "seconds": round(elapsed, 1)}


def collect(round_dir: Path) -> dict[str, list[dict]]:
    """一轮的 finding，按文档分。"""
    out: dict[str, list[dict]] = {}
    for path in sorted((round_dir / "outputs").glob("*.jsonl")):
        doc_id = path.stem
        findings = []
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            for item in row["prediction_json"].get("findings") or []:
                findings.append(item)
        out[doc_id] = findings
    return out


def main():
    parser = argparse.ArgumentParser(description="并集饱和试验")
    parser.add_argument("--input", default="data/inputs/docx_sources/three_docs.jsonl")
    parser.add_argument("--out", default="data/runs/saturation")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--no-verify", action="store_true", default=True)
    parser.add_argument("--vision", action="store_true", default=True)
    parser.add_argument("--pause", type=int, default=60, help="轮间隔秒数")
    args = parser.parse_args()

    load_env(ROOT / "projects/eval_runner/.env")
    inputs = ROOT / args.input
    out_root = ROOT / args.out
    out_root.mkdir(parents=True, exist_ok=True)

    extra = []
    if args.no_verify:
        extra.append("--no-verify")
    if args.vision:
        extra.append("--vision")

    print(f"输入 {inputs}", flush=True)
    print(f"轮数 {args.rounds}，每轮间隔 {args.pause}s，参数 {extra}", flush=True)

    records = []
    for index in range(1, args.rounds + 1):
        records.append(run_round(index, inputs, out_root, extra))
        if index < args.rounds:
            time.sleep(args.pause)

    # 聚类
    from union_saturation_lib import cluster_rounds
    runs = []
    for index in range(1, args.rounds + 1):
        directory = out_root / f"round_{index:02d}"
        if (directory / "outputs").is_dir():
            runs.append(collect(directory))
    curve, rows = cluster_rounds(runs, ROOT)

    summary = {
        "input": args.input,
        "rounds": len(runs),
        "curve": curve,
        "union_total": curve[-1]["union"] if curve else 0,
        "records": records,
    }
    (out_root / "saturation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out_root / "union.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n=== 饱和曲线 ===", flush=True)
    print(f"{'N':>3}{'并集':>8}{'新增':>7}{'增幅':>8}", flush=True)
    for point in curve:
        growth = point.get("growth")
        print(f"{point['n']:>3}{point['union']:>8}{point['added']:>7}"
              f"{('' if growth is None else f'{growth:+.1%}'):>8}", flush=True)
    print(f"\n最终并集 {summary['union_total']} 条", flush=True)
    print(f"明细 {out_root / 'union.jsonl'}", flush=True)


if __name__ == "__main__":
    main()