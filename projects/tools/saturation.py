# -*- coding: utf-8 -*-
"""并集饱和试验：同一批输入跑 N 轮，按「位置 + Skill」聚类看并集增长。

    python -m projects.tools.saturation --rounds 8 --out data/runs/saturation

每轮调用 `projects.reviewagent.review`，输出到 `<out>/round_XX/`，
最后汇总到 `<out>/saturation.json` 与 `union.jsonl`。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "projects/tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "projects/tools"))


from projects.reviewagent import review
from union_saturation_lib import cluster_rounds, collect_round, snapshot_text


def freeze_config(out_root, hashes, args, settings):
    files = [Path(__file__), Path(__file__).with_name("union_saturation_lib.py"),
             Path(__file__).with_name("visual_check.py"), Path(__file__).with_name("render.py"),
             Path(review.__file__), *sorted(review.SRC.glob("core/*.py")),
             *sorted((review.SRC.parent / "skills").glob("*.md"))]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    endpoints = json.loads(review.PROFILES.read_text(encoding="utf-8"))
    profile = endpoints["profiles"]["dsv4f"]
    config = {
        "inputs": hashes, "skills": list(review.ALL_SKILLS), "index_radius": 3000,
        "pipeline_sha256": digest.hexdigest(), "settings": settings,
        "profile": profile,
        "context_tokens": profile.get("context_tokens", endpoints["context_tokens"]),
        "reserve_tokens": profile.get("reserve_tokens", endpoints["reserve_tokens"]),
        "verify": not args.no_verify, "vision": True, "vision_policy": "model_requested",
        "vision_model": os.environ.get("VL_MODEL_NAME", ""),
    }
    path = out_root / "baseline.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise SystemExit("配置、代码或输入已改变，请为新基线指定独立的 --out")
    elif any(out_root.glob("round_*")):
        raise SystemExit("此目录已有未记录基线的历史轮次，请指定新的 --out")
    else:
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def complete_round(directory, inputs):
    records = sorted(directory.glob("run_*.json"))
    if not records:
        return False
    try:
        record = json.loads(records[-1].read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    items = record["items"]
    if {item.get("doc_id") for item in items} != set(inputs):
        return False
    for item in items:
        key = item["doc_id"]
        path = directory / "outputs" / f"{key}.jsonl"
        snapshot = directory / "work" / key / f"{key}.md"
        if (item.get("input_sha256") != inputs[key] or not path.is_file() or not snapshot.is_file()
                or not item.get("segments") or not item["add_stats"]["calls"]
                or item.get("routing", {}).get("policy") != "full"
                or item["routing"]["selected_pairs"] != len(review.ALL_SKILLS) * item["segments"]
                or set(item.get("routed_skills", ())) != set(review.ALL_SKILLS)
                or item.get("status") == "failed" or item["vision"].get("errors", 0)
                or (record["vision"] and not item["vision"]["available"]
                    and item["vision"].get("status") != "not_requested")
                or item["add_stats"]["errors"] or item["sub_stats"]["errors"]):
            return False
        try:
            snapshot_text(snapshot, item["parsed_sha256"])
        except ValueError:
            return False
        with path.open(encoding="utf-8") as handle:
            if sum(bool(line.strip()) for line in handle) != item["segments"]:
                return False
    return {p.stem for p in (directory / "outputs").glob("*.jsonl")} == set(inputs)


def run_round(index: int, inputs: Path, out_root: Path, extra: list[str], hashes, settings) -> dict:
    target = out_root / f"round_{index:02d}"
    if complete_round(target, hashes):
        print(f"  第 {index} 轮已存在，跳过", flush=True)
        return {"round": index, "reused": True}
    cmd = [sys.executable, "-m", "projects.reviewagent.review",
           "--input", str(inputs), "--out", str(target)] + extra
    started = time.perf_counter()
    print(f"  第 {index} 轮开始", flush=True)
    env = {**os.environ, **settings}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                            text=True, encoding="utf-8", errors="replace", env=env)
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        print(f"  第 {index} 轮失败：{result.stderr[-400:]}", flush=True)
        raise SystemExit(f"第 {index} 轮失败：{(result.stderr or result.stdout)[-1000:]}")
    tail = [l for l in (result.stdout or "").splitlines()
            if "分段" in l or "完成" in l]
    for line in tail[-4:]:
        print(f"    {line.strip()}", flush=True)
    if not complete_round(target, hashes):
        raise SystemExit(f"第 {index} 轮未完整完成，请检查 {target} 的运行记录后用同一命令重试")
    return {"round": index, "status": "ok", "seconds": round(elapsed, 1)}


def write_summary(out_root, summary, rows):
    for name, content in (
        ("union.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)),
        ("saturation.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n"),
    ):
        target = out_root / name
        temp = target.with_suffix(".tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description="并集饱和试验")
    parser.add_argument("--input", default="data/inputs/docx_sources/three_docs.jsonl")
    parser.add_argument("--out", default="data/runs/saturation")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--pause", type=int, default=60, help="轮间隔秒数")
    args = parser.parse_args()
    if args.rounds < 1 or args.pause < 0:
        parser.error("--rounds must be positive and --pause must be nonnegative")

    config_path = Path(__file__).with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))["saturation"]
    for key, minimum in (("patience", 0), ("batch_segments", 1), ("batch_chars", 1)):
        value = config.get(key)
        if type(value) is not int or value < minimum:
            parser.error(f"{config_path}: saturation.{key} must be an integer >= {minimum}")
    patience = config["patience"]

    review.load_env_file(review.ENV_FILE)
    inputs = ROOT / args.input
    out_root = ROOT / args.out
    out_root.mkdir(parents=True, exist_ok=True)

    sources = review.collect_inputs(inputs)
    hashes = {s.stem: review.sha256_of(s) for s in sources}
    if not sources or len(hashes) != len(sources):
        raise SystemExit("输入必须包含至少一篇文档，且文档文件名不能重名")
    settings = {"DOCX_PARSER": "fodt", "SKILL_RULES": "full", "SEGMENT_GROUP_BY": "skill",
                "SEGMENT_PER_CALL": str(config["batch_segments"]), "SEGMENT_MAX_CHARS": str(config["batch_chars"]),
                "SEGMENT_MAX_TOKENS": "8192"}
    freeze_config(out_root, hashes, args, settings)
    extra = ["--profile", "dsv4f"]
    if args.no_verify:
        extra.append("--no-verify")

    print(f"输入 {inputs}", flush=True)
    print(f"轮数 {args.rounds}，每轮间隔 {args.pause}s，参数 {extra}", flush=True)

    existing_rounds = [int(p.name[6:]) for p in out_root.glob("round_*") if p.name[6:].isdigit()]
    last_existing = max(existing_rounds, default=0)
    if args.rounds < last_existing:
        parser.error(f"--rounds 不能小于此实验已启动的轮数 {last_existing}")
    records, runs, documents = [], [], {}
    quiet = 0
    for index in range(1, args.rounds + 1):
        records.append(run_round(index, inputs, out_root, extra, hashes, settings))
        runs.append(collect_round(out_root / f"round_{index:02d}", documents))
        curve, rows = cluster_rounds(runs, documents)
        quiet = quiet + 1 if index > 1 and curve[-1]["added"] == 0 else 0
        converged = bool(patience and quiet >= patience)
        summary = {"input": args.input, "rounds": index, "curve": curve, "union_total": len(rows),
                   "patience": patience, "zero_added_rounds": quiet,
                   "converged": converged, "records": records}
        if index >= last_existing:
            write_summary(out_root, summary, rows)
        print(f"  新增 {curve[-1]['added']}，累计 {len(rows)}，连续零新增 {quiet} 轮", flush=True)
        if converged and index >= last_existing:
            break
        if index < args.rounds and not (out_root / f"round_{index + 1:02d}").exists():
            time.sleep(args.pause)

    print("\n=== 饱和曲线 ===", flush=True)
    print(f"{'N':>3}{'并集':>8}{'新增':>7}{'增幅':>8}", flush=True)
    for point in curve:
        growth = point.get("growth")
        print(f"{point['n']:>3}{point['union']:>8}{point['added']:>7}"
              f"{('' if growth is None else f'{growth:+.1%}'):>8}", flush=True)
    print("达到零新增停止条件" if converged else "已到轮数上限，尚未判定收敛")
    print(f"\n最终并集 {summary['union_total']} 条", flush=True)
    print(f"明细 {out_root / 'union.jsonl'}", flush=True)


if __name__ == "__main__":
    main()