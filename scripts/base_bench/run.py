# -*- coding: utf-8 -*-
"""基模对比入口。

用法（在仓库根目录，填好 config 里的 api_key 后再运行）：

    python scripts/base_bench/run.py --config scripts/base_bench/config.example.json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.base_bench.client import RequestPolicy, run_all
from scripts.base_bench.metrics import summarize
from scripts.base_bench.preprocess import load_uploads
from scripts.base_bench.prompts import (
    SKILL_NAMES,
    build_messages,
    load_gb11,
    load_skills,
    load_system_prompt,
)
from scripts.base_bench.report import _pct, render
from scripts.base_bench.store import RunStore, job_key


def _endpoints(config):
    usable = []
    for item in config["models"]:
        if not str(item.get("api_key", "")).strip():
            print(f"跳过 {item.get('id')}：未填 api_key")
            continue
        usable.append(item)
    return usable


def _cfg(config, key, cast, default):
    value = config.get(key)
    return cast(value) if value is not None else default


def _resolve_resume(output_root, name):
    """把 --resume 的运行目录名解析为 data/bench 下的目录名；空串表示最近一次。"""
    root = Path(output_root)
    if name:
        if not (root / name).is_dir():
            raise SystemExit(f"--resume 指定的运行目录不存在：{root / name}")
        return name
    runs = sorted([p for p in root.glob("*") if p.is_dir()])
    if not runs:
        raise SystemExit(f"没有可续跑的运行目录：{root}")
    return runs[-1].name


def _secs(value):
    return "—" if value is None else f"{value:.1f}s"


def _print_summary(summary):
    models = summary["models"]
    if not models:
        return
    agreement = summary["agreement"]
    print("\n模型对比（与 metrics.json 同源）：")
    print("指标  |  " + "  |  ".join(models))
    rows = [
        ("Skill 覆盖", "skill_coverage", _pct),
        ("可解析率", "parse_rate", _pct),
        ("错误率", "error_rate", _pct),
        ("原文可回溯率", "grounding_rate", _pct),
        ("字段齐全率", "field_complete_rate", _pct),
        ("章条号外泄率", "clause_number_leak_rate", _pct),
        ("思考泄漏率", "thinking_leak_rate", _pct),
        ("疑似误报率", "absent_false_alarm_rate", _pct),
        ("时延中位", "latency_p50_s", _secs),
        ("发现条数", "findings", str),
    ]
    for label, key, fmt in rows:
        cells = "  |  ".join(fmt(models[m].get(key)) for m in models)
        print(f"{label}  |  {cells}")
    if agreement.get("reference"):
        print(f"Jaccard 参照：{agreement['reference']}")
        for m in models:
            jv = models[m].get("jaccard_vs_reference")
            if jv is not None:
                print(f"  {m}: {_pct(jv)}")


def main():
    parser = argparse.ArgumentParser(description="用生产 Skill 对比候选基模")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        help="续跑：复用 data/bench 下最近一次运行目录并跳过已完成请求，可指定运行目录名",
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = config["paths"]
    budgets = config["budgets"]
    policy = RequestPolicy(
        timeout=_cfg(config, "timeout", int, 120),
        max_tokens=_cfg(config, "max_tokens", int, 4096),
        retries=_cfg(config, "retries", int, 2),
        retry_sleep=_cfg(config, "retry_sleep", float, 2.0),
    )

    documents = load_uploads(ROOT / paths["uploads"], max_docs=int(config.get("max_docs") or 0))
    skills = load_skills(ROOT / paths["skills"])
    system_prompt = load_system_prompt(ROOT / paths["agent_py"])
    gb11 = load_gb11(ROOT / paths["gb11"])
    endpoints = _endpoints(config)
    if not documents:
        raise SystemExit("uploads 中没有可用 txt")
    if not endpoints:
        raise SystemExit("没有填 api_key 的模型")

    store = RunStore(
        ROOT / paths["output"],
        stamp=_resolve_resume(ROOT / paths["output"], args.resume) if args.resume is not None else None,
    )
    existing_jobs = store.load_jobs() if args.resume is not None else []
    done = {job_key(job["model_id"], job["doc_id"], job["skill"]) for job in existing_jobs}
    reference_id = next((item["id"] for item in endpoints if item.get("reference")), None)

    def message_builder(doc, skill):
        return build_messages(doc, skill, system_prompt, gb11, budgets)

    new_jobs = run_all(
        endpoints,
        documents,
        skills,
        message_builder,
        budgets,
        workers=int(config.get("workers") or 8),
        max_rounds=int(config.get("max_rounds") or 4),
        book=gb11,
        policy=policy,
        skip=done,
    )
    jobs = existing_jobs + new_jobs
    gold = None
    if config.get("gold"):
        gold = json.loads((ROOT / config["gold"]).read_text(encoding="utf-8"))

    for job in new_jobs:
        store.save_job(job)
    by_doc = {}
    for job in jobs:
        by_doc.setdefault(job["doc_id"], []).append(job)
    for doc_id, rows in by_doc.items():
        store.save_document_view(doc_id, rows)

    summary = summarize(documents, jobs, SKILL_NAMES, gold, reference_id)
    store.write_json("metrics.json", summary)
    store.write_json(
        "manifest.json",
        {
            "documents": [doc.doc_id for doc in documents],
            "models": [item["id"] for item in endpoints],
            "skills": SKILL_NAMES,
            "reference": reference_id,
        },
    )
    html_path = store.save_html(render(documents, jobs, summary, SKILL_NAMES))
    print(html_path)
    _print_summary(summary)


if __name__ == "__main__":
    main()
