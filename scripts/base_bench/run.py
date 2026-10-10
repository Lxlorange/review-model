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

from scripts.base_bench.client import run_all
from scripts.base_bench.metrics import summarize
from scripts.base_bench.preprocess import load_uploads
from scripts.base_bench.prompts import (
    SKILL_NAMES,
    build_messages,
    load_gb11,
    load_skills,
    load_system_prompt,
)
from scripts.base_bench.report import render
from scripts.base_bench.store import RunStore


def _endpoints(config):
    usable = []
    for item in config["models"]:
        if not str(item.get("api_key", "")).strip():
            print(f"跳过 {item.get('id')}：未填 api_key")
            continue
        usable.append(item)
    return usable


def main():
    parser = argparse.ArgumentParser(description="用生产 Skill 对比候选基模")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = config["paths"]
    budgets = config["budgets"]

    documents = load_uploads(ROOT / paths["uploads"], max_docs=int(config.get("max_docs") or 0))
    skills = load_skills(ROOT / paths["skills"])
    system_prompt = load_system_prompt(ROOT / paths["agent_py"])
    gb11 = load_gb11(ROOT / paths["gb11"])
    endpoints = _endpoints(config)
    if not documents:
        raise SystemExit("uploads 中没有可用 txt")
    if not endpoints:
        raise SystemExit("没有填 api_key 的模型")

    def message_builder(doc, skill):
        return build_messages(doc, skill, system_prompt, gb11, budgets)

    jobs = run_all(
        endpoints,
        documents,
        skills,
        message_builder,
        budgets,
        workers=int(config.get("workers") or 8),
        timeout=int(config.get("timeout") or 120),
        max_rounds=int(config.get("max_rounds") or 4),
        book=gb11,
    )
    gold = None
    if config.get("gold"):
        gold = json.loads((ROOT / config["gold"]).read_text(encoding="utf-8"))

    store = RunStore(ROOT / paths["output"])
    for job in jobs:
        store.save_job(job)
    by_doc = {}
    for job in jobs:
        by_doc.setdefault(job["doc_id"], []).append(job)
    for doc_id, rows in by_doc.items():
        store.save_document_view(doc_id, rows)

    summary = summarize(documents, jobs, SKILL_NAMES, gold)
    store.write_json("metrics.json", summary)
    store.write_json(
        "manifest.json",
        {
            "documents": [doc.doc_id for doc in documents],
            "models": [item["id"] for item in endpoints],
            "skills": SKILL_NAMES,
        },
    )
    html_path = store.save_html(render(documents, jobs, summary, SKILL_NAMES))
    print(html_path)


if __name__ == "__main__":
    main()
