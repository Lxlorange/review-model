# -*- coding: utf-8 -*-
"""基线模型出报告：train 文档 -> 本地 Qwen -> 审查报告。

    cd projects/eval_runner
    python run_baseline.py --limit 5 --dry-run
    python run_baseline.py --limit 5
    python run_baseline.py --resume

默认读 projects/eval_runner/.env 的 REVIEW_LLM_*：
  REVIEW_LLM_BASE_URL=http://localhost:31632/v1
  REVIEW_LLM_MODEL=qwen3.8-27b
  REVIEW_LLM_API_KEY=dummy
  REVIEW_LLM_MAX_TOKENS=16384
  REVIEW_LLM_TIMEOUT=600
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runner.client import run_all  # noqa: E402
from runner.store import RunStore, job_key  # noqa: E402

DEFAULT_SPLIT = "data/inputs/prod_review/splits/train_306.jsonl"
DEFAULT_OUT = "data/runs/eval/baseline"


@dataclass
class Doc:
    doc_id: str
    path: str


def load_env(path):
    """读项目内 .env；已有 shell 环境变量优先。"""
    file_path = Path(path)
    if not file_path.is_file():
        return
    for raw in file_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key):
            os.environ[key] = value


def load_docs(split_path, limit=0):
    rows = []
    for line in Path(split_path).open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    if limit:
        rows = rows[:limit]
    docs = []
    for row in rows:
        source = Path(row.get("source_text") or "")
        if not source.is_absolute():
            source = ROOT / source
        if not source.is_file():
            print(f"跳过，原文不存在：{row.get('doc_id')} {source}", flush=True)
            continue
        docs.append(Doc(doc_id=row["doc_id"], path=str(source)))
    return docs


def main():
    parser = argparse.ArgumentParser(description="基线模型审查 train 文档")
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--model-id", default="qwen3.8-27b")
    parser.add_argument("--base", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--key", default="")
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--context-tokens", type=int, default=65536)
    parser.add_argument("--reserve-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=0)
    parser.add_argument("--num-runs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="默认串行")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stamp", default="")
    args = parser.parse_args()

    load_env(PROJECT_ROOT / ".env")
    base = args.base or os.environ.get("REVIEW_LLM_BASE_URL") or ""
    model = args.model or os.environ.get("REVIEW_LLM_MODEL") or ""
    key = args.key or os.environ.get("REVIEW_LLM_API_KEY") or "dummy"
    max_tokens = int(args.max_tokens or os.environ.get("REVIEW_LLM_MAX_TOKENS") or 16384)
    timeout = float(args.timeout or os.environ.get("REVIEW_LLM_TIMEOUT") or 600)
    if not base or not model:
        raise SystemExit("缺少 REVIEW_LLM_BASE_URL / REVIEW_LLM_MODEL；先在 .env 或命令行设置")

    split_path = Path(args.split)
    if not split_path.is_absolute():
        split_path = ROOT / split_path
    docs = load_docs(split_path, args.limit)
    endpoint = {
        "id": args.model_id,
        "model": model,
        "base_url": base,
        "api_key": key,
        "max_tokens": max_tokens,
        "context_tokens": args.context_tokens,
        "reserve_tokens": args.reserve_tokens,
        "timeout": timeout,
        "extra": {},
    }
    print(f"模型 {model}  {base}  文档 {len(docs)}  max_tokens={max_tokens}  "
          f"context={args.context_tokens}  reserve={args.reserve_tokens}  timeout={timeout}s", flush=True)
    if args.dry_run:
        for doc in docs:
            print(f"  {doc.doc_id}  {doc.path}", flush=True)
        return

    store = RunStore(ROOT / args.out, stamp=args.stamp or None)
    skip = set()
    if args.resume:
        for job in store.load_jobs():
            if job.get("status") == "completed" and not job.get("error"):
                skip.add(job_key(job.get("model_id"), job.get("doc_id")))
    print(f"输出：{store.root}  已完成跳过：{len(skip)}", flush=True)
    jobs = run_all([endpoint], docs, args.num_runs, store, args.workers, skip)
    ok = sum(1 for job in jobs if job.get("parsed"))
    print(f"完成 {len(jobs)} 个，成功 {ok} 个，失败 {len(jobs) - ok} 个", flush=True)
    print(f"报告：{store.root}", flush=True)


if __name__ == "__main__":
    main()
