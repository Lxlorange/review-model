# -*- coding: utf-8 -*-
"""从清单运行审查。agent 目录的 agent.json 决定用哪套实现。

从仓库根目录运行：
python -m projects.eval_runner.run_baseline --profile lora --agent reviewagent
python -m projects.eval_runner.run_baseline --profile lora --agent reviewagent_baseline
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT.parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runner.client import run_all  # noqa: E402
from runner.store import RunStore, job_key  # noqa: E402


@dataclass
class Doc:
    doc_id: str
    path: str


def load_env(path):
    if not Path(path).is_file():
        raise SystemExit(f"缺少 {path}；请复制 .env.example 并配置密钥")
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key):
            os.environ[key] = value


def env(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"缺少环境变量 {name}，在 {PROJECT_ROOT / '.env'} 配置")
    return value


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def build_endpoint(cfg, name):
    profile = cfg["profiles"][name]
    base_url = os.environ.get(profile.get("base_url_env") or "") or profile.get("base_url")
    if not profile.get("model") or not base_url:
        raise SystemExit(f"profiles.{name} 缺少 model 或 base_url，请先在 {CONFIG_PATH} 配置")
    return {
        "id": profile["model_id"],
        "model": profile["model"],
        "base_url": base_url,
        "api_key": env(profile["api_key_env"]),
        "max_tokens": profile["max_tokens"],
        "context_tokens": profile.get("context_tokens", cfg["context_tokens"]),
        "reserve_tokens": profile.get("reserve_tokens", cfg["reserve_tokens"]),
        "timeout": profile["timeout"],
        "extra": profile["extra_body"],
        "api_style": profile.get("api_style", "chat"),
        "extra_headers": profile.get("extra_headers", {}),
    }


def load_docs(split_path, limit):
    lines = Path(split_path).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    if limit:
        rows = rows[:limit]
    docs = []
    for row in rows:
        name = row["source_text"]
        if not isinstance(name, str) or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"source_text 必须是清单同目录下的 TXT 文件名: {name!r}")
        source = Path(split_path).parent / name
        if source.suffix.lower() != ".txt" or not source.is_file():
            raise ValueError(f"审查输入必须是存在的 TXT: {source}")
        docs.append(Doc(doc_id=row["doc_id"], path=str(source)))
    return docs


def agent_path(name):
    """agent 名称解析到 projects/<name>，也接受绝对路径。"""
    path = Path(name)
    if not path.is_absolute():
        path = ROOT / "projects" / name
    if not (path / "src" / "core").is_dir():
        raise SystemExit(f"agent 目录无效: {path}")
    return path.resolve()


def summarize(jobs):
    total = len(jobs)
    ok = sum(1 for job in jobs if job.get("parsed"))
    stats = {"documents": total, "completed": ok, "failed": total - ok,
             "prompt_tokens": sum(int((job.get("usage") or {}).get("prompt_tokens") or 0) for job in jobs),
             "completion_tokens": sum(int((job.get("usage") or {}).get("completion_tokens") or 0) for job in jobs),
             "latency_s": [job.get("latency_s") for job in jobs],
             "findings": sum(len(job.get("findings") or []) for job in jobs),
             "parse_errors": sum(int((job.get("stats") or {}).get("parse_errors") or 0) for job in jobs)}
    stats["total_tokens"] = stats["prompt_tokens"] + stats["completion_tokens"]
    return stats


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="TXT 整篇审查运行")
    parser.add_argument("--profile", choices=sorted(cfg["profiles"]), default=cfg["default_profile"])
    parser.add_argument("--agent", default=cfg.get("agent", "reviewagent"))
    parser.add_argument("--split", default=cfg["split"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stamp", default="")
    args = parser.parse_args()

    load_env(PROJECT_ROOT / ".env")
    limit = cfg["limit"] if args.limit is None else args.limit
    split_path = Path(args.split)
    if not split_path.is_absolute():
        split_path = ROOT / split_path
    docs = load_docs(split_path, limit)
    if len({doc.doc_id for doc in docs}) != len(docs):
        raise SystemExit(f"输入清单有重复 doc_id: {split_path}")
    endpoint = build_endpoint(cfg, args.profile)
    agent = agent_path(args.agent)
    print(
        f"[{args.profile}] {endpoint['model']}  {endpoint['base_url']}  文档 {len(docs)}  "
        f"agent={agent.name}  "
        f"max_tokens={endpoint['max_tokens']}  context={endpoint['context_tokens']}  "
        f"reserve={endpoint['reserve_tokens']}  timeout={endpoint['timeout']}s",
        flush=True,
    )
    if args.dry_run:
        for doc in docs:
            print(f"  {doc.doc_id}  {doc.path}", flush=True)
        return

    # 输出按 agent 分开，避免两套实现互相覆盖
    store_root = ROOT / cfg["profiles"][args.profile]["out"] / agent.name
    stamp = args.stamp
    if args.resume and not stamp:
        latest = max((p for p in store_root.glob("*") if p.is_dir()), key=lambda p: p.name, default=None)
        stamp = latest.name if latest else None
    store = RunStore(store_root, stamp=stamp)
    skip = set()
    if args.resume:
        selected = {job_key(endpoint["id"], doc.doc_id) for doc in docs}
        for job in store.load_jobs():
            key = job_key(job.get("model_id"), job.get("doc_id"))
            if key not in selected:
                continue
            if (job.get("status") == "completed" and job.get("parsed")
                    and not job.get("error") and job.get("report_path")):
                skip.add(key)
    print(f"输出 {store.root}  已完成跳过 {len(skip)}", flush=True)
    jobs = run_all([endpoint], docs, cfg["num_runs"], store, cfg["workers"], skip,
                   agent=str(agent))
    persisted = store.load_jobs()
    stats = summarize(persisted or jobs)
    stats.update({"profile": args.profile, "agent": agent.name,
                  "model": endpoint["model"], "stamp": store.root.name})
    store.write_json(f"{store.root.name}.summary.json", stats)
    print(f"完成 {len(jobs)} 个，成功 {stats['completed']} 个，失败 {stats['failed']} 个", flush=True)
    print(f"tokens：prompt {stats['prompt_tokens']} / completion {stats['completion_tokens']}", flush=True)
    print(f"报告 {store.root}", flush=True)


if __name__ == "__main__":
    main()