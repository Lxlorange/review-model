"""文档审查命令行。使用 --input 指定待审文件或目录，--out 指定输出目录。"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "projects/reviewagent/src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.segmenter import ALL_SKILLS
from core.flow import review_one
from core.source import collect_inputs, sha256_of

PROFILES = ROOT / "projects/eval_runner/config.json"
ENV_FILE = ROOT / "projects/eval_runner/.env"
SKILL_DENY_DEFAULT = ""

# 实验工具复用的命令行模块接口。
__all__ = ["ALL_SKILLS", "SRC", "PROFILES", "ENV_FILE", "apply_profile", "load_env_file",
           "collect_inputs", "sha256_of", "review_one", "main"]


# ---------------------------------------------------------------- 环境


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def apply_profile(name: str) -> None:
    load_env_file(ENV_FILE)
    config = json.loads(PROFILES.read_text(encoding="utf-8"))
    profile = config["profiles"][name]
    if not profile.get("model") or not profile.get("base_url"):
        raise SystemExit(f"{PROFILES} 的 profiles.{name} 缺少 model 或 base_url")
    for field, env in (("context_tokens", "MODEL_CONTEXT_TOKENS"), ("reserve_tokens", "MODEL_OUTPUT_RESERVE")):
        value = profile.get(field, config[field])
        if type(value) is not int or value < int(field == "context_tokens"):
            raise SystemExit(f"{PROFILES} 的 {field} 数值无效")
        os.environ[env] = str(value)
    tokenizer = profile.get("tokenizer_file")
    os.environ["REVIEW_TOKENIZER_FILE"] = str(PROFILES.parent / tokenizer) if tokenizer else ""
    key_env = profile.get("api_key_env") or "DS_V4_API_KEY"
    key = os.environ.get(key_env) or ""
    if not key:
        raise SystemExit(f"缺少 {key_env}，检查 {ENV_FILE}")
    os.environ["API_KEYS"] = key
    os.environ["API_BASE_URL"] = profile.get("base_url") or ""
    os.environ["MODEL_NAME"] = profile.get("model") or ""
    os.environ["MODEL_MAX_TOKENS"] = str(profile.get("max_tokens") or 8192)
    os.environ["MODEL_TIMEOUT_S"] = str(profile.get("timeout") or 180)
    os.environ["MODEL_API_STYLE"] = profile.get("api_style") or "chat"
    extra = profile.get("extra_body") or {}
    os.environ["MODEL_EXTRA_BODY"] = json.dumps(extra, ensure_ascii=False) if extra else ""
    headers = profile.get("extra_headers") or {}
    os.environ["MODEL_EXTRA_HEADERS"] = json.dumps(headers, ensure_ascii=False) if headers else ""


def main():
    parser = argparse.ArgumentParser(description="文档审查（加法层 + 可选减法层）")
    parser.add_argument("--input", required=True, help="文件或目录")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--no-model", action="store_true", help="只跑索引诊断")
    parser.add_argument("--no-verify", action="store_true", help="关闭减法层")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--profile", default="dsv4f",
                        choices=("dsv4f", "qwen", "lora"))
    parser.add_argument("--deny", default=SKILL_DENY_DEFAULT,
                        help="不交给模型的 Skill，逗号分隔；空串表示全交")
    parser.add_argument("--judge", action="store_true",
                        help="用裁判模型做语义去重（调用量大，默认关）")
    args = parser.parse_args()

    os.environ["MODEL_SKILL_DENY"] = args.deny
    if not args.no_model:
        apply_profile(args.profile)
    args.verify = (not args.no_verify) and (not args.no_model)

    sources = list(dict.fromkeys(p.resolve() for p in collect_inputs(Path(args.input))))
    if args.limit:
        sources = sources[: args.limit]
    if not sources:
        raise SystemExit(f"{args.input} 下没有可处理的文件")

    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")

    results = []
    stems = Counter(p.stem.casefold() for p in sources)
    used = set(stems)
    for number, source in enumerate(sources, 1):
        print(f"[{number}/{len(sources)}] {source.name}", flush=True)
        doc_id = source.stem
        if stems[doc_id.casefold()] > 1:
            suffix = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:12]
            doc_id = f"{source.stem}_{suffix}"
            while doc_id.casefold() in used:
                doc_id += "_"
            used.add(doc_id.casefold())
        summary = review_one(source, run_dir, args, doc_id=doc_id)
        results.append(summary)
        if summary.get("status") == "failed":
            print(f"    失败：{summary.get('error')}", flush=True)
        elif summary.get("status") == "partial":
            print(f"    部分完成：{summary.get('error')}", flush=True)
        else:
            routing = summary["routing"]
            if routing["policy"] == "full":
                print(f"    全量审查 {routing['selected_pairs']} 个段落–Skill 组合，"
                      f"初审计划 {summary['add_stats']['planned_calls']} 批", flush=True)
            print(f"    分段 {summary['segments']}  "
                  f"加法 {summary['findings_before_verify']} → 减法后 "
                  f"{summary['findings_after_verify']}  {summary['latency_s']}s", flush=True)

    record = {
        "created_at": started,
        "tool": "projects.reviewagent.review",
        "use_model": not args.no_model,
        "verify": args.verify,
        "profile": args.profile,
        "deny": args.deny,
        "vision": not args.no_model,
        "vision_policy": "model_requested",
        "items": results,
    }
    record_path = run_dir / f"run_{datetime.now().strftime('%y%m%d%H%M%S')}.json"
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    ok = sum(1 for r in results if r.get("status") != "failed")
    print(f"\n完成 {ok}/{len(results)}")
    print(f"审查报告与结构化结果：{run_dir / 'outputs'}")
    print(f"运行记录：{record_path}")
    if ok != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()