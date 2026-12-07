# -*- coding: utf-8 -*-
"""重放历史 trace 里的 segment prompt，测端点确定性。

    export DS_V4_API_KEY=...
    python -m projects.tools.replay_probe --repeat 5
    python -m projects.tools.replay_probe --repeat 5 --extra '{"seed": 1234}'

从 trace 的 stage=segment_call 行取原始 prompt，按生产同一条代码路径
（responses_compat）重发，记录响应 id / model / completion / 正文哈希。
两次请求的正文哈希相同即为可复现。
"""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects/reviewagent/src"))

TRACE_DIRS = [
    "data/runs/eval/dsv4f/reviewagent/20261201-152739",
    "data/runs/eval/dsv4f/reviewagent/20261204-110011",
]
CONFIG = ROOT / "projects/eval_runner/config.json"


def load_prompts(extra_dirs):
    seen, prompts = set(), []
    for base in list(TRACE_DIRS) + list(extra_dirs):
        for trace in sorted((ROOT / base).glob("dsv4f/*.trace.jsonl")):
            doc = trace.stem[:8]
            for line in trace.open(encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("stage") != "segment_call":
                    continue
                prompt = row.get("prompt") or ""
                digest = hashlib.sha256(prompt.encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                prompts.append({"doc": doc, "batch": row.get("batch"),
                                "sha": digest[:16], "prompt": prompt})
    return prompts


def load_env(path):
    file_path = Path(path)
    if not file_path.is_file():
        return
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def main():
    parser = argparse.ArgumentParser(description="重放 segment prompt 测确定性")
    parser.add_argument("--repeat", type=int, default=5, help="每个 prompt 重发次数")
    parser.add_argument("--limit", type=int, default=0, help="只测前 N 个 prompt")
    parser.add_argument("--extra", default="", help="覆盖 MODEL_EXTRA_BODY 的 JSON")
    parser.add_argument("--out", default="data/runs/diagnostics/replay")
    parser.add_argument("--env-file", default="projects/eval_runner/.env")
    args = parser.parse_args()

    load_env(args.env_file)

    profile = json.loads(CONFIG.read_text(encoding="utf-8"))["profiles"]["dsv4f"]
    key = os.environ.get(profile["api_key_env"], "")
    if not key:
        raise SystemExit(f"缺少环境变量 {profile['api_key_env']}")

    extra = profile.get("extra_body") or {}
    if args.extra:
        extra = json.loads(args.extra)
    if os.environ.get("DS_V4_EXTRA_BODY"):
        merged = json.loads(os.environ["DS_V4_EXTRA_BODY"])
        if isinstance(merged, dict):
            extra = {**extra, **merged}
    os.environ["MODEL_EXTRA_BODY"] = json.dumps(extra, ensure_ascii=False)
    os.environ["MODEL_MAX_TOKENS"] = str(profile["max_tokens"])
    os.environ["MODEL_TIMEOUT_S"] = str(profile["timeout"])
    if os.environ.get("DS_V4_EXTRA_HEADERS"):
        os.environ["MODEL_EXTRA_HEADERS"] = os.environ["DS_V4_EXTRA_HEADERS"]

    from core.responses_compat import create_response

    class Client:
        base_url = profile["base_url"]

        def get_current_key(self):
            return key

        def get_key_count(self):
            return 1

        def next_key(self):
            return False

    prompts = load_prompts([])
    if args.limit:
        prompts = prompts[: args.limit]
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "replay.jsonl"
    print(f"prompt 数 {len(prompts)}，每个重发 {args.repeat} 次，extra={extra}")
    print(f"输出 {path}")

    client = Client()
    stats = defaultdict(list)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for index, item in enumerate(prompts, 1):
            for run in range(args.repeat):
                record = {"doc": item["doc"], "batch": item["batch"],
                          "prompt_sha": item["sha"], "run": run}
                try:
                    result = create_response(client, profile["model"],
                                             [{"role": "user", "content": item["prompt"]}])
                    text = result.choices[0].message.content or ""
                    record.update({
                        "ok": True,
                        "text_sha": hashlib.sha256(text.encode()).hexdigest()[:16],
                        "text_len": len(text),
                        "completion_tokens": (result.usage or {}).get("completion_tokens"),
                        "model": getattr(result, "model", ""),
                    })
                except Exception as exc:
                    record.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]})
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                stats[item["sha"]].append(record)
            texts = {r.get("text_sha") for r in stats[item["sha"]] if r.get("ok")}
            print(f"[{index}/{len(prompts)}] {item['doc']} batch{item['batch']} "
                  f"{item['sha']} 不同响应 {len(texts)}/{args.repeat}", flush=True)

    same = sum(1 for v in stats.values() if len({r.get("text_sha") for r in v if r.get("ok")}) == 1)
    models = Counter(r.get("model") for v in stats.values() for r in v)
    print(f"\n完全可复现的 prompt: {same}/{len(stats)}")
    print("响应 model 字段分布:", dict(models))
    print(f"明细 {path}")


if __name__ == "__main__":
    main()
