# -*- coding: utf-8 -*-
"""试验 C：确定 LoRA 触发报错的材料长度阈值。

同一批样本，从 span 两侧等量扩展材料到若干固定长度，只改材料长度，其余 prompt 不变。

    python -m projects.tools.exp_c
    python -m projects.tools.exp_c --lengths 1000,2000,4000,8000
    python -m projects.tools.exp_c --models lora
"""

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .exp_b import MATERIAL_MARK, load_samples, parse_findings

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("config.json")
LOCK = threading.Lock()


def call(url: str, key: str, model: str, prompt: str, cfg: dict) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=cfg["timeout_s"]) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}"}
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    choice = (data.get("choices") or [{}])[0]
    usage = data.get("usage") or {}
    return {
        "ok": True,
        "content": (choice.get("message") or {}).get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "latency_s": round(time.perf_counter() - started, 3),
    }


def pad_to(text: str, start: int, end: int, target: int) -> str:
    """从 span 两侧等量扩展，使返回长度尽量接近 target。"""
    span = end - start
    if target <= span:
        return text[start:end]
    need = target - span
    left = min(start, need // 2)
    right = min(len(text) - end, need - left)
    left = min(start, need - right)
    return text[start - left:end + right]


def rematerial(prompt: str, material: str) -> str:
    return f"{prompt.split(MATERIAL_MARK)[0]}{MATERIAL_MARK}\n{material.strip()}\n"


def summarize(records: list[dict]) -> dict:
    positive = [r for r in records if r["gt_findings"] > 0]
    negative = [r for r in records if r["gt_findings"] == 0]
    return {
        "samples": len(records),
        "parse_failures": sum(1 for r in records if not r.get("parsed")),
        "mean_material_chars": round(sum(r["material_chars"] for r in records) / max(1, len(records))),
        "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in records) / max(1, len(records))),
        "gt_positive": len(positive),
        "gt_positive_any_finding": sum(1 for r in positive if r["pred_findings"] > 0),
        "gt_positive_claims_violation": sum(1 for r in positive if "违规" in (r.get("checks_results") or [])),
        "gt_negative": len(negative),
        "gt_negative_any_finding": sum(1 for r in negative if r["pred_findings"] > 0),
        "mean_latency_s": round(sum(r.get("latency_s") or 0 for r in records) / max(1, len(records)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="试验 C：材料长度阈值")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--test", default="")
    parser.add_argument("--docs", default="")
    parser.add_argument("--skill", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--lengths", default="0,1000,2000,3000,5000,7000,10000")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--models", default="lora")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    client, data = cfg["client"], cfg["data"]
    base_url = client["base_url"].rstrip("/") + "/chat/completions"
    test_path = ROOT / (args.test or data["test"])
    skill_id = args.skill or data["skill_id"]
    out_dir = ROOT / (args.out or data.get("exp_c_out") or "data/runs/diagnostics/exp_c")
    roots = [ROOT / item.strip() for item in
             (args.docs or ",".join(data.get("doc_roots") or [])).split(",") if item.strip()]

    rows, stats = load_samples(test_path, skill_id, roots)
    print("候选统计:", json.dumps({k: v for k, v in stats.items() if k != "missing_docs"}, ensure_ascii=False))
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("没有可用样本")

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"base": client["base_model"], "lora": client["lora_model"]}
    summary = {"skill_id": skill_id, "lengths": lengths, "result": {}}

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        summary["result"][name] = {}
        for length in lengths:
            tag = f"{length}" if length else "span"
            target = out_dir / f"results_{name}_{tag}.jsonl"
            done = set()
            if target.exists():
                for line in target.open(encoding="utf-8"):
                    try:
                        record = json.loads(line)
                        if record.get("ok"):
                            done.add(record["sample_id"])
                    except (KeyError, json.JSONDecodeError):
                        continue
            todo = [r for r in rows if r["sample_id"] not in done]
            print(f"[{name}/{tag}] 已完成 {len(done)}，待跑 {len(todo)}", flush=True)

            def work(row):
                material = row["origin"] if length == 0 else pad_to(
                    row["source_text"], row["start"], row["end"], length)
                prompt = rematerial(row["prompt"], material)
                result = call(base_url, client["api_key"], names[name], prompt, client)
                if not result.get("ok"):
                    raise RuntimeError(result.get("error"))
                count, checks, parsed = parse_findings(result["content"])
                record = {
                    "model": name, "target_length": length, "sample_id": row["sample_id"],
                    "doc_id": row["doc_id"],
                    "material_chars": len(prompt.split(MATERIAL_MARK)[-1]),
                    "gt_findings": row["gt_findings"], "pred_findings": count,
                    "checks_results": checks, "parsed": parsed, "ok": True,
                    "finish_reason": result.get("finish_reason"),
                    "prompt_tokens": result.get("prompt_tokens"),
                    "completion_tokens": result.get("completion_tokens"),
                    "latency_s": result.get("latency_s"),
                    "raw": result["content"][:2000],
                }
                with LOCK, target.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                return record

            if todo:
                with ThreadPoolExecutor(max_workers=int(client["concurrency"])) as pool:
                    try:
                        list(pool.map(work, todo))
                    except RuntimeError as exc:
                        target.unlink(missing_ok=True)
                        raise SystemExit(f"[{name}/{tag}] 调用失败，已清空 {target.name}：{exc}")
            summary["result"][name][tag] = summarize(
                [json.loads(line) for line in target.open(encoding="utf-8")])

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()