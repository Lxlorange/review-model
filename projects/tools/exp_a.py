# -*- coding: utf-8 -*-
"""实验 A：确认 16_language_expression 在 base / LoRA 上是否恒输出空 findings。

    python -m projects.tools.exp_a
    python -m projects.tools.exp_a --limit 20 --models base

输入 data.test 中 skill_id 匹配的样本，输出 data.out 下
results_base.jsonl / results_lora.jsonl / summary.json。
断点续跑：已写过的 sample_id 自动跳过。
"""

import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("config.json")
LOCK = threading.Lock()


def call(url: str, key: str, model: str, prompt: str, cfg: dict) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
        # 不关 thinking 时模型会先输出大段推理，JSON 被挤到后面甚至截断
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
        detail = exc.read().decode("utf-8", "replace")[:300]
        return {"ok": False, "error": f"HTTP {exc.code}: {detail}",
                "latency_s": round(time.perf_counter() - started, 3)}
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "latency_s": round(time.perf_counter() - started, 3)}

    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    usage = data.get("usage") or {}
    return {
        "ok": True, "content": content, "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "latency_s": round(time.perf_counter() - started, 3),
    }


def parse_findings(content: str):
    """与 reviewagent 的 try_parse_json 一致：先 markdown 块，再找最后一个完整 JSON 对象。"""
    text = content.strip()
    for block in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S):
        try:
            value = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("findings"), list):
            return _count(value)
    decoder = json.JSONDecoder()
    found = None
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("findings"), list):
            found = value
    if found is not None:
        return _count(found)
    return 0, [], False


def _count(value):
    results = [item.get("结果") for item in value.get("checks") or [] if isinstance(item, dict)]
    return len(value["findings"]), results, True


def load_samples(path: Path, skill_id: str) -> list[dict]:
    rows = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        record = json.loads(line)
        meta = json.loads(record["meta"])
        if meta.get("skill_id") != skill_id:
            continue
        answer = json.loads(record["messages"][1]["content"])
        prompt = record["messages"][0]["content"]
        rows.append({
            "sample_id": meta["sample_id"],
            "doc_id": meta.get("job_id", ""),
            "prompt": prompt,
            "material_chars": len(prompt.split("【待审材料】")[-1]),
            "gt_findings": len(answer.get("findings") or []),
        })
    return rows


def summarize(records: list[dict]) -> dict:
    positive = [r for r in records if r["gt_findings"] > 0]
    negative = [r for r in records if r["gt_findings"] == 0]
    checks = {}
    for record in records:
        for value in record.get("checks_results") or []:
            checks[str(value)] = checks.get(str(value), 0) + 1
    return {
        "samples": len(records),
        "parse_failures": sum(1 for r in records if not r.get("parsed")),
        "http_failures": sum(1 for r in records if not r.get("ok")),
        "mean_latency_s": round(sum(r.get("latency_s") or 0 for r in records) / max(1, len(records)), 3),
        "gt_positive": len(positive),
        "gt_positive_pred_nonzero": sum(1 for r in positive if r["pred_findings"] > 0),
        "gt_negative": len(negative),
        "gt_negative_pred_nonzero": sum(1 for r in negative if r["pred_findings"] > 0),
        "checks_counter": checks,
    }


def main():
    parser = argparse.ArgumentParser(description="实验 A：多 Skill 的空输出检验")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--test", default="")
    parser.add_argument("--skill", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--models", default="base,lora")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    client, data = cfg["client"], cfg["data"]
    base_url = client["base_url"].rstrip("/") + "/chat/completions"
    test_path = ROOT / (args.test or data["test"])
    skill_id = args.skill or data["skill_id"]
    out_dir = ROOT / (args.out or data["exp_a_out"])

    rows = load_samples(test_path, skill_id)
    if args.limit:
        rows = rows[:args.limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{skill_id}: {len(rows)} 条，GT 有 findings {sum(r['gt_findings'] > 0 for r in rows)} 条", flush=True)

    names = {"base": client["base_model"], "lora": client["lora_model"]}
    summary = {"skill_id": skill_id, "config": cfg, "models": {}}

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        target = out_dir / f"results_{name}.jsonl"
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
        print(f"[{name}] 已完成 {len(done)}，待跑 {len(todo)}", flush=True)

        def work(row):
            result = call(base_url, client["api_key"], names[name], row["prompt"], client)
            count, checks, parsed = (0, [], False)
            if result.get("ok"):
                count, checks, parsed = parse_findings(result["content"])
            record = {
                "model": name, "sample_id": row["sample_id"], "doc_id": row["doc_id"],
                "material_chars": row["material_chars"], "gt_findings": row["gt_findings"],
                "pred_findings": count, "checks_results": checks, "parsed": parsed,
                "ok": result.get("ok"), "error": result.get("error"),
                "finish_reason": result.get("finish_reason"),
                "prompt_tokens": result.get("prompt_tokens"),
                "completion_tokens": result.get("completion_tokens"),
                "latency_s": result.get("latency_s"),
                "raw": (result.get("content") or "")[:2000],
            }
            if not result.get("ok"):
                # 连接级失败不落盘，避免污染断点续跑记录
                raise RuntimeError(f"{result.get('error')}")
            with LOCK, target.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            return record

        if todo:
            with ThreadPoolExecutor(max_workers=int(client["concurrency"])) as pool:
                try:
                    list(pool.map(work, todo))
                except RuntimeError as exc:
                    target.unlink(missing_ok=True)
                    raise SystemExit(f"[{name}] 调用失败，已清空 {target.name}：{exc}")
        summary["models"][name] = summarize([json.loads(l) for l in target.open(encoding="utf-8")])

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()