# -*- coding: utf-8 -*-
"""实验 B：把材料从「单句」扩到「所在整章」，检验 16 号能否恢复检出。

同一 sample，两种材料：
  span —— 原样（material_span 对应的那一小段）
  chapter —— span 所在的章或条（含上下文）

    python -m projects.tools.exp_b
    python -m projects.tools.exp_b --limit 20 --models lora
    python -m projects.tools.exp_b --contexts span,chapter,chapter2

chapter2 为「再往上扩一级」：若 span 在条内，扩到该条所属的整章。
输出 data.out 下 results_<model>_<context>.jsonl 与 summary.json。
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

MATERIAL_MARK = "【待审材料】"
HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\s+\S|附录\s*[A-Z]|前\s*言|参考文献)")


def call(url: str, key: str, model: str, prompt: str, cfg: dict) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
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


def parse_findings(content: str):
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    candidates = [text]
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{"):text.rfind("}") + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("findings"), list):
            results = [item.get("结果") for item in value.get("checks") or [] if isinstance(item, dict)]
            return len(value["findings"]), results, True
    return 0, [], False


def heading_bounds(text: str) -> list[int]:
    """返回所有标题行的起始偏移。"""
    offsets, cursor = [], 0
    for line in text.split("\n"):
        if HEADING_RE.match(line.strip()) and len(line.strip()) <= 40:
            offsets.append(cursor)
        cursor += len(line) + 1
    return offsets


def expand(text: str, start: int, end: int, levels: int) -> str:
    """从 span 向外扩 levels 级标题边界；levels=0 返回原样。"""
    if levels <= 0:
        return text[start:end]
    bounds = heading_bounds(text)
    before = [b for b in bounds if b <= start]
    after = [b for b in bounds if b > start]
    left = before[-levels] if len(before) >= levels else 0
    right = after[levels - 1] if len(after) >= levels else len(text)
    return text[left:right]


def rematerial(prompt: str, material: str) -> str:
    head = prompt.split(MATERIAL_MARK)[0]
    return f"{head}{MATERIAL_MARK}\n{material.strip()}\n"


def load_samples(test: Path, skill: str, docs_dir: Path) -> list[dict]:
    rows = []
    cache: dict[str, str] = {}
    for line in test.open(encoding="utf-8"):
        if not line.strip():
            continue
        record = json.loads(line)
        meta = json.loads(record["meta"])
        if meta.get("skill_id") != skill:
            continue
        span = meta.get("material_span") or {}
        start, end = span.get("start"), span.get("end")
        doc_id = meta.get("job_id", "")
        source = docs_dir / f"{doc_id}.txt"
        if not isinstance(start, int) or not isinstance(end, int) or not source.is_file():
            continue
        if doc_id not in cache:
            cache[doc_id] = source.read_text(encoding="utf-8")
        answer = json.loads(record["messages"][1]["content"])
        prompt = record["messages"][0]["content"]
        rows.append({
            "sample_id": meta["sample_id"],
            "doc_id": doc_id,
            "prompt": prompt,
            "origin": prompt.split(MATERIAL_MARK)[-1].strip(),
            "source_text": cache[doc_id],
            "start": start,
            "end": end,
            "gt_findings": len(answer.get("findings") or []),
        })
    return rows


def build_prompt(row: dict, context: str) -> str:
    if context == "span":
        material = row["origin"]
    elif context == "chapter":
        material = expand(row["source_text"], row["start"], row["end"], 1)
    elif context == "chapter2":
        material = expand(row["source_text"], row["start"], row["end"], 2)
    else:
        raise ValueError(f"未知 context: {context}")
    return rematerial(row["prompt"], material)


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
        "mean_latency_s": round(sum(r.get("latency_s") or 0 for r in records) / max(1, len(records)), 3),
        "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in records) / max(1, len(records)), 1),
        "gt_positive": len(positive),
        "gt_positive_pred_nonzero": sum(1 for r in positive if r["pred_findings"] > 0),
        "gt_negative": len(negative),
        "gt_negative_pred_nonzero": sum(1 for r in negative if r["pred_findings"] > 0),
        "mean_material_chars": round(sum(r["material_chars"] for r in records) / max(1, len(records)), 1),
        "checks_counter": checks,
    }


def main():
    parser = argparse.ArgumentParser(description="实验 B：材料长度对照")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--test", default="")
    parser.add_argument("--docs", default="data/inputs/standards_gb2020")
    parser.add_argument("--skill", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--contexts", default="span,chapter")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--models", default="base,lora")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    client, data = cfg["client"], cfg["data"]
    base_url = client["base_url"].rstrip("/") + "/chat/completions"
    test_path = ROOT / (args.test or data["test"])
    skill_id = args.skill or data["skill_id"]
    out_dir = ROOT / (args.out or data["out"])

    rows = load_samples(test_path, skill_id, ROOT / args.docs)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("没有可用样本：检查 material_span 与原文目录是否匹配")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{skill_id}: {len(rows)} 条，GT 有 findings {sum(r['gt_findings'] > 0 for r in rows)} 条", flush=True)

    names = {"base": client["base_model"], "lora": client["lora_model"]}
    contexts = [c.strip() for c in args.contexts.split(",") if c.strip()]
    summary = {"skill_id": skill_id, "contexts": {}, "config": cfg}

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        summary["contexts"][name] = {}
        for context in contexts:
            target = out_dir / f"results_{name}_{context}.jsonl"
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
            print(f"[{name}/{context}] 已完成 {len(done)}，待跑 {len(todo)}", flush=True)

            def work(row):
                prompt = build_prompt(row, context)
                material_chars = len(prompt.split(MATERIAL_MARK)[-1])
                result = call(base_url, client["api_key"], names[name], prompt, client)
                if not result.get("ok"):
                    raise RuntimeError(result.get("error"))
                count, checks, parsed = parse_findings(result["content"])
                record = {
                    "model": name, "context": context, "sample_id": row["sample_id"],
                    "doc_id": row["doc_id"], "material_chars": material_chars,
                    "gt_findings": row["gt_findings"], "pred_findings": count,
                    "checks_results": checks, "parsed": parsed,
                    "ok": True, "finish_reason": result.get("finish_reason"),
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
                        raise SystemExit(f"[{name}/{context}] 调用失败，已清空 {target.name}：{exc}")
            summary["contexts"][name][context] = summarize(
                [json.loads(line) for line in target.open(encoding="utf-8")])

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()