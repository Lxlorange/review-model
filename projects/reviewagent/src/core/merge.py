"""合并、按偏移去重、证据窗口复核。"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from core.ai_client import LightAIClient
from core.json_parser import try_parse_json
from core.segmenter import Segment


VERIFY_SYSTEM = (
    "你是 GB/T 1.1-2020 审查复核员。只依据给定原文片段和 finding 列表判断，不推测片段外的内容。"
    "逐条判断后只输出 JSON："
    '{"results":[{"index":0,"grounded":true,"rule_holds":true,"suggestion_minimal":true,"note":"一句话"}]}。'
    "index 与输入编号一致；grounded 表示原文片段中确有该问题原文；"
    "rule_holds 表示规则前提成立；suggestion_minimal 表示修改建议是最小修改且未改变技术含义。"
)


def dedupe(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一 Skill、同类缺陷的多处实例合并；同偏移同规则视为重复。"""
    return _merge_repeats(_dedupe_exact(findings))


def _dedupe_exact(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同偏移同规则视为重复；保留最长的问题描述。"""
    best: dict[tuple, dict[str, Any]] = {}
    for finding in findings:
        key = (finding.get("char_offset"), finding.get("rule_ref"), finding.get("original_text"))
        existing = best.get(key)
        if existing is None or len(finding.get("problem") or "") > len(existing.get("problem") or ""):
            best[key] = finding
    output = sorted(best.values(), key=lambda item: (item.get("char_offset") or 0, item.get("rule_ref") or ""))
    return output


def window_of(segment: Segment, findings: list[dict[str, Any]], padding: int) -> str:
    """覆盖一组 finding 的最小文本窗口。"""
    starts, ends = [], []
    for finding in findings:
        offset = finding.get("char_offset")
        original = finding.get("original_text") or ""
        if not isinstance(offset, int):
            return segment.text
        local = max(0, min(len(segment.text), offset - segment.char_start))
        starts.append(local)
        ends.append(local + len(original))
    start = max(0, min(starts) - padding)
    end = min(len(segment.text), max(ends) + padding)
    return segment.text[start:end]


def _pending(finding: dict[str, Any]) -> None:
    finding["review_confidence"] = "high"
    finding["review_note"] = "确定性规则命中"
    finding["suggestion_minimal"] = None


def verify(findings: list[dict[str, Any]], segments: list[Segment], client: LightAIClient,
           model: str, max_workers: int = 8, trace=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按段批量复核：一段一次调用，返回该段全部 finding 的判定。"""
    padding = int(os.environ.get("VERIFY_PADDING_CHARS", "800"))
    by_id = {segment.segment_id: segment for segment in segments}
    stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0,
             "kept": 0, "dropped": 0, "skipped_deterministic": 0}

    deterministic = [f for f in findings if f.get("source") == "deterministic"]
    for finding in deterministic:
        _pending(finding)
    stats["skipped_deterministic"] = len(deterministic)

    groups: dict[str, list[dict[str, Any]]] = {}
    for finding in findings:
        if finding.get("source") == "deterministic":
            continue
        segment = by_id.get(finding.get("segment_id", ""))
        if segment is None:
            finding["review_confidence"] = "low"
            finding["review_note"] = "找不到来源段落"
            continue
        groups.setdefault(segment.segment_id, []).append(finding)

    def work(item: tuple[str, list[dict[str, Any]]]) -> dict[str, Any]:
        segment_id, batch = item
        segment = by_id[segment_id]
        window = window_of(segment, batch, padding)
        lines = [f"## 原文片段（位置：{segment.heading}）", "", window, "", "## 待复核 finding", ""]
        for index, finding in enumerate(batch):
            lines.append(f"[{index}] 问题原文：{finding.get('original_text', '')}")
            lines.append(f"    存在的问题：{finding.get('problem', '')}")
            lines.append(f"    修改建议：{finding.get('suggestion', '')}")
            lines.append(f"    规则依据：{finding.get('rule_ref', '')}")
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": VERIFY_SYSTEM},
                      {"role": "user", "content": "\n".join(lines)}],
            temperature=0,
            seed=42,
            max_tokens=int(os.environ.get("VERIFY_MAX_TOKENS") or 2048),
        )
        stats["calls"] += 1
        if getattr(response, "usage", None):
            stats["prompt_tokens"] += int(response.usage.get("prompt_tokens") or 0)
            stats["completion_tokens"] += int(response.usage.get("completion_tokens") or 0)
        content = response.choices[0].message.content if response.choices else ""
        finish = response.choices[0].finish_reason if response.choices else None
        parsed, error = try_parse_json(content or "")
        verdicts = {}
        if finish != "length" and isinstance(parsed, dict):
            for item_verdict in parsed.get("results") or []:
                if isinstance(item_verdict, dict) and isinstance(item_verdict.get("index"), int):
                    verdicts[item_verdict["index"]] = item_verdict
        if not verdicts:
            stats["errors"] += 1
            for finding in batch:
                finding["review_confidence"] = "unknown"
                finding["review_note"] = f"复核失败: {error[:80]}"
            return {"segment": segment_id, "count": len(batch), "ok": 0}
        for index, finding in enumerate(batch):
            verdict = verdicts.get(index)
            if verdict is None:
                finding["review_confidence"] = "unknown"
                finding["review_note"] = "复核结果缺该条"
                continue
            ok = bool(verdict.get("grounded")) and bool(verdict.get("rule_holds"))
            finding["review_confidence"] = "high" if ok else "low"
            finding["review_note"] = str(verdict.get("note") or "")
            finding["suggestion_minimal"] = bool(verdict.get("suggestion_minimal"))
        return {"segment": segment_id, "count": len(batch), "ok": len(verdicts)}

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        summaries = list(pool.map(work, groups.items()))
    if trace is not None:
        for item in summaries:
            trace.write("verify_batch", **item)
        for finding in findings:
            trace.write("verify", finding_id=finding.get("finding_id"),
                        original_text=finding.get("original_text"),
                        review_confidence=finding.get("review_confidence"),
                        review_note=finding.get("review_note"),
                        suggestion_minimal=finding.get("suggestion_minimal"))
    kept = _merge_repeats(
        [item for item in findings if item.get("review_confidence") in {"high", "unknown"}])
    stats["kept"] = len(kept)
    stats["dropped"] = len(findings) - len(kept)
    stats["merged_repeats"] = sum(item.get("repeat_count", 1) - 1 for item in kept)
    return kept, stats


def number(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for index, item in enumerate(findings, 1):
        item["finding_id"] = f"f{index}"
    return findings


def _merge_repeats(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同 Skill 下同类缺陷的多处实例合并为一条，保留全部位置。"""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for item in findings:
        key = (item.get("skill_used"), item.get("rule_ref"),
               _problem_signature(item.get("problem") or ""))
        groups.setdefault(key, []).append(item)
    merged = []
    for items in groups.values():
        head = items[0]
        if len(items) > 1:
            head = dict(head)
            head["repeat_count"] = len(items)
            head["repeat_instances"] = [
                {"original_text": item.get("original_text"),
                 "chapter": item.get("chapter"),
                 "char_offset": item.get("char_offset")} for item in items]
        merged.append(head)
    merged.sort(key=lambda item: (item.get("char_offset") or 0, item.get("rule_ref") or ""))
    return merged


def _problem_signature(problem: str) -> str:
    """去掉具体引文、编号和空格，留下问题类型描述。"""
    import re
    text = re.sub(r"“[^”]*”|\"[^\"]*\"|[A-Za-z]+\s*\d+(?:\.\d+)*|\d+(?:\.\d+)*", "", problem)
    return re.sub(r"\s+", "", text)[:40]