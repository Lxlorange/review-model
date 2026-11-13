"""Turn either SFT JSON findings or Agent issues into one review record."""

from __future__ import annotations

import json
import re


FIELDS = ("判断", "所处位置", "问题原文", "存在的问题", "修改建议", "规则依据")


def parse_json(raw: str) -> dict | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def material_of(user: str) -> str:
    for marker in ("【待审材料】", "待审材料："):
        if marker in user:
            return user.split(marker, 1)[1]
    return user


def findings_of(answer: dict | None, layer: str, dimension: str = "") -> list[dict]:
    if not isinstance(answer, dict):
        return []
    raw_items = answer.get("findings") if layer == "l0" else answer.get("findings")
    if not isinstance(raw_items, list):
        return []
    result = []
    for index, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            continue
        if layer == "l0":
            section = raw.get("所处位置") or ""
            skill = dimension
            quote = raw.get("问题原文") or ""
            problem = raw.get("存在的问题") or ""
            correction = raw.get("修改建议") or ""
            evidence = raw.get("规则依据") or ""
        else:
            section = raw.get("chapter") or ""
            skill = raw.get("skill_used") or ""
            quote = raw.get("original_text") or raw.get("original_text_verbatim") or ""
            problem = raw.get("problem") or raw.get("title") or ""
            correction = raw.get("suggestion") or ""
            evidence = raw.get("rule_ref") or ""
        result.append({
            "pred_id": f"P{index + 1:04d}",
            "section_number": str(section),
            "dimension": str(skill),
            "error_type": "",
            "quote": str(quote),
            "problem": str(problem),
            "correction": str(correction),
            "rule_evidence": str(evidence),
            "raw": raw,
        })
    return result


def l0_quality(answer: dict | None, material: str) -> dict:
    schema_ok = isinstance(answer, dict) and isinstance(answer.get("checks"), list) and isinstance(answer.get("findings"), list)
    if schema_ok:
        schema_ok = all(isinstance(item, dict) and "检查项" in item and "结果" in item for item in answer["checks"])
        schema_ok = schema_ok and all(isinstance(item, dict) and all(field in item for field in FIELDS) for item in answer["findings"])
    findings = answer.get("findings") if isinstance(answer, dict) and isinstance(answer.get("findings"), list) else []
    complete = all(isinstance(item, dict) and all(str(item.get(field) or "").strip() for field in FIELDS) for item in findings)
    grounded = all(isinstance(item, dict) and bool(item.get("问题原文")) and str(item["问题原文"]) in material for item in findings)
    return {
        "parse_ok": isinstance(answer, dict),
        "schema_ok": schema_ok,
        "field_complete": complete,
        "quote_grounded": grounded,
        "has_finding": bool(findings),
    }
