"""段落级审查：每个段落按需注入 skill，单次调用产出 JSON。"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from core import skill_store
from core.ai_client import LightAIClient
from core.json_parser import try_parse_json
from core.segmenter import Segment


SYSTEM = (
    "你是 GB/T 1.1-2020 标准审查执行器。只依据给定的 Skill 规则和待审材料审查，只输出 JSON："
    '{"checks":[...],"findings":[...]}。\n'
    "只报告在给定文本中可直接核实的问题；无法从文本确认时不报告。\n"
    "每条 finding 必须有 判断、所处位置、问题原文、存在的问题、修改建议、规则依据。\n"
    "问题原文必须逐字取自待审材料，不得改写或概括。\n"
    "没有问题时 findings 为空数组。不要输出 Markdown 代码块。"
)

SKILL_ORDER = (
    "01_essential_elements", "02_structure_numbering", "03_document_title", "04_scope",
    "05_normative_references", "06_terms_definitions", "07_main_text_elements", "08_clause_types",
    "09_references_citations", "10_annexes", "11_figures", "12_tables",
    "13_values_formulas", "14_notes_examples_footnotes", "16_language_expression",
)


def max_skills_per_call() -> int:
    return int(os.environ.get("SEGMENT_SKILLS_PER_CALL", "4"))


def segments_per_call() -> int:
    return int(os.environ.get("SEGMENT_PER_CALL", "3"))


def build_prompt(segments: list[Segment]) -> str:
    skills: list[str] = []
    for segment in segments:
        for skill in segment.skills:
            if skill not in skills:
                skills.append(skill)
    skills = [s for s in SKILL_ORDER if s in skills]
    parts = [SYSTEM, ""]
    for skill in skills:
        text = skill_store.get_skill(skill) or ""
        if text:
            parts.append(f"【Skill 全文】\n{_condense(text)}\n")
    for segment in segments:
        parts.append(f"【待审材料】\n{segment.text.strip()}\n")
    parts.append(
        "规则依据字段填实际命中的 skill 与规则编号，例如 08_clause_types#1。"
        "所处位置填材料内可见的章条号或标题。"
    )
    return "\n".join(parts)


def _condense(text: str, limit: int = 1600) -> str:
    """Skill 过长时只保留审查范围、可审查清单与检查要点。"""
    if len(text) <= limit:
        return text.strip()
    kept, capture = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            capture = any(key in line for key in ("审查范围", "可审查", "检查要点"))
            if capture:
                kept.append(line)
            continue
        if capture:
            kept.append(line)
        elif line.lstrip().startswith("- [ ]"):
            kept.append(line)
    body = "\n".join(kept).strip()
    return body[:limit] if len(body) > limit else body


ALL_SKILLS = tuple(SKILL_ORDER)

SKILL_ALIASES = {
    # 模型自造的英文规则前缀
    "01_required_elements": "01_essential_elements",
    "01_essential_elements": "01_essential_elements",
    "02_structure": "02_structure_numbering",
    "02_structure_numbering": "02_structure_numbering",
    "03_title": "03_document_title",
    "03_document_title": "03_document_title",
    "04_clause_types": "08_clause_types",
    "05_references": "05_normative_references",
    "06_numbers_formulas": "13_values_formulas",
    # 中文主题名
    "必备要素": "01_essential_elements",
    "结构": "02_structure_numbering",
    "编号": "02_structure_numbering",
    "名称": "03_document_title",
    "范围": "04_scope",
    "引用文件": "05_normative_references",
    "术语": "06_terms_definitions",
    "正文要素": "07_main_text_elements",
    "条款类型": "08_clause_types",
    "引用": "09_references_citations",
    "附录": "10_annexes",
    "图": "11_figures",
    "表": "12_tables",
    "数值": "13_values_formulas",
    "公式": "13_values_formulas",
    "16_language_expression": "16_language_expression",
    "language_expression": "16_language_expression",
    "语言表达": "16_language_expression",
    "缩略语": "16_language_expression",
    "示例": "14_notes_examples_footnotes",
    "脚注": "14_notes_examples_footnotes",
}

COMPLIANT_PATTERN = re.compile(
    r"使用正确|格式正确|符合要求|不构成问题|属正常|无问题|本身符合|可接受|无需修改|未发现问题"
)


def _is_compliant(item: dict[str, Any]) -> bool:
    """模型常把「检查通过」也写成 finding，只保留判定为违规的条目。"""
    problem = str(item.get("存在的问题") or "")
    suggestion = str(item.get("修改建议") or "").strip()
    if suggestion in {"无需修改", "无需修改。", "无", "不涉及修改"}:
        return True
    if not problem.strip():
        return True
    # 问题描述整体在说「没问题」才算合规；出现缺陷词就不算
    if not COMPLIANT_PATTERN.search(problem):
        return False
    return not re.search(r"不一致|缺少|缺失|多余|不规范|应改|不符合|未使用|错误|重复|矛盾", problem)


def _normalize(item: dict[str, Any], segments: list[Segment], skill_names: list[str]) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    if _is_compliant(item):
        return None
    original = str(item.get("问题原文") or "").strip()
    if not original:
        return None
    location = str(item.get("所处位置") or "").strip()
    for segment in segments:
        position = segment.text.find(original)
        if position >= 0:
            return {
                "chapter": location or segment.heading,
                "original_text": original,
                "problem": str(item.get("存在的问题") or "").strip(),
                "suggestion": str(item.get("修改建议") or "").strip(),
                "skill_used": _pick_skill(item.get("规则依据"), skill_names),
                "error_type": _error_type(item),
                "rule_ref": str(item.get("规则依据") or "").strip(),
                "source": "segment",
                "char_offset": segment.char_start + position,
                "segment_id": segment.segment_id,
            }
    return None


def _pick_skill(rule_ref: Any, skill_names: list[str]) -> str:
    """同一 rule_ref 必须映射到同一 Skill，不能随批次变化。"""
    text = str(rule_ref or "")
    prefix = text.split("#")[0].strip()
    if prefix in ALL_SKILLS:
        return prefix
    if prefix in SKILL_ALIASES:
        return SKILL_ALIASES[prefix]
    digits = re.match(r"^(\d{2})[_\s]", prefix)
    if digits:
        for name in ALL_SKILLS:
            if name.startswith(digits.group(1) + "_"):
                return name
    for alias, name in SKILL_ALIASES.items():
        if alias and alias in text:
            return name
    for name in ALL_SKILLS:
        if name in text:
            return name
    return "unknown"


def _error_type(item: dict[str, Any]) -> str:
    value = str(item.get("错误类型") or "").strip()
    return value or "规则不符"


def run(segments: list[Segment], client: LightAIClient, model: str,
        max_workers: int = 8, trace=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按批并发审查。返回 (findings, 统计)。"""
    per_call = segments_per_call()
    per_skill = max_skills_per_call()
    batches = _batches(segments, per_call, per_skill)
    if trace is not None:
        trace.write("segment_batches", batches=len(batches),
                    segments=[{"id": s.segment_id, "kind": s.kind, "heading": s.heading,
                               "chars": len(s.text), "skills": s.skills} for s in segments],
                    plan=[[s.segment_id for s in batch] for batch in batches])

    def work(batch: list[Segment]) -> tuple[list[dict[str, Any]], dict[str, int], str, str]:
        prompt = build_prompt(batch)
        names = sorted({s for segment in batch for s in segment.skills})
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "errors": 0}
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            seed=42,
            max_tokens=int(os.environ.get("SEGMENT_MAX_TOKENS")
                           or os.environ.get("MODEL_MAX_TOKENS")
                           or 4096),
        )
        usage["calls"] = 1
        if getattr(response, "usage", None):
            usage["prompt_tokens"] = int(response.usage.get("prompt_tokens") or 0)
            usage["completion_tokens"] = int(response.usage.get("completion_tokens") or 0)
        content = response.choices[0].message.content if response.choices else ""
        finish = response.choices[0].finish_reason if response.choices else None
        parsed, error = try_parse_json(content or "")
        if finish == "length" or not isinstance(parsed, dict):
            usage["errors"] = 1
            if finish == "length":
                print(f"[segment] output truncated at max_tokens, batch dropped", flush=True)
            else:
                print(f"[segment] parse failed: {error[:160]}", flush=True)
            return [], usage, prompt, str(content or "")
        findings = []
        for item in parsed.get("findings") or []:
            normalized = _normalize(item, batch, names)
            if normalized:
                findings.append(normalized)
        return findings, usage, prompt, str(content or "")

    results: list[list[dict[str, Any]]] = [None] * len(batches)  # type: ignore[list-item]
    stats = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "errors": 0, "batches": len(batches)}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = {pool.submit(work, batch): index for index, batch in enumerate(batches)}
        for future, index in futures.items():
            findings, usage, prompt, raw = future.result()
            results[index] = findings
            for key in ("prompt_tokens", "completion_tokens", "calls", "errors"):
                stats[key] += usage[key]
            if trace is not None:
                trace.write("segment_call", batch=index,
                            segments=[s.segment_id for s in batches[index]],
                            prompt_chars=len(prompt), prompt=prompt, response=raw,
                            findings=findings, **usage)
    findings = [item for batch_result in results for item in (batch_result or [])]
    return findings, stats


def _batches(segments: list[Segment], per_call: int, per_skill: int) -> list[list[Segment]]:
    """按估算字符预算打包，控制单次 prompt 不超过训练长度附近。"""
    budget = int(os.environ.get("SEGMENT_PROMPT_CHARS", "60000"))
    batches: list[list[Segment]] = []
    current: list[Segment] = []
    current_skills: set[str] = set()

    def cost(items: list[Segment], skills: set[str]) -> int:
        skill_chars = sum(len(skill_store.get_skill(s) or "") for s in skills)
        return skill_chars + sum(len(segment.text) for segment in items)

    for segment in segments:
        candidate_skills = current_skills | set(segment.skills)
        candidate = current + [segment]
        if (current
                and (len(current) >= per_call
                     or len(candidate_skills) > per_skill
                     or cost(candidate, candidate_skills) > budget)):
            batches.append(current)
            current, current_skills = [segment], set(segment.skills)
            continue
        current = candidate
        current_skills = candidate_skills
    if current:
        batches.append(current)
    return batches