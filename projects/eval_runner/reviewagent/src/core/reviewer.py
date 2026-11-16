"""纯文本审查发现的原文证据复核。"""

import json
import os
import re
from core.ai_client import LightAIClient
from core import skill_store
from infrastructure.otel_tracer import get_tracer


def _load_skill_rule(skill_used: str) -> str:
    """根据 skill_used 名称加载 skill 文件的 GB/T 1.1 审查规则。"""
    if not skill_used:
        return ""
    content = skill_store.get_skill(skill_used)
    if content is not None:
        return content
    return skill_store.fuzzy_match(skill_used) or ""


REVIEW_SINGLE_PROMPT = """你是 GB/T 1.1—2020 纯文本审查复核员。只依据提供的 TXT 及审查规则判断单条 finding。
检查问题位置、逐字原文、具体错误类型、规则依据和修改建议。若需要 PDF/Word 的视觉信息才能确认，或原文证据不足，返回 low；不能假定缺失的版式信息存在问题。只输出 JSON 对象，字段为 review_confidence（high/low）、review_note、evidence。"""


def review_finding_single(finding: dict, doc_content: str, key_index: int = 0, seed: int = None) -> dict:
    """复核单条 finding，返回 review_confidence + evidence。

    Args:
        finding: 单条 finding 字典
        doc_content: 文档全文（LLM 自行定位相关段落）
        key_index: API key 索引
        seed: random seed for reproducibility
    """
    model = os.environ.get("REVIEW_MODEL_NAME") or os.environ.get("MODEL_NAME")
    client = LightAIClient(start_index=key_index)

    MAX_CHARS = 40000
    if len(doc_content) > MAX_CHARS:
        doc_content = doc_content[:MAX_CHARS] + "\n\n[...文档过长，已截断]"

    if not doc_content.strip():
        doc_content = "[文档内容为空，无法进行证据核查]"

    user_prompt = (
        "## 文档全文\n\n请在以下文档中自行定位与审查发现相关的段落。\n\n```\n" + doc_content + "\n```\n\n"
        + "## 审查发现\n\n"
        + f"- **章节**：{finding.get('chapter', '')}\n"
        + f"- **问题原文**：{finding.get('original_text', '')}\n"
        + f"- **存在的问题**：{finding.get('problem', '')}\n"
        + f"- **修改建议**：{finding.get('suggestion', '')}\n"
        + f"- **严重程度**：{finding.get('severity', '')}\n"
        + f"- **规则依据**：{finding.get('rule_ref', '')}\n"
        + f"- **多轮检出次数**：{finding.get('multi_run_count', 1)}\n"
    )

    skill_rule = _load_skill_rule(finding.get("skill_used", ""))
    if skill_rule:
        review_rules = skill_rule[:3000]
        user_prompt += "\n## 适用的审查规则\n\n```\n" + review_rules + "\n```\n"

    messages = [
        {"role": "system", "content": REVIEW_SINGLE_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        actual_seed = seed if seed is not None else 42
        response = client.chat.completions.create(
            model=model, messages=messages, temperature=0, seed=actual_seed,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            json_match = re.search(r'\{[\s\S]*\}', content)
            result = json.loads(json_match.group()) if json_match else {}

        # OTel: 复核 LLM span
        _rev_tracer = get_tracer()
        if _rev_tracer:
            try:
                from infrastructure.otel_tracer import messages_to_otlp_json, assistant_output_to_otlp_json
                _rev_usage = getattr(response, "usage", None) or {}
                _rev_span = _rev_tracer.start_span(
                    f"chat {model}",
                    attributes={
                        "gen_ai.operation.name": "chat",
                        "gen_ai.request.model": model,
                        "gen_ai.request.temperature": 0,
                        "gen_ai.input.messages": messages_to_otlp_json(messages, truncate=800),
                        "gen_ai.output.messages": assistant_output_to_otlp_json("assistant", content, truncate=800),
                        "gen_ai.usage.input_tokens": _rev_usage.get("prompt_tokens", 0),
                        "gen_ai.usage.output_tokens": _rev_usage.get("completion_tokens", 0),
                    },
                )
                _rev_span.end()
            except Exception:
                pass

        return {
            "review_confidence": result.get("review_confidence", "unknown"),
            "review_note": result.get("review_note", ""),
            "evidence": result.get("evidence", ""),
            "_usage": getattr(response, "usage", None) or {},
        }
    except Exception as e:
        return {
            "review_confidence": "unknown",
            "review_note": "复核失败: {}".format(e),
            "evidence": "",
        }
