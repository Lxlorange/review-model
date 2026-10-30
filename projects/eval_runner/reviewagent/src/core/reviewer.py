"""
审查结果复核模块

设计理念（Harness 架构）：
- 主审查 Agent 输出 findings
- 复核 Agent 逐条复核，引用原文证据
- VL Agent 对排版/格式类问题二次验证
- 最后综合 review + VL 给出最终置信度

复核流程（由 main.py review_findings 编排）：
1. review_finding_single：每条 finding + 对应章节原文 → review_confidence + evidence + needs_vl
2. VL（排版/格式类）：vl_confidence + vl_note
3. review_finding_with_vl：综合 review + VL → 最终 review_confidence + review_note
"""

import json
import os
import re
from core.ai_client import LightAIClient
from core import skill_store
from infrastructure.otel_tracer import get_tracer


try:
    _THINKING_OFF_BODY = json.loads(os.environ.get(
        "REVIEW_THINKING_OFF_BODY",
        '{"chat_template_kwargs": {"enable_thinking": false}}',
    ))
except json.JSONDecodeError:
    _THINKING_OFF_BODY = {}


def _create_json(client, model, messages, seed, max_tokens):
    """空正文时关思考重试一次。"""
    response = client.chat.completions.create(
        model=model, messages=messages, temperature=0, seed=seed, max_tokens=max_tokens,
    )
    content = response.choices[0].message.content if response.choices else None
    if content and str(content).strip():
        return response, content
    if _THINKING_OFF_BODY:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages + [{"role": "user", "content": "不要思考，直接输出 JSON 对象。"}],
                temperature=0,
                seed=seed,
                max_tokens=max_tokens,
                extra_body=_THINKING_OFF_BODY,
            )
            content = response.choices[0].message.content if response.choices else None
        except Exception:
            pass
    return response, content


def _load_skill_rule(skill_used: str) -> str:
    """根据 skill_used 名称加载 skill 文件的 GB/T 1.1 审查规则。"""
    if not skill_used:
        return ""
    content = skill_store.get_skill(skill_used)
    if content is not None:
        return content
    return skill_store.fuzzy_match(skill_used) or ""


REVIEW_SINGLE_PROMPT = """你是 GB/T 1.1-2020 标准审查结果的复核员。

你的任务：复核以下单条审查发现（finding），判断其是否准确。

复核要点：
1. **证据核查**：在下方提供的章节原文中找到并引用具体证据，确认问题是否存在
2. **规则遵从**：下方提供的审查规则是审查的最终依据。判断 finding 是否与提供的审查规则一致——如果 finding 描述的违规行为确实存在于原文中，且与审查规则的检查项匹配，则 confidence 应为 "high"。即使你认为 GB/T 1.1 原文对某要求使用了"宜"等非强制措辞，也不应降低置信度——审查规则已由专家验证，是审查的最终依据。
3. **准确度**：问题描述是否准确？是否存在幻觉？提到的问题是真实存在的吗？注意：如果 finding 中引用了具体 GB/T 1.1 条款号（如"8.7.3.3"），该条款号不可信、不应作为判断依据，请忽略条款号，仅以问题描述和审查规则为准。
4. **TXT 缺失兜底**：如果 finding 涉及文档结构/编号/标题等（TXT 提取常丢失自动编号、章节号），且你在下方文档原文中找不到相关证据，**不应直接判 confidence=low**——TXT 可能丢失了原文中的编号信息。此时应将 needs_vl 设为 true，让 VL 查看原稿图片做最终判断。
5. **审查范围检查**：审查规则中如有"不应审查的内容"章节，请检查 finding 是否落入该范围。如果 finding 涉及明确标记为不应审查的内容，则 confidence 应为 "low"。
6. **rule_ref 检查**：检查 finding 中的 `rule_ref` 字段是否与审查规则中"可审查的内容"匹配。如果 `rule_ref` 指向的内容不在"可审查的内容"中，或 `rule_ref` 为空且无法在"可审查的内容"中找到对应规则，confidence 应为 "low"。
7. **多轮交叉参考**：如果提供了"多轮检出次数"，表示该 finding 在多次独立审查中被重复检出。次数越高（如3次），问题真实存在的可能性越大；仅检出1次时需更严格核查。

输出要求：只输出一个 JSON 对象（不要任何前后文字），包含以下字段：
- "review_confidence": "high"（确认正确）或 "low"（可疑/误判/超出审查范围）
- "review_note": 复核说明（1-2 句话，必须引用具体原文证据说明判断理由）
- "evidence": 原文中引用作为证据的精确文本片段
- "needs_vl": true 或 false。如果该问题涉及格式/排版/缺失/视觉等可能因 txt 提取而误判的方面（如缺少句号、标点符号、空格、编号格式、缩进等），设为 true；纯内容或规则判断类问题设为 false。**注意：当你在文档原文中找不到对应证据，但怀疑是 TXT 提取丢失导致时，也应设为 true。**"""


REVIEW_WITH_VL_PROMPT = """你是 GB/T 1.1-2020 标准审查结果的复核员。

以下是一条审查发现及其初步复核结论和视觉语言模型（VL）的验证结果。请综合两者给出最终判断。

文档全文（自行定位相关段落）：
```
{section_text}
```

审查发现：
- 章节：{chapter}
- 问题原文：{original_text}
- 存在的问题：{problem}
- 多轮检出次数：{multi_run_count}

初步复核：
- 置信度：{preliminary_confidence}
- 说明：{preliminary_note}
- 引用的证据：{evidence}

VL 视觉验证结果：
- 验证结论：{vl_confidence}
- VL 说明：{vl_note}

判断逻辑：
- VL 是直接查看原始文档页面图片的，比纯文本复核更可靠
- 如果 VL 未确认该问题，且多轮检出次数 < 4，优先以 VL 为准
- 多轮检出次数 >= 4 时，此问题已在多次独立审查中被验证，可靠性高。VL 未确认时应结合多轮检出次数重新评估，不应简单否定
- 如果 VL 确认存在，维持置信度

输出要求：只输出一个 JSON 对象：
{{"review_confidence": "high" 或 "low", "review_note": "最终复核说明（综合初步核查和 VL 结果，1-2 句话）"}}"""


REVIEW_RETHINK_PROMPT = """你是 GB/T 1.1-2020 标准审查结果的复核员。

这条审查发现的多轮检出次数为 {multi_run_count}/3 次，说明在多次独立审查中均被检出。VL 视觉模型未能确认此问题，但 VL 模型有时会因页面提取质量、图片分辨率等因素产生漏报。

请重新综合评估：
- 多轮独立审查均检出此问题，问题真实存在的可能性很高
- VL 未确认不能作为否定依据
- 请再次检查下方原文证据，做出最终判断

输出要求：只输出一个 JSON 对象：
{{"review_confidence": "high" 或 "low", "review_note": "最终复核说明（1-2 句话）"}}"""


def review_finding_single(finding: dict, doc_content: str, key_index: int = 0, seed: int = None) -> dict:
    """复核单条 finding，返回 review_confidence + evidence + needs_vl。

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
        response, content = _create_json(
            client, model, messages, actual_seed,
            int(os.environ.get("REVIEW_FINDING_MAX_TOKENS", "4096")),
        )
        content = content or ""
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
            "needs_vl": result.get("needs_vl", False),
            "_usage": getattr(response, "usage", None) or {},
        }
    except Exception as e:
        return {
            "review_confidence": "unknown",
            "review_note": "复核失败: {}".format(e),
            "evidence": "",
            "needs_vl": False,
        }


def review_finding_with_vl(finding: dict, doc_content: str, key_index: int = 0, seed: int = None, rethink: bool = False) -> dict:
    """综合 VL 结果给出最终判断，更新 review_confidence + review_note。

    Args:
        finding: 单条 finding 字典（须含 review_confidence, review_note, evidence, vl_confidence, vl_note）
        doc_content: 文档全文（LLM 自行定位相关段落）
        key_index: API key 索引
        rethink: 是否使用重新评估模式（多轮检出高但 VL 未确认时）
    """
    model = os.environ.get("REVIEW_MODEL_NAME") or os.environ.get("MODEL_NAME")
    client = LightAIClient(start_index=key_index)

    MAX_CHARS = 40000
    if len(doc_content) > MAX_CHARS:
        doc_content = doc_content[:MAX_CHARS] + "\n\n[...文档过长，已截断]"

    if not doc_content.strip():
        doc_content = "[文档内容为空]"

    skill_rule = _load_skill_rule(finding.get("skill_used", ""))
    skill_context = "\n## 适用的审查规则\n\n```\n" + skill_rule[:3000] + "\n```\n" if skill_rule else "\n## 适用的审查规则\n\n[未指定 skill，无专用审查规则，请基于 GB/T 1.1 通用知识复核]\n"

    if rethink:
        user_prompt = REVIEW_RETHINK_PROMPT.format(
            multi_run_count=finding.get("multi_run_count", 1),
        )
        user_prompt += (
            "\n\n## 文档全文\n\n```\n" + doc_content + "\n```\n\n"
            + "## 审查发现\n\n"
            + f"- **章节**：{finding.get('chapter', '')}\n"
            + f"- **问题原文**：{finding.get('original_text', '')}\n"
            + f"- **存在的问题**：{finding.get('problem', '')}\n"
            + f"- **修改建议**：{finding.get('suggestion', '')}\n"
            + f"- **严重程度**：{finding.get('severity', '')}\n"
            + f"- **规则依据**：{finding.get('rule_ref', '')}\n"
            + f"- **初步复核置信度**：{finding.get('review_confidence', 'unknown')}\n"
            + f"- **初步复核说明**：{finding.get('review_note', '')}\n"
            + f"- **引用的原文证据**：{finding.get('evidence', '')}\n"
            + f"- **VL 验证结论**：{finding.get('vl_confidence', 'unknown')}\n"
            + f"- **VL 说明**：{finding.get('vl_note', '')}\n"
        ) + skill_context
    else:
        user_prompt = REVIEW_WITH_VL_PROMPT.format(
            section_text=doc_content,
            chapter=finding.get("chapter", ""),
            original_text=finding.get("original_text", ""),
            problem=finding.get("problem", ""),
            multi_run_count=finding.get("multi_run_count", 1),
            preliminary_confidence=finding.get("review_confidence", "unknown"),
            preliminary_note=finding.get("review_note", ""),
            evidence=finding.get("evidence", ""),
            vl_confidence=finding.get("vl_confidence", "unknown"),
            vl_note=finding.get("vl_note", ""),
        ) + skill_context

    messages = [
        {"role": "system", "content": "你是 GB/T 1.1-2020 标准审查结果的复核员。综合初步复核和 VL 验证结果，给出最终判断。"},
        {"role": "user", "content": user_prompt},
    ]

    try:
        actual_seed = seed if seed is not None else 42
        response, content = _create_json(
            client, model, messages, actual_seed,
            int(os.environ.get("REVIEW_FINDING_MAX_TOKENS", "4096")),
        )
        content = content or ""
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            json_match = re.search(r'\{[\s\S]*\}', content)
            result = json.loads(json_match.group()) if json_match else {}

        # OTel: 综合复核 LLM span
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
            "_usage": getattr(response, "usage", None) or {},
        }
    except Exception as e:
        return {
            "review_confidence": "unknown",
            "review_note": "综合复核失败: {}".format(e),
        }
