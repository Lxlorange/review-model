"""模型初审与逐条复核。"""

from __future__ import annotations

import json
import os
import re
import time

from core.prompts import LAYOUT_RULES, build_prompt, load_skill_text
from core.segmenter import ALL_SKILLS
from core.batching import PromptBudget, ReviewJob, review_jobs
from collections import deque

# 外部端点的瞬时失败重试；持续失败仍作废整轮，不静默吞掉
TRANSIENT_RETRIES = int(os.environ.get("REVIEW_RETRIES") or 2)
RETRY_BACKOFF_S = float(os.environ.get("REVIEW_RETRY_BACKOFF_S") or 3)

TRANSIENT_MARKERS = (
    "502", "503", "504", "429", "timeout", "timed out", "connection",
    "temporarily", "overloaded", "rate limit", "bad gateway", "gateway time-out",
)


def _transient(detail: str) -> bool:
    return any(marker in detail for marker in TRANSIENT_MARKERS)


def parse_json(text: str):
    if not isinstance(text, str) or not text.strip():
        return None
    value = re.sub(r"^```[a-zA-Z]*\s*", "", text.strip())
    value = re.sub(r"```$", "", value).strip()
    block = re.search(r"\{.*\}", value, re.S)
    for candidate in (value, block.group(0) if block else None):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def dedupe_findings(findings: list[dict], judge=None, trace=None) -> tuple[list[dict], int]:
    """合并重复 finding。

    两级判定：
      1. 原文区间、规则与完整问题完全相同 → 必合并
      2. 位置相近 → 交给 judge 判断是否同一问题（judge 为 None 时跳过）

    分段审查会对相邻段落重复报同一处问题，措辞往往略有不同，
    只靠字符串比对合不掉，所以要靠语义判定。
    """
    best: list[dict] = []
    dropped = 0
    for item in findings:
        offset = item.get("char_offset") or 0
        hit_index = -1
        if item.get("locate_status") == "unresolved":
            best.append(item)
            continue
        for index, existing in enumerate(best):
            if existing.get("locate_status") == "unresolved":
                continue
            if (existing.get("skill_used") != item.get("skill_used")
                    or existing.get("object_id") != item.get("object_id")):
                continue
            e_offset = existing.get("char_offset") or 0
            if offset == e_offset and all(existing.get(key) == item.get(key) for key in
                                          ("char_end", "规则依据", "存在的问题", "问题原文", "verify_status")):
                hit_index = index
                break
            if judge is not None and item.get("verify_status") == existing.get("verify_status") and abs(offset - e_offset) <= 200:
                if judge.same(existing, item):
                    hit_index = index
                    break
        if hit_index < 0:
            best.append(item)
            continue
        dropped += 1
        hit = best[hit_index]
        if item.get("source") != hit.get("source") and "vision" in (item.get("source"), hit.get("source")):
            if item.get("source") == "vision":
                best[hit_index] = item
        elif len(str(item.get("修改建议") or "")) > len(str(hit.get("修改建议") or "")):
            best[hit_index] = item
        if trace is not None:
            trace.write("dedup_merge", inputs=[hit, item], selected=best[hit_index].get("trace_id"))
    return best, dropped


def locate_quote(doc, quote, batch, segment_id, *, before="", after=""):
    """在待审单元内寻找唯一证据，归一化空白时保留原文坐标。"""
    candidates = [seg for seg in batch if seg.segment_id == segment_id] if segment_id else batch
    if not candidates:
        return batch[0].char_start, None, "unresolved"
    quote = quote.strip()
    compact = "".join(quote.split())
    if compact:
        for status in ("exact", "partial"):
            hits = []
            for seg in candidates:
                body = doc.text[seg.char_start:seg.char_end]
                needle = quote
                if status == "partial":
                    positions = [i for i, char in enumerate(body) if not char.isspace()]
                    body = "".join(body[i] for i in positions)
                    needle = compact
                pos = body.find(needle)
                while pos >= 0:
                    stop = pos + len(needle)
                    left, right = pos, stop
                    if status == "partial":
                        left, right = positions[pos], positions[stop - 1] + 1
                    left += seg.char_start
                    right += seg.char_start
                    prefix = doc.text[seg.char_start:left]
                    suffix = doc.text[right:seg.char_end]
                    if (not before or prefix.rstrip().endswith(before.rstrip())) and (
                            not after or suffix.lstrip().startswith(after.lstrip())):
                        if hits:
                            return candidates[0].char_start, None, "unresolved"
                        hits.append((left, right, status))
                    pos = body.find(needle, pos + 1)
            if hits:
                return hits[0]
    return candidates[0].char_start, None, "unresolved"


def _skill_of(item, batch, focus_skill: str = "") -> tuple[str, str]:
    """返回 (skill_id, 来源)。

    按 Skill 分组时直接采信 focus_skill，不需要解析模型输出。
    """
    if focus_skill:
        return focus_skill, "focus"
    rule = str(item.get("规则依据") or "")
    match = re.match(r"([0-9]{2}_[a-z_]+)", rule)
    if match and match.group(1) in ALL_SKILLS:
        return match.group(1), "from_rule_ref"
    # 规则依据里没有合法 Skill：记为 unknown，不静默回退到别的 Skill
    return "", "unknown"


def visual_request(doc, batch, need, focus_skill, *, known_span=None):
    scope = [seg.segment_id for seg in batch]
    if not isinstance(need, dict):
        return {"error": "need_vision 格式无效", "segments": scope, "skill": focus_skill}
    question = str(need.get("question") or "").strip()
    quote = str(need.get("quote") or need.get("问题原文") or "").strip()
    segment_id = str(need.get("segment_id") or "")
    skill, _ = _skill_of(need, batch, focus_skill)
    rule = str(need.get("规则依据") or skill)
    context = need.get("page_context", "current")
    request = dict(question=question, quote=quote, skill=skill, rule=rule, page_context=context,
                   segments=scope)
    if segment_id in scope:
        request["segment_id"] = segment_id
    object_id = str(need.get("object_id") or "").strip()
    if object_id:
        request["object_id"] = object_id
    if not question or not skill or (segment_id and segment_id not in scope):
        request["error"] = "视觉请求缺少有效的问题、引文、单元或 Skill"
    elif context not in ("current", "previous", "next", "both"):
        request["error"] = "视觉请求的相邻页范围无效"
    elif object_id:
        owners = [seg for seg in batch if seg.segment_id == segment_id]
        if len(owners) != 1 or object_id not in doc.layout_nodes(owners[0].char_start, owners[0].char_end)[1]:
            request["error"] = "所选页面对象未出现在该单元的结构旁证中"
            return request
        owner = owners[0]
        node = doc.page_nodes[object_id]
        page = node["page"]
        request.update(heading=owner.heading, char_start=owner.char_start, char_end=None,
                       quote="", locate_status="object", page_hint=page,
                       evidence=f"PDF 第 {page} 页，页面宽高 {doc.page_sizes[page]} pt。"
                                f"目标 {object_id}，{node['kind']}，左上原点矩形 {node['box']} pt。")
    elif not any(ch.isalnum() for ch in quote.replace("[图片]", "").replace("[绘图对象]", "")):
        request["error"] = "文字锚点仅含占位符、空白或符号，需要真实引文或页面对象 ID"
    else:
        if known_span is not None:
            offset, end, status = known_span
        else:
            offset, end, status = locate_quote(doc, quote, batch, segment_id,
                                               before=str(need.get("before") or ""),
                                               after=str(need.get("after") or ""))
        if end is None:
            request["error"] = "视觉请求引文无法唯一定位到材料"
        else:
            owner = next(seg for seg in batch if seg.char_start <= offset < seg.char_end)
            request.update(segment_id=owner.segment_id, heading=owner.heading, char_start=offset,
                           char_end=end, quote=doc.text[offset:end], locate_status=status,
                           page_hint=doc.page_for(offset, end), evidence=(f"章节：{doc.section_at(offset)}\n引文附近正文："
                                     f"{doc.text[max(owner.char_start, offset-100):min(owner.char_end, end+100)]}\n"
                                     + doc.layout_context(offset, end)))
    return request


def _completion(client, trace, stage, context, **params):
    """调用模型并记录轨迹。网关抖动重试，其余异常直接抛出。"""
    request = trace.write(stage + "_request", **context, input=params)
    retries = int(os.environ.get("REVIEW_RETRIES") or 2)
    backoff = float(os.environ.get("REVIEW_RETRY_BACKOFF_S") or 3)
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(**params)
            choice = response.choices[0]
        except Exception as exc:
            detail = str(exc).lower()
            trace.write(stage + "_failure", input_step=request, attempt=attempt + 1,
                        error=str(exc)[:200])
            if attempt < retries and _transient(detail):
                time.sleep(backoff * (attempt + 1))
                continue
            raise
        trace.write(stage + "_response", input_step=request, output=choice.message.content,
                    finish_reason=choice.finish_reason, usage=getattr(response, "usage", None))
        return response


def add_layer(doc, segments, use_model: bool, doc_index, trace, visual_requests) -> tuple[list[dict], dict]:
    """加法层。默认按 Skill 组织：一个 Skill 一次调用，规则全文注入。

    同一 Skill 的多个段合在一次调用里，既保证规则完整，又不让多个
    Skill 互相挤占注意力。SEGMENT_GROUP_BY=segment 可退回旧的按段分组。
    """
    stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}
    if not use_model:
        return [], stats

    from core.ai_client import LightAIClient
    from core.skill_store import get_skill

    model = os.environ.get("MODEL_NAME") or ""
    if not model:
        raise RuntimeError("启用模型时必须设置 MODEL_NAME")
    client = LightAIClient()

    group_by = (os.environ.get("SEGMENT_GROUP_BY") or "skill").strip().lower()
    skills = sorted({s for seg in segments for s in seg.skills})
    # 规则全文注入，不压缩：单个 Skill 4,000–7,500 字，上下文完全够
    skill_texts = {s: load_skill_text(s, get_skill) for s in skills}

    if any(not text for text in skill_texts.values()):
        raise ValueError("启用的 Skill 缺少规则文本")

    budget = PromptBudget()
    def prompt_for(batch, skill, batch_skills=None):
        return build_prompt(batch, doc_index, skill_texts, skill, doc, batch_skills=batch_skills)

    jobs = deque(review_jobs(segments, group_by, budget, doc, prompt_for))
    stats["planned_calls"] = len(jobs)
    stats["full_plan_calls"] = len(jobs)
    trace.write("add_plan", group_by=group_by, jobs=len(jobs), full_jobs=stats["full_plan_calls"],
                plan=[{"skill": job.skill, "segments": [(s.segment_id, s.char_start, s.char_end) for s in job.batch],
                       "estimated_tokens": job.tokens} for job in jobs],
                skills=len(skills), context_tokens=budget.context, prompt_budget=budget.limit,
                output_tokens=budget.output, count_method="tokenizer" if budget.tokenizer else "utf8_bytes")
    findings: list[dict] = []
    number = 0
    while jobs:
        job = jobs.popleft()
        focus_skill, batch = job.skill, job.batch
        number += 1
        scope = [seg.segment_id for seg in batch]
        context = {"batch": number, "skill": focus_skill, "segments": scope,
                   "ranges": [(s.char_start, s.char_end) for s in batch]}
        if job.tokens > budget.limit:
            stats["errors"] += 1
            stats.setdefault("incomplete_segments", []).extend(scope)
            trace.write("add_error", batch=number, segments=scope, skill=focus_skill,
                        prompt=job.prompt, error="单元和必要旁证超过窗口", estimated=job.tokens, budget=budget.limit)
            continue
        length_limited = False
        parsed = None
        last_error = ""
        for attempt in range(1 + TRANSIENT_RETRIES):
            try:
                response = _completion(client, trace, "add", {**context, "attempt": attempt + 1},
                    model=model,
                    messages=[{"role": "user", "content": job.prompt}],
                    temperature=0, seed=42, max_tokens=budget.output)
                stats["calls"] += 1
                if getattr(response, "usage", None):
                    stats["prompt_tokens"] += int(response.usage.get("prompt_tokens") or 0)
                    stats["completion_tokens"] += int(response.usage.get("completion_tokens") or 0)
                choice = response.choices[0]
                if choice.finish_reason == "length":
                    length_limited = True
                    raise ValueError("审查输出达到 token 上限")
                content = choice.message.content
            except Exception as exc:  # noqa: BLE001
                detail = str(exc).lower()
                length_limited = length_limited or any(marker in detail for marker in (
                    "context_length_exceeded", "maximum context length", "context window",
                    "input is too long", "max_output_tokens reached", "没有返回正文或工具调用：max_output_tokens"))
                last_error = f"{type(exc).__name__}: {exc}"
                # 传输层重试已在 _completion 内完成，这里只处理输出截断
                break
            parsed = parse_json(content)
            batch_findings = parsed.get("findings") if isinstance(parsed, dict) else None
            if isinstance(parsed, dict) and "findings" not in parsed and parsed.get("need_vision"):
                batch_findings = []
            if isinstance(batch_findings, list) and not any(
                    not isinstance(item, dict) or not isinstance(item.get("存在的问题"), str)
                    or not item["存在的问题"].strip()
                    for item in batch_findings):
                break
            # schema 不合规：多半是截断或模型偶发，重试一次
            last_error = "审查返回不符合 findings schema"
            parsed = None
            if attempt < TRANSIENT_RETRIES:
                trace.write("add_retry", batch=number, attempt=attempt, reason=last_error)
                time.sleep(RETRY_BACKOFF_S * attempt)
                continue
        if parsed is None:
            if length_limited and len(batch) > 1:
                middle = len(batch) // 2
                for part in (batch[middle:], batch[:middle]):
                    prompt = prompt_for(part, focus_skill)
                    jobs.appendleft(ReviewJob(focus_skill, part, prompt, budget.count(prompt)))
                trace.write("add_split", batch=number, segments=scope, skill=focus_skill, reason=last_error[:200])
                continue
            stats["errors"] += 1
            stats.setdefault("incomplete_segments", []).extend(scope)
            trace.write("add_error", batch=number, error=last_error[:200])
            continue
        batch_findings = parsed.get("findings") if isinstance(parsed, dict) else None
        if isinstance(parsed, dict) and "findings" not in parsed and parsed.get("need_vision"):
            batch_findings = []
        trace.write("add_parsed", **context, output=parsed)
        start_finding, start_request = len(findings), len(visual_requests)
        needs = parsed.get("need_vision", [])
        if needs is None or needs is False:
            needs = []
        if not isinstance(needs, list):
            needs = [needs]
        for item in batch_findings:
            item.pop("_visual_request", None)
            # 兼容旧模型把待核验的问题写在 finding 内。结论待视觉确认。
            if item.get("need_vision"):
                nested = item["need_vision"]
                need = {**item, **nested} if isinstance(nested, dict) else item
                item["_visual_request"] = visual_request(doc, batch, need, focus_skill)
                visual_requests.append(item["_visual_request"])
        visual_requests.extend(visual_request(doc, batch, need, focus_skill) for need in needs)
        for ordinal, item in enumerate(batch_findings, 1):
            item["trace_id"] = f"add-{number}-{ordinal}"
            if item.get("判断") not in (None, "", "违规") and not item.get("need_vision"):
                trace.write("add_filtered", batch=number, input=item, reason="不属于违规候选")
                continue
            quote = str(item.get("问题原文") or "")
            offset, end, status = locate_quote(doc, quote, batch, item.get("segment_id"),
                                               before=str(item.get("before") or ""), after=str(item.get("after") or ""))
            # 只输出本机实际取得的版面与视觉证据。
            for key in ("object_id", "page", "layout_evidence", "visual_evidence", "visual_pages", "verify_status", "verification"):
                item.pop(key, None)
            if end is not None:
                item["问题原文"] = doc.text[offset:end]
            item["char_end"] = end
            item["char_offset"] = offset
            item["locate_status"] = status
            stats[f"locate_{status}"] = stats.get(f"locate_{status}", 0) + 1
            skill, skill_source = _skill_of(item, batch, focus_skill)
            item["skill_used"] = skill
            item["skill_source"] = skill_source
            if skill_source == "unknown":
                stats["skill_unknown"] = stats.get("skill_unknown", 0) + 1
            item["source"] = "model"
            findings.append(item)
        trace.write("add_batch", batch=number, segments=scope, skill=focus_skill, prompt_tokens_estimate=job.tokens,
                    model_checks=parsed.get("checks"), findings=len(batch_findings),
                    output=findings[start_finding:], visual_requests=visual_requests[start_request:])
    return findings, stats


# ---------------------------------------------------------------- 减法层


def related_headings(doc, offset):
    """返回附近父条、同级条和子条的已解析标题。"""
    stack, entries = [], []
    current = None
    for heading in doc.headings():
        while stack and stack[-1].level >= heading.level:
            stack.pop()
        parent = stack[-1] if stack else None
        entries.append((heading, parent))
        if heading.char_start <= offset:
            current = (heading, parent)
        stack.append(heading)
    if current is None:
        return []
    active, parent = current
    nearby = [h for h, p in entries if h is parent or p is parent or p is active]
    nearby.sort(key=lambda h: (h is not active and h is not parent, abs(h.char_start - offset)))
    return [h.display_heading[:160] for h in sorted(nearby[:24], key=lambda h: h.char_start)]


def subtract_layer(findings: list[dict], doc, use_verify: bool, trace, doc_index, pending=None) -> tuple[list[dict], dict]:
    stats = {"verify_calls": 0, "verify_prompt_tokens": 0, "verify_completion_tokens": 0,
             "dropped": 0, "unverified": 0, "errors": 0}
    if not use_verify or not findings:
        # 未开启复核时全部标 UNVERIFIED，不能假装已核验
        for item in findings:
            if item.get("verify_status") == "unverified":
                stats["unverified"] += 1
            else:
                item["verify_status"] = "vision_checked" if item.get("source") == "vision" else "skipped"
        return findings, stats

    from core.ai_client import LightAIClient

    model = os.environ.get("MODEL_NAME") or ""
    client = LightAIClient()
    from core.skill_store import get_skill
    rules = {skill: get_skill(skill) for skill in {f.get("skill_used") for f in findings} if skill}
    structure = doc_index.summary()
    keep: list[dict] = []
    for index, item in enumerate(findings):
        # 定位失败的不送复核：窗口本身是错的
        if (item.get("locate_status") == "unresolved" or item.get("verify_status") == "unverified"
                or not rules.get(item.get("skill_used"))):
            item["verify_status"] = "unverified"
            stats["unverified"] += 1
            trace.write("verify_skipped", finding=item, rule_available=bool(rules.get(item.get("skill_used"))))
            keep.append(item)
            continue
        quote = str(item.get("问题原文") or "")
        offset = int(item.get("char_offset") or 0)
        end = item.get("char_end") or offset + len(quote)
        window = doc.text[max(0, offset - 600):end + 600]
        headings = related_headings(doc, offset)
        outline = "\n".join(headings) or "未取得"
        rule_text = rules[item["skill_used"]]
        observation = item.get("visual_evidence") or ""
        layout = ""
        if doc.source == "docx":
            layout = (f"{LAYOUT_RULES}\n所属章节：{doc.section_at(offset)}\n"
                      f"引文对应的版面旁证：\n{doc.layout_context(offset, end) or '未确认'}\n")
        if item.get("object_id"):
            layout += f"页面对象：{item['object_id']}，本项依据截图观察。\n"
        if item.get("visual_evidence"):
            pages = "、".join(map(str, item.get("visual_pages") or [item["page"]]))
            layout += f"第 {pages} 页视觉核验记录：{item['visual_evidence']}\n"
        prompt = (
            "你是标准审查复核员。依据规则全文、结构索引和原文窗口判断。缺少证据时不要推测。\n"
            "只输出 JSON。decision 取 confirmed、refuted 或 insufficient_evidence。另填 note 和布尔值 suggestion_minimal。\n"
            "所有裁定都必须填 summary。summary 给出一句话结论，只陈述事实与判断，不复述证据、不写规则编号，30 字以内；note 写完整推理与证据引用。\n"
            '输出示例：{"decision":"refuted","summary":"封面已标注CCS号，缺少CCS号的主张不成立。","note":"……","suggestion_minimal":true}\n'
            "confirmed 需要核实原文或页面对象、违规事实和规则前提。\n"
            "refuted 需要明确反证。counterevidence 对象的 source 取 text、heading、rule 或 vision，"
            "quote 填逐字反证，note 说明它如何推翻这条具体主张。"
            "若反证直接可见，basis 填 explicit_fact；若反驳依赖某项缺失或材料完整性，填 absence。"
            "章级索引、局部窗口或标题列表的缺项不能证明原件缺项。无法裁定时填 insufficient_evidence。\n"
            f"【规则全文】\n{rule_text}\n【全篇候选索引，仅供查找】\n{structure}\n"
            f"【解析到的关联标题，最多 24 条，可能漏识别或截断】\n{outline}\n"
            f"{layout}【原文窗口】\n{window}\n\n"
            f"【待复核】\n问题原文：{quote}\n存在的问题：{item.get('存在的问题') or ''}\n"
            f"修改建议：{item.get('修改建议') or ''}\n规则依据：{item.get('规则依据') or ''}\n")
        can_request = pending is not None and item.get("source") != "vision"
        if can_request:
            prompt += ('若裁定依赖尚未确认的页面事实，请仅返回 '
                       '{"need_vision":{"question":"待确认的问题","page_context":"current|previous|next|both"}}。')
        try:
            response = _completion(client, trace, "verify", {"index": index, "finding": item},
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=0, seed=42, max_tokens=2048)
            stats["verify_calls"] += 1
            if getattr(response, "usage", None):
                stats["verify_completion_tokens"] += int(response.usage.get("completion_tokens") or 0)
                stats["verify_prompt_tokens"] += int(
                    response.usage.get("prompt_tokens") or 0)
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise ValueError("复核输出达到 token 上限")
            verdict = parse_json(choice.message.content)
            if can_request and isinstance(verdict, dict) and "need_vision" in verdict:
                need = verdict["need_vision"]
                if not isinstance(need, dict) or not isinstance(need.get("question"), str) or not need["question"].strip():
                    raise ValueError("复核视觉请求缺少问题")
                trace.write("verify_pending", finding=item, request=need)
                pending.append((item, need))
                continue
            if not isinstance(verdict, dict):
                raise ValueError("复核返回不符合 schema")
            decision = verdict.get("decision")
            if decision is None:
                if verdict.get("insufficient_evidence") is True:
                    decision = "insufficient_evidence"
                elif all(type(verdict.get(k)) is bool for k in ("grounded", "rule_holds", "suggestion_minimal")):
                    decision = "confirmed" if verdict["grounded"] and verdict["rule_holds"] else "insufficient_evidence"
            if decision not in ("confirmed", "refuted", "insufficient_evidence"):
                raise ValueError("复核返回缺少有效裁定")
            if decision == "refuted":
                counter = verdict.get("counterevidence")
                counter = counter if isinstance(counter, dict) else {}
                sources = {"text": [window], "heading": headings, "rule": [rule_text], "vision": [observation]}
                cited = counter.get("quote")
                if (verdict.get("basis") != "explicit_fact" or not isinstance(cited, str)
                        or not any(ch.isalnum() for ch in cited) or not isinstance(verdict.get("note"), str) or not verdict["note"].strip()
                        or not any(cited in evidence for evidence in sources.get(str(counter.get("source")), []))):
                    decision = "insufficient_evidence"
                verdict["summary"] = "未取得可核对的明确反证，保留候选。"
            verdict["decision"] = decision
            if not isinstance(verdict.get("summary"), str) or not verdict["summary"].strip():
                verdict["summary"] = "复核未给出简短结论。"
        except Exception as exc:  # noqa: BLE001
            stats["errors"] += 1
            trace.write("verify_error", index=index, trace_id=item.get("trace_id"), error=str(exc))
            item["verify_status"] = "unverified"
            stats["unverified"] += 1
            keep.append(item)
            continue
        trace.write("verify_decision", trace_id=item.get("trace_id"), output=verdict)
        item["verification"] = verdict
        if decision == "insufficient_evidence":
            item["verify_status"] = "unverified"
            stats["unverified"] += 1
            keep.append(item)
            continue
        if decision == "refuted":
            item["verify_status"] = "dropped"
            stats["dropped"] += 1
            trace.write("verify_drop", index=index, char_offset=offset, skill=item["skill_used"],
                        claim=item.get("存在的问题"), verification=verdict)
            continue
        item["verify_status"] = "verified"
        keep.append(item)
    return keep, stats
