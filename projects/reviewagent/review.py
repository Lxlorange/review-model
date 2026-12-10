# -*- coding: utf-8 -*-
"""文档审查命令行。

    python -m projects.reviewagent.review --input doc.pdf --out runs/r1
    python -m projects.reviewagent.review --input docs/ --out runs/r1 --no-verify

输出与 `data/runs/tests/pred_*/test_lora.jsonl` 同构，可直接用评估工具读取。
路径配对不写进产物，由调用方按需记录。

两层结构：
  加法层  索引上下文 + 分段审查，尽可能多报
  减法层  逐条复核 grounded / rule_holds，--no-verify 可关闭
不审查标点/全半角/空格等格式问题（PDF→文本不可信，且业务上由程序处理）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "projects/reviewagent/src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.document import load  # noqa: E402
from core.segmenter import ALL_SKILLS
from core.segments import split  # noqa: E402
from core import index as index_mod  # noqa: E402

SUPPORTED = {".pdf", ".docx", ".md", ".txt"}
PROFILES = ROOT / "projects/eval_runner/config.json"
ENV_FILE = ROOT / "projects/eval_runner/.env"
SKILL_DENY_DEFAULT = ""


# ---------------------------------------------------------------- 环境


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def apply_profile(name: str) -> None:
    load_env_file(ENV_FILE)
    profile = json.loads(PROFILES.read_text(encoding="utf-8"))["profiles"][name]
    key_env = profile.get("api_key_env") or "DS_V4_API_KEY"
    key = os.environ.get(key_env) or ""
    if not key:
        raise SystemExit(f"缺少 {key_env}，检查 {ENV_FILE}")
    os.environ["API_KEYS"] = key
    os.environ["API_BASE_URL"] = profile.get("base_url") or ""
    os.environ["MODEL_NAME"] = profile.get("model") or ""
    os.environ["MODEL_MAX_TOKENS"] = str(profile.get("max_tokens") or 8192)
    os.environ["MODEL_TIMEOUT_S"] = str(profile.get("timeout") or 180)
    os.environ["MODEL_API_STYLE"] = profile.get("api_style") or "chat"
    extra = profile.get("extra_body") or {}
    os.environ["MODEL_EXTRA_BODY"] = json.dumps(extra, ensure_ascii=False) if extra else ""
    headers = profile.get("extra_headers") or {}
    if headers:
        os.environ["MODEL_EXTRA_HEADERS"] = json.dumps(headers, ensure_ascii=False)


# ---------------------------------------------------------------- 转换


def mineru_convert(pdf: Path) -> str:
    cache_dir = ROOT / "data/minerU"
    cache_index_path = cache_dir / "index.json"
    if cache_index_path.is_file():
        try:
            cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache_index = {}
        for item in cache_index.values():
            if not isinstance(item, dict) or item.get("name") != pdf.name:
                continue
            md = cache_dir / str(item.get("md") or "")
            if md.is_file():
                print(f"    MinerU 缓存命中：{md.name}", flush=True)
                return md.read_text(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(ROOT / "projects/sft_data"))
    from sft_pipeline.mineru import MineruClient  # type: ignore

    print("    MinerU 解析中（首次较慢）", flush=True)
    return MineruClient().parse(pdf)


def parse_source(source: Path, work: Path):
    """返回 (StructuredDocument, 解析后文本路径)。

    DOCX 走 LibreOffice → FODT：python-docx 会静默丢掉内容控件（w:sdt）里的
    文字，实测关键引导语和文件名称都藏在控件里。可用 DOCX_PARSER=docx 切回旧解析。
    """
    suffix = source.suffix.lower()
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"{source.stem}.md"
    if suffix == ".docx":
        mode = (os.environ.get("DOCX_PARSER") or "fodt").strip().lower()
        if mode == "docx":
            doc = load(source)
        else:
            from core.fodt import load_docx
            doc = load_docx(source, work)
        path.write_text(doc.text, encoding="utf-8")
        return doc, path
    if suffix == ".pdf":
        path.write_text(mineru_convert(source), encoding="utf-8")
    else:
        shutil.copy2(source, path)
    doc = load(path)
    path.write_text(doc.text, encoding="utf-8")
    return doc, path


# ---------------------------------------------------------------- 加法层


SYSTEM_RULES = (
    "你是 GB/T 1.1-2020 标准审查执行器。只依据给定 Skill 和待审材料审查，只输出 JSON："
    '{"checks":[...],"findings":[...]}\n'
    "只报告能在给定材料中直接核实的问题；无法确认时不报告。\n"
    "每条 finding 必须有：判断、所处位置、问题原文、存在的问题、修改建议、规则依据。\n"
    "问题原文必须逐字取自材料，不得改写。没有问题时 findings 为空数组。\n"
    "合规、豁免、证据不足和撤回的判断均不得写入 findings。"
    "每条 finding 的判断填违规，segment_id 填引文所在的待审单元编号。\n"
    "不要输出 Markdown 代码块。\n"
    "不审查标点、全半角、空格、字体等格式问题，这些由程序处理；"
    "只审内容、结构、条款类型、引用。自动编号可能未呈现在纯文本中，不能据此认定原件漏编号。\n"
    "如果某处判断需要看原文的页面图像（表格结构、图内标号、公式符号），"
    '可以在结果里加 "need_vision": {"page": 页码, "question": "你想确认什么"}，'
    "系统会补一次视觉检查。不要因为看不到就猜，也不要把猜测写成 finding。\n"
    "【重要】你只看得到待审材料这一小段，但系统会附上「全篇章级标题」「全篇图表清单」。"
    "判断某个要素是否缺失时，必须以这份全篇清单为准——清单里有的章，"
    "不能因为本段没出现就说缺失。清单可能截断或漏识别，未列出或本段未提及都不足以证明全篇缺失。"
)


def condense(text: str, limit: int = 1600) -> str:
    """旧版压缩：只留审查范围与检查项，其余章节丢弃。

    仅供对照实验用（SKILL_RULES=condensed），默认走全文。
    实测会丢掉「豁免/合法场景」章节，导致把合法写法报成违规。
    """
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


def load_skill_text(skill: str, get_skill) -> str:
    """按 SKILL_RULES 决定注入全文还是压缩版。"""
    raw = (get_skill(skill) or "").strip()
    if (os.environ.get("SKILL_RULES") or "full").strip().lower() == "condensed":
        return condense(raw)
    return raw


def build_prompt(batch, doc_index, skill_texts, focus_skill: str = "") -> str:
    """构造审查 prompt。

    focus_skill 非空时只注入这一个 Skill 的全文规则（同 Skill 跨段批处理）。
    为空时退回旧行为：注入这批段涉及的所有 Skill。
    """
    if focus_skill:
        skills = [focus_skill]
    else:
        skills = []
        for segment in batch:
            for skill in segment.skills:
                if skill not in skills:
                    skills.append(skill)
    parts = [SYSTEM_RULES, ""]
    if focus_skill:
        parts.append(f"本次只审查这一个 Skill：{focus_skill}。"
                     f"其余类别的规则不在本次范围内，即使发现问题也不要报。\n")
    for skill in skills:
        text = skill_texts.get(skill) or ""
        if text:
            parts.append(f"【Skill 全文】\n{text}\n")

    # 全篇结构先给，模型据此判断"某要素是否存在"
    summary = doc_index.summary()
    if summary:
        parts.append("【全篇结构索引（已识别项，省略号表示截断）】")
        parts.append(summary + "\n")

    start = min(s.char_start for s in batch)
    end = max(s.char_end for s in batch)
    context = doc_index.context_for(start, end)
    if context:
        parts.append(context + "\n")

    for segment in batch:
        parts.append(f"【待审材料 {segment.segment_id}】\n{segment.text.strip()}\n")
    if focus_skill:
        parts.append(f"规则依据填 {focus_skill}#编号。")
    else:
        parts.append("规则依据填实际命中的 skill 与规则编号，例如 08_clause_types#1。")
    return "\n".join(parts)


def parse_json(text: str):
    if not text:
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


def dedupe_findings(findings: list[dict], judge=None) -> tuple[list[dict], int]:
    """合并重复 finding。

    两级判定：
      1. 位置 + 问题前 20 字完全相同 → 必合并
      2. 位置相近 → 交给 judge 判断是否同一问题（judge 为 None 时跳过）

    分段审查会对相邻段落重复报同一处问题，措辞往往略有不同，
    只靠字符串比对合不掉，所以要靠语义判定。
    """
    best: list[dict] = []
    dropped = 0
    for item in findings:
        offset = item.get("char_offset") or 0
        problem = re.sub(r"\s+", "", str(item.get("存在的问题") or ""))[:20]
        hit_index = -1
        if item.get("locate_status") == "unresolved":
            best.append(item)
            continue
        for index, existing in enumerate(best):
            if existing.get("locate_status") == "unresolved":
                continue
            if existing.get("skill_used") != item.get("skill_used"):
                continue
            e_offset = existing.get("char_offset") or 0
            e_problem = re.sub(r"\s+", "", str(existing.get("存在的问题") or ""))[:20]
            if offset == e_offset and problem == e_problem:
                hit_index = index
                break
            if judge is not None and abs(offset - e_offset) <= 200:
                if judge.same(existing, item):
                    hit_index = index
                    break
        if hit_index < 0:
            best.append(item)
            continue
        dropped += 1
        hit = best[hit_index]
        if len(str(item.get("修改建议") or "")) > len(str(hit.get("修改建议") or "")):
            best[hit_index] = item
    return best, dropped


def locate_quote(doc, quote, batch, segment_id):
    """在待审单元内寻找唯一证据，归一化空白时保留原文坐标。"""
    candidates = [seg for seg in batch if seg.segment_id == segment_id] or batch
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
                start = body.find(needle)
                if start < 0:
                    continue
                if body.find(needle, start + 1) >= 0 or hits:
                    return candidates[0].char_start, None, "unresolved"
                end = start + len(needle)
                if status == "partial":
                    start, end = positions[start], positions[end - 1] + 1
                hits.append((seg.char_start + start, seg.char_start + end, status))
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


def add_layer(doc, segments, use_model: bool, doc_index, trace) -> tuple[list[dict], dict]:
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

    if group_by == "segment":
        per_call = int(os.environ.get("SEGMENT_PER_CALL", "3"))
        jobs = [(None, segments[i:i + per_call])
                for i in range(0, len(segments), per_call)]
    else:
        # 按 Skill 分组：规则只注入一次，把这个 Skill 的所有段一并送上。
        # 若单批材料过大，再按 SEGMENT_MAX_CHARS 切。
        max_chars = int(os.environ.get("SEGMENT_MAX_CHARS", "6000"))
        max_segs = int(os.environ.get("SEGMENT_PER_CALL", "4"))
        jobs = []
        for skill in skills:
            owned = [seg for seg in segments if skill in seg.skills]
            if not owned:
                continue
            chunk, size = [], 0
            for seg in owned:
                full = (chunk and (size + len(seg.text) > max_chars
                                   or len(chunk) >= max_segs))
                if full:
                    jobs.append((skill, chunk))
                    chunk, size = [], 0
                chunk.append(seg)
                size += len(seg.text)
            if chunk:
                jobs.append((skill, chunk))

    trace.write("add_plan", group_by=group_by, jobs=len(jobs),
                skills=len(skills))
    findings: list[dict] = []
    for number, (focus_skill, batch) in enumerate(jobs, 1):
        prompt = build_prompt(batch, doc_index, skill_texts, focus_skill or "")
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, seed=42,
                max_tokens=int(os.environ.get("SEGMENT_MAX_TOKENS")
                               or os.environ.get("MODEL_MAX_TOKENS") or 4096))
            stats["calls"] += 1
            if getattr(response, "usage", None):
                stats["prompt_tokens"] += int(response.usage.get("prompt_tokens") or 0)
                stats["completion_tokens"] += int(response.usage.get("completion_tokens") or 0)
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise ValueError("审查输出达到 token 上限")
            content = choice.message.content
        except Exception as exc:  # noqa: BLE001
            stats["errors"] += 1
            trace.write("add_error", batch=number,
                        error=f"{type(exc).__name__}: {exc}"[:200])
            continue
        parsed = parse_json(content)
        batch_findings = parsed.get("findings") if isinstance(parsed, dict) else None
        if not isinstance(batch_findings, list) or any(
                not isinstance(item, dict) or not isinstance(item.get("存在的问题"), str)
                or not item["存在的问题"].strip()
                for item in batch_findings):
            stats["errors"] += 1
            trace.write("add_error", batch=number, error="审查返回不符合 findings schema")
            continue
        for item in batch_findings:
            quote = str(item.get("问题原文") or "")
            offset, end, status = locate_quote(doc, quote, batch, item.get("segment_id"))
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
        trace.write("add_batch", batch=number, findings=len(batch_findings))
    return findings, stats


# ---------------------------------------------------------------- 减法层


def subtract_layer(findings: list[dict], doc, use_verify: bool, trace, doc_index) -> tuple[list[dict], dict]:
    stats = {"verify_calls": 0, "verify_prompt_tokens": 0,
             "dropped": 0, "unverified": 0, "errors": 0}
    if not use_verify or not findings:
        # 未开启复核时全部标 UNVERIFIED，不能假装已核验
        for item in findings:
            item["verify_status"] = "skipped"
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
        if item.get("locate_status") == "unresolved":
            item["verify_status"] = "unverified"
            stats["unverified"] += 1
            keep.append(item)
            continue
        quote = str(item.get("问题原文") or "")
        offset = int(item.get("char_offset") or 0)
        window = doc.text[max(0, offset - 600):(item.get("char_end") or offset + len(quote)) + 600]
        prompt = (
            "你是标准审查复核员。依据规则全文、结构索引和原文窗口判断。缺少证据时不要推测。\n"
            '只输出 JSON：{"grounded":true/false,"rule_holds":true/false,'
            '"suggestion_minimal":true/false,"note":"一句话"}\n'
            "grounded：原文窗口里确有该问题原文。\n"
            "rule_holds：原文确实违规，规则前提成立且无适用豁免。合规或无法证实违规时填 false。\n"
            "suggestion_minimal：修改建议是最小修改。\n\n"
            f"【规则全文】\n{rules.get(item.get('skill_used')) or ''}\n【全篇结构索引】\n{structure}\n"
            f"【原文窗口】\n{window}\n\n"
            f"【待复核】\n问题原文：{quote}\n存在的问题：{item.get('存在的问题') or ''}\n"
            f"修改建议：{item.get('修改建议') or ''}\n规则依据：{item.get('规则依据') or ''}\n")
        try:
            response = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=0, seed=42, max_tokens=256)
            stats["verify_calls"] += 1
            if getattr(response, "usage", None):
                stats["verify_prompt_tokens"] += int(
                    response.usage.get("prompt_tokens") or 0)
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise ValueError("复核输出达到 token 上限")
            verdict = parse_json(choice.message.content)
            if not isinstance(verdict, dict) or any(
                    type(verdict.get(key)) is not bool
                    for key in ("grounded", "rule_holds", "suggestion_minimal")):
                raise ValueError("复核返回不符合 schema")
        except Exception as exc:  # noqa: BLE001
            stats["errors"] += 1
            trace.write("verify_error", index=index, error=str(exc)[:160])
            item["verify_status"] = "unverified"
            stats["unverified"] += 1
            keep.append(item)
            continue
        item["verification"] = verdict
        if not verdict["grounded"] or not verdict["rule_holds"]:
            item["verify_status"] = "dropped"
            stats["dropped"] += 1
            trace.write("verify_drop", index=index, note=verdict.get("note"))
            continue
        item["verify_status"] = "verified"
        keep.append(item)
    return keep, stats


# ---------------------------------------------------------------- 输出


def to_eval_rows(doc, doc_id: str, segments, findings, run_id: str) -> list[dict]:
    """转成 test_*.jsonl 同构的行。一个审查单元一行。"""
    by_segment: dict[str, list[dict]] = {}
    for item in findings:
        offset = int(item.get("char_offset") or 0)
        owner = None
        for segment in segments:
            if segment.char_start <= offset < max(segment.char_end,
                                                  segment.char_start + 1):
                owner = segment
                break
        if owner is None and segments:
            owner = min(segments, key=lambda s: abs(s.char_start - offset))
        key = owner.segment_id if owner else "seg_0"
        by_segment.setdefault(key, []).append(item)

    rows = []
    for number, segment in enumerate(segments, 1):
        items = by_segment.get(segment.segment_id, [])
        findings_json = [{
            "判断": "违规",
            "所处位置": segment.heading or segment.segment_id,
            "问题原文": str(item.get("问题原文") or ""),
            "存在的问题": str(item.get("存在的问题") or ""),
            "修改建议": str(item.get("修改建议") or ""),
            "规则依据": str(item.get("规则依据") or ""),
            "skill_used": str(item.get("skill_used") or ""),
            "char_offset": item.get("char_offset"),
            "char_end": item.get("char_end"),
            "source": item.get("source") or "model",
            "locate_status": item.get("locate_status") or "",
            "skill_source": item.get("skill_source") or "",
            "verify_status": item.get("verify_status") or "",
            "verification": item.get("verification"),
        } for item in items]
        prediction = {
            "checks": [{"检查项": segment.heading or segment.segment_id,
                        "结果": "违规" if findings_json else "合规"}],
            "findings": findings_json,
        }
        rows.append({
            "run_id": run_id,
            "sample_id": f"{doc_id}:{segment.segment_id}",
            "source_line": number,
            "meta": json.dumps({
                "sample_id": f"{doc_id}:{segment.segment_id}",
                "job_id": doc_id,
                "split": "test",
                "skill_id": ",".join(segment.skills),
                "rule_ids": [],
                "label": "违规" if findings_json else "合规",
                "negative_type": "positive" if findings_json else "compliant",
                "char_start": segment.char_start,
                "char_end": segment.char_end,
                "heading": segment.heading,
                "kind": segment.kind,
                "degraded": doc.degraded,
            }, ensure_ascii=False),
            "prediction": json.dumps(prediction, ensure_ascii=False),
            "prediction_json": prediction,
            "generation_status": "ok",
            "prompt_tokens": None,
            "completion_tokens": None,
            "finish_reason": "stop",
        })
    return rows


def _run_vision(source: Path, out_dir: Path, segments, doc_index,
                additions: list[dict], trace) -> dict:
    """视觉补充轮（Hybrid Trigger，最多一轮）。"""
    from core import vision

    result = vision.run(source, out_dir, segments, doc_index, additions, trace)
    for item in result.get("findings") or []:
        additions.append(item)
    trace.write("vision", available=result.get("available"),
                requests=len(result.get("requests") or []),
                regions=len(result.get("regions") or []),
                findings=len(result.get("findings") or []),
                reason=result.get("reason") or "")
    return {"available": bool(result.get("available")),
            "reason": result.get("reason") or "",
            "requests": len(result.get("requests") or []),
            "findings": len(result.get("findings") or [])}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- 主流程


def review_one(source: Path, run_dir: Path, args) -> dict:
    started = time.perf_counter()
    doc_id = source.stem
    work = run_dir / "work" / doc_id
    outputs = run_dir / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)

    try:
        doc, parsed_path = parse_source(source, work)
    except Exception as exc:  # noqa: BLE001
        return {"input": str(source), "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"[:300]}

    from core.trace import Trace
    trace = Trace(work / "trace.jsonl")
    trace.write("input", path=str(source), chars=len(doc.text),
                degraded=doc.degraded, blocks=len(doc.blocks))

    segments = split(doc, 3000)
    trace.write("segments", count=len(segments))

    doc_index = index_mod.build(doc)
    trace.write("index", definitions=len(doc_index.definitions),
                references=len(doc_index.references))

    # 索引只作上下文：给模型提供全篇章节/图表清单，不自己出 finding。
    # 确定性规则例外太多（缩略语、术语出现次数等），全部交给模型判断。
    additions, add_stats = add_layer(doc, segments, not args.no_model, doc_index, trace)

    # 视觉通道：只在有图/表区域时触发，端点缺失或渲染不可用时跳过
    vision_stats = {"available": False, "reason": "未启用"}
    if args.vision and not args.no_model:
        vision_stats = _run_vision(source, work / "render", segments, doc_index, additions, trace)
    judge = None
    if args.judge:
        sys.path.insert(0, str(ROOT / "projects/tools"))
        from semantic_judge import Judge
        judge = Judge()
    additions, dedup_dropped = dedupe_findings(additions, judge=judge)
    if judge is not None:
        judge.finish()
    trace.write("add_total", count=len(additions), dedup_dropped=dedup_dropped)

    kept, sub_stats = subtract_layer(additions, doc, args.verify, trace, doc_index)
    trace.write("subtract", kept=len(kept), **sub_stats)

    run_id = sha256_of(source)[:12] + "-" + datetime.now(
        timezone(timedelta(hours=8))).strftime("%y%m%d%H%M")
    rows = to_eval_rows(doc, doc_id, segments, kept, run_id)

    out_path = outputs / f"{doc_id}.jsonl"
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "doc_id": doc_id,
        "input": str(source),
        "input_sha256": sha256_of(source),
        "output": str(out_path),
        "parsed_text": str(parsed_path),
        "trace": str(work / "trace.jsonl"),
        "chars": len(doc.text),
        "degraded": doc.degraded,
        "segments": len(segments),
        "headings": len(doc.headings()),
        "routed_skills": sorted({skill for segment in segments for skill in segment.skills}),
        "tables": len(doc.tables()),
        "parsed_sha256": doc.sha256,
        "index_definitions": len(doc_index.definitions),
        "findings_before_verify": len(additions),
        "findings_after_verify": len(kept),
        "add_stats": add_stats,
        "dedup_dropped": dedup_dropped,
        "sub_stats": sub_stats,
        "vision": vision_stats,
        "latency_s": round(time.perf_counter() - started, 1),
    }
    trace.write("done", **{k: v for k, v in summary.items() if k != "trace"})
    return summary


def collect_inputs(target: Path) -> list[Path]:
    if target.is_file():
        if target.suffix.lower() == ".jsonl":
            # 清单文件：每行 {"doc_id" 或 "source_text"}
            base = target.parent
            out = []
            for line in target.open(encoding="utf-8"):
                if not line.strip():
                    continue
                item = json.loads(line)
                name = item.get("source_text") or item.get("path") or ""
                if not name and item.get("doc_id"):
                    name = f"{item['doc_id']}.docx"
                path = Path(name) if Path(name).is_absolute() else base / name
                if path.is_file():
                    out.append(path)
                else:
                    raise FileNotFoundError(f"清单里的文件不存在：{path}")
            return out
        return [target]
    return [p for p in sorted(target.rglob("*"))
            if p.is_file() and p.suffix.lower() in SUPPORTED]


def main():
    parser = argparse.ArgumentParser(description="文档审查（加法层 + 可选减法层）")
    parser.add_argument("--input", required=True, help="文件或目录")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--no-model", action="store_true", help="只跑索引诊断")
    parser.add_argument("--no-verify", action="store_true", help="关闭减法层")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--profile", default="dsv4f",
                        choices=("dsv4f", "qwen", "lora"))
    parser.add_argument("--deny", default=SKILL_DENY_DEFAULT,
                        help="不交给模型的 Skill，逗号分隔；空串表示全交")
    parser.add_argument("--vision", action="store_true",
                        help="启用视觉通道（需要 LibreOffice + VL 端点）")
    parser.add_argument("--judge", action="store_true",
                        help="用裁判模型做语义去重（调用量大，默认关）")
    args = parser.parse_args()

    os.environ["MODEL_SKILL_DENY"] = args.deny
    if not args.no_model:
        apply_profile(args.profile)
    args.verify = (not args.no_verify) and (not args.no_model)

    sources = collect_inputs(Path(args.input))
    if args.limit:
        sources = sources[: args.limit]
    if not sources:
        raise SystemExit(f"{args.input} 下没有可处理的文件")

    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")

    results = []
    for number, source in enumerate(sources, 1):
        print(f"[{number}/{len(sources)}] {source.name}", flush=True)
        summary = review_one(source, run_dir, args)
        results.append(summary)
        if summary.get("status") == "failed":
            print(f"    失败：{summary.get('error')}", flush=True)
        else:
            print(f"    分段 {summary['segments']}  "
                  f"加法 {summary['findings_before_verify']} → 减法后 "
                  f"{summary['findings_after_verify']}  {summary['latency_s']}s", flush=True)

    record = {
        "created_at": started,
        "tool": "projects.reviewagent.review",
        "use_model": not args.no_model,
        "verify": args.verify,
        "profile": args.profile,
        "deny": args.deny,
        "vision": args.vision,
        "items": results,
    }
    record_path = run_dir / f"run_{datetime.now().strftime('%y%m%d%H%M%S')}.json"
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    ok = sum(1 for r in results if r.get("status") != "failed")
    print(f"\n完成 {ok}/{len(results)}")
    print(f"审查结果：{run_dir / 'outputs'}/*.jsonl（与 test_*.jsonl 同构）")
    print(f"运行记录：{record_path}")
    if ok != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()