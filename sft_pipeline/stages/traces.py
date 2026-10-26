# -*- coding: utf-8 -*-
"""从 tasks 的消息记录里抽出生产模型已经写成的问题。

不读 trajectory、traces。那些文件里是工具来回和思考过程，不能当答案。
一条发现配上同一次送审的 txt。txt 被截断、没有 txt、或原文对不上，就整条丢掉。
"""

import json
import re
from pathlib import Path

from ..catalog import SKILL_FAMILY
from ..schema import Sample, empty_answer

JOB_MESSAGES = re.compile(
    r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_messages\.json$",
    re.IGNORECASE,
)
SKILL_15 = "15_formatting_layout"
MATERIAL_CHARS = 8000


def load_historical(tasks_dir, drafts):
    by_id = {item.doc_id: item for item in drafts}
    root = Path(tasks_dir) if tasks_dir else None
    samples = []
    skipped = {"无送审文本": 0, "送审文本截断": 0, "编排格式": 0, "原文对不上": 0}
    if root is None or not root.exists():
        return samples, skipped
    for path in sorted(root.glob("*_messages.json")):
        matched = JOB_MESSAGES.match(path.name)
        if not matched:
            continue
        job_id = matched.group(1)
        draft = by_id.get(job_id)
        if draft is None or draft.text_status != "ready":
            skipped["无送审文本"] += 1
            continue
        if draft.truncated:
            skipped["送审文本截断"] += 1
            continue
        for index, finding in enumerate(_findings(path)):
            skill = str(finding.get("skill_used") or "")
            if SKILL_15 in skill or skill.startswith("15_"):
                skipped["编排格式"] += 1
                continue
            quote = str(finding.get("original_text") or "").strip()
            material = _around(draft.text, quote, MATERIAL_CHARS)
            if not material:
                skipped["原文对不上"] += 1
                continue
            family = _family(skill)
            status = "ready" if family else "needs_family"
            samples.append(_sample(job_id, draft, index, finding, material, family, status))
    return samples, skipped


def _findings(path):
    try:
        messages = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(messages, list):
        return []
    found = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != "report_save":
                continue
            arguments = _load_args(function.get("arguments"))
            rows = arguments.get("findings") if isinstance(arguments, dict) else None
            if isinstance(rows, list):
                found = [row for row in rows if isinstance(row, dict)]
    return found


def _load_args(raw):
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def _family(skill):
    names = [part.strip() for part in skill.split(",") if part.strip()]
    families = {SKILL_FAMILY.get(name, "") for name in names}
    families.discard("")
    if len(families) == 1 and len(names) == 1:
        return families.pop()
    return ""


def _sample(job_id, draft, index, finding, material, family, status):
    answer = empty_answer()
    answer.update({
        "判断": "违规",
        "所处位置": str(finding.get("chapter") or ""),
        "问题原文": str(finding.get("original_text") or ""),
        "存在的问题": str(finding.get("problem") or ""),
        "修改建议": str(finding.get("suggestion") or ""),
        "任务编码": "",
        "规则依据": str(finding.get("rule_ref") or ""),
    })
    return Sample(
        sample_id=f"{job_id}-h{index}",
        doc_id=job_id,
        standard_id=draft.standard_id,
        source_kind="historical",
        truncated=False,
        task_family=family,
        task_code="",
        agent_id="",
        label="违规",
        material=material,
        instruction="根据送审材料指出这一处编写问题，给出位置、原文和修改建议。没有依据就不要编造。",
        answer=answer,
        status=status,
        confidence=None,
        skill_used=str(finding.get("skill_used") or ""),
    )


def _around(text, quote, limit):
    if not quote or len(re.sub(r"\s+", "", quote)) < 4:
        return ""
    compact_quote = re.sub(r"\s+", "", quote)
    if compact_quote not in re.sub(r"\s+", "", text):
        return ""
    if len(text) <= limit:
        return text
    pos = text.find(quote.strip()[:20])
    if pos < 0:
        return ""
    half = max(0, limit // 2)
    snippet = text[max(0, pos - half) : max(0, pos - half) + limit]
    if compact_quote not in re.sub(r"\s+", "", snippet):
        return ""
    return snippet
