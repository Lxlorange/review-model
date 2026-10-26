# -*- coding: utf-8 -*-
"""内容转换。对应 open-agentinstruct 的 content_transformation_flow，智能体是 CT-01 到 CT-07。"""

import hashlib
import time

from ..catalog import agents_for
from ..io_util import append_jsonl, log
from ..schema import Material
from ..teacher import TeacherError

TEACHER_MAX_CHARS = 60000


def build_jobs(sources):
    jobs = []
    for source in sources:
        if source.source_kind != "published" or source.text_status != "ready":
            continue
        if source.truncated or not source.text.strip():
            continue
        if len(source.text) > TEACHER_MAX_CHARS:
            continue
        outline = "\n".join(source.outline) or "（未识别到章节标题）"
        for agent in agents_for("transform"):
            user = agent["user_prompt_template"].format(
                standard_id=source.standard_id,
                outline=outline,
                text=source.text,
            )
            jobs.append((source, agent, user))
    return jobs


def run(sources, teacher, path, done=None):
    done = done or set()
    jobs = build_jobs(sources)
    pending = [
        (source, agent, user) for source, agent, user in jobs
        if _material_id(source.doc_id, agent["id"]) not in done
    ]
    log(f"内容转换：{len(jobs)} 个任务，已完成 {len(jobs) - len(pending)} 个，待生成 {len(pending)} 个")
    written = 0
    failed = 0
    for index, (source, agent, user) in enumerate(pending, 1):
        material_id = _material_id(source.doc_id, agent["id"])
        started = time.monotonic()
        try:
            text = teacher.complete(agent["system_prompt"], user)
        except TeacherError as exc:
            failed += 1
            log(f"[{index}/{len(pending)}] {source.standard_id} {agent['id']} -> 教师调用失败，已跳过：{exc}")
            continue
        if not text.strip():
            failed += 1
            log(f"[{index}/{len(pending)}] {source.standard_id} {agent['id']} -> 教师返回空文本，已跳过")
            continue
        elapsed = time.monotonic() - started
        material = Material(
            material_id=material_id,
            doc_id=source.doc_id,
            standard_id=source.standard_id,
            agent_id=agent["id"],
            text=text,
            status="ready",
        )
        append_jsonl(path, material.to_dict())
        written += 1
        log(f"[{index}/{len(pending)}] {source.standard_id} {agent['id']} -> {len(text)} 字 ({elapsed:.1f}s)")
    log(f"内容转换完成：新增 {written} 条，教师调用失败 {failed} 个")


def _material_id(doc_id, agent_id):
    digest = hashlib.sha1(f"{doc_id}|{agent_id}".encode("utf-8")).hexdigest()[:12]
    return f"{agent_id}-{digest}"
