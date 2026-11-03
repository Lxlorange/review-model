# -*- coding: utf-8 -*-
"""RF-03 验证者：确定性检查 + 可选教师复核。对应 instruction_verification。"""

import hashlib
import json
import time
from collections import Counter

from ..catalog import agent_by_id
from ..io_util import append_jsonl, dump_text, log, parse_object, read_jsonl, write_jsonl
from ..rules import skill_text, task_clause_text, task_line
from ..teacher import TeacherError
from .clean import contradictions, reject_reason

VERDICTS = ("pass", "fail", "uncertain")


def _stratified(samples, limit):
    """按任务族轮转取样，避免 max_samples 只截到第一族。"""
    groups = {}
    for sample in samples:
        groups.setdefault(sample.task_family or "unknown", []).append(sample)
    queues = [groups[key] for key in sorted(groups)]
    picked = []
    index = 0
    while len(picked) < limit and any(queues):
        queue = queues[index % len(queues)]
        if queue:
            picked.append(queue.pop(0))
        index += 1
    return picked


def run(samples, teacher, rulebook, path, done=None, config=None):
    """逐条验证并追加到 verified.jsonl。调用失败的不写，下次 --resume 会重试。"""
    config = config or {}
    if not config.get("enabled", True):
        log("验证：配置里已关闭，跳过")
        return {}
    done = done or set()
    agent = agent_by_id("RF-03")
    if agent is None:
        raise RuntimeError("智能体目录里没有 RF-03")

    fail_map, review_map = contradictions(samples)
    pending = [sample for sample in samples if sample.sample_id not in done]
    max_samples = int(config.get("max_samples") or 0)
    if max_samples:
        pending = _stratified(pending, max_samples)
    log(f"验证：待处理 {len(pending)} 条，已完成 {len(samples) - len(pending)} 条，"
        f"矛盾 {len(fail_map)} 条，待复核 {len(review_map)} 条")

    counts = Counter()
    call_failed = 0
    for index, sample in enumerate(pending, 1):
        started = time.monotonic()
        verdict, reason, confidence, raw = _check(
            sample, fail_map, review_map, agent, teacher, rulebook, config
        )
        if not verdict:
            call_failed += 1
            log(f"[{index}/{len(pending)}] {sample.sample_id} -> 验证调用失败，未写入，可重试")
            continue
        if raw and verdict == "uncertain":
            dump_text(path, f"verify_{sample.sample_id}", raw)
        sample.verify_status = verdict
        sample.verify_reason = reason
        sample.verify_confidence = confidence
        append_jsonl(path, sample.to_dict())
        counts[verdict] += 1
        elapsed = time.monotonic() - started
        log(f"[{index}/{len(pending)}] {sample.sample_id} ({sample.label}) -> {verdict} {reason} ({elapsed:.1f}s)")

    _write_review(path)
    log(f"验证完成：{dict(counts)}，调用失败 {call_failed} 条；复核清单见 {path.parent / 'review.jsonl'}")
    return dict(counts)


def _check(sample, fail_map, review_map, agent, teacher, rulebook, config):
    reason = reject_reason(sample)
    if reason:
        return "fail", reason, None, ""
    if sample.sample_id in fail_map:
        return "fail", fail_map[sample.sample_id], None, ""
    if sample.sample_id in review_map:
        return "uncertain", review_map[sample.sample_id], None, ""
    if not _should_llm(sample, config):
        return "pass", "确定性检查通过", None, ""

    user = agent["user_prompt_template"].format(
        task_code=sample.task_code,
        task=task_line(sample.task_code),
        clauses=task_clause_text(sample.task_code, rulebook),
        skills=skill_text(sample.agent_id),
        material=sample.material,
        instruction=sample.instruction,
        label=sample.label,
        answer=json.dumps(sample.answer, ensure_ascii=False),
    )
    try:
        raw = teacher.complete(agent["system_prompt"], user)
    except TeacherError as exc:
        log(f"{sample.sample_id} -> 验证者调用失败：{exc}")
        return "", "", None, ""

    payload = parse_object(raw)
    verdict = str(payload.get("verdict") or "").strip().lower()
    reason = str(payload.get("reason") or "").strip()
    checks = payload.get("checks") if isinstance(payload.get("checks"), dict) else {}
    if verdict not in VERDICTS:
        return "uncertain", f"验证者输出无法解析：{reason or raw[:80]}", None, raw
    if verdict == "pass" and checks:
        bad = [key for key, value in checks.items() if not _as_bool(value)]
        if bad:
            verdict = "fail"
            reason = reason or ("检查未通过：" + "、".join(bad))
    confidence = _confidence(payload.get("confidence"))
    return verdict, reason or "验证者未给出原因", confidence, raw


def _should_llm(sample, config):
    if config.get("skip_historical", True) and sample.source_kind == "historical":
        return False
    scope = str(config.get("llm_scope") or "violations").lower()
    if scope == "none":
        return False
    if scope == "all":
        return True
    if scope == "violations":
        return sample.label == "违规"
    if scope == "sampled":
        rate = float(config.get("sample_rate") or 0.2)
        digest = hashlib.sha1(sample.sample_id.encode("utf-8")).hexdigest()[:8]
        return (int(digest, 16) % 1000) / 1000.0 < rate
    return False


def _confidence(value):
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "否", "不通过")
    return bool(value)


def _write_review(path):
    if not path.exists():
        return
    rows = [row for row in read_jsonl(path) if row.get("verify_status") == "uncertain"]
    write_jsonl(path.parent / "review.jsonl", rows)
