# -*- coding: utf-8 -*-
"""指令细化。对应 instruction_refinement：RF-01 提一种改法，RF-02 改材料并重写答案。"""

import re
import time

from ..catalog import OUTPUT_CONTRACT, agent_by_id, codes_for
from ..io_util import append_jsonl, dump_text, log, parse_object, parse_samples
from ..rules import clause_text, task_instruction
from ..schema import Sample, empty_answer
from ..teacher import TeacherError


def run(seeds, teacher, rulebook, path, done=None):
    done = done or set()
    suggester = agent_by_id("RF-01")
    editor = agent_by_id("RF-02")
    pending = [seed for seed in seeds if seed.sample_id not in done]
    log(f"细化：待生成 {len(pending)} 条，已跳过 {len(seeds) - len(pending)} 条")
    written = 0
    written_samples = []
    bad_codes = 0
    failed = 0
    call_failed = 0
    unchanged = 0
    for index, seed in enumerate(pending, 1):
        started = time.monotonic()
        try:
            suggestion, raw = _suggest(seed, suggester, teacher)
        except TeacherError as exc:
            call_failed += 1
            log(f"[{index}/{len(pending)}] {seed.sample_id} -> 建议者调用失败，已跳过：{exc}")
            continue
        if not suggestion:
            failed += 1
            debug_path = dump_text(path, f"refine_suggest_{seed.sample_id}", raw)
            suffix = f"原始输出见 {debug_path}" if debug_path else "未保存原始输出"
            log(f"[{index}/{len(pending)}] {seed.sample_id} -> 建议者解析失败，已跳过；{suffix}")
            continue
        try:
            rows, raw = _edit(seed, suggestion, editor, teacher, rulebook)
        except TeacherError as exc:
            call_failed += 1
            log(f"[{index}/{len(pending)}] {seed.sample_id} -> 编辑者调用失败，已跳过：{exc}")
            continue
        if not rows:
            failed += 1
            debug_path = dump_text(path, f"refine_edit_{seed.sample_id}", raw)
            suffix = f"原始输出见 {debug_path}" if debug_path else "未保存原始输出"
            log(f"[{index}/{len(pending)}] {seed.sample_id} -> 编辑者解析失败，已跳过；{suffix}")
            continue
        changed = [row for row in rows if not _same(seed, row)]
        if not changed:
            unchanged += 1
            append_jsonl(path, _marker(seed).to_dict())
            log(f"[{index}/{len(pending)}] {seed.sample_id} -> 细化未改动，已记录跳过")
            continue
        rows = changed
        allowed = codes_for(seed.agent_id)
        produced = 0
        dumped = False
        for row in rows:
            if row.task_code not in allowed:
                bad_codes += 1
                if not dumped:
                    dump_text(path, f"refine_edit_{seed.sample_id}", raw)
                    dumped = True
                log(f"跳过一条细化样本：任务表之外的编码 {row.task_code or '（空）'} / {seed.agent_id}")
                continue
            append_jsonl(path, row.to_dict())
            written += 1
            written_samples.append(row)
            produced += 1
        elapsed = time.monotonic() - started
        log(f"[{index}/{len(pending)}] {seed.sample_id} ({seed.task_code}) -> {produced} 条 ({elapsed:.1f}s)")
    log(f"细化完成：新增 {written} 条，未改动 {unchanged} 条，编码不合规 {bad_codes} 条，解析失败 {failed} 条，教师调用失败 {call_failed} 条")
    return written_samples


def _same(seed, row):
    return _signature(seed) == _signature(row)


def _signature(sample):
    return (
        re.sub(r"\s+", "", sample.instruction or ""),
        re.sub(r"\s+", "", sample.material or ""),
        sample.label,
        tuple(
            re.sub(r"\s+", "", str(sample.answer.get(key, "")))
            for key in sorted(sample.answer)
        ),
    )


def _marker(seed):
    return Sample(
        sample_id=f"{seed.sample_id}-rf-noop",
        doc_id=seed.doc_id,
        standard_id=seed.standard_id,
        source_kind="rewrite",
        truncated=seed.truncated,
        task_family=seed.task_family,
        task_code=seed.task_code,
        agent_id="RF-02",
        label=seed.label,
        material=seed.material,
        instruction=seed.instruction,
        answer=dict(seed.answer),
        parent_id=seed.sample_id,
        status="skipped",
    )


def _suggest(seed, agent, teacher):
    user = agent["user_prompt_template"].format(
        label=seed.label,
        task_code=seed.task_code,
        material=seed.material,
        instruction=seed.instruction,
    )
    raw = teacher.complete(agent["system_prompt"], user)
    suggestion = str(parse_object(raw).get("suggestion") or "").strip()
    if not suggestion:
        matched = re.search(r'"suggestion"\s*:\s*"(.*)', raw, re.S)
        if matched:
            suggestion = re.sub(r'["\s}]*$', "", matched.group(1)).strip()
    return suggestion, raw


def _edit(seed, suggestion, agent, teacher, rulebook):
    user = agent["user_prompt_template"].format(
        clauses=clause_text(seed.agent_id, rulebook),
        label=seed.label,
        task_code=seed.task_code,
        instruction=seed.instruction,
        suggestion=suggestion,
        material=seed.material,
    )
    system = agent["system_prompt"] + "\n" + OUTPUT_CONTRACT
    raw = teacher.complete(system, user)
    rows = parse_samples(raw)
    written = []
    for index, row in enumerate(rows):
        answer = row.get("answer") if isinstance(row.get("answer"), dict) else {}
        label = str(row.get("label") or answer.get("判断") or "")
        task_code = str(row.get("task_code") or answer.get("任务编码") or seed.task_code).strip()
        if task_code.isdigit():
            task_code = task_code.zfill(9)
        values = empty_answer()
        values.update({
            "判断": label,
            "所处位置": str(answer.get("所处位置") or ""),
            "问题原文": str(answer.get("问题原文") or ""),
            "存在的问题": str(answer.get("存在的问题") or ""),
            "修改建议": str(answer.get("修改建议") or ""),
            "任务编码": task_code,
            "规则依据": str(answer.get("规则依据") or ""),
        })
        written.append(
            Sample(
                sample_id=f"{seed.sample_id}-rf{index}",
                doc_id=seed.doc_id,
                standard_id=seed.standard_id,
                source_kind="rewrite",
                truncated=seed.truncated,
                task_family=seed.task_family,
                task_code=task_code,
                agent_id="RF-02",
                label=label,
                material=str(row.get("material") or seed.material),
                instruction=str(row.get("instruction") or "").strip() or task_instruction(task_code),
                answer=values,
                parent_id=seed.sample_id,
                status="ready",
            )
        )
    return written, raw
