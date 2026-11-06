# -*- coding: utf-8 -*-
"""种子指令生成。对应 instruction_generation，智能体是 N、L、C 三组。"""

import hashlib
import time
from collections import Counter

from ..catalog import OUTPUT_CONTRACT, ROUTES, agents_for, codes_for
from ..io_util import append_jsonl, dump_text, log, parse_samples
from ..rules import case_text, clause_text, exclusion_text, skill_text, task_instruction, task_text
from ..schema import Sample, empty_answer
from ..teacher import TeacherError


def run(materials, teacher, rulebook, path, done=None, family_passes=None):
    done = done or set()
    passes_map = family_passes or {}
    by_agent = {}
    for item in materials:
        by_agent.setdefault(item.agent_id, []).append(item)

    agents = agents_for("seed")
    allowed_codes = {item["id"]: codes_for(item["id"]) for item in agents}
    excluded = exclusion_text()
    context = {
        item["id"]: {
            "tasks": task_text(item["id"]),
            "clauses": clause_text(item["id"], rulebook),
            "skills": skill_text(item["id"]),
            "cases": case_text(item["id"]),
            "excluded": excluded,
        }
        for item in agents
    }

    pending = []
    skipped = 0
    for agent in agents:
        passes = max(1, int(passes_map.get(agent["family"], 1)))
        for pass_no in range(1, passes + 1):
            for upstream in ROUTES.get(agent["id"], []):
                for material in by_agent.get(upstream, []):
                    template_id = _sample_id(material.material_id, agent["id"], pass_no)
                    if template_id in done:
                        skipped += 1
                        continue
                    pending.append((agent, material, template_id, pass_no, passes))
    log(f"种子出题：待生成 {len(pending)} 组，已跳过 {skipped} 组")

    written = 0
    written_samples = []
    bad_codes = 0
    failed = 0
    call_failed = 0
    families = Counter()
    for index, (agent, material, template_id, pass_no, passes) in enumerate(pending, 1):
        started = time.monotonic()
        user = agent["user_prompt_template"].format(**context[agent["id"]], text=material.text)
        if passes > 1:
            user += f"\n\n本轮是第 {pass_no}/{passes} 轮：优先使用任务表中前几轮尚未覆盖的编码，并换用不同的案例方向。"
        system = agent["system_prompt"] + "\n" + OUTPUT_CONTRACT
        try:
            raw = teacher.complete(system, user)
        except TeacherError as exc:
            call_failed += 1
            log(f"[{index}/{len(pending)}] {agent['id']} <- {material.agent_id} {material.standard_id} -> 教师调用失败，已跳过：{exc}")
            continue
        rows = parse_samples(raw)
        if not rows:
            failed += 1
            debug_path = dump_text(path, f"seed_{agent['id']}_{material.material_id}", raw)
            suffix = f"原始输出见 {debug_path}" if debug_path else "未保存原始输出"
            log(f"[{index}/{len(pending)}] {agent['id']} <- {material.agent_id} {material.standard_id} -> 解析失败，已跳过；{suffix}")
            continue
        produced = 0
        dumped = False
        for row_index, row in enumerate(rows):
            sample = _sample(template_id, row_index, row, material, agent)
            if sample.task_code not in allowed_codes[agent["id"]]:
                bad_codes += 1
                if not dumped:
                    dump_text(path, f"seed_{agent['id']}_{material.material_id}", raw)
                    dumped = True
                log(f"跳过一条样本：任务表之外的编码 {sample.task_code or '（空）'} / {agent['id']}")
                continue
            append_jsonl(path, sample.to_dict())
            written += 1
            written_samples.append(sample)
            produced += 1
        elapsed = time.monotonic() - started
        families[agent["family"]] += produced
        round_label = f" r{pass_no}/{passes}" if passes > 1 else ""
        log(f"[{index}/{len(pending)}] {agent['id']}{round_label} <- {material.agent_id} {material.standard_id} -> {produced} 条 ({elapsed:.1f}s)")
    log(f"种子完成：新增 {written} 条，编码不合规 {bad_codes} 条，解析失败 {failed} 组，教师调用失败 {call_failed} 组；{dict(families)}")
    return written_samples


def _sample(template_id, index, row, material, agent):
    answer = row.get("answer") if isinstance(row.get("answer"), dict) else {}
    label = str(row.get("label") or answer.get("判断") or "")
    task_code = str(row.get("task_code") or answer.get("任务编码") or "").strip()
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
    return Sample(
        sample_id=f"{template_id}-{index}",
        doc_id=material.doc_id,
        standard_id=material.standard_id,
        source_kind=material.source_kind,
        truncated=material.truncated,
        task_family=agent["family"],
        task_code=task_code,
        agent_id=agent["id"],
        label=label,
        material=material.text,
        instruction=str(row.get("instruction") or "").strip() or task_instruction(task_code),
        answer=values,
        status="ready",
    )


def _sample_id(material_id, agent_id, pass_no=1):
    digest = hashlib.sha1(f"{material_id}|{agent_id}".encode("utf-8")).hexdigest()[:12]
    prefix = agent_id if pass_no <= 1 else f"{agent_id}-p{pass_no}"
    return f"{prefix}-{digest}"
