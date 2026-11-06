# -*- coding: utf-8 -*-
"""清洗、去重、按标准号划分。这一步不调用教师模型。"""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import replace

from ..catalog import EXCLUDED_TASK_CODES, IN_TEXT_ONLY_CODES, family_of
from ..io_util import garbled_reason, has_fake_hanzi
from ..rules import task_instruction
from ..schema import ANSWER_KEYS, FAMILIES, LABELS

CLAUSE_NUMBER = re.compile(r"第\s*\d+(?:\.\d+)+\s*条")
IDENTITY = re.compile(r"作为人工智能|作为语言模型|作为大语言模型|我是AI|我是ChatGPT")
EXTERNAL_JUDGEMENT = ("尚无定义", "不同语境理解不一致")
TOKEN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
PROBE_BLOCKLIST = ("CS2026-384", "CS2026-38", "CS2026-179", "CS2026-176", "CS2026-251")
SPLIT_RATIOS = {"train": 0.8, "dev": 0.1, "accept": 0.1}
SPLIT_SEED = 20261010
TARGET_TOTAL = 20000
CONFLICT_PREFER_LABELS = ()


def prepare(samples, quota=None, options=None):
    """返回 (保留, 丢弃原因计数)。同一标准的改写件跟原件走同一组。"""
    options = options or {}
    kept = []
    reasons = Counter()
    for sample in samples:
        filled = _fill_instruction(sample)
        if filled and sample.material.strip() and sample.verify_status == "fail" and "缺少材料或题目" in sample.verify_reason:
            sample.verify_status = "repaired"
            sample.verify_reason = "补全题目"
        reason = reject_reason(sample)
        if reason:
            reasons[reason] += 1
            continue
        kept.append(sample)
    kept, resolved = resolve_conflicts(kept, options)
    reasons["冲突消解"] += resolved
    deduped, removed = dedupe(kept)
    reasons["重复"] += removed
    merged = group_samples(deduped)
    if quota:
        merged, dropped = rebalance(merged, quota)
        reasons["类型配额削峰"] += dropped
    return merged, reasons


def _fill_instruction(sample):
    if sample.instruction.strip():
        return False
    sample.instruction = task_instruction(sample.task_code)
    return bool(sample.instruction)


def resolve_conflicts(samples, options=None):
    """同一标准、同一任务、同一材料只保留一条；优先已验证、目标标签。"""
    options = options or {}
    prefer = tuple(options.get("conflict_prefer_labels") or CONFLICT_PREFER_LABELS)
    groups = defaultdict(list)
    for sample in samples:
        key = (
            ("historical", sample.sample_id)
            if sample.source_kind == "historical"
            else (sample.standard_id or sample.doc_id, sample.task_code, _norm(sample.material))
        )
        groups[key].append(sample)
    kept = []
    dropped = 0
    for rows in groups.values():
        if len({row.label for row in rows}) <= 1:
            kept.extend(rows)
            continue
        winner = min(rows, key=lambda row: _conflict_rank(row, prefer))
        chosen = [row for row in rows if row.label == winner.label]
        for row in chosen:
            if row.verify_status == "conflict":
                row.verify_status = "resolved"
                row.verify_reason = "冲突消解"
        kept.extend(chosen)
        dropped += len(rows) - len(chosen)
    return kept, dropped


def _conflict_rank(sample, prefer):
    return (
        0 if sample.verify_status == "pass" else 1,
        0 if sample.label in prefer else 1,
        0 if sample.source_kind == "rewrite" else 1,
        0 if str(sample.answer.get("问题原文") or "").strip() else 1,
        sample.sample_id,
    )


def contradictions(samples):
    """同一标准、同一任务、同一材料下，标签相反才算矛盾。

    同一标签有多个问题原文是合法的：一个文段本来就可能有多处错误，后面的 group_samples 会合并成多条发现。
    """
    groups = defaultdict(list)
    for sample in samples:
        if sample.status != "ready":
            continue
        # 历史发现是同一次审查里的多条独立问题，不能按“同一输入只能一个答案”判重。
        if sample.source_kind == "historical":
            continue
        key = (
            sample.standard_id or sample.doc_id,
            sample.task_code,
            _norm(sample.material),
        )
        groups[key].append(sample)
    fail = {}
    for rows in groups.values():
        if len({row.label for row in rows}) > 1:
            for row in rows:
                fail[row.sample_id] = "同一输入出现相反标签"
    return fail, {}


def group_samples(samples):
    """把同一标准、同一任务、同一材料的多个发现合并成一条样本。

    答案写成 findings 数组，让模型一次学“把这段里的错误都找出来”。
    """
    groups = defaultdict(list)
    for sample in samples:
        if sample.source_kind == "historical":
            groups[("historical", sample.sample_id)].append(sample)
            continue
        key = (sample.standard_id or sample.doc_id, sample.task_code, _norm(sample.material))
        groups[key].append(sample)

    merged = []
    for rows in groups.values():
        if len({row.label for row in rows}) > 1:
            continue
        label = rows[0].label
        findings = []
        seen = set()
        if label == "违规":
            for row in rows:
                quote = _norm(row.answer.get("问题原文", ""))
                if quote in seen:
                    continue
                seen.add(quote)
                findings.append(dict(row.answer))
        instructions = {row.instruction.strip() for row in rows if row.instruction.strip()}
        instruction = rows[0].instruction
        if len(instructions) > 1:
            instruction = "找出这段材料中的所有编写问题，给出位置、原文、问题描述和修改建议。"
        merged.append(
            replace(
                rows[0],
                instruction=instruction,
                findings=findings,
                source_sample_ids=[row.sample_id for row in rows],
            )
        )
    return merged


def rebalance(samples, quota):
    """按上限削峰：单类占比和单任务编码条数。

    max_family_share：单类占比上限。按“只削这一类”的公式算保留数，削完占比正好到上限。
    max_per_task：单个任务编码最多保留多少条。
    """
    if not samples or not quota:
        return samples, 0
    kept = list(samples)
    dropped = 0

    share = float(quota.get("max_family_share") or 0)
    if 0 < share < 1:
        total = len(kept)
        groups = defaultdict(list)
        for sample in kept:
            groups[sample.task_family].append(sample)
        if len(groups) > 1:
            out = []
            for family, rows in groups.items():
                original = len(rows)
                if original > share * total:
                    keep = int(share * (total - original) / (1 - share))
                    keep = max(1, min(original, keep))
                    if keep < original:
                        seed = int(hashlib.sha1(family.encode("utf-8")).hexdigest()[:8], 16)
                        rows = random.Random(SPLIT_SEED + seed).sample(rows, keep)
                        dropped += original - keep
                out.extend(rows)
            kept = out

    max_task = int(quota.get("max_per_task") or 0)
    if max_task > 0:
        groups = defaultdict(list)
        for sample in kept:
            groups[sample.task_code].append(sample)
        out = []
        for code, rows in groups.items():
            original = len(rows)
            if original > max_task:
                seed = int(hashlib.sha1(code.encode("utf-8")).hexdigest()[:8], 16)
                rows = random.Random(SPLIT_SEED + seed).sample(rows, max_task)
                dropped += original - max_task
            out.extend(rows)
        kept = out

    return kept, dropped


def reject_reason(sample):
    if sample.status == "needs_family":
        return "历史发现跨类，未归入单一主任务"
    if sample.status == "skipped":
        return "细化未改动"
    if sample.status != "ready":
        return "尚未生成"
    if sample.verify_status == "fail":
        if "同一输入出现相反标签" in sample.verify_reason:
            sample.verify_status = "conflict"
        else:
            return f"验证未通过：{sample.verify_reason}" if sample.verify_reason else "验证未通过"
    if sample.verify_status == "uncertain":
        return f"验证待复核：{sample.verify_reason}" if sample.verify_reason else "验证不确定，待人工复核"
    if sample.truncated:
        return "来源截断"
    if sample.task_family not in FAMILIES:
        return "任务类不在本期"
    if sample.task_code in EXCLUDED_TASK_CODES:
        return "事实性引用核查"
    if sample.label not in LABELS:
        return "标签非法"
    if sample.agent_id and family_of(sample.agent_id) not in ("", sample.task_family):
        return "智能体与主任务不一致"
    if not sample.material.strip() or not sample.instruction.strip():
        return "缺少材料或题目"
    answer = sample.answer or {}
    blob = sample.material + sample.instruction + "".join(str(answer.get(key, "")) for key in ANSWER_KEYS)
    if "\ufffd" in blob:
        return "含替换字符"
    if garbled_reason(sample.material) or garbled_reason(str(answer.get("问题原文", ""))):
        return "含乱码"
    if has_fake_hanzi(sample.material) or has_fake_hanzi(str(answer.get("问题原文", ""))):
        return "含伪汉字"
    if any(key not in answer for key in ANSWER_KEYS):
        return "答案字段缺失"
    problem = f"{answer.get('存在的问题', '')}{answer.get('修改建议', '')}"
    if CLAUSE_NUMBER.search(problem):
        return "问题或建议写出章条号"
    if IDENTITY.search(problem):
        return "答案写成了模型自我说明"
    if sample.label == "不适用":
        if answer.get("存在的问题", "").strip() or answer.get("修改建议", "").strip():
            return "不适用仍写了问题"
        return ""
    if sample.label == "合规":
        quote = answer.get("问题原文", "").strip()
        if not answer.get("所处位置", "").strip() or not quote:
            return "缺少位置或原文"
        if not answer.get("规则依据", "").strip():
            return "合规缺少规则依据"
        if not _in_material(quote, sample.material):
            return "原文不在材料中"
        return ""
    quote = answer.get("问题原文", "").strip()
    if not answer.get("所处位置", "").strip() or not quote:
        return "缺少位置或原文"
    if not answer.get("存在的问题", "").strip() or not answer.get("修改建议", "").strip():
        return "缺少问题或建议"
    if not _in_material(quote, sample.material):
        return "原文不在材料中"
    if sample.task_code in IN_TEXT_ONLY_CODES and any(phrase in problem for phrase in EXTERNAL_JUDGEMENT):
        return "文内题做成了外部判断"
    return ""


def dedupe(samples):
    seen = set()
    kept = []
    removed = 0
    for sample in samples:
        key = _dedupe_key(sample)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        kept.append(sample)
    return kept, removed


def assign_splits(samples):
    """按标准号分组。抽检过的计划整组进 probe，不进训练、开发或验收。"""
    groups = defaultdict(list)
    for sample in samples:
        groups[sample.standard_id or sample.doc_id].append(sample)
    probe_keys = []
    rest = []
    for key, rows in groups.items():
        blob = " ".join([key] + [row.doc_id for row in rows])
        if _blocked(blob, PROBE_BLOCKLIST):
            probe_keys.append(key)
        else:
            rest.append(key)
    order = sorted(rest)
    random.Random(SPLIT_SEED).shuffle(order)
    cuts = _cuts(len(order), SPLIT_RATIOS)
    assigned = {}
    for key in probe_keys:
        assigned[key] = "probe"
    for key, split in zip(order, _labels(order, cuts)):
        assigned[key] = split
    return assigned


def to_messages(sample, split):
    findings = []
    if sample.label == "违规":
        findings = [dict(item) for item in (sample.findings or [dict(sample.answer)])]
        for item in findings:
            item["判断"] = sample.label
            item["任务编码"] = sample.task_code
    user = f"{sample.instruction}\n\n待审材料：\n{sample.material}"
    target = {"findings": findings}
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
        "meta": json.dumps(
            {
                "sample_id": sample.sample_id,
                "source_sample_ids": sample.source_sample_ids or [sample.sample_id],
                "standard_id": sample.standard_id,
                "doc_id": sample.doc_id,
                "split": split,
                "task_family": sample.task_family,
                "task_code": sample.task_code,
                "agent_id": sample.agent_id,
                "label": sample.label,
                "findings_count": len(findings),
                "source_kind": sample.source_kind,
                "parent_id": sample.parent_id,
                "skill_used": sample.skill_used,
                "verify_status": sample.verify_status,
                "verify_reason": sample.verify_reason,
                "verify_confidence": sample.verify_confidence,
            },
            ensure_ascii=False,
        ),
    }


def report(samples, splits, reasons, quota=None):
    by_split = Counter(splits.values())
    by_family = Counter(sample.task_family for sample in samples)
    by_label = Counter(sample.label for sample in samples)
    by_task = Counter(sample.task_code for sample in samples)
    by_verify = Counter(sample.verify_status or "未验证" for sample in samples)
    findings = sum(len(sample.findings) for sample in samples)
    multi = sum(1 for sample in samples if len(sample.findings) > 1)
    quota = quota or {}
    min_per_task = int(quota.get("min_per_task") or 0)
    gaps = sorted(code for code, count in by_task.items() if code and count < min_per_task) if min_per_task else []
    train_family = Counter(
        sample.task_family
        for sample in samples
        if splits.get(sample.standard_id or sample.doc_id) == "train"
    )
    return {
        "kept": len(samples),
        "findings": findings,
        "multi_finding_samples": multi,
        "target_total": TARGET_TOTAL,
        "dropped": dict(reasons),
        "by_split_standards": dict(by_split),
        "by_family": dict(by_family),
        "by_label": dict(by_label),
        "by_task_code": dict(by_task),
        "by_verify": dict(by_verify),
        "train_by_family": dict(train_family),
        "family_share": _share(by_family),
        "label_share": _share(by_label),
        "quota": quota,
        "task_gaps": gaps,
    }


def _dedupe_key(sample):
    quote = _norm(sample.answer.get("问题原文", ""))
    raw = "|".join([
        sample.standard_id,
        sample.task_code,
        sample.label,
        quote,
        _norm(sample.instruction),
        _norm(sample.material),
    ])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _norm(text):
    return re.sub(r"\s+", "", text or "")


def _in_material(quote, material):
    needle = _norm(quote)
    if len(needle) < 4:
        return False
    return needle in _norm(material)


def _blocked(text, blocklist):
    tokens = set(TOKEN.findall(text or ""))
    return any(item and item in tokens for item in blocklist)


def _cuts(total, ratios):
    names = ("train", "dev", "accept")
    values = [float(ratios.get(name, 0)) for name in names]
    if total == 0 or sum(values) <= 0:
        return {"train": 0, "dev": 0, "accept": 0}
    scale = total / sum(values)
    counts = [int(value * scale) for value in values]
    counts[0] += total - sum(counts)
    return dict(zip(names, counts))


def _labels(keys, cuts):
    labels = []
    labels += ["train"] * cuts["train"]
    labels += ["dev"] * cuts["dev"]
    labels += ["accept"] * cuts["accept"]
    if len(labels) < len(keys):
        labels += ["train"] * (len(keys) - len(labels))
    return labels[: len(keys)]


def _share(counter):
    total = sum(counter.values())
    if not total:
        return {}
    return {key: round(value / total, 4) for key, value in counter.items()}
