# -*- coding: utf-8 -*-
"""按段落重建 16 号的训练数据。

    python -m projects.tools.make_segment16

短档保留原 span，但补齐标签：窗口内含其它已标注问题的，补进答案；标成空 GT 的转为
正样本。负样本按同长配对补到与正样本持平，长度不再携带标签。
段档用 split_document 切整篇，每段只标注落在段内的问题；段与段不重叠。
dev/test 原样复制，其余 15 个 Skill 的训练行逐字节不变。
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects/reviewagent/src"))
sys.path.insert(0, str(ROOT / "projects/tools"))

from core.segmenter import split_document
from exp_b import find_doc

CONFIG = Path(__file__).with_name("config.json")
MARK = "【待审材料】"
SKILL = "16_language_expression"
RULES = ",".join(f"{SKILL}#{i}" for i in (1, 2, 3))
TASK = "依据当前 Skill 和规则审查待审材料"


def load_rows(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def meta_of(row):
    return json.loads(row["meta"])


def answer_of(row):
    return json.loads(row["messages"][1]["content"])


def digest_id(*parts):
    return "B-seg" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def head_template(rows):
    head = rows[0]["messages"][0]["content"].split(MARK, 1)[0]
    lines = []
    for line in head.splitlines():
        if line.startswith("规则："):
            lines.append(f"规则：{RULES}")
        elif line.startswith("任务："):
            lines.append(f"任务：{TASK}")
        else:
            lines.append(line)
    return "\n".join(lines)


def quote_index(doc_rows, min_chars):
    """引文 -> 首次出现它的 finding，用于补齐标签。"""
    index = {}
    for row in doc_rows:
        meta = meta_of(row)
        for finding in answer_of(row).get("findings") or []:
            quote = str(finding.get("问题原文") or "")
            if len(quote) < min_chars or quote in index:
                continue
            item = {k: v for k, v in finding.items()}
            item["_sample_id"] = meta["sample_id"]
            item["_task_code"] = meta.get("task_code") or ""
            index[quote] = item
    return index


def occurrences(text, quote):
    found, index = [], text.find(quote)
    while index >= 0:
        found.append((index, index + len(quote)))
        index = text.find(quote, index + 1)
    return found


def clean_window(text, length, blocked, rng, tolerance):
    """行长对齐、长度接近、且不碰 blocked 区间的负窗口。"""
    lines, offsets, cursor = text.split("\n"), [], 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line) + 1
    candidates = []
    for start in range(len(lines)):
        total, end = 0, start
        while end < len(lines) and total < length * tolerance:
            total += len(lines[end]) + 1
            end += 1
        if total < length / tolerance:
            continue
        low, high = offsets[start], offsets[start] + total
        if any(not (high <= a or low >= b) for a, b in blocked):
            continue
        candidates.append((low, high))
    rng.shuffle(candidates)
    return candidates[0] if candidates else None


def build_row(key, material, span, findings, doc_id, doc_meta, source_kind, head, split, tag):
    if findings:
        checks = [{"检查项": str(f.get("存在的问题") or "")[:60], "结果": "违规"} for f in findings]
        label, negative_type = "违规", "multi" if len(findings) > 1 else "positive"
        task_code = findings[0].get("_task_code") or ""
        sources = sorted({f["_sample_id"] for f in findings})
    else:
        checks = [{"检查项": TASK, "结果": "合规"}]
        label, negative_type, task_code, sources = "合规", "compliant", "", []
    body = {"checks": checks,
            "findings": [{k: v for k, v in f.items() if not k.startswith("_")} for f in findings]}
    meta = {
        "sample_id": digest_id(doc_id, tag, key),
        "source_sample_ids": sources,
        "job_id": doc_id,
        "split": split,
        "source_kind": source_kind,
        "task_family": "语言表达",
        "task_code": task_code,
        "skill_id": SKILL,
        "rule_ids": [f"{SKILL}#{i}" for i in (1, 2, 3)],
        "label": label,
        "negative_type": negative_type,
        "material_span": span,
        "doc_meta": doc_meta,
        "verify_status": tag,
        "verify_confidence": "high",
    }
    prompt = f"{head}{MARK}\n{material.strip()}\n"
    return {"messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": json.dumps(body, ensure_ascii=False)}],
            "meta": json.dumps(meta, ensure_ascii=False)}


def build(rows, roots, spec, split):
    target = [r for r in rows if meta_of(r).get("skill_id") == SKILL]
    others = [r for r in rows if meta_of(r).get("skill_id") != SKILL]
    head = head_template(target)
    rng = random.Random(spec["seed"])

    by_doc = defaultdict(list)
    for row in target:
        by_doc[meta_of(row)["job_id"]].append(row)

    short, segments_rows = [], []
    stats = Counter()
    for doc_id, doc_rows in sorted(by_doc.items()):
        text = find_doc(doc_id, roots).read_text(encoding="utf-8")
        index = quote_index(doc_rows, spec["min_quote_chars"])
        doc_meta = meta_of(doc_rows[0])["doc_meta"]
        source_kind = Counter(meta_of(r).get("source_kind") for r in doc_rows).most_common(1)[0][0]

        # 短档：补齐窗口内其它已标注问题
        for row in doc_rows:
            meta, answer = meta_of(row), answer_of(row)
            span = meta["material_span"]
            window = text[span["start"]:span["end"]]
            findings, seen = [], set()
            for finding in answer.get("findings") or []:
                item = dict(finding)
                item["_sample_id"] = meta["sample_id"]
                item["_task_code"] = meta.get("task_code") or ""
                key = (item.get("问题原文"), item.get("存在的问题"))
                if key not in seen:
                    seen.add(key)
                    findings.append(item)
            if answer.get("findings"):
                stats["short_positive_rows"] += 1
            for quote, item in index.items():
                if quote in window and (quote, item.get("存在的问题")) not in seen:
                    seen.add((quote, item.get("存在的问题")))
                    findings.append(item)
                    stats["label_completed" if answer.get("findings") else "negative_to_positive"] += 1
            tag = "short_filled" if not answer.get("findings") else (
                "short_completed" if findings else "short")
            short.append(build_row(meta["sample_id"], window.strip(), span, findings,
                                   doc_id, doc_meta, source_kind, head, split, tag))

        # 段档
        segments = split_document(text)
        per_segment = defaultdict(list)
        for row in doc_rows:
            meta, answer = meta_of(row), answer_of(row)
            for finding in answer.get("findings") or []:
                quote = str(finding.get("问题原文") or "")
                hit = [s for s in segments if s.char_start <= meta["material_span"]["start"] < s.char_end and quote in s.text]
                if not hit:
                    hit = [s for s in segments if quote in s.text]
                if not hit:
                    stats["finding_outside_segments"] += 1
                    continue
                item = dict(finding)
                item["_sample_id"] = meta["sample_id"]
                item["_task_code"] = meta.get("task_code") or ""
                per_segment[hit[0].segment_id].append(item)
        for seg in segments:
            items, seen = [], set()
            for item in per_segment.get(seg.segment_id, []):
                key = (item.get("问题原文"), item.get("存在的问题"))
                if key not in seen:
                    seen.add(key)
                    items.append(item)
            # 段内有与别处已标注问题逐字相同的文本却未标注：标签无从确定
            assigned = {item["问题原文"] for item in items}
            if any(quote in seg.text and quote not in assigned for quote in index):
                stats["segment_dropped_ambiguous"] += 1
                continue
            span = {"start": seg.char_start, "end": seg.char_end}
            segments_rows.append(build_row(seg.segment_id, seg.text, span, items,
                                           doc_id, doc_meta, source_kind, head, split, "segment"))
            stats["segment_positive"] += 1 if items else 0
        stats["segments"] += len(segments)

        # 负样本补齐：按长度从长到短配对
        positives = [r for r in short if meta_of(r)["job_id"] == doc_id and answer_of(r)["findings"]]
        negatives = [r for r in short if meta_of(r)["job_id"] == doc_id and not answer_of(r)["findings"]]
        stats["short_final_positive"] += len(positives)
        stats["short_final_negative"] += len(negatives)
        deficit = len(positives) - len(negatives)
        if deficit <= 0:
            continue
        blocked = [(quota["start"], quota["end"]) for row in positives + negatives
                   for quota in [meta_of(row)["material_span"]]]
        blocked += [iv for quote in index for iv in occurrences(text, quote)]
        for row in sorted(positives, key=lambda r: meta_of(r)["material_span"]["end"] - meta_of(r)["material_span"]["start"], reverse=True)[:deficit]:
            span = meta_of(row)["material_span"]
            window = clean_window(text, span["end"] - span["start"], blocked, rng, spec["pair_tolerance"])
            if window is None:
                stats["pair_failed"] += 1
                continue
            blocked.append(window)
            short.append(build_row(f"pair:{window[0]}", text[window[0]:window[1]],
                                   {"start": window[0], "end": window[1]},
                                   [], doc_id, doc_meta, source_kind, head, split, "short_paired"))
            stats["paired"] += 1

    merged = others + short + segments_rows
    merged, merged_duplicates = dedupe(merged)
    summary = {
        "skill_rows_before": len(target),
        "merged_duplicate_prompts": merged_duplicates,
        "short_rows": len(short),
        "short_positive": stats["short_final_positive"],
        "short_negative": stats["short_final_negative"],
        "segment_rows": len(segments_rows),
        "segment_positive": stats["segment_positive"],
        "label_completed": stats["label_completed"],
        "negative_to_positive": stats["negative_to_positive"],
        "paired_negatives": stats["paired"],
        "pair_failed": stats["pair_failed"],
        "segment_dropped_ambiguous": stats["segment_dropped_ambiguous"],
        "finding_outside_segments": stats["finding_outside_segments"],
        "skill_rows_after": sum(1 for r in merged if meta_of(r)["skill_id"] == SKILL),
        "train_rows": len(merged),
    }
    return merged, summary


def dedupe(rows):
    """同一输入合并：findings 取并集，source_sample_ids 合并。"""
    groups = {}
    for row in rows:
        prompt = row["messages"][0]["content"]
        groups.setdefault(prompt, []).append(row)
    out, duplicates = [], 0
    for prompt, group in groups.items():
        if len(group) == 1:
            out.append(group[0])
            continue
        duplicates += len(group) - 1
        base = json.loads(json.dumps(group[0]))
        meta, body = json.loads(base["meta"]), answer_of(base)
        seen = {(f.get("问题原文"), f.get("存在的问题")) for f in body["findings"]}
        for other in group[1:]:
            other_meta, other_body = json.loads(other["meta"]), answer_of(other)
            meta["source_sample_ids"] = sorted(set(meta["source_sample_ids"]) | set(other_meta["source_sample_ids"]))
            for finding in other_body["findings"]:
                key = (finding.get("问题原文"), finding.get("存在的问题"))
                if key not in seen:
                    seen.add(key)
                    body["findings"].append(finding)
        if body["findings"]:
            body["checks"] = [{"检查项": str(f.get("存在的问题") or "")[:60], "结果": "违规"}
                              for f in body["findings"]]
            meta["label"] = "违规"
            meta["negative_type"] = "multi" if len(body["findings"]) > 1 else "positive"
        base["meta"] = json.dumps(meta, ensure_ascii=False)
        base["messages"][1]["content"] = json.dumps(body, ensure_ascii=False)
        out.append(base)
    return out, duplicates


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="按段落重建 16 号训练数据")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--base", default="", help="final_v4 所在目录，默认 config.segment16.base")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    spec = cfg["segment16"]
    base = ROOT / (args.base or spec["base"])
    out_dir = ROOT / spec["out"]
    roots = [ROOT / item for item in cfg["data"]["doc_roots"]]

    rows, summary = build(load_rows(base / "train.jsonl"), roots, spec, "train")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows(out_dir / "train.jsonl", rows)
    for split in ("dev", "test"):
        (out_dir / f"{split}.jsonl").write_bytes((base / f"{split}.jsonl").read_bytes())
    (out_dir / "dataset_info.json").write_bytes((base / "dataset_info.json").read_bytes())
    (out_dir / "segment_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"输出：{out_dir}")


if __name__ == "__main__":
    main()