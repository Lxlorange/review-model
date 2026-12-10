# -*- coding: utf-8 -*-
"""把多轮 finding 按「位置 + Skill」聚类，供饱和试验调用。

判定规则：
  位置  引文区间重叠且起点接近，或长引文间有充分重叠
  Skill 必须相同；同一位置不同 Skill 分别计数
"""

from __future__ import annotations

import json
from collections import defaultdict


def collect_round(directory, documents):
    """每个偏移均使用该轮归档的解析正文，跨轮比较同一份文本。"""
    run = {}
    for path in sorted((directory / "outputs").glob("*.jsonl")):
        doc_id = path.stem
        snapshot = directory / "work" / doc_id / f"{doc_id}.md"
        text = snapshot.read_text(encoding="utf-8")
        if doc_id in documents and text != documents[doc_id]:
            raise ValueError(f"{directory}: {doc_id} 的解析文本与前轮不同")
        documents[doc_id] = text
        findings = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    findings.extend(json.loads(line)["prediction_json"]["findings"])
        run[doc_id] = findings
    if not run or run.keys() != documents.keys():
        raise ValueError(f"{directory}: 审查文档不齐")
    return run


def evidence_span(text, finding):
    if finding.get("locate_status") == "unresolved" or finding.get("verify_status") == "unverified":
        return None
    quote = str(finding.get("问题原文") or "").strip()
    if not quote:
        return None
    start = finding.get("char_offset")
    if isinstance(start, int) and 0 <= start < len(text):
        if text.startswith(quote, start):
            return start, start + len(quote)
        end = finding.get("char_end")
        if isinstance(end, int) and start < end <= len(text):
            if "".join(text[start:end].split()) == "".join(quote.split()):
                return start, end
    # 旧结果可能没有可靠的偏移；只有逐字唯一命中才可恢复坐标。
    start = text.find(quote)
    if start >= 0 and text.find(quote, start + 1) < 0:
        return start, start + len(quote)
    return None


def same_place(a, b):
    gap = abs(a[0] - b[0])
    if a[1] <= b[0] or b[1] <= a[0]:
        return False
    if gap <= 5:
        return True
    smaller = min(a[1] - a[0], b[1] - b[0])
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    return overlap >= smaller * 0.8 and gap <= smaller * 0.5


def cluster_rounds(runs: list[dict], documents: dict[str, str],
                   judge=None) -> tuple[list[dict], list[dict]]:
    """逐轮累加聚类，返回 (曲线, 并集清单)。

    judge 为 None 时只按位置判定；传入 Judge 实例时，
    位置相同但问题描述不同的一对会再问一次裁判。
    """
    excluded = []
    clusters: dict[str, list[dict]] = defaultdict(list)

    for round_index, run in enumerate(runs):
        excluded.append(0)
        if run.keys() != documents.keys():
            raise ValueError(f"第 {round_index + 1} 轮的文档集合不一致")
        for doc_id, findings in run.items():
            for finding in findings:
                skill = str(finding.get("skill_used") or "")
                span = evidence_span(documents[doc_id], finding)
                if span is None or not skill:
                    excluded[-1] += 1
                    continue
                hit = None
                for item in clusters[doc_id]:
                    if item["skill"] != skill:
                        continue
                    if not same_place(item["span"], span):
                        continue
                    if judge is not None and not judge.same(item["samples"][0], finding):
                        continue
                    hit = item
                    break
                if hit is None:
                    clusters[doc_id].append({
                        "skill": skill, "span": span,
                        "rounds": {round_index}, "samples": [finding],
                    })
                else:
                    hit["rounds"].add(round_index)
                    hit["samples"].append(finding)

    curve, previous = [], 0
    previous_by_doc = dict.fromkeys(documents, 0)
    for n in range(1, len(runs) + 1):
        by_doc = {doc_id: sum(min(item["rounds"]) < n for item in clusters[doc_id])
                  for doc_id in documents}
        delta = {key: value - previous_by_doc[key] for key, value in by_doc.items()}
        previous_by_doc = by_doc
        total = sum(by_doc.values())
        added = total - previous
        curve.append({"n": n, "union": total, "added": added,
                      "growth": (added / previous) if previous else None,
                      "by_document": {key: {"union": value, "added": delta[key]} for key, value in by_doc.items()},
                      "excluded": excluded[n - 1]})
        previous = total

    rows = []
    for doc_id, items in sorted(clusters.items()):
        for item in sorted(items, key=lambda x: x["span"][0]):
            first = item["samples"][0]
            rows.append({
                "doc_id": doc_id,
                "skill": item["skill"],
                "char_start": item["span"][0],
                "char_end": item["span"][1],
                "rounds": sorted(item["rounds"]),
                "agreement": f"{len(item['rounds'])}/{len(runs)}",
                "original_text": documents[doc_id][item["span"][0]:item["span"][1]],
                "problem": str(first.get("存在的问题") or ""),
                "suggestion": first.get("修改建议") or "",
                "rule": first.get("规则依据") or "",
                "source": first.get("source") or "",
            })
    return curve, rows