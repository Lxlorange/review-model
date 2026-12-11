# -*- coding: utf-8 -*-
"""把多轮 finding 按「位置 + Skill」聚类，供饱和试验调用。

判定规则：
  位置  引文区间重叠且起点接近，或长引文间有充分重叠
  Skill 必须相同；同一位置不同 Skill 分别计数
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict


def snapshot_text(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == digest:
        return raw.decode("utf-8")
    # 旧版 Windows 文本写入会将解析正文中的 LF 转成 CRLF。
    normalized = raw.replace(b"\r\n", b"\n")
    if digest and hashlib.sha256(normalized).hexdigest() != digest:
        raise ValueError(f"{path} 的正文与运行记录的摘要不符")
    return normalized.decode("utf-8")


def collect_round(directory, documents):
    """每个偏移均使用该轮归档的解析正文，跨轮比较同一份文本。"""
    run = {}
    records = sorted(directory.glob("run_*.json"))
    items = json.loads(records[-1].read_text(encoding="utf-8"))["items"] if records else []
    digests = {item["doc_id"]: item.get("parsed_sha256") for item in items}
    for path in sorted((directory / "outputs").glob("*.jsonl")):
        doc_id = path.stem
        snapshot = directory / "work" / doc_id / f"{doc_id}.md"
        text = snapshot_text(snapshot, digests.get(doc_id))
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
    """同一处证据：区间相交且不是「一个包含另一个的长短引文」这种错配。"""
    if a is None or b is None:
        return False
    if a[1] <= b[0] or b[1] <= a[0]:
        return False
    small = min(a[1] - a[0], b[1] - b[0])
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    if small <= 0:
        return False
    # 区间大部分重叠，或短引文几乎完全落在长引文里
    return overlap >= small * 0.7


def same_issue(a_skill, a_span, a_sample, b_skill, b_span, b_sample,
               documents: dict, doc_id: str):
    """同一条缺陷的多个实例：同一 Skill、问题描述高度相似、位置在同章范围内。

    用于把「表 1 脚注缺编号、表 2 脚注缺编号」这类同构问题合并成一条，
    但不会把「同一表里两个逗号写错」这种位置不同的独立缺陷合并。
    """
    if a_skill != b_skill:
        return False
    if a_sample.get("object_id") or b_sample.get("object_id"):
        return (a_sample.get("object_id") == b_sample.get("object_id")
                and a_sample.get("page") == b_sample.get("page")
                and a_sample.get("规则依据") == b_sample.get("规则依据")
                and overlap_ratio(strip_problem(a_sample.get("存在的问题")), strip_problem(b_sample.get("存在的问题"))) >= 0.7)
    if same_place(a_span, b_span):
        return True
    pa = strip_problem(a_sample.get("存在的问题") or "")
    pb = strip_problem(b_sample.get("存在的问题") or "")
    if not pa or not pb:
        return False
    # 描述必须先足够相似，才考虑合并
    if overlap_ratio(pa, pb) < 0.7:
        return False
    # 位置限制在 3,000 字以内，避免跨章误合
    return abs(a_span[0] - b_span[0]) <= 3000


def strip_problem(text: str) -> str:
    return re.sub(r"[\s，。；：、,.;:（）()「」『』“”\"']", "", str(text or ""))


def overlap_ratio(a: str, b: str) -> float:
    """两段文本的字符级相似度（短串落在长串里的比例）。"""
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if not short:
        return 0.0
    if short in long:
        return 1.0
    # 用 3-gram 覆盖率近似
    grams = {short[i:i + 3] for i in range(len(short) - 2)}
    if not grams:
        return 0.0
    hit = sum(1 for g in grams if g in long)
    return hit / len(grams)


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
                anchored_object = (finding.get("locate_status") == "object" and finding.get("source") == "vision"
                                   and finding.get("verify_status") in ("vision_checked", "verified")
                                   and finding.get("object_id") and finding.get("page") and finding.get("visual_evidence"))
                if (span is None and not anchored_object) or not skill:
                    excluded[-1] += 1
                    continue
                hit = None
                for item in clusters[doc_id]:
                    if item["skill"] != skill:
                        continue
                    if not same_issue(item["skill"], item["span"], item["samples"][0],
                                      skill, span, finding, documents, doc_id):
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
        for item in sorted(items, key=lambda x: (x["span"] is None, (x["span"] or (0,))[0])):
            first = item["samples"][0]
            span = item["span"]
            rows.append({
                "doc_id": doc_id,
                "skill": item["skill"],
                "char_start": span[0] if span else None,
                "char_end": span[1] if span else None,
                **({k: first[k] for k in ("object_id", "page", "visual_evidence")} if not span else {}),
                "rounds": sorted(item["rounds"]),
                "agreement": f"{len(item['rounds'])}/{len(runs)}",
                "original_text": documents[doc_id][span[0]:span[1]] if span else "",
                "problem": str(first.get("存在的问题") or ""),
                "suggestion": first.get("修改建议") or "",
                "rule": first.get("规则依据") or "",
                "source": first.get("source") or "",
            })
    return curve, rows