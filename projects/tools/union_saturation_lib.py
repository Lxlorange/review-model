# -*- coding: utf-8 -*-
"""把多轮 finding 按「位置 + Skill」聚类，供饱和试验调用。

判定规则：
  位置  同一行、相邻行，或证据片段在原文中有重叠
  Skill 必须相同；同一位置不同 Skill 分别计数
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

DOC_DIRS = (
    "data/inputs/docx_sources",
    "data/inputs/review",
    "data/inputs/prod_review/docs/train",
)


class Document:
    """缓存原文，提供偏移到行号与片段重叠判断。"""

    def __init__(self, text: str):
        self.text = text
        self.starts = []
        cursor = 0
        for line in text.split("\n"):
            self.starts.append(cursor)
            cursor += len(line) + 1

    def line_of(self, offset: int) -> int:
        if offset <= 0 or not self.starts:
            return 0
        low, high = 0, len(self.starts) - 1
        while low < high:
            mid = (low + high + 1) // 2
            if self.starts[mid] <= offset:
                low = mid
            else:
                high = mid - 1
        return low

    def span(self, offset: int, quote: str):
        start = self.text.find(quote) if quote else -1
        if start < 0:
            start = offset if isinstance(offset, int) and offset >= 0 else None
        if start is None:
            return None
        return (start, start + len(quote or ""))

    def same_place(self, a, b) -> bool:
        """同一处问题：起点接近且引文长度相近。

        只看区间重叠会误合相邻的独立问题（如表题与表头），
        因此要求起点差在窗口内，且长度不成倍差。
        """
        if a is None or b is None:
            return False
        start_gap = abs(a[0] - b[0])
        len_a = a[1] - a[0]
        len_b = b[1] - b[0]
        if start_gap <= 5:
            return True
        # 起点差较大时，只有区间强重叠且长度接近才算同一处
        if len_a <= 0 or len_b <= 0:
            return False
        overlap = min(a[1], b[1]) - max(a[0], b[0])
        if overlap <= 0:
            return False
        smaller = min(len_a, len_b)
        return overlap >= smaller * 0.8 and start_gap <= smaller * 0.5


def find_doc(doc_id: str, root: Path) -> Document | None:
    import sys

    src = root / "projects/reviewagent/src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from core.document import load

    for base in DOC_DIRS:
        for suffix in (".docx", ".md", ".txt"):
            path = root / base / f"{doc_id}{suffix}"
            if path.is_file():
                return Document(load(path).text)
    return None


def cluster_rounds(runs: list[dict], root: Path,
                   judge=None) -> tuple[list[dict], list[dict]]:
    """逐轮累加聚类，返回 (曲线, 并集清单)。

    judge 为 None 时只按位置判定；传入 Judge 实例时，
    位置相同但问题描述不同的一对会再问一次裁判。
    """
    cache: dict[str, Document | None] = {}
    clusters: dict[str, list[dict]] = defaultdict(list)

    for round_index, run in enumerate(runs):
        for doc_id, findings in run.items():
            if doc_id not in cache:
                cache[doc_id] = find_doc(doc_id, root)
            doc = cache[doc_id]
            if doc is None:
                continue
            for finding in findings:
                skill = str(finding.get("skill_used") or "")
                offset = int(finding.get("char_offset") or 0)
                quote = str(finding.get("问题原文") or "")
                span = doc.span(offset, quote)
                if span is None or not skill:
                    continue
                hit = None
                for item in clusters[doc_id]:
                    if item["skill"] != skill:
                        continue
                    if not doc.same_place(item["span"], span):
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
                    low = min(hit["span"][0], span[0])
                    high = max(hit["span"][1], span[1])
                    hit["span"] = (low, high)

    curve, previous = [], 0
    for n in range(1, len(runs) + 1):
        total = sum(1 for items in clusters.values() for it in items
                    if min(it["rounds"]) < n)
        added = total - previous
        curve.append({"n": n, "union": total, "added": added,
                      "growth": (added / previous) if previous else None})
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
                "original_text": str(first.get("问题原文") or "")[:120],
                "problem": str(first.get("存在的问题") or "")[:200],
                "source": first.get("source") or "",
            })
    return curve, rows