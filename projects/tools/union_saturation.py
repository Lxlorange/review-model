# -*- coding: utf-8 -*-
"""按「位置 + Skill」聚类 DSV4 多轮输出，算并集饱和曲线。

    python -m projects.tools.union_saturation
    python -m projects.tools.union_saturation --runs data/runs/eval/dsv4f/reviewagent/20261201-152739,data/runs/eval/dsv4f/reviewagent/20261204-110011

匹配规则：
  位置   同一行、相邻行，或证据片段在原文中有重叠
  Skill  必须相同；同一位置不同 Skill 分别计数
  并集   同一问题只保留一条，记录出现轮数
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_DIRS = [ROOT / "data/inputs/review", ROOT / "data/inputs/prod_review/docs/train"]


class Document:
    """按行缓存原文，提供偏移到行号、以及片段重叠判断。"""

    def __init__(self, text):
        self.text = text
        self.starts = []
        cursor = 0
        for line in text.split("\n"):
            self.starts.append(cursor)
            cursor += len(line) + 1

    def line_of(self, offset):
        if not isinstance(offset, int) or offset < 0:
            return None
        low, high = 0, len(self.starts) - 1
        while low < high:
            mid = (low + high + 1) // 2
            if self.starts[mid] <= offset:
                low = mid
            else:
                high = mid - 1
        return low

    def span(self, offset, quote):
        start = self.text.find(quote) if quote else -1
        if start < 0:
            start = offset if isinstance(offset, int) else None
        if start is None:
            return None
        return (start, start + len(quote or ""))

    def same_place(self, a, b, line_tolerance=1):
        if a is None or b is None:
            return False
        if a[1] > b[0] and b[1] > a[0]:
            return True
        return abs(a[0] - b[0]) <= line_tolerance


def load_doc(doc_id):
    for base in DOC_DIRS:
        path = base / f"{doc_id}.txt"
        if path.is_file():
            return Document(path.read_text(encoding="utf-8", errors="ignore"))
    return None


def load_run(run_dir):
    """返回 {doc_id: [finding, ...]}。"""
    out = {}
    for job in sorted((run_dir / "dsv4f").glob("*.job.json")):
        data = json.loads(job.read_text(encoding="utf-8"))
        doc_id = job.name.replace(".job.json", "")
        out[doc_id] = data.get("findings") or []
    return out


def cluster(runs, docs):
    """逐轮累加，返回 {doc: [cluster, ...]}，cluster 带轮次集合。"""
    clusters = defaultdict(list)
    for round_index, run in enumerate(runs):
        for doc_id, findings in run.items():
            doc = docs.get(doc_id)
            if doc is None:
                continue
            for finding in findings:
                skill = str(finding.get("skill_used") or finding.get("skill_id") or "")
                span = doc.span(finding.get("char_offset"), finding.get("original_text") or "")
                if span is None or not skill:
                    continue
                hit = None
                for item in clusters[doc_id]:
                    if item["skill"] != skill:
                        continue
                    if doc.same_place(item["span"], span):
                        hit = item
                        break
                if hit is None:
                    clusters[doc_id].append({
                        "skill": skill,
                        "span": span,
                        "rounds": {round_index},
                        "samples": [finding],
                    })
                else:
                    hit["rounds"].add(round_index)
                    hit["samples"].append(finding)
                    low = min(hit["span"][0], span[0])
                    high = max(hit["span"][1], span[1])
                    hit["span"] = (low, high)
    return clusters


def main():
    parser = argparse.ArgumentParser(description="DSV4 并集饱和曲线")
    parser.add_argument("--runs", required=True, help="逗号分隔的运行目录，按轮次顺序")
    parser.add_argument("--out", default="data/runs/diagnostics/union")
    args = parser.parse_args()

    run_dirs = [Path(item) for item in args.runs.split(",") if item]
    runs = []
    for path in run_dirs:
        if not (path / "dsv4f").is_dir():
            raise SystemExit(f"缺少 dsv4f 目录：{path}")
        runs.append(load_run(path))

    doc_ids = sorted(set().union(*[set(run) for run in runs]))
    docs = {d: load_doc(d) for d in doc_ids}
    missing = [d for d, v in docs.items() if v is None]
    if missing:
        print(f"警告：找不到原文 {len(missing)} 份：{missing[:3]}")

    clusters = cluster(runs, docs)
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"轮数 {len(runs)}，文档 {len(doc_ids)}")
    print(f"\n{'N':>3}{'累计并集':>10}{'新增':>7}{'较上一轮增幅':>14}")
    total_prev = 0
    curve = []
    for n in range(1, len(runs) + 1):
        total = sum(1 for doc in clusters for item in clusters[doc] if min(item["rounds"]) < n)
        added = total - total_prev
        growth = added / total_prev if total_prev else None
        curve.append({"n": n, "union": total, "added": added})
        print(f"{n:>3}{total:>10}{added:>7}{('' if growth is None else f'{growth:+.1%}'):>14}")
        total_prev = total

    rows = []
    for doc_id, items in sorted(clusters.items()):
        for item in sorted(items, key=lambda x: x["span"][0]):
            rows.append({
                "doc_id": doc_id,
                "skill": item["skill"],
                "char_start": item["span"][0],
                "char_end": item["span"][1],
                "rounds": sorted(item["rounds"]),
                "agreement": f"{len(item['rounds'])}/{len(runs)}",
                "original_text": (item["samples"][0].get("original_text") or "")[:120],
                "problem": (item["samples"][0].get("problem") or "")[:160],
                "variants": len({(s.get("problem") or "")[:40] for s in item["samples"]}),
            })
    with (out_dir / "union.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "curve.json").write_text(
        json.dumps({"runs": [str(p) for p in run_dirs], "curve": curve,
                    "union_total": rows and curve[-1]["union"]},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n并集清单 {out_dir / 'union.jsonl'}（{len(rows)} 条）")
    dist = defaultdict(int)
    for row in rows:
        dist[row["agreement"]] += 1
    print("同意度分布：", dict(sorted(dist.items(), key=lambda kv: kv[0])))


if __name__ == "__main__":
    main()