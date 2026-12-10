# -*- coding: utf-8 -*-
"""生成带分母的业务漏项表。

    python -m projects.tools.audit_misses --run data/runs/tests/pred_2612051216

输出：
  per_doc.csv    每篇文档的 GT 数 / 命中 / 漏项 / 精确率
  per_skill.csv  按 Skill 汇总
  misses.jsonl   逐条漏项，供人工分层

分母口径：GT 目录里的每一条 finding 都算分母，不按样本算。
匹配口径：同位置（字符区间重叠）+ 同一 Skill。位置缺失时退回 12 字窗口比对。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def norm(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def quote(finding: dict) -> str:
    return finding.get("问题原文") or finding.get("original_text") or ""


def span_keys(finding: dict, doc_text: str) -> set[int]:
    """把 finding 映射到 50 字一格的粗坐标集合，用于重叠判定。"""
    q = norm(quote(finding))
    if not q:
        return set()
    keys, start = set(), doc_text.find(q)
    while start >= 0:
        keys.add(start // 50)
        keys.add((start + len(q) - 1) // 50)
        start = doc_text.find(q, start + 1)
    return keys


def load_gt(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        meta = json.loads(row["meta"])
        body = json.loads(row["messages"][1]["content"])
        out[meta["sample_id"]] = {
            "job_id": meta["job_id"],
            "skill": meta.get("skill_id") or "",
            "findings": body.get("findings") or [],
        }
    return out


def load_pred(path: Path) -> dict[str, list]:
    out = {}
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        parsed = row.get("prediction_json")
        if not isinstance(parsed, dict):
            try:
                parsed = json.loads(row.get("prediction") or "{}")
            except json.JSONDecodeError:
                parsed = {}
        out[row["sample_id"]] = (parsed or {}).get("findings") or []
    return out


def load_doc_texts(job_ids: set[str]) -> dict[str, str]:
    """从 data/inputs 找原文。找不到就返回空串，退回引文比对。"""
    roots = [
        ROOT / "data/inputs/prod_review/docs/train",
        ROOT / "data/inputs/prod_review/docs/test",
        ROOT / "data/inputs/review",
        ROOT / "data/inputs/standards_gb2020",
    ]
    out = {}
    for job_id in job_ids:
        for base in roots:
            hit = next(base.glob(f"{job_id}*"), None)
            if hit and hit.is_file():
                out[job_id] = hit.read_text(encoding="utf-8", errors="ignore")
                break
        out.setdefault(job_id, "")
    return out


def matched(preds: list, gts: list, doc_text: str) -> tuple[set[int], set[int]]:
    """一对一匹配，返回 (命中 GT 下标, 命中预测下标)。"""
    hit_gt, hit_pred = set(), set()
    for pi, pred in enumerate(preds):
        pq = norm(quote(pred))
        if not pq:
            continue
        pkeys = span_keys(pred, doc_text)
        for gi, gold in enumerate(gts):
            if gi in hit_gt:
                continue
            gq = norm(quote(gold))
            if not gq:
                continue
            ok = False
            if doc_text:
                gkeys = span_keys(gold, doc_text)
                ok = bool(pkeys & gkeys)
            if not ok:
                ok = (pq == gq or (len(pq) >= 12 and pq[:12] in gq)
                      or (len(gq) >= 12 and gq[:12] in pq))
            if ok:
                hit_gt.add(gi)
                hit_pred.add(pi)
                break
    return hit_gt, hit_pred


def main():
    parser = argparse.ArgumentParser(description="生成带分母的漏项表")
    parser.add_argument("--run", required=True)
    parser.add_argument("--gt", default="data/datasets/sft_v1/test.jsonl")
    parser.add_argument("--pred", default="test_lora.jsonl")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    run_dir = ROOT / args.run if not Path(args.run).is_absolute() else Path(args.run)
    out_dir = Path(args.out) if args.out else run_dir / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = load_gt(ROOT / args.gt)
    pred = load_pred(run_dir / args.pred)
    docs = load_doc_texts({v["job_id"] for v in gt.values()})
    missing_docs = sum(1 for v in docs.values() if not v)

    per_doc = defaultdict(lambda: {"gt": 0, "hit": 0, "pred": 0, "hit_pred": 0})
    per_skill = defaultdict(lambda: {"gt": 0, "hit": 0, "pred": 0, "hit_pred": 0})
    misses = []

    for sid, gold in gt.items():
        preds = pred.get(sid, [])
        text = docs.get(gold["job_id"], "")
        hit_gt, hit_pred = matched(preds, gold["findings"], text)
        d = per_doc[gold["job_id"]]
        s = per_skill[gold["skill"]]
        d["gt"] += len(gold["findings"]); d["hit"] += len(hit_gt)
        d["pred"] += len(preds); d["hit_pred"] += len(hit_pred)
        s["gt"] += len(gold["findings"]); s["hit"] += len(hit_gt)
        s["pred"] += len(preds); s["hit_pred"] += len(hit_pred)
        for gi, finding in enumerate(gold["findings"]):
            if gi in hit_gt:
                continue
            misses.append({
                "sample_id": sid, "job_id": gold["job_id"], "skill": gold["skill"],
                "问题原文": quote(finding),
                "存在的问题": finding.get("存在的问题") or "",
                "修改建议": finding.get("修改建议") or "",
                "规则依据": finding.get("规则依据") or "",
                "pred_count": len(preds),
            })

    def write_csv(path, rows, key_name):
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([key_name, "GT条数", "命中", "漏项", "召回率",
                             "预测条数", "预测命中", "精确率"])
            for key, v in sorted(rows.items()):
                recall = v["hit"] / v["gt"] if v["gt"] else 0
                prec = v["hit_pred"] / v["pred"] if v["pred"] else 0
                writer.writerow([key, v["gt"], v["hit"], v["gt"] - v["hit"],
                                 f"{recall:.1%}", v["pred"], v["hit_pred"], f"{prec:.1%}"])

    write_csv(out_dir / "per_doc.csv", per_doc, "job_id")
    write_csv(out_dir / "per_skill.csv", per_skill, "skill")
    with (out_dir / "misses.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for item in misses:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    total_gt = sum(v["gt"] for v in per_doc.values())
    total_hit = sum(v["hit"] for v in per_doc.values())
    print(f"文档 {len(per_doc)} 篇（{missing_docs} 篇找不到原文，退回引文比对）")
    print(f"GT {total_gt} 条，命中 {total_hit}，漏项 {total_gt - total_hit}，"
          f"召回 {total_hit / max(total_gt, 1):.1%}")
    print(f"\n输出：{out_dir}/{{per_doc.csv, per_skill.csv, misses.jsonl}}")
    print("\n按 Skill 的漏项数（降序）：")
    for skill, v in sorted(per_skill.items(), key=lambda kv: -(kv[1]["gt"] - kv[1]["hit"])):
        gap = v["gt"] - v["hit"]
        if not gap:
            continue
        print(f"  {skill:32} GT={v['gt']:>4} 漏={gap:>4} "
              f"召回={v['hit'] / max(v['gt'], 1):>5.1%}")


if __name__ == "__main__":
    main()