# -*- coding: utf-8 -*-
"""导出并集清单的人工抽检表。

    python -m projects.tools.export_review_sheet
    python -m projects.tools.export_review_sheet --union data/runs/diagnostics/union15/union.jsonl

每行一条 finding，附原文上下文与「格式风险」标记，便于区分模型误报和
PDF→TXT 转换误差。判定列留空，由人工填写。
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_DIRS = [ROOT / "data/inputs/review", ROOT / "data/inputs/prod_review/docs/train"]

RISK = {
    "公式符号": re.compile(r"[=≈≤≥±×÷∑∫√∞‰]|[\^_]\s*\d"),
    "表格管道": re.compile(r"\|"),
    "转换缺失": re.compile(r"[□]"),
    "上下标": re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉]"),
}


def find_doc_text(doc_id):
    for base in DOC_DIRS:
        path = base / f"{doc_id}.txt"
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="ignore")
    return ""


def context(text, start, end, before=120, after=120):
    left = max(0, start - before)
    right = min(len(text), end + after)
    piece = text[left:right]
    mark_start = start - left
    mark_end = end - left
    return piece, mark_start, mark_end


def risks_of(piece, mark_start, mark_end):
    narrow = piece[max(0, mark_start - 40):mark_end + 40]
    return "、".join(name for name, pattern in RISK.items() if pattern.search(narrow))


def main():
    parser = argparse.ArgumentParser(description="导出人工抽检表")
    parser.add_argument("--union", default="data/runs/diagnostics/union15/union.jsonl")
    parser.add_argument("--out", default="data/runs/diagnostics/union15/抽检表.xlsx")
    parser.add_argument("--per-band", type=int, default=0, help="每档最多导出多少条，0 为全部")
    args = parser.parse_args()

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    rows = [json.loads(line) for line in Path(args.union).open(encoding="utf-8") if line.strip()]
    text_cache = {}

    grouped = {}
    for row in rows:
        band = int(row["agreement"].split("/")[0])
        grouped.setdefault(band, []).append(row)

    wb = Workbook()
    ws = wb.active
    ws.title = "抽检"
    headers = ["序号", "文档", "Skill", "出现轮数", "格式风险", "原文字符位置",
               "待审原文（★为问题处）", "模型指出的问题", "模型修改建议",
               "判定（真问题/误报/转换误差）", "备注"]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")

    index = 0
    stats = {}
    for band in sorted(grouped, reverse=True):
        items = sorted(grouped[band], key=lambda r: (r["doc_id"], r["char_start"]))
        if args.per_band:
            items = items[: args.per_band]
        stats[band] = len(items)
        for row in items:
            doc = row["doc_id"]
            text = text_cache.setdefault(doc, find_doc_text(doc))
            if not text:
                continue
            piece, ms, me = context(text, row["char_start"], row["char_end"])
            marked = piece[:ms] + "★" + piece[ms:me] + "★" + piece[me:]
            index += 1
            ws.append([
                index,
                doc,
                row["skill"],
                row["agreement"],
                risks_of(piece, ms, me),
                f"{row['char_start']}-{row['char_end']}",
                marked.replace("\n", " ⏎ "),
                row["problem"],
                (row.get("suggestion") or "")[:200],
                "",
                "",
            ])

    widths = [5, 28, 24, 9, 12, 14, 90, 60, 40, 22, 20]
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
    for line in ws.iter_rows(min_row=2):
        for cell in line:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    guide = wb.create_sheet("填写说明")
    for line in [
        "【这是什么】",
        "DSV4 在 10 篇标准文档上跑了 15 轮的并集。同一位置同一 Skill 合并为一行，「出现轮数」是它在几轮里被报出。",
        "",
        "【怎么判定】",
        "真问题     —— 原文确实有问题，模型定位正确。",
        "误报       —— 原文没有问题，模型判断错误（含把正确写法说成错误）。",
        "转换误差   —— PDF→TXT 过程中信息丢失或变形（公式、表格、上下标），导致无法判断或误判。",
        "              这类不计入模型精确率，但要单独统计。",
        "",
        "【格式风险列】",
        "标出该行上下文是否落在易失真的区域：公式符号、表格管道、转换缺失（□/）、上下标。",
        "有标记的行更可能是转换误差，请优先核对原始 PDF。",
        "",
        "【优先看哪些】",
        "建议先看「出现轮数 = 1」的，它占 39%，是全并集里最不确定的部分。",
        "如果 1 轮项的误报率明显高于多轮项，分母就应该用「≥2 轮」。",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 110
    for row in guide.iter_rows():
        row[0].alignment = Alignment(wrap_text=True, vertical="top")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"导出 {index} 条 -> {out}")
    print("分档：", {f"{k}/15": v for k, v in sorted(stats.items(), reverse=True)})


if __name__ == "__main__":
    main()