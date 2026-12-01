# -*- coding: utf-8 -*-
"""把审查结果导出为人工标注用的 Excel。

python -m projects.eval_runner.export_review \
  --run data/runs/eval/dsv4f/reviewagent \
  --out data/runs/eval/dsv4f/标注_新版.xlsx --limit 40
"""

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

WORK_ROOT = Path(__file__).resolve().parents[2]


HEADERS = [
    ("序号", 6),
    ("文档", 14),
    ("Skill", 22),
    ("所在章节", 12),
    ("问题原文（应在文档中逐字可查）", 40),
    ("模型指出的问题", 45),
    ("模型给出的修改建议", 40),
    ("上下文（问题前后约 300 字）", 60),
    ("是否是真问题", 14),
    ("问题类型", 16),
    ("标注说明", 30),
]

VERDICT_OPTIONS = "是 / 否 / 存疑"
TYPE_OPTIONS = "格式 / 内容 / 结构 / 引用 / 术语 / 标点 / 其他"

INSTRUCTIONS = """【填写说明】
本表用于评估自动审查模型找出的问题准不准。每行是模型报出的一条问题，请在最后一列组里填写判断。

一、「是否是真问题」只能填三个值之一：
  是   —— 文档确实存在这处问题，模型的定位和描述基本正确，按建议修改是合理的。
  否   —— 文档没有这个问题；或模型把“符合规定”误当成问题；或定位错误、说的是另一处。
  存疑 —— 需要查看原稿版式/图像才能判断，或规则本身存在争议、无法确定。

二、「问题类型」按问题性质选一个（不确定就留空）：
  格式 —— 编号、空格、全半角、字体字号、连接符等书写格式
  内容 —— 表述不准确、内容缺失、与事实/数据不符
  结构 —— 章节层级、条款归类、要素顺序、悬置段
  引用 —— 规范性引用文件、交叉引用、参考文献
  术语 —— 术语定义、缩略语、名称一致性
  标点 —— 标点符号使用
  其他

三、「标注说明」只在下列情况必填：
  - 判为「否」：一句话说明为什么不是问题（如“该写法符合 GB/T 1.1 规定”）。
  - 判为「存疑」：说明缺什么信息才能判断。

四、注意事项：
  - 只看「问题原文」和「模型指出的问题」两列就能判断的，不必读上下文。
  - 「问题原文」一列是模型声称在文档中逐字存在的证据；若该句在文档里根本找不到，判「否」并在说明里写“原文不存在”。
  - 同一处问题被模型报成多行时，每行独立判断，但可在说明里注明“与第 N 行重复”。

【本表列含义】
  序号、文档、Skill、所在章节：定位信息
  问题原文：模型引用的文档原句
  模型指出的问题：模型认为这处有什么错
  模型给出的修改建议：模型建议怎么改
  上下文：该句前后的原文，供快速核对
"""


def latest_run(root: Path) -> Path:
    stamps = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not stamps:
        raise SystemExit(f"没有运行目录: {root}")
    return stamps[-1]


def locate_source(job: dict, run_dir: Path) -> str:
    """优先用 job 记录的 uploads；基线不写 uploads，回落到输入清单同目录。"""
    work = Path(job.get("work_dir") or "")
    uploads = work / "uploads"
    if uploads.is_dir():
        files = sorted(uploads.glob("*.txt"))
        if files:
            return files[0].read_text(encoding="utf-8")
    source = WORK_ROOT / "data" / "inputs" / "review" / f"{job.get('doc_id')}.txt"
    if source.is_file():
        return source.read_text(encoding="utf-8")
    return ""


def load_rows(run_dir: Path) -> list[dict]:
    rows = []
    for job_path in run_dir.glob("*/*.job.json"):
        job = json.loads(job_path.read_text(encoding="utf-8"))
        if not job.get("parsed"):
            continue
        text = locate_source(job, run_dir)
        for finding in job.get("findings") or []:
            offset = finding.get("char_offset")
            if isinstance(offset, int):
                start = max(0, offset - 300)
                context = text[start:start + 900]
            elif finding.get("original_text") and text:
                position = text.find(finding["original_text"])
                context = text[max(0, position - 300):max(0, position - 300) + 900] if position >= 0 else ""
            elif finding.get("evidence") and text:
                position = text.find(finding["evidence"][:80])
                context = text[max(0, position - 300):max(0, position - 300) + 900] if position >= 0 else ""
            else:
                context = ""
            rows.append({
                "doc_id": job.get("doc_id", "")[:8],
                "skill_used": finding.get("skill_used", ""),
                "chapter": finding.get("chapter", ""),
                "original_text": finding.get("original_text", ""),
                "problem": finding.get("problem", ""),
                "suggestion": finding.get("suggestion", ""),
                "context": context,
            })
    return rows


def write_workbook(rows: list[dict], out: Path, title: str) -> None:
    wb = Workbook()
    sheet = wb.active
    sheet.title = "标注"

    sheet["A1"] = title
    sheet["A1"].font = Font(bold=True, size=14)
    sheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(HEADERS))

    header_row = 2
    for col, (name, width) in enumerate(HEADERS, 1):
        cell = sheet.cell(row=header_row, column=col, value=name)
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.column_dimensions[get_column_letter(col)].width = width
    sheet.freeze_panes = sheet.cell(row=header_row + 1, column=1)

    for index, row in enumerate(rows, 1):
        line = header_row + index
        values = [
            index, row["doc_id"], row["skill_used"], row["chapter"],
            row["original_text"], row["problem"], row["suggestion"], row["context"],
            "", "", "",
        ]
        for col, value in enumerate(values, 1):
            cell = sheet.cell(row=line, column=col, value=value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        sheet.row_dimensions[line].height = 90

    # 判断列下拉，减少手填错误
    from openpyxl.worksheet.datavalidation import DataValidation
    verdict_col = len(HEADERS) - 2
    last = header_row + max(1, len(rows))
    verdict = DataValidation(type="list", formula1=f'"{VERDICT_OPTIONS.replace(" / ", ",")}"', allow_blank=True)
    verdict.error = "请从下拉中选择"
    sheet.add_data_validation(verdict)
    verdict.add(f"{get_column_letter(verdict_col)}{header_row + 1}:{get_column_letter(verdict_col)}{last}")

    type_col = len(HEADERS) - 1
    kinds = DataValidation(type="list", formula1=f'"{TYPE_OPTIONS.replace(" / ", ",")}"', allow_blank=True)
    sheet.add_data_validation(kinds)
    kinds.add(f"{get_column_letter(type_col)}{header_row + 1}:{get_column_letter(type_col)}{last}")

    notes = wb.create_sheet("填写说明")
    notes.column_dimensions["A"].width = 110
    for line_number, text in enumerate(INSTRUCTIONS.split("\n"), 1):
        cell = notes.cell(row=line_number, column=1, value=text)
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)


def main():
    parser = argparse.ArgumentParser(description="导出人工标注用 Excel")
    parser.add_argument("--run", required=True, help="agent 输出根目录，取其中最新的 stamp")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0, help="最多导出多少行；0 为全部")
    parser.add_argument("--stamp", default="", help="指定 stamp 目录；默认取最新")
    parser.add_argument("--title", default="")
    args = parser.parse_args()

    root = Path(args.run)
    run_dir = root / args.stamp if args.stamp else latest_run(root)
    rows = load_rows(run_dir)
    if args.limit:
        rows = rows[:args.limit]
    title = args.title or f"{root.name} · {run_dir.name}"
    write_workbook(rows, Path(args.out), title)
    print(f"{len(rows)} 条 -> {args.out}")


if __name__ == "__main__":
    main()