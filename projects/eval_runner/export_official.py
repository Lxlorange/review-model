# -*- coding: utf-8 -*-
"""把 official.jsonl 导出为专家确认用 Excel。

python -m projects.eval_runner.export_official \
  --out data/runs/official_标注.xlsx
"""

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


HEADERS = [
    ("序号", 6),
    ("样本 ID", 16),
    ("Skill", 22),
    ("规则依据", 26),
    ("待审材料（模型看到的输入）", 55),
    ("问题原文", 34),
    ("问题描述", 45),
    ("修改建议", 40),
    ("能否作为测试题", 14),
    ("问题类型", 14),
    ("备注", 28),
]

VERDICT = "可用,不可用,需修改"
KINDS = "格式,内容,结构,引用,术语,标点,其他"

INSTRUCTIONS = """【这是什么】
本表 68 条来自《怎样写好国家标准——标准编写差错案例解析100例》书中“主案例”。
每条已经做成一道测试题：给模型一段“待审材料”，它应指出其中的差错；本表最后一列供专家判断这道题能不能用。

【怎么填】

一、「能否作为测试题」只能选三个值：
  可用   —— 材料本身确实是错的，问题描述准确，修改建议合理。这条可以直接进测试集。
  不可用 —— 材料有误但“问题原文”“问题描述”或“修改建议”不正确，或材料本身不构成差错。
  需修改 —— 方向对，但表述要调整（在“备注”里写清怎么改）。

二、「问题类型」选一个（可不填）：
  格式 / 内容 / 结构 / 引用 / 术语 / 标点 / 其他

三、「备注」在下列情况必填：
  判“不可用”：一句话说明原因。
  判“需修改”：写清要改哪一处。

【本表各列含义】
  样本 ID：系统内部编号，保留原样即可
  Skill：该题归属的审查维度
  规则依据：对应 GB/T 1.1 的规则编号
  待审材料：模型实际收到的输入，即书上案例中的“误”部分
  问题原文：模型应指出的那一句错在哪里（必须逐字出现在待审材料中）
  问题描述：错在哪
  修改建议：应怎么改

【背景：这批数据怎么来的】
  书中按章给出 100 个编号案例（案例1-1 至 案例7-8），其中 68 个能切出完整的
  “主案例 + 原因分析”结构，已由模型抽取成上面的字段。其余 32 个有标题但
  正文结构不完整（多为图表、索引类案例），未入库。
  另有“案例延伸”部分共 99 处，其中 51 处也含“误/正”对照，可作为后续补充，
  本轮未纳入。
"""


def load_records(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        meta = json.loads(record["meta"])
        answer = json.loads(record["messages"][1]["content"])
        user = record["messages"][0]["content"]
        material = user.split("【待审材料】")[-1].strip() if "【待审材料】" in user else user
        findings = answer.get("findings") or []
        finding = findings[0] if findings else {}
        rows.append({
            "sample_id": meta.get("sample_id", ""),
            "skill": meta.get("skill_id", ""),
            "rule_ref": finding.get("规则依据", ""),
            "material": material,
            "original": finding.get("问题原文", ""),
            "problem": finding.get("存在的问题", ""),
            "suggestion": finding.get("修改建议", ""),
        })
    return rows


def write_workbook(rows: list[dict], out: Path) -> None:
    wb = Workbook()
    sheet = wb.active
    sheet.title = "确认"

    sheet["A1"] = "书本案例测试题 · 待专家确认"
    sheet["A1"].font = Font(bold=True, size=14)
    sheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(HEADERS))

    for col, (name, width) in enumerate(HEADERS, 1):
        cell = sheet.cell(row=2, column=col, value=name)
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.column_dimensions[get_column_letter(col)].width = width
    sheet.freeze_panes = sheet.cell(row=3, column=1)

    for index, row in enumerate(rows, 1):
        line = index + 2
        values = [index, row["sample_id"], row["skill"], row["rule_ref"],
                  row["material"], row["original"], row["problem"], row["suggestion"],
                  "", "", ""]
        for col, value in enumerate(values, 1):
            cell = sheet.cell(row=line, column=col, value=value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        sheet.row_dimensions[line].height = 110

    last = 2 + max(1, len(rows))
    for col_index, options in ((9, VERDICT), (10, KINDS)):
        validation = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
        sheet.add_data_validation(validation)
        letter = get_column_letter(col_index)
        validation.add(f"{letter}3:{letter}{last}")

    notes = wb.create_sheet("填写说明")
    notes.column_dimensions["A"].width = 110
    for number, text in enumerate(INSTRUCTIONS.split("\n"), 1):
        cell = notes.cell(row=number, column=1, value=text)
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)


def main():
    parser = argparse.ArgumentParser(description="导出 official.jsonl 确认表")
    parser.add_argument("--input", default="data/runs/official.jsonl")
    parser.add_argument("--out", default="data/runs/official_标注.xlsx")
    args = parser.parse_args()

    rows = load_records(Path(args.input))
    write_workbook(rows, Path(args.out))
    print(f"{len(rows)} 条 -> {args.out}")


if __name__ == "__main__":
    main()