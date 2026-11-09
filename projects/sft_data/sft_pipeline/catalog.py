# -*- coding: utf-8 -*-
"""智能体目录。提示词在 agents/*.json，任务范围直接来自方案第 5 节的 234 条任务表。"""

import json
import re
from pathlib import Path

_DIR = Path(__file__).resolve().parent / "agents"


def _load(name):
    return json.loads((_DIR / name).read_text(encoding="utf-8"))


SEED_AGENTS = _load("instruction_generation.json")
REFINE_AGENTS = _load("instruction_refinement.json")
VERIFY_AGENTS = _load("instruction_verification.json")
AGENTS = SEED_AGENTS + REFINE_AGENTS + VERIFY_AGENTS
TASKS = _load("tasks.json")
CASE_TITLES = _load("case_titles.json")
AGENT_BY_ID = {item["id"]: item for item in AGENTS}
TASK_BY_CODE = {item["code"]: item for item in TASKS}

INCLUDED = ("纳入", "仅文内")
# 事实性引用核查和明确排除的方向，不进入出题范围。
EXCLUDED_DIRECTIONS = (
    "1-13 英文译本引用标准名称有误；1-36 引用法律法规；"
    "7-6 图表中的科学性错误；第3章名词术语（国家、民族、地名、机构、人名、"
    "拉丁学名、基因符号、科技名词和术语使用错误）"
)

OUTPUT_CONTRACT = """只输出一个 JSON 对象，不要写思考过程。
格式示例：
{"samples": [{"task_code": "010101000", "label": "违规", "instruction": "指出这处表述的问题",
  "answer": {"判断": "违规", "所处位置": "封面", "问题原文": "材料中的原句",
             "存在的问题": "具体问题", "修改建议": "具体改法",
             "任务编码": "010101000", "规则依据": "任务表中对应的规则"}}]}
label 只能是「违规」「合规」「不适用」。先判断材料是否真的违规，不要默认写违规。
task_code 必须取自用户给出的任务表。
每次只输出 1 到 3 条 samples，不要一次输出很多条。
问题原文必须逐字出现在材料中；问题和建议里不要写「第 x.x 条」；不编造外部标准号。
不适用时只填「判断」和「任务编码」，其余字段留空字符串，不要写「无」「不适用」。
合规时「存在的问题」可以写「无」，但「规则依据」要写明哪条规则被满足。
不把截断文本写成「文件缺少某章」。"""


def agents_for(stage):
    return [item for item in AGENTS if item["stage"] == stage]


def agent_by_id(agent_id):
    return AGENT_BY_ID.get(agent_id)


def family_of(agent_id):
    item = AGENT_BY_ID.get(agent_id)
    return item["family"] if item else ""


def tasks_for(agent_id):
    return [
        item for item in TASKS
        if item["agent_id"] == agent_id and item["included"] in INCLUDED
    ]


def codes_for(agent_id):
    return {item["code"] for item in tasks_for(agent_id)}


_CLAUSE_PREFIX = re.compile(r"(?<![.\d])((?:[6-9]|10)(?:\.\d+)+|[CD](?:\.\d+)+)")


def _clauses(agent_id):
    found = []
    for item in tasks_for(agent_id):
        for clause in _CLAUSE_PREFIX.findall(item.get("basis") or ""):
            if clause not in found:
                found.append(clause)
    return found


def _cases(agent_id):
    found = []
    for item in tasks_for(agent_id):
        for case in item.get("cases") or []:
            if case not in found:
                found.append(case)
    return found


CLAUSES = {item["id"]: _clauses(item["id"]) for item in SEED_AGENTS}
CASES = {item["id"]: _cases(item["id"]) for item in SEED_AGENTS}
EXCLUDED_TASK_CODES = frozenset(
    item["code"] for item in TASKS if item["included"] == "不纳入"
)
IN_TEXT_ONLY_CODES = frozenset(
    item["code"] for item in TASKS if item["included"] == "仅文内"
)

# 种子智能体读哪些转换结果。CT-07 专门切附录、参考文献和索引。
ROUTES = {
    "N01": ["CT-01"],
    "N02": ["CT-03"],
    "N03": ["CT-01"],
    "N04": ["CT-01", "CT-03"],
    "N05": ["CT-01"],
    "N06": ["CT-02"],
    "N07": ["CT-03"],
    "N08": ["CT-07"],
    "N09": ["CT-04"],
    "N10": ["CT-03", "CT-04"],
    "L01": ["CT-03", "CT-06"],
    "L02": ["CT-02"],
    "L03": ["CT-03"],
    "C01": ["CT-05"],
    "C02": ["CT-05", "CT-07"],
    "C03": ["CT-05"],
    "C04": ["CT-02", "CT-05"],
    "C05": ["CT-04", "CT-05"],
    "C06": ["CT-03", "CT-05"],
}

# 与 scripts/base_bench/metrics.py 的 14 个 Skill 映射保持一致，避免历史发现被误判为跨类。
SKILL_FAMILY = {
    "01_essential_elements": "规范性审查",
    "02_structure_numbering": "规范性审查",
    "03_document_title": "规范性审查",
    "04_scope": "规范性审查",
    "05_normative_references": "规范性审查",
    "06_terms_definitions": "规范性审查",
    "07_main_text_elements": "规范性审查",
    "08_clause_types": "语言表达",
    "09_references_citations": "内部一致性",
    "10_annexes": "规范性审查",
    "11_figures": "内部一致性",
    "12_tables": "内部一致性",
    "13_values_formulas": "规范性审查",
    "14_notes_examples_footnotes": "规范性审查",
    "16_language_expression": "语言表达",
}

# 任务智能体 -> 现网 Skill，来源《审查任务与数据智能体目录》第 3 节。
# 验证者按这个映射把对应 Skill 全文附在提示词里。
SKILLS_OF_AGENT = {
    "N01": ["01_essential_elements", "03_document_title"],
    "N02": ["02_structure_numbering"],
    "N03": ["01_essential_elements"],
    "N04": ["04_scope", "07_main_text_elements"],
    "N05": ["05_normative_references", "09_references_citations"],
    "N06": ["06_terms_definitions", "07_main_text_elements"],
    "N07": ["08_clause_types", "14_notes_examples_footnotes"],
    "N08": ["10_annexes"],
    "N09": ["11_figures", "12_tables", "13_values_formulas"],
    "N10": ["13_values_formulas"],
    "L01": ["16_language_expression"],
    "L02": ["06_terms_definitions"],
    "L03": ["16_language_expression"],
    "C01": ["01_essential_elements"],
    "C02": ["02_structure_numbering"],
    "C03": ["05_normative_references", "09_references_citations"],
    "C04": ["06_terms_definitions"],
    "C05": ["11_figures", "12_tables"],
    "C06": ["04_scope", "07_main_text_elements"],
}
