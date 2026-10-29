# -*- coding: utf-8 -*-
"""把 terms.jsonl 变成独立的术语 SFT 数据集。

只做确定性的问答：定义、英文、符号、替代表达、示例、说明。
不做“术语用得对不对”的判定——那需要上下文和标准条款，放到后续版本。
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT.parents[1]
TERMS = ROOT / "data/runs/term_sft/terms.jsonl"
OUT = ROOT / "data/runs/term_sft/clean"
SEED = 20261029
RATIOS = (0.8, 0.9)  # train / dev / accept

SYSTEM = (
    "你是交通运输标准术语助手。只依据标准术语库回答，不要编造。"
    "回答使用 JSON，字段名与用户问题对应。"
)


def _source(term):
    doc = term.get("doc_no") or term.get("standard_doc_name") or ""
    clause = term.get("clause_no") or term.get("source_clause_no") or ""
    return " ".join(part for part in (doc, clause) if part) or "术语库"


def _split(group):
    digest = hashlib.sha1(f"{SEED}:{group}".encode("utf-8")).hexdigest()
    point = int(digest[:8], 16) / 0xFFFFFFFF
    if point < RATIOS[0]:
        return "train"
    if point < RATIOS[1]:
        return "dev"
    return "accept"


def _tasks(term):
    zh = term["term_zh"]
    source = _source(term)
    base = {
        "术语": zh,
        "定义": term["term_definition"],
        "英文": term.get("term_en") or "",
        "符号": term.get("term_symbol") or "",
        "来源": source,
    }
    yield "TD", f"请给出交通运输标准术语“{zh}”的标准定义。", base
    if term.get("term_en"):
        yield "TE", f"术语“{zh}”的英文是什么？", {"术语": zh, "英文": term["term_en"]}
    if term.get("term_symbol"):
        yield "TS", f"术语“{zh}”用什么符号表示？", {"术语": zh, "符号": term["term_symbol"]}
    if term.get("term_alt_expressions"):
        yield "TA", f"术语“{zh}”有哪些替代表达？", {"术语": zh, "替代表达": term["term_alt_expressions"]}
    if term.get("term_examples"):
        yield "TX", f"请给出术语“{zh}”的示例。", {"术语": zh, "示例": term["term_examples"]}
    if term.get("term_notes"):
        yield "TN", f"关于术语“{zh}”有哪些说明？", {"术语": zh, "说明": term["term_notes"]}


def _sample(term, code, instruction, answer, split):
    uid = term.get("uuid") or term.get("term_id") or term["term_zh"]
    sample_id = f"term-{uid}-{code}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ],
        "meta": json.dumps(
            {
                "sample_id": sample_id,
                "task_family": "术语",
                "task_code": code,
                "agent_id": "term",
                "split": split,
                "term": term["term_zh"],
                "doc_no": term.get("doc_no") or "",
                "standard": term.get("standard_doc_name") or "",
                "clause": term.get("clause_no") or term.get("source_clause_no") or "",
                "uuid": term.get("uuid") or "",
                "source_kind": "terminology",
                "label": "",
                "findings_count": 0,
            },
            ensure_ascii=False,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="构建术语 SFT 数据集")
    parser.add_argument("--terms", default=str(TERMS))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--limit", type=int, default=0, help="最多读取多少条术语，0 为不限")
    args = parser.parse_args()

    terms_path = Path(args.terms)
    if not terms_path.is_file():
        raise SystemExit(f"找不到 {terms_path}，先运行 build_terms.py")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = {name: (out / f"{name}.jsonl").open("w", encoding="utf-8") for name in ("train", "dev", "accept")}
    terms = tasks = 0
    by_code = Counter()
    by_split = Counter()
    try:
        with terms_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if args.limit and terms >= args.limit:
                    break
                term = json.loads(line)
                terms += 1
                group = term.get("doc_no") or term.get("standard_doc_name") or term["term_zh"]
                split = _split(group)
                for code, instruction, answer in _tasks(term):
                    row = _sample(term, code, instruction, answer, split)
                    files[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                    tasks += 1
                    by_code[code] += 1
                    by_split[split] += 1
    finally:
        for handle in files.values():
            handle.close()

    print(f"术语 {terms} 条，样本 {tasks} 条 -> {out}")
    print("task:", dict(sorted(by_code.items())))
    print("split:", dict(sorted(by_split.items())))


if __name__ == "__main__":
    main()
