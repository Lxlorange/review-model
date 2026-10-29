# -*- coding: utf-8 -*-
"""把术语库原始 CSV 去重成 terms.jsonl。

原始文件 882 MB，`wc -l` 看起来有 3300 万行，主要是 chapter_content 里的换行；
真实 CSV 记录数要以 csv 模块读出来的为准。这里只保留术语本身，不保留整章正文。
"""

import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT.parents[1]
RAW = ROOT / "data/inputs/terminology/app_dify_transport_terminology.csv"
OUT = ROOT / "data/runs/term_sft/terms.jsonl"

FIELDS = (
    "uuid",
    "term_id",
    "term_zh",
    "term_en",
    "term_definition",
    "term_symbol",
    "term_alt_expressions",
    "term_examples",
    "term_notes",
    "clause_no",
    "source_clause_no",
    "doc_no",
    "source_doc_no",
    "standard_doc_name",
    "standard_title_zh",
    "standard_title_en",
)


def _text(row, key):
    return (row.get(key) or "").strip()


def _deleted(row):
    return _text(row, "is_delete").lower() in {"1", "true", "yes"}


def _record(row):
    term = _text(row, "term_zh")
    definition = _text(row, "term_definition")
    if not term or not definition or _deleted(row):
        return None
    doc_no = _text(row, "doc_no")
    standard = _text(row, "standard_doc_name") or _text(row, "standard_title_zh")
    return {
        "uuid": _text(row, "uuid"),
        "term_id": _text(row, "term_id"),
        "term_zh": term,
        "term_en": _text(row, "term_en"),
        "term_definition": definition,
        "term_symbol": _text(row, "term_symbol"),
        "term_alt_expressions": _text(row, "term_alt_expressions"),
        "term_examples": _text(row, "term_examples"),
        "term_notes": _text(row, "term_notes"),
        "clause_no": _text(row, "clause_no"),
        "source_clause_no": _text(row, "source_clause_no"),
        "doc_no": doc_no,
        "source_doc_no": _text(row, "source_doc_no"),
        "standard_doc_name": standard,
        "standard_title_zh": _text(row, "standard_title_zh"),
        "standard_title_en": _text(row, "standard_title_en"),
    }


def _key(rec):
    group = rec["doc_no"] or rec["standard_doc_name"]
    clause = rec["clause_no"] or rec["source_clause_no"]
    return group, clause, rec["term_zh"], rec["term_definition"]


def main():
    parser = argparse.ArgumentParser(description="术语库去重")
    parser.add_argument("--csv", default=str(RAW))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--limit", type=int, default=0, help="最多读取多少条 CSV 记录，0 为不限")
    parser.add_argument("--max-terms", type=int, default=100000, help="最多保留多少条术语，0 为不限")
    parser.add_argument("--progress-every", type=int, default=100000)
    args = parser.parse_args()

    csv.field_size_limit(10**9)
    source = Path(args.csv)
    if not source.is_file():
        raise SystemExit(f"找不到术语 CSV：{source}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    read = kept = skipped = 0
    with source.open(encoding="utf-8-sig", newline="") as handle, out.open("w", encoding="utf-8") as sink:
        for row in csv.DictReader(handle):
            read += 1
            if args.limit and read > args.limit:
                break
            rec = _record(row)
            if rec is None:
                skipped += 1
            else:
                key = _key(rec)
                if key in seen:
                    skipped += 1
                else:
                    seen.add(key)
                    sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                    if args.max_terms and kept >= args.max_terms:
                        break
            if args.progress_every and read % args.progress_every == 0:
                print(f"读取 {read} 条，保留 {kept} 条，跳过 {skipped} 条", flush=True)
    print(f"完成：读取 {read} 条，保留 {kept} 条，跳过 {skipped} 条 -> {out}")


if __name__ == "__main__":
    main()
