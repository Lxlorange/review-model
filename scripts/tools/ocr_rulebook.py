# -*- coding: utf-8 -*-
"""用 MinerU 重抽 GB/T 1.1 节选，清理乱码后重建 sft_pipeline/rules/gb11_full.md。"""

import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sft_pipeline.io_util import garbled_reason, log
from sft_pipeline.stages.extract import OcrCache, OcrClient, _quality_reason

PDF = ROOT / "data/inputs/rule_sources/GB_T1.1-2020标准化工作导则.pdf"
OUT = ROOT / "sft_pipeline/rules/gb11_full.md"
CACHE = ROOT / "data/minerU"


def main():
    cache = OcrCache(CACHE)
    text = cache.get(PDF)
    if text:
        log(f"命中 OCR 缓存：{len(text)} 字")
    else:
        log("提交 MinerU OCR ...")
        started = time.monotonic()
        text = OcrClient("http://220.154.140.153:8001", timeout_s=1800).parse(PDF)
        cache.put(PDF, text)
        log(f"OCR 完成：{len(text)} 字，{round(time.monotonic() - started, 1)}s")

    lines = _clean(text)
    header = (
        "# GB/T 1.1-2020 标准化工作导则 第1部分：标准化文件的结构和起草规则（节选）\n\n"
        "> 由 data/inputs/rule_sources/GB_T1.1-2020标准化工作导则.pdf 经 MinerU OCR 并清理乱码；供 sft_pipeline 按条号查询。\n\n"
    )
    OUT.write_text(header + "\n".join(lines), encoding="utf-8")
    log(f"写出 {OUT}：{len(lines)} 行，{len(header) + sum(len(line) + 1 for line in lines)} 字")

    from sft_pipeline.rules import load_rulebook, task_clause_text

    book = load_rulebook(str(OUT))
    log(f"条款数：{len(book.sections) if book else 0}")
    sample = task_clause_text("010102000", book, limit=300)
    log("10.3.1.2 检查：" + ("找到" if "依据：10.3.1.2" in sample and "没有切出" not in sample else "未找到"))
    print(sample[:500])


def _clean(text):
    def bad_char(char):
        if "" <= char <= "":
            return True
        if "一" <= char <= "鿿":
            try:
                char.encode("gb2312")
                return False
            except UnicodeEncodeError:
                return True
        return False

    lines = []
    for raw in text.splitlines():
        line = re.sub(r"^#+\s*", "", raw.strip()).replace("　", " ")
        if not line:
            continue
        hanzi = [char for char in line if "一" <= char <= "鿿"]
        bad = sum(1 for char in hanzi if bad_char(char))
        run = longest = 0
        for char in hanzi:
            if bad_char(char):
                run += 1
                longest = max(longest, run)
            else:
                run = 0
        if hanzi and (bad / len(hanzi) > 0.15 or longest >= 8):
            continue
        heading = re.match(r"^(1[0-4]|[1-9]|[CD])(?:\.\d+)*\s*\S", line)
        if len(hanzi) < 2 and not heading:
            continue
        if re.search(r"[õÏ³¦¬]", line) and len(hanzi) < 6:
            continue
        lines.append(line)
    return lines


if __name__ == "__main__":
    main()
