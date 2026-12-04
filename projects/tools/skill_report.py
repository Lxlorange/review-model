# -*- coding: utf-8 -*-
"""按 Skill 汇总一次评测运行的结果。

    python -m projects.tools.skill_report                # 取最新一次运行
    python -m projects.tools.skill_report --run data/runs/tests/pred_2611191203

读取运行目录下 test_{base,lora}.jsonl 与 manifest.json，用 manifest 里的
test_files 回查 GT，输出分 Skill 的开口率、召回、精确率和误报样本数。
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "data/runs/tests"


def norm(text):
    return re.sub(r"[\s，。、；：,.;:（）()\"'“”‘’]", "", str(text or ""))


def quote_of(finding):
    return finding.get("问题原文") or finding.get("original_text") or ""


def problem_of(finding):
    return finding.get("存在的问题") or finding.get("problem") or ""


def parse(row):
    value = row.get("prediction_json")
    if isinstance(value, dict):
        return value
    text = str(row.get("prediction") or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"```$", "", text).strip()
    block = re.search(r"\{.*\}", text, re.S)
    for candidate in (text, block.group(0) if block else None):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def matches(pred, gold):
    """逐条一对一匹配：有原文按原文，无原文（基模英文 schema）按整段文本找 GT。"""
    quote = norm(quote_of(pred))
    if quote:
        target = norm(quote_of(gold))
        if not target:
            return False
        return quote == target or (len(quote) >= 15 and quote in target) or (len(target) >= 15 and target in quote)
    blob = norm(" ".join(str(pred.get(key) or "") for key in
                         ("问题原文", "original_text", "存在的问题", "problem",
                          "description", "修改建议", "suggestion", "所处位置", "location")))
    for key in (norm(quote_of(gold)), norm(problem_of(gold))):
        if len(key) >= 10 and key in blob:
            return True
    return False


def load_gt(files):
    gt = {}
    for value in files:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                meta = json.loads(row["meta"])
                body = json.loads(row["messages"][1]["content"])
                gt[meta["sample_id"]] = {
                    "skill": meta.get("skill_id") or "unknown",
                    "findings": body.get("findings") or [],
                }
    return gt


def matched(preds, gts):
    used, count = set(), 0
    for pred in preds:
        for index, gold in enumerate(gts):
            if index in used:
                continue
            if matches(pred, gold):
                used.add(index)
                count += 1
                break
    return count


def latest_run(root):
    runs = [p for p in root.glob("pred_*") if (p / "manifest.json").is_file()]
    if not runs:
        raise SystemExit(f"{root} 下没有可用的运行目录")
    return max(runs, key=lambda p: p.stat().st_mtime)


def collect(run, name, gt):
    stats = defaultdict(lambda: {"n": 0, "gt": 0, "pred": 0, "hit": 0,
                                 "pos": 0, "open": 0, "clean": 0, "fp": 0, "parse": 0})
    path = run / f"test_{name}.jsonl"
    if not path.is_file():
        raise SystemExit(f"缺少 {path}")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            entry = gt.get(row["sample_id"])
            if entry is None:
                continue
            parsed = parse(row)
            preds = (parsed or {}).get("findings") or [] if isinstance(parsed, dict) else []
            golds = entry["findings"]
            item = stats[entry["skill"]]
            item["n"] += 1
            item["gt"] += len(golds)
            item["pred"] += len(preds)
            item["hit"] += matched(preds, golds)
            if row.get("prediction") and parsed is None:
                item["parse"] += 1
            if golds:
                item["pos"] += 1
                item["open"] += 1 if preds else 0
            else:
                item["clean"] += 1
                item["fp"] += 1 if preds else 0
    return stats


def ratio(num, den):
    return num / den if den else float("nan")


def render(name, stats):
    print(f"\n### {name}\n")
    print("| Skill | 样本 | GT | 预测 | 命中 | 开口率 | 召回 | 精确率 | 误报样本 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    total = {"n": 0, "gt": 0, "pred": 0, "hit": 0, "pos": 0, "open": 0, "clean": 0, "fp": 0, "parse": 0}
    for skill in sorted(stats, key=lambda s: -stats[s]["gt"]):
        item = stats[skill]
        for key in total:
            total[key] += item[key]
        print(f"| {skill} | {item['n']} | {item['gt']} | {item['pred']} | {item['hit']} | "
              f"{ratio(item['open'], item['pos']):.1%} | {ratio(item['hit'], item['gt']):.1%} | "
              f"{ratio(item['hit'], item['pred']):.1%} | {item['fp']}/{item['clean']} |")
    print(f"| **合计** | {total['n']} | {total['gt']} | {total['pred']} | {total['hit']} | "
          f"{ratio(total['open'], total['pos']):.1%} | {ratio(total['hit'], total['gt']):.1%} | "
          f"{ratio(total['hit'], total['pred']):.1%} | {total['fp']}/{total['clean']} |")
    if total["parse"]:
        print(f"\nJSON 解析失败样本：{total['parse']}")
    return total


def main():
    parser = argparse.ArgumentParser(description="按 Skill 汇总评测结果")
    parser.add_argument("--run", default="", help="运行目录，默认取最新一次")
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="运行目录根")
    parser.add_argument("--gt", default="", help="直接指定 GT 文件，逗号分隔")
    args = parser.parse_args()

    run = Path(args.run) if args.run else latest_run(Path(args.root))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    config = manifest.get("config") or {}
    if args.gt:
        files = [item for item in args.gt.split(",") if item]
    else:
        files = config.get("test_files") or ([config["test_file"]] if config.get("test_file") else [])
    missing = [f for f in files if not (Path(f) if Path(f).is_absolute() else ROOT / f).is_file()]
    if missing:
        raise SystemExit(f"GT 文件不存在：{missing}；用 --gt 指定")
    if not files:
        raise SystemExit("manifest.json 里没有 test_files")
    gt = load_gt(files)
    print(f"运行目录：{run}")
    print(f"GT 样本：{len(gt)}，测试文件：{', '.join(str(Path(f).name) for f in files)}")
    print("匹配口径：原文 ≥15 字互相包含；基模英文 schema 按 GT 原文/问题在预测文本中出现。"
          "与历史 LLM 裁判口径不同，跨轮对比请用本工具重算。")

    summary = {}
    for name in ("base", "lora"):
        summary[name] = render(name, collect(run, name, gt))

    out = run / "skill_report.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n明细：{out}")


if __name__ == "__main__":
    main()
