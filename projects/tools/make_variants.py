# -*- coding: utf-8 -*-
"""生成 16 号数据的消融变体，供对比训练。

    python -m projects.tools.make_variants
    python -m projects.tools.make_variants --only base,expand
    python -m projects.tools.make_variants --base data/inputs

每个变体输出到 <out_root>/<name>/，含 train/dev/test.jsonl 与 dataset_info.json。
dev/test 原样复制，只改 train，且只改 skill_id = config.data.skill_id 的样本。

变体：
    base        原样
    cap_empty   空 GT 抽样到 cap_empty，正样本全留
    expand      用 material_span 把材料扩到 target_chars 以上，标签不变
    expand_cap  expand + cap_empty
"""

import argparse
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("config.json")
MARK = "【待审材料】"


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def material_chars(row: dict) -> int:
    return len(row["messages"][0]["content"].split(MARK)[-1])


def meta_of(row: dict) -> dict:
    return json.loads(row["meta"])


def has_finding(row: dict) -> bool:
    return bool(json.loads(row["messages"][1]["content"]).get("findings"))


def find_doc(doc_id: str, roots: list[Path]) -> Path | None:
    for root in roots:
        candidate = root / f"{doc_id}.txt"
        if candidate.is_file():
            return candidate
    return None


def pad_to(text: str, start: int, end: int, target: int) -> str:
    """从 span 两侧等量扩展，使返回长度尽量接近 target。"""
    span = end - start
    if target <= span:
        return text[start:end]
    need = target - span
    left = min(start, need // 2)
    right = min(len(text) - end, need - left)
    left = min(start, need - right)
    return text[start - left:end + right]


def expand_row(row: dict, target: int, roots: list[Path],
               cache: dict[str, str | None]) -> tuple[dict, bool]:
    """把材料扩到 target 字；找不到源文档则原样返回。"""
    meta = meta_of(row)
    span = meta.get("material_span") or {}
    start, end = span.get("start"), span.get("end")
    doc_id = meta.get("job_id", "")
    if not isinstance(start, int) or not isinstance(end, int) or material_chars(row) >= target:
        return row, False
    if doc_id not in cache:
        path = find_doc(doc_id, roots)
        cache[doc_id] = path.read_text(encoding="utf-8") if path else None
    text = cache[doc_id]
    if not text or start >= len(text):
        return row, False
    material = pad_to(text, start, end, target)
    head = row["messages"][0]["content"].split(MARK)[0]
    new_row = json.loads(json.dumps(row))
    new_row["messages"][0]["content"] = f"{head}{MARK}\n{material.strip()}\n"
    return new_row, True


def build(rows: list[dict], skill: str, spec: dict, cfg: dict,
          roots: list[Path], rng: random.Random) -> tuple[list[dict], dict]:
    stats = {"skill_before": 0, "positive": 0, "empty": 0, "expanded": 0,
             "dropped_empty": 0, "mean_material": 0}
    target = [r for r in rows if meta_of(r).get("skill_id") == skill]
    others = [r for r in rows if meta_of(r).get("skill_id") != skill]
    stats["skill_before"] = len(target)

    positive = [r for r in target if has_finding(r)]
    empty = [r for r in target if not has_finding(r)]

    cap = spec.get("cap_empty")
    if cap is not None and len(empty) > cap:
        stats["dropped_empty"] = len(empty) - cap
        empty = rng.sample(empty, cap)

    target_chars = spec.get("target_chars")
    if target_chars:
        cache: dict[str, str | None] = {}
        for group in (positive, empty):
            for index, row in enumerate(group):
                new_row, ok = expand_row(row, target_chars, roots, cache)
                if ok:
                    group[index] = new_row
                    stats["expanded"] += 1

    stats["positive"] = len(positive)
    stats["empty"] = len(empty)
    merged = others + positive + empty
    stats["mean_material"] = round(
        sum(material_chars(r) for r in positive + empty) / max(1, len(positive) + len(empty)))
    return merged, stats


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="生成 16 号消融数据变体")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--base", default="")
    parser.add_argument("--docs", default="")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    vcfg = cfg["variants"]
    data = cfg["data"]
    base = ROOT / (args.base or vcfg["base_dir"])
    out_root = ROOT / vcfg["out_root"]
    skill = data["skill_id"]
    docs = args.docs or ",".join(vcfg.get("doc_roots") or data.get("doc_roots") or [])
    roots = [ROOT / item.strip() for item in docs.split(",") if item.strip()]

    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(vcfg["variants"])
    report = {}

    for name in names:
        spec = vcfg["variants"].get(name)
        if spec is None:
            raise SystemExit(f"未知变体 {name}，可选：{list(vcfg['variants'])}")
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)

        rows, stats = build(load_rows(base / "train.jsonl"), skill, spec, vcfg,
                            roots, random.Random(vcfg["seed"]))
        write_rows(out_dir / "train.jsonl", rows)
        for split in ("dev", "test"):
            source = base / f"{split}.jsonl"
            if source.is_file():
                (out_dir / f"{split}.jsonl").write_bytes(source.read_bytes())
        info = base / "dataset_info.json"
        if info.is_file():
            (out_dir / "dataset_info.json").write_bytes(info.read_bytes())

        stats["train_rows"] = len(rows)
        report[name] = stats
        print(f"[{name}] 16号 {stats['skill_before']} -> {stats['positive']}正+{stats['empty']}空"
              f" 扩写 {stats['expanded']} 删空 {stats['dropped_empty']}"
              f" 平均材料 {stats['mean_material']} 字，train 总 {len(rows)}", flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "variant_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"输出：{out_root}", flush=True)


if __name__ == "__main__":
    main()