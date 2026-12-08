# -*- coding: utf-8 -*-
"""文档审查命令行。

    python -m projects.reviewagent.review --input doc.pdf --out runs/r1
    python -m projects.reviewagent.review --input docs/ --out runs/r1 --no-verify

输出与 `data/runs/tests/pred_*/test_lora.jsonl` 同构，可直接用评估工具读取。
路径配对不写进产物，由调用方按需记录。

两层结构：
  加法层  索引上下文 + 分段审查，尽可能多报
  减法层  逐条复核 grounded / rule_holds，--no-verify 可关闭
不审查标点/全半角/空格等格式问题（PDF→文本不可信，且业务上由程序处理）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "projects/reviewagent/src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.document import load  # noqa: E402
from core.segments import split  # noqa: E402
from core import index as index_mod  # noqa: E402

SUPPORTED = {".pdf", ".docx", ".md", ".txt"}
PROFILES = ROOT / "projects/eval_runner/config.json"
ENV_FILE = ROOT / "projects/eval_runner/.env"
SKILL_DENY_DEFAULT = "16_language_expression"


# ---------------------------------------------------------------- 环境


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def apply_profile(name: str) -> None:
    load_env_file(ENV_FILE)
    profile = json.loads(PROFILES.read_text(encoding="utf-8"))["profiles"][name]
    key_env = profile.get("api_key_env") or "DS_V4_API_KEY"
    key = os.environ.get(key_env) or ""
    if not key:
        raise SystemExit(f"缺少 {key_env}，检查 {ENV_FILE}")
    os.environ["API_KEYS"] = key
    os.environ["API_BASE_URL"] = profile.get("base_url") or ""
    os.environ["MODEL_NAME"] = profile.get("model") or ""
    os.environ["MODEL_MAX_TOKENS"] = str(profile.get("max_tokens") or 8192)
    os.environ["MODEL_TIMEOUT_S"] = str(profile.get("timeout") or 180)
    os.environ["MODEL_API_STYLE"] = profile.get("api_style") or "chat"
    extra = profile.get("extra_body") or {}
    os.environ["MODEL_EXTRA_BODY"] = json.dumps(extra, ensure_ascii=False) if extra else ""
    headers = profile.get("extra_headers") or {}
    if headers:
        os.environ["MODEL_EXTRA_HEADERS"] = json.dumps(headers, ensure_ascii=False)


# ---------------------------------------------------------------- 转换


def mineru_convert(pdf: Path) -> str:
    cache_dir = ROOT / "data/minerU"
    cache_index_path = cache_dir / "index.json"
    if cache_index_path.is_file():
        try:
            cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache_index = {}
        for item in cache_index.values():
            if not isinstance(item, dict) or item.get("name") != pdf.name:
                continue
            md = cache_dir / str(item.get("md") or "")
            if md.is_file():
                print(f"    MinerU 缓存命中：{md.name}", flush=True)
                return md.read_text(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(ROOT / "projects/sft_data"))
    from sft_pipeline.mineru import MineruClient  # type: ignore

    print("    MinerU 解析中（首次较慢）", flush=True)
    return MineruClient().parse(pdf)


def parse_source(source: Path, work: Path):
    """返回 (StructuredDocument, 解析后文本路径)。"""
    suffix = source.suffix.lower()
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"{source.stem}.md"
    if suffix == ".docx":
        doc = load(source)
        path.write_text(doc.text, encoding="utf-8")
        return doc, path
    if suffix == ".pdf":
        path.write_text(mineru_convert(source), encoding="utf-8")
    else:
        shutil.copy2(source, path)
    return load(path), path


# ---------------------------------------------------------------- 加法层


def condense(text: str, limit: int = 1600) -> str:
    if len(text) <= limit:
        return text.strip()
    kept, capture = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            capture = any(key in line for key in ("审查范围", "可审查", "检查要点"))
            if capture:
                kept.append(line)
            continue
        if capture:
            kept.append(line)
        elif line.lstrip().startswith("- [ ]"):
            kept.append(line)
    body = "\n".join(kept).strip()
    return body[:limit] if len(body) > limit else body


SYSTEM_RULES = (
    "你是 GB/T 1.1-2020 标准审查执行器。只依据给定 Skill 和待审材料审查，只输出 JSON："
    '{"checks":[...],"findings":[...]}\n'
    "只报告能在给定材料中直接核实的问题；无法确认时不报告。\n"
    "每条 finding 必须有：判断、所处位置、问题原文、存在的问题、修改建议、规则依据。\n"
    "问题原文必须逐字取自材料，不得改写。没有问题时 findings 为空数组。\n"
    "不要输出 Markdown 代码块。\n"
    "不审查标点、全半角、空格、字体等格式问题，这些由程序处理；"
    "只审内容、结构、条款类型、引用。\n"
    "如果某处判断需要看原文的页面图像（表格结构、图内标号、公式符号），"
    '可以在结果里加 "need_vision": {"page": 页码, "question": "你想确认什么"}，'
    "系统会补一次视觉检查。不要因为看不到就猜，也不要把猜测写成 finding。"
)


def build_prompt(batch, doc_index, skill_texts) -> str:
    skills = []
    for segment in batch:
        for skill in segment.skills:
            if skill not in skills:
                skills.append(skill)
    parts = [SYSTEM_RULES, ""]
    for skill in skills:
        text = skill_texts.get(skill) or ""
        if text:
            parts.append(f"【Skill 全文】\n{text}\n")

    start = min(s.char_start for s in batch)
    end = max(s.char_end for s in batch)
    context = doc_index.context_for(start, end)
    if context:
        parts.append(context + "\n")
    summary = doc_index.summary()
    if summary:
        parts.append(f"【全篇图表与附录清单】\n{summary}\n")

    for segment in batch:
        parts.append(f"【待审材料】\n{segment.text.strip()}\n")
    parts.append("规则依据填实际命中的 skill 与规则编号，例如 08_clause_types#1。")
    return "\n".join(parts)


def parse_json(text: str):
    if not text:
        return None
    value = re.sub(r"^```[a-zA-Z]*\s*", "", text.strip())
    value = re.sub(r"```$", "", value).strip()
    block = re.search(r"\{.*\}", value, re.S)
    for candidate in (value, block.group(0) if block else None):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def dedupe_findings(findings: list[dict]) -> tuple[list[dict], int]:
    """同一位置同一问题只留一条。

    分段审查会对相邻段落重复报同一处问题，尤其是表格和小节交叉处。
    判定键：偏移 + 问题前 20 字（措辞可能有细微差异）。
    """
    best: dict[tuple, dict] = {}
    for item in findings:
        offset = item.get("char_offset") or 0
        problem = re.sub(r"\s+", "", str(item.get("存在的问题") or ""))[:20]
        key = (offset, problem)
        existing = best.get(key)
        if existing is None:
            best[key] = item
            continue
        # 保留建议更完整的那条
        if len(str(item.get("修改建议") or "")) > len(str(existing.get("修改建议") or "")):
            best[key] = item
    kept = list(best.values())
    return kept, len(findings) - len(kept)


def _skill_of(item, batch) -> str:
    rule = str(item.get("规则依据") or "")
    match = re.match(r"([0-9]{2}_[a-z_]+)", rule)
    if match and match.group(1) in VALID_SKILLS:
        return match.group(1)
    skills = [s for seg in batch for s in seg.skills]
    return skills[0] if skills else ""


VALID_SKILLS = {
    "01_essential_elements", "02_structure_numbering", "03_document_title",
    "04_scope", "05_normative_references", "06_terms_definitions",
    "07_main_text_elements", "08_clause_types", "09_references_citations",
    "10_annexes", "11_figures", "12_tables", "13_values_formulas",
    "14_notes_examples_footnotes", "16_language_expression",
}

# 模型有时把「检查通过」也写成 finding
NOT_A_PROBLEM = re.compile(
    r"^\s*无[。，；]?\s*$|不构成问题|符合要求|符合规定|无需修改|没有问题|"
    r"经核实.{0,6}符合|为符合性确认")


def is_not_a_problem(item: dict) -> bool:
    problem = str(item.get("存在的问题") or "").strip()
    if not problem:
        return True
    if NOT_A_PROBLEM.search(problem):
        return True
    quote = str(item.get("问题原文") or "").strip()
    if not quote and not str(item.get("修改建议") or "").strip():
        return True
    return False


def add_layer(doc, segments, use_model: bool, doc_index, trace) -> tuple[list[dict], dict]:
    stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}
    if not use_model:
        return [], stats

    from core.ai_client import LightAIClient
    from core.skill_store import get_skill

    model = os.environ.get("MODEL_NAME") or ""
    if not model:
        raise RuntimeError("启用模型时必须设置 MODEL_NAME")
    client = LightAIClient()
    skills = sorted({s for seg in segments for s in seg.skills})
    skill_texts = {s: condense(get_skill(s) or "") for s in skills}

    per_call = int(os.environ.get("SEGMENT_PER_CALL", "3"))
    batches = [segments[i:i + per_call] for i in range(0, len(segments), per_call)]
    findings: list[dict] = []
    for number, batch in enumerate(batches, 1):
        prompt = build_prompt(batch, doc_index, skill_texts)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, seed=42,
                max_tokens=int(os.environ.get("SEGMENT_MAX_TOKENS")
                               or os.environ.get("MODEL_MAX_TOKENS") or 4096))
            stats["calls"] += 1
            if getattr(response, "usage", None):
                stats["prompt_tokens"] += int(response.usage.get("prompt_tokens") or 0)
                stats["completion_tokens"] += int(response.usage.get("completion_tokens") or 0)
            content = response.choices[0].message.content if response.choices else ""
        except Exception as exc:  # noqa: BLE001
            stats["errors"] += 1
            trace.write("add_error", batch=number,
                        error=f"{type(exc).__name__}: {exc}"[:200])
            continue
        parsed = parse_json(content)
        batch_findings = (parsed or {}).get("findings") or []
        base_offset = min(seg.char_start for seg in batch)
        for item in batch_findings:
            if is_not_a_problem(item):
                stats.setdefault("noise", 0)
                stats["noise"] = stats.get("noise", 0) + 1
                continue
            quote = str(item.get("问题原文") or "")
            offset = doc.text.find(quote) if quote else -1
            item["char_offset"] = offset if offset >= 0 else base_offset
            item["skill_used"] = _skill_of(item, batch)
            item["source"] = "model"
            findings.append(item)
        trace.write("add_batch", batch=number, findings=len(batch_findings))
    return findings, stats


# ---------------------------------------------------------------- 减法层


def subtract_layer(findings: list[dict], doc, use_verify: bool, trace) -> tuple[list[dict], dict]:
    stats = {"verify_calls": 0, "verify_prompt_tokens": 0, "dropped": 0}
    if not use_verify or not findings:
        return findings, stats

    from core.ai_client import LightAIClient

    model = os.environ.get("MODEL_NAME") or ""
    client = LightAIClient()
    keep: list[dict] = []
    for index, item in enumerate(findings):
        quote = str(item.get("问题原文") or "")
        offset = int(item.get("char_offset") or 0)
        window = doc.text[max(0, offset - 600):offset + len(quote) + 600]
        prompt = (
            "你是标准审查复核员。只能依据下面的原文窗口判断，不要推测窗口外的内容。\n"
            '只输出 JSON：{"grounded":true/false,"rule_holds":true/false,'
            '"suggestion_minimal":true/false,"note":"一句话"}\n'
            "grounded：原文窗口里确有该问题原文。\n"
            "rule_holds：规则前提成立。\n"
            "suggestion_minimal：修改建议是最小修改。\n\n"
            f"【原文窗口】\n{window}\n\n"
            f"【待复核】\n问题原文：{quote}\n存在的问题：{item.get('存在的问题') or ''}\n"
            f"修改建议：{item.get('修改建议') or ''}\n规则依据：{item.get('规则依据') or ''}\n")
        try:
            response = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=0, seed=42, max_tokens=256)
            stats["verify_calls"] += 1
            if getattr(response, "usage", None):
                stats["verify_prompt_tokens"] += int(
                    response.usage.get("prompt_tokens") or 0)
            verdict = parse_json(response.choices[0].message.content) or {}
        except Exception as exc:  # noqa: BLE001
            trace.write("verify_error", index=index, error=str(exc)[:160])
            keep.append(item)  # 复核失败保留，加法层不惩罚
            continue
        item["verification"] = verdict
        if verdict.get("grounded") is False and quote:
            stats["dropped"] += 1
            trace.write("verify_drop", index=index, note=verdict.get("note"))
            continue
        keep.append(item)
    return keep, stats


# ---------------------------------------------------------------- 输出


def to_eval_rows(doc, doc_id: str, segments, findings, run_id: str) -> list[dict]:
    """转成 test_*.jsonl 同构的行。一个审查单元一行。"""
    by_segment: dict[str, list[dict]] = {}
    for item in findings:
        offset = int(item.get("char_offset") or 0)
        owner = None
        for segment in segments:
            if segment.char_start <= offset < max(segment.char_end,
                                                  segment.char_start + 1):
                owner = segment
                break
        if owner is None and segments:
            owner = min(segments, key=lambda s: abs(s.char_start - offset))
        key = owner.segment_id if owner else "seg_0"
        by_segment.setdefault(key, []).append(item)

    rows = []
    for number, segment in enumerate(segments, 1):
        items = by_segment.get(segment.segment_id, [])
        findings_json = [{
            "判断": "违规",
            "所处位置": segment.heading or segment.segment_id,
            "问题原文": str(item.get("问题原文") or ""),
            "存在的问题": str(item.get("存在的问题") or ""),
            "修改建议": str(item.get("修改建议") or ""),
            "规则依据": str(item.get("规则依据") or ""),
            "skill_used": str(item.get("skill_used") or ""),
            "char_offset": item.get("char_offset"),
            "source": item.get("source") or "model",
        } for item in items]
        prediction = {
            "checks": [{"检查项": segment.heading or segment.segment_id,
                        "结果": "违规" if findings_json else "合规"}],
            "findings": findings_json,
        }
        rows.append({
            "run_id": run_id,
            "sample_id": f"{doc_id}:{segment.segment_id}",
            "source_line": number,
            "meta": json.dumps({
                "sample_id": f"{doc_id}:{segment.segment_id}",
                "job_id": doc_id,
                "split": "test",
                "skill_id": ",".join(segment.skills),
                "rule_ids": [],
                "label": "违规" if findings_json else "合规",
                "negative_type": "positive" if findings_json else "compliant",
                "char_start": segment.char_start,
                "char_end": segment.char_end,
                "heading": segment.heading,
                "kind": segment.kind,
                "degraded": doc.degraded,
            }, ensure_ascii=False),
            "prediction": json.dumps(prediction, ensure_ascii=False),
            "prediction_json": prediction,
            "generation_status": "ok",
            "prompt_tokens": None,
            "completion_tokens": None,
            "finish_reason": "stop",
        })
    return rows


def _run_vision(source: Path, out_dir: Path, segments, doc_index,
                additions: list[dict], trace) -> dict:
    """视觉补充轮（Hybrid Trigger，最多一轮）。"""
    from core import vision

    result = vision.run(source, out_dir, segments, doc_index, additions, trace)
    for item in result.get("findings") or []:
        additions.append(item)
    trace.write("vision", available=result.get("available"),
                requests=len(result.get("requests") or []),
                regions=len(result.get("regions") or []),
                findings=len(result.get("findings") or []),
                reason=result.get("reason") or "")
    return {"available": bool(result.get("available")),
            "reason": result.get("reason") or "",
            "requests": len(result.get("requests") or []),
            "findings": len(result.get("findings") or [])}


def _diag_skill(rule: str) -> str:
    if rule.startswith("figure"):
        return "11_figures"
    if rule.startswith("table"):
        return "12_tables"
    if rule.startswith("appendix"):
        return "10_annexes"
    return ""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- 主流程


def review_one(source: Path, run_dir: Path, args) -> dict:
    started = time.perf_counter()
    doc_id = source.stem
    work = run_dir / "work" / doc_id
    outputs = run_dir / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)

    try:
        doc, parsed_path = parse_source(source, work)
    except Exception as exc:  # noqa: BLE001
        return {"input": str(source), "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"[:300]}

    from core.trace import Trace
    trace = Trace(work / "trace.jsonl")
    trace.write("input", path=str(source), chars=len(doc.text),
                degraded=doc.degraded, blocks=len(doc.blocks))

    segments = split(doc, 3000)
    trace.write("segments", count=len(segments))

    doc_index = index_mod.build(doc)
    trace.write("index", definitions=len(doc_index.definitions),
                references=len(doc_index.references),
                diagnostics=len(doc_index.diagnostics))

    additions, add_stats = add_layer(doc, segments, not args.no_model, doc_index, trace)
    # 索引诊断也进加法层：确定性、零成本、宁多不少
    for diag in doc_index.diagnostics:
        additions.append({
            "判断": "违规",
            "所处位置": "",
            "问题原文": "",
            "存在的问题": diag["problem"],
            "修改建议": "",
            "规则依据": diag["rule"],
            "skill_used": _diag_skill(diag["rule"]),
            "char_offset": diag["char_offset"],
            "source": "index",
        })

    # 视觉通道：只在有图/表区域时触发，端点缺失或渲染不可用时跳过
    vision_stats = {"available": False, "reason": "未启用"}
    if args.vision and not args.no_model:
        vision_stats = _run_vision(source, work / "render", segments, doc_index, additions, trace)
    additions, dedup_dropped = dedupe_findings(additions)
    trace.write("add_total", count=len(additions), dedup_dropped=dedup_dropped)

    kept, sub_stats = subtract_layer(additions, doc, args.verify, trace)
    trace.write("subtract", kept=len(kept), **sub_stats)

    run_id = sha256_of(source)[:12] + "-" + datetime.now(
        timezone(timedelta(hours=8))).strftime("%y%m%d%H%M")
    rows = to_eval_rows(doc, doc_id, segments, kept, run_id)

    out_path = outputs / f"{doc_id}.jsonl"
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "doc_id": doc_id,
        "input": str(source),
        "input_sha256": sha256_of(source),
        "output": str(out_path),
        "parsed_text": str(parsed_path),
        "trace": str(work / "trace.jsonl"),
        "chars": len(doc.text),
        "degraded": doc.degraded,
        "segments": len(segments),
        "index_definitions": len(doc_index.definitions),
        "index_diagnostics": len(doc_index.diagnostics),
        "findings_before_verify": len(additions),
        "findings_after_verify": len(kept),
        "add_stats": add_stats,
        "dedup_dropped": dedup_dropped,
        "sub_stats": sub_stats,
        "vision": vision_stats,
        "latency_s": round(time.perf_counter() - started, 1),
    }
    trace.write("done", **{k: v for k, v in summary.items() if k != "trace"})
    return summary


def collect_inputs(target: Path) -> list[Path]:
    if target.is_file():
        if target.suffix.lower() == ".jsonl":
            # 清单文件：每行 {"doc_id" 或 "source_text"}
            base = target.parent
            out = []
            for line in target.open(encoding="utf-8"):
                if not line.strip():
                    continue
                item = json.loads(line)
                name = item.get("source_text") or item.get("path") or ""
                if not name and item.get("doc_id"):
                    name = f"{item['doc_id']}.docx"
                path = Path(name) if Path(name).is_absolute() else base / name
                if path.is_file():
                    out.append(path)
                else:
                    print(f"  清单里的文件不存在：{path}", flush=True)
            return out
        return [target]
    return [p for p in sorted(target.rglob("*"))
            if p.is_file() and p.suffix.lower() in SUPPORTED]


def main():
    parser = argparse.ArgumentParser(description="文档审查（加法层 + 可选减法层）")
    parser.add_argument("--input", required=True, help="文件或目录")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--no-model", action="store_true", help="只跑索引诊断")
    parser.add_argument("--no-verify", action="store_true", help="关闭减法层")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--profile", default="dsv4f",
                        choices=("dsv4f", "qwen", "lora"))
    parser.add_argument("--deny", default=SKILL_DENY_DEFAULT,
                        help="不交给模型的 Skill，逗号分隔；空串表示全交")
    parser.add_argument("--vision", action="store_true",
                        help="启用视觉通道（需要 LibreOffice + VL 端点）")
    args = parser.parse_args()

    os.environ["MODEL_SKILL_DENY"] = args.deny
    if not args.no_model:
        apply_profile(args.profile)
    args.verify = (not args.no_verify) and (not args.no_model)

    sources = collect_inputs(Path(args.input))
    if args.limit:
        sources = sources[: args.limit]
    if not sources:
        raise SystemExit(f"{args.input} 下没有可处理的文件")

    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")

    results = []
    for number, source in enumerate(sources, 1):
        print(f"[{number}/{len(sources)}] {source.name}", flush=True)
        summary = review_one(source, run_dir, args)
        results.append(summary)
        if summary.get("status") == "failed":
            print(f"    失败：{summary.get('error')}", flush=True)
        else:
            print(f"    分段 {summary['segments']}  索引诊断 {summary['index_diagnostics']}  "
                  f"加法 {summary['findings_before_verify']} → 减法后 "
                  f"{summary['findings_after_verify']}  {summary['latency_s']}s", flush=True)

    record = {
        "created_at": started,
        "tool": "projects.reviewagent.review",
        "use_model": not args.no_model,
        "verify": args.verify,
        "profile": args.profile,
        "deny": args.deny,
        "vision": args.vision,
        "items": results,
    }
    record_path = run_dir / f"run_{datetime.now().strftime('%y%m%d%H%M%S')}.json"
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    ok = sum(1 for r in results if r.get("status") != "failed")
    print(f"\n完成 {ok}/{len(results)}")
    print(f"审查结果：{run_dir / 'outputs'}/*.jsonl（与 test_*.jsonl 同构）")
    print(f"运行记录：{record_path}")


if __name__ == "__main__":
    main()