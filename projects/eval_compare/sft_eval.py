# -*- coding: utf-8 -*-
"""对 final_v4/test 做 Qwen3.8 推理，并用生产模型做语义裁判。"""

import argparse
import csv
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT.parents[1]
DEFAULT_TEST = "data/runs/sft/final_v4/test.jsonl"
PROFILE_OUT = {
    "base": "data/runs/eval/sft_test",
    "sft": "data/runs/eval/sft_sft_test",
}
INTERVAL_S = 1.0
MATERIAL_MARKER = "【待审材料】"
FINDING_FIELDS = ("判断", "所处位置", "问题原文", "存在的问题", "修改建议", "规则依据")
ENV_PATHS = (PROJECT_ROOT / ".env", ROOT / "projects/eval_runner/.env")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/159.0 Safari/537.36"
BROWSER_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "X-Requested-With": "XMLHttpRequest",
}


def request_headers(key, base_url, browser=False):
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": UA,
    }
    if browser:
        headers.update(BROWSER_HEADERS)
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme and parsed.netloc:
            origin = f"{parsed.scheme}://{parsed.netloc}"
            headers["Origin"] = origin
            headers["Referer"] = origin + "/"
        extra = os.environ.get("JUDGE_EXTRA_HEADERS", "").strip()
        if extra:
            try:
                data = json.loads(extra)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict):
                headers.update({str(k): str(v) for k, v in data.items()})
    return headers


def env_or(name, default=""):
    return os.environ.get(name) or default


def key_env(preferred, fallback):
    return preferred if os.environ.get(preferred) else fallback


def profile(name):
    if name == "base":
        return {
            "base_url": env_or("QWEN38_API_BASE", env_or("DASHSCOPE_API_BASE", "https://api.siliconflow.cn/v1")),
            "model": env_or("QWEN38_MODEL", "Qwen/Qwen3.8-27B"),
            "api_key_env": "DASHSCOPE_API_KEY",
            "max_tokens": 4096,
            "temperature": 0,
            "timeout": 600,
            "extra_body": {"enable_thinking": False},
            "out": PROFILE_OUT["base"],
        }
    if name == "sft":
        return {
            "base_url": env_or("SFT_API_BASE", env_or("REVIEW_LLM_BASE_URL", "http://localhost:8000/v1")),
            "model": env_or("SFT_MODEL", env_or("REVIEW_LLM_MODEL", "qwen3.8-27b-sft-v4")),
            "api_key_env": key_env("SFT_API_KEY", "REVIEW_LLM_API_KEY"),
            "max_tokens": 4096,
            "temperature": 0,
            "timeout": 600,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            "out": PROFILE_OUT["sft"],
        }
    raise SystemExit(f"未知 profile：{name}")


def judge_profile():
    base_url = env_or("JUDGE_API_BASE", "https:///gateway/v1")
    style = env_or("JUDGE_API_STYLE", "")
    if not style:
        style = "responses" if ("" in base_url or base_url.endswith("/responses")) else "chat"
    return {
        "base_url": base_url,
        "model": env_or("JUDGE_MODEL", "deepseek-v4.1-flash-1017"),
        "api_key_env": "JUDGE_API_KEY",
        "api_style": style,
        "max_tokens": 2048,
        "temperature": 0,
        "timeout": 600,
        "extra_body": {},
    }


def load_env():
    for path in ENV_PATHS:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key and not os.environ.get(key):
                os.environ[key] = value.strip().strip('"').strip("'")


def env(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"缺少环境变量 {name}")
    return value


def load_rows(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        data = json.loads(text)
        return data if isinstance(data, list) else []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
        return None


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"\s+", "", text)


def material_of(user):
    if MATERIAL_MARKER in user:
        return user.split(MATERIAL_MARKER, 1)[1]
    if "待审材料：" in user:
        return user.split("待审材料：", 1)[1]
    return user


def answer_of(row):
    content = row["messages"][1]["content"]
    if isinstance(content, str):
        return parse_json(content) or {}
    return content if isinstance(content, dict) else {}


def status_of(answer, meta):
    findings = answer.get("findings") or []
    if findings:
        return "违规"
    checks = answer.get("checks") or []
    results = {str(item.get("结果") or "") for item in checks if isinstance(item, dict)}
    if "不适用" in results:
        return "不适用"
    if "合规" in results:
        return "合规"
    if "违规" in results:
        return "违规"
    return str(meta.get("label") or "")


def chat(base_url, key, model, messages, max_tokens, temperature, timeout, extra, browser=False, api_style="chat"):
    if api_style == "responses":
        system = next((m["content"] for m in messages if m.get("role") == "system"), "")
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        payload = {
            "model": model,
            "instructions": system,
            "input": user,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        url = base_url if base_url.endswith("/responses") else base_url.rstrip("/") + "/responses"
    else:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        url = base_url.rstrip("/") + "/chat/completions"
    payload.update(extra or {})
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=request_headers(key, base_url, browser),
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    if api_style == "responses":
        text = data.get("output_text")
        if not isinstance(text, str) or not text.strip():
            for item in data.get("output") or []:
                for part in item.get("content") or []:
                    if part.get("type") in ("output_text", "text"):
                        text = part.get("text")
                        break
                if text:
                    break
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"没有 output_text：{str(data)[:300]}")
        return text
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"没有 choices：{str(data)[:300]}")
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("模型返回空 content")
    return content


def qwen_prompt(user):
    return [{"role": "user", "content": user}]


def judge_prompt(material, reference, prediction, ref_status, pred_status):
    payload = {
        "材料": material[:16000],
        "参考判断": ref_status,
        "参考输出": reference,
        "模型判断": pred_status,
        "模型输出": prediction,
    }
    return (
        "你是标准审查结果比对裁判。参考输出是正确答案。\n"
        "请判断模型预测是否表达了与参考相同的审查结论和缺陷。\n"
        "禁止引入材料之外的知识，禁止因为措辞不同而误判。\n\n"
        "只输出 JSON：\n"
        '{"status_match": true, "matches": [{"reference_index": 0, "prediction_index": 0, '
        '"relation": "same|partial|different|uncertain", "confidence": 0.0, "reason": ""}], "notes": ""}\n\n'
        "规则：\n"
        "- 同一位置、同一规则、同一缺陷、同一修改方向，算 same；\n"
        "- 只覆盖参考问题的一部分，算 partial；\n"
        "- 缺陷类型、规则或修改方向不同，算 different；\n"
        "- 材料不足或无法判断，算 uncertain；\n"
        "- 每条 reference finding 最多匹配一条 prediction finding，反之亦然。\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def judge_sample(cfg, key, material, reference, prediction, ref_status, pred_status):
    prompt = judge_prompt(material, reference, prediction, ref_status, pred_status)
    raw = chat(
        cfg["base_url"], key, cfg["model"],
        [{"role": "system", "content": "只输出合法 JSON。"}, {"role": "user", "content": prompt}],
        cfg["max_tokens"], cfg["temperature"], cfg["timeout"], cfg.get("extra_body") or {},
        browser=True, api_style=cfg.get("api_style", "chat"),
    )
    parsed = parse_json(raw)
    if not isinstance(parsed, dict):
        return None, raw
    return parsed, raw


def check_schema(answer):
    if not isinstance(answer, dict):
        return False
    if not isinstance(answer.get("checks"), list) or not isinstance(answer.get("findings"), list):
        return False
    for item in answer["checks"]:
        if not isinstance(item, dict) or "检查项" not in item or "结果" not in item:
            return False
    for item in answer["findings"]:
        if not isinstance(item, dict) or any(field not in item for field in FINDING_FIELDS):
            return False
    return True


def field_complete(answer):
    findings = answer.get("findings") or []
    return all(all(str(item.get(field) or "").strip() for field in FINDING_FIELDS) for item in findings)


def grounding(answer, material):
    findings = answer.get("findings") or []
    return all(str(item.get("问题原文") or "") in material for item in findings)


def validate_matches(judge, ref_count, pred_count):
    if not isinstance(judge, dict):
        return [], []
    used_ref, used_pred, matches = set(), set(), []
    for item in judge.get("matches") or []:
        try:
            ri, pi = int(item["reference_index"]), int(item["prediction_index"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= ri < ref_count and 0 <= pi < pred_count):
            continue
        if ri in used_ref or pi in used_pred:
            continue
        relation = str(item.get("relation") or "uncertain")
        if relation not in ("same", "partial", "different", "uncertain"):
            relation = "uncertain"
        used_ref.add(ri)
        used_pred.add(pi)
        matches.append({"reference_index": ri, "prediction_index": pi, "relation": relation})
    return matches, sorted(set(range(ref_count)) - used_ref)


def run(name, test_path, out_dir, limit=0, resume=False, dry_run=False):
    if name not in PROFILE_OUT:
        raise SystemExit(f"未知 profile：{name}")
    load_env()
    qwen = profile(name)
    judge = judge_profile()
    test_path = Path(test_path)
    if not test_path.is_absolute():
        if test_path.is_file():
            test_path = test_path.resolve()
        else:
            test_path = ROOT / test_path
    out = Path(out_dir) if out_dir else ROOT / qwen["out"]
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(test_path)
    if limit:
        rows = rows[:limit]
    if dry_run:
        print(f"test={test_path} rows={len(rows)} out={out}")
        return
    qwen_key = env(qwen["api_key_env"])
    judge_key = env(judge["api_key_env"])

    pred_path = out / "predictions.jsonl"
    done = set()
    if resume and pred_path.is_file():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line).get("sample_id"))
        print(f"resume: 已完成 {len(done)} 条")

    interval = INTERVAL_S
    with pred_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(rows, 1):
            meta = json.loads(row["meta"])
            sample_id = meta.get("sample_id")
            if sample_id in done:
                continue
            user = row["messages"][0]["content"]
            reference = answer_of(row)
            ref_status = status_of(reference, meta)
            material = material_of(user)
            record = {
                "sample_id": sample_id,
                "skill_id": meta.get("skill_id"),
                "task_family": meta.get("task_family"),
                "reference_status": ref_status,
                "prediction_status": "",
                "raw": "",
                "prediction": {},
                "judge": {},
                "parse_ok": False,
                "schema_ok": False,
                "field_complete": False,
                "grounding": False,
                "status_ok": False,
                "strict_ok": False,
                "tp": 0, "fp": 0, "fn": 0, "partial": 0, "uncertain": 0,
                "error": "",
            }
            try:
                raw = chat(
                    qwen["base_url"], qwen_key, qwen["model"], qwen_prompt(user),
                    qwen["max_tokens"], qwen["temperature"], qwen["timeout"], qwen.get("extra_body") or {},
                )
                record["raw"] = raw
                prediction = parse_json(raw)
                record["prediction"] = prediction if isinstance(prediction, dict) else {}
                record["parse_ok"] = isinstance(prediction, dict)
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, RuntimeError, ValueError) as exc:
                record["error"] = f"qwen: {type(exc).__name__}: {exc}"
                prediction = None
            if prediction is None:
                prediction = {}
            record["schema_ok"] = check_schema(prediction)
            record["field_complete"] = field_complete(prediction)
            record["grounding"] = grounding(prediction, material)
            pred_status = status_of(prediction, {})
            record["prediction_status"] = pred_status
            record["status_ok"] = pred_status == ref_status
            ref_findings = reference.get("findings") or []
            pred_findings = prediction.get("findings") or []
            if ref_findings or pred_findings:
                try:
                    judged, judge_raw = judge_sample(
                        judge, judge_key, material, reference, prediction, ref_status, pred_status
                    )
                    record["judge"] = judged or {"raw": judge_raw}
                    matches, unmatched_ref = validate_matches(judged, len(ref_findings), len(pred_findings))
                    same = sum(1 for item in matches if item["relation"] == "same")
                    partial = sum(1 for item in matches if item["relation"] == "partial")
                    uncertain = sum(1 for item in matches if item["relation"] == "uncertain")
                    record["tp"] = same
                    record["fp"] = len(pred_findings) - same
                    record["fn"] = len(ref_findings) - same
                    record["partial"] = partial
                    record["uncertain"] = uncertain
                except (urllib.error.URLError, urllib.error.HTTPError, KeyError, RuntimeError, ValueError) as exc:
                    record["error"] = f"judge: {type(exc).__name__}: {exc}"
                    record["uncertain"] = len(ref_findings) + len(pred_findings)
            record["strict_ok"] = (
                record["status_ok"] and record["parse_ok"] and record["schema_ok"]
                and record["field_complete"] and record["grounding"]
                and record["tp"] == len(ref_findings)
                and record["fp"] == 0 and record["partial"] == 0 and record["uncertain"] == 0
            )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{index}/{len(rows)}] {sample_id} {ref_status}->{pred_status} tp={record['tp']} fp={record['fp']} fn={record['fn']}", flush=True)
            if interval:
                time.sleep(interval)

    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = summarize(records)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(out / "report.md", metrics)
    write_skill_csv(out / "per_skill.csv", metrics.get("by_skill") or {})
    print(f"metrics -> {out / 'metrics.json'}")
    print(f"report  -> {out / 'report.md'}")


def summarize(records):
    total = len(records)
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    by_skill = defaultdict(list)
    by_family = defaultdict(list)
    for record in records:
        by_skill[record.get("skill_id") or "unknown"].append(record)
        by_family[record.get("task_family") or "unknown"].append(record)
    return {
        "samples": total,
        "status_accuracy": ratio(sum(r["status_ok"] for r in records), total),
        "strict_accuracy": ratio(sum(r["strict_ok"] for r in records), total),
        "parse_rate": ratio(sum(r["parse_ok"] for r in records), total),
        "schema_rate": ratio(sum(r["schema_ok"] for r in records), total),
        "field_complete_rate": ratio(sum(r["field_complete"] for r in records), total),
        "grounding_rate": ratio(sum(r["grounding"] for r in records), total),
        "findings": {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
                     "partial": sum(r["partial"] for r in records), "uncertain": sum(r["uncertain"] for r in records)},
        "by_skill": {k: summarize_group(v) for k, v in sorted(by_skill.items())},
        "by_family": {k: summarize_group(v) for k, v in sorted(by_family.items())},
    }


def summarize_group(records):
    total = len(records)
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "samples": total,
        "status_accuracy": ratio(sum(r["status_ok"] for r in records), total),
        "strict_accuracy": ratio(sum(r["strict_ok"] for r in records), total),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "parse_rate": ratio(sum(r["parse_ok"] for r in records), total),
        "field_complete_rate": ratio(sum(r["field_complete"] for r in records), total),
        "grounding_rate": ratio(sum(r["grounding"] for r in records), total),
    }


def ratio(value, total):
    return round(value / total, 4) if total else 0.0


def write_report(path, metrics):
    f = metrics["findings"]
    lines = [
        "# Qwen3.8-27B test 评测",
        "",
        f"- samples: {metrics['samples']}",
        f"- status_accuracy: {metrics['status_accuracy']:.4f}",
        f"- strict_accuracy: {metrics['strict_accuracy']:.4f}",
        f"- finding_precision: {f['precision']:.4f}",
        f"- finding_recall: {f['recall']:.4f}",
        f"- finding_f1: {f['f1']:.4f}",
        f"- parse_rate: {metrics['parse_rate']:.4f}",
        f"- schema_rate: {metrics['schema_rate']:.4f}",
        f"- field_complete_rate: {metrics['field_complete_rate']:.4f}",
        f"- grounding_rate: {metrics['grounding_rate']:.4f}",
        f"- partial: {f['partial']} / uncertain: {f['uncertain']}",
        "",
        "## By Skill",
        "",
        "| skill | samples | status_acc | strict_acc | P | R | F1 | parse | field | grounding |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for skill, item in metrics["by_skill"].items():
        lines.append(
            f"| {skill} | {item['samples']} | {item['status_accuracy']:.4f} | {item['strict_accuracy']:.4f} | "
            f"{item['precision']:.4f} | {item['recall']:.4f} | {item['f1']:.4f} | {item['parse_rate']:.4f} | "
            f"{item['field_complete_rate']:.4f} | {item['grounding_rate']:.4f} |"
        )
    lines += ["", "## By Family", "", "| family | samples | status_acc | strict_acc | P | R | F1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for family, item in metrics["by_family"].items():
        lines.append(
            f"| {family} | {item['samples']} | {item['status_accuracy']:.4f} | {item['strict_accuracy']:.4f} | "
            f"{item['precision']:.4f} | {item['recall']:.4f} | {item['f1']:.4f} |"
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_skill_csv(path, by_skill):
    fields = ("skill", "samples", "status_accuracy", "strict_accuracy", "precision", "recall", "f1", "parse_rate", "field_complete_rate", "grounding_rate")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for skill, item in by_skill.items():
            writer.writerow({"skill": skill, **{key: item.get(key) for key in fields if key != "skill"}})


def main():
    parser = argparse.ArgumentParser(description="Qwen3.8 test 推理 + 生产模型裁判")
    parser.add_argument("--profile", choices=tuple(PROFILE_OUT), default="base")
    parser.add_argument("--test", default=DEFAULT_TEST)
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.profile, args.test, args.out, args.limit, args.resume, args.dry_run)


if __name__ == "__main__":
    main()
