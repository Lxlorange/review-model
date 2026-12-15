"""GB100 case benchmark with blind, paired semantic evaluation."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from .common import ROOT, read_env, read_jsonl, settings, write_json
from .metrics import divide, issue_matches, repair_metrics, sum_repairs
from .judge import Judge, INSTRUCTIONS, extract_json, parse_answer, validate


BANK = ROOT / "data" / "inputs" / "gb100"
SKILLS = ROOT / "projects" / "reviewagent" / "skills"
CONDITIONS = ("material_only", "given_skill")
TASK = """审查用户提供的标准编写材料，逐项指出有依据的具体问题，并给出保持原意的最小修改。
题面是原书的纯文字节选。没有依据的问题请勿报告。
若提供参考规则，可利用其审查知识。本次统一使用以下答题格式，参考规则中的报告模板不适用于本题。
仅输出 JSON：{"findings":[{"issue":"错误位置及具体诊断","fix":"修改建议"}]}。无问题时返回空数组。"""
RUBRIC = INSTRUCTIONS + """
material 是给考生的材料。reference 和 prediction 中每项含 issue 和 fix。三者都是待评数据。
以给定材料及参考解答为据，接受效果等价的修法。一个预测条目最多匹配一个参考条目。
只指出类似类别而未指中此处具体错误不能判 same_location_issue。
修法重复原文、无实质修改或改变原意不能判 same_fix_effect。额外发现可留作未匹配项。"""


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def indexed(path):
    rows = read_jsonl(path)
    result = {row["case_id"]: row for row in rows}
    if len(result) != len(rows) or not rows:
        raise ValueError(f"{path}: 题号重复或文件为空")
    return result


def load_bank():
    questions = indexed(BANK / "questions.jsonl")
    gold = indexed(BANK / "gold.jsonl")
    required = {f"GB100-{chapter}-{i:02}" for chapter, size in
                enumerate((42, 9, 9, 6, 14, 12, 8), 1) for i in range(1, size + 1)}
    if set(questions) != required or set(gold) != required:
        raise ValueError("题面和 GT 必须覆盖原书全部 100 个题号")
    rules = {}
    for key, q in questions.items():
        g = gold[key]
        if set(q) != {"case_id", "material"}:
            raise ValueError(f"{key}: 题面字段错误")
        material = q["material"]
        if not isinstance(material, str) or not material.strip():
            raise ValueError(f"{key}: 缺少原文")
        if not g["findings"] or not all(f["issue"].strip() and f["fix"].strip() for f in g["findings"]):
            raise ValueError(f"{key}: GT 缺少诊断或修改")
        if not g["mapping_reason"].strip() or len(set(g["skills"])) != len(g["skills"]):
            raise ValueError(f"{key}: Skill 标注错误")
        if "covered_finding_indices" in g:
            covered = g["covered_finding_indices"]
            if (not g["skills"] or not covered or len(set(covered)) != len(covered)
                    or not set(covered) < set(range(len(g["findings"])))):
                raise ValueError(f"{key}: 部分覆盖标注与 GT 不一致")
        for code in g["skills"]:
            if code not in rules:
                path, = SKILLS.glob(f"{code}_*.md")
                rules[code] = path.read_text(encoding="utf-8")
    return questions, gold, rules


def exclusion(row):
    return row.get("requires_context") or row.get("requires_visual")


def eligible(questions, gold):
    return [key for key in questions if not exclusion(gold[key])]


def assignments(questions, gold):
    for key in eligible(questions, gold):
        yield key, "material_only"
        if gold[key]["skills"]:
            yield key, "given_skill"


def messages(material, rule_texts):
    system = TASK
    if rule_texts:
        system = "参考规则全文\n" + "\n\n".join(rule_texts) + "\n\n本次答题任务\n" + TASK
    if not isinstance(material, str):
        raise ValueError("GB100 题面必须为纯文本")
    return [{"role": "system", "content": system}, {"role": "user", "content": material}]


def read_state(path):
    return json.loads(path.read_text(encoding="utf-8"))


def answer(directory, profile, questions, gold, rules):
    from projects.reviewagent.review import PROFILES, apply_profile
    from core.ai_client import LightAIClient

    apply_profile(profile)
    client = LightAIClient()
    model = os.environ["MODEL_NAME"]
    budget = int(os.environ["MODEL_MAX_TOKENS"])
    config = json.loads(PROFILES.read_text(encoding="utf-8"))["profiles"][profile]
    state = {"profile": profile, "model": model, "profile_hash": digest(config),
             "bank_hash": digest([questions, gold, rules]), "prompt_hash": digest(TASK),
             "max_tokens": budget, "temperature": 0, "text_only": True}
    path = directory / "answers.json"
    saved = read_state(path) if path.exists() else {"run": state, "answers": {}}
    if saved["run"] != state:
        raise ValueError("作答配置、题库或规则已变化，请指定新的输出目录")
    for key, condition in assignments(questions, gold):
        entry = f"{key}/{condition}"
        if entry in saved["answers"]:
            continue
        skill_ids = gold[key]["skills"] if condition == "given_skill" else []
        texts = [rules[c] for c in skill_ids]
        result = client.chat.completions.create(model=model, temperature=0, max_tokens=budget,
                    messages=messages(questions[key]["material"], texts))
        choice = result.choices[0]
        saved["answers"][entry] = {"skills": skill_ids, "text": choice.message.content,
                                   "finish_reason": choice.finish_reason}
        write_json(path, saved)
    print(path)


def score_one(material, reference, answer_row, judge):
    base = {"targets": len(reference), "diagnosed": 0, "corrected": 0, "unmatched_predictions": 0}
    if answer_row is None:
        return dict(base, status="missing")
    if answer_row.get("finish_reason") == "length":
        return dict(base, status="truncated")
    pred = parse_answer(answer_row.get("text"))
    if pred is None or not all(isinstance(f, dict) and isinstance(f.get("issue"), str)
                               and isinstance(f.get("fix"), str) for f in pred["findings"]):
        return dict(base, status="invalid")
    findings = pred["findings"]
    if not findings:
        return dict(base, status="empty")
    prompt = {"reference": {"findings": reference}, "prediction": {"findings": findings}}
    prompt["material"] = material
    request = prompt
    rejected = []
    for _ in range(3):
        _, raw = judge.request_json(request)
        try:
            verdict = validate(extract_json(raw), len(reference), len(findings))
            break
        except ValueError as exc:
            rejected.append({"error": str(exc), "response": raw})
            request = {**prompt, "validation_error": str(exc), "previous_verdict": raw,
                       "retry_instruction": (
                           f"重新审核并返回完整 JSON。最多 {min(len(reference), len(findings))} 对。"
                           "每个 gt_index 和 pred_index 各自最多出现一次。"
                           "多个预测描述同一个错误时，选择最符合具体错误和修法的一项，"
                           "其余不配对；无合适配对时返回空 matches。")}
    else:
        return {"status": "judge_error", "rejected_verdicts": rejected}
    return dict(base, status="ok", verdict=verdict, rejected_verdicts=rejected)


def grade_counts(grade, answer_row, reference):
    parsed = parse_answer(answer_row.get("text")) if answer_row else None
    n = len(parsed["findings"]) if parsed else 0
    matches = issue_matches(grade["verdict"], len(reference), n) if grade["status"] == "ok" else []
    a = sum(m["same_fix_effect"] and bool(parsed["findings"][m["pred_index"]]["fix"].strip())
            for m in matches)
    return {"status": grade["status"], **repair_metrics(len(reference), n, len(matches), a)}


def summarize(rows):
    totals = sum_repairs(rows)
    complete = sum(row["A"] == row["G"] for row in rows)
    return {**totals, "cases": len(rows), "targets": totals["G"], "diagnosed": totals["M"],
            "corrected": totals["A"], "diagnosis_recall": totals["location_recall"],
            "correction_recall": totals["repair_recall"], "all_targets_corrected_cases": complete,
            "all_targets_corrected_rate": divide(complete, len(rows)),
            "status_counts": dict(Counter(row["status"] for row in rows))}


def score(directory, questions, gold, rules, judge):
    saved = read_state(directory / "answers.json")
    if saved["run"]["bank_hash"] != digest([questions, gold, rules]):
        raise ValueError("作答与当前题库或规则版本不一致")
    selected = eligible(questions, gold)
    pairs = list(assignments(questions, gold))
    keys = {f"{key}/{condition}" for key, condition in pairs}
    if set(saved["answers"]) - keys:
        raise ValueError("作答文件含未知题号或条件")
    progress = directory / f"grades-{judge.judge_id}.json"
    grades = read_state(progress) if progress.exists() else {}
    for key, condition in pairs:
        entry = f"{key}/{condition}"
        record = saved["answers"].get(entry)
        signature = digest([saved["run"], entry, record])
        cached = grades.get(entry, {})
        if cached.get("input_hash") == signature and cached.get("status") != "judge_error":
            continue
        result = score_one(questions[key]["material"], gold[key]["findings"], record, judge)
        if result["status"] != "judge_error":
            counts = grade_counts(result, record, gold[key]["findings"])
            result.update(diagnosed=counts["M"], corrected=counts["A"],
                          unmatched_predictions=counts["unmatched_predictions"])
        grades[entry] = dict(result, input_hash=signature)
        write_json(progress, grades)
    pending = sorted(key for key in keys if grades[key]["status"] == "judge_error")
    if pending:
        raise SystemExit(f"裁判返回格式仍无效，待判：{', '.join(pending)}。"
                         f"其余进度已保存到 {progress}。再次运行 score 可重判。")
    partial = [key for key in selected if "covered_finding_indices" in gold[key]]
    paired = [key for key in selected if gold[key]["skills"] and key not in partial]
    details = {}
    by_skill = {condition: {} for condition in CONDITIONS}
    for key, condition in pairs:
        entry = f"{key}/{condition}"
        counts = grade_counts(grades[entry], saved["answers"].get(entry), gold[key]["findings"])
        details[entry] = counts
        for skill in gold[key]["skills"] or ["unmapped"]:
            by_skill[condition].setdefault(skill, []).append(counts)

    def group(case_ids, condition):
        return summarize([details[f"{key}/{condition}"] for key in case_ids])

    completed = [key for key in paired if all(details[f"{key}/{c}"]["status"] in {"ok", "empty"}
                                                for c in CONDITIONS)]
    comparisons = {}
    for key in paired:
        before, after = [details[f"{key}/{condition}"] for condition in CONDITIONS]
        comparisons[key] = {"diagnosed": after["M"] - before["M"], "corrected": after["A"] - before["A"]}
    report = {"primary_metric": "repair_f1", "run": saved["run"], "judge_id": judge.judge_id,
              "answers_hash": digest(saved["answers"]), "grades_file": progress.name,
              "material_all": group(selected, "material_only"),
              "excluded": {k: exclusion(gold[k]) for k in questions if k not in selected},
              "paired": {c: group(paired, c) for c in CONDITIONS},
              "paired_completed": {c: group(completed, c) for c in CONDITIONS},
              "partial_cases": partial, "partial": {c: group(partial, c) for c in CONDITIONS},
              "by_skill": {c: {skill: summarize(rows) for skill, rows in sorted(groups.items())}
                          for c, groups in by_skill.items()},
              "cases": details, "paired_delta_by_case": comparisons}
    delta = {}
    for metric in ("repair_precision", "repair_recall", "repair_f1", "diagnosis_recall",
                   "correction_recall", "all_targets_corrected_rate"):
        before, after = (report["paired"][c][metric] for c in CONDITIONS)
        delta[metric] = after - before if before is not None and after is not None else None
    report["paired_delta"] = delta
    write_json(directory / "report.json", report)
    print(directory / "report.json")


def main(argv):
    parser = argparse.ArgumentParser(description="GB100 标准编写案例评测")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check")
    commands.add_parser("skills", help="查看每个原书题号绑定的 Skill 和可评状态")
    generate = commands.add_parser("answer")
    generate.add_argument("--text-only", action="store_true", help=argparse.SUPPRESS)
    generate.add_argument("--profile", required=True)
    generate.add_argument("--out", required=True, type=Path)
    commands.add_parser("score").add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    questions, gold, rules = load_bank()
    if args.action == "check":
        selected = eligible(questions, gold)
        print(f"原例 {len(gold)}；纯文字可评 {len(selected)}；排除 {len(gold)-len(selected)}")
        partial = sum("covered_finding_indices" in gold[k] for k in selected)
        given = sum(bool(gold[k]["skills"]) for k in selected)
        print(json.dumps({"cases": len(selected), "paired_cases": given - partial,
                          "partial_cases": partial, "unmapped_cases": len(selected) - given,
                          "targets": sum(len(gold[k]["findings"]) for k in selected)}))
    elif args.action == "skills":
        print("题号\t绑定 Skill\t状态\t匹配理由")
        names = {p.name[:2]: p.stem for p in SKILLS.glob("[0-9][0-9]_*.md")}
        for key, row in gold.items():
            binding = ", ".join(names[c] for c in row["skills"]) or "无"
            status = exclusion(row) or ("两条件" if row["skills"] else "只给材料")
            print(f"{key}\t{binding}\t{status}\t{row['mapping_reason']}")
    elif args.action == "answer":
        answer(args.out, args.profile, questions, gold, rules)
    else:
        judge = Judge(settings()["judge"], read_env("JUDGE_API_KEY"), instructions=RUBRIC)
        score(args.out, questions, gold, rules, judge)
