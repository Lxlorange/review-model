# -*- coding: utf-8 -*-
"""生成一份自包含的 HTML 结构报告。"""

from html import escape


def render(documents, jobs, summary, skill_names):
    cards = []
    for model_id, stats in summary["models"].items():
        ref_label = "（对照）" if stats.get("is_reference") else ""
        cards.append(
            "<section class='card'>"
            f"<h2>{escape(model_id)}{ref_label}</h2>"
            f"<p>Skill 调用覆盖 { _pct(stats['skill_coverage']) } · "
            f"并行审查 { _pct(stats['parallel_rate']) } · "
            f"覆盖检查 { _pct(stats['coverage_check_rate']) } · "
            f"补查 { _pct(stats['supplement_rate']) }</p>"
            f"<p>可解析 { _pct(stats['parse_rate']) } · "
            f"原文可回溯 { _pct(stats['grounding_rate']) } · "
            f"字段齐全 { _pct(stats['field_complete_rate']) }</p>"
            f"<p>复核 { _pct(stats['review_rate']) } · "
            f"看图 { _pct(stats['vision_rate']) } · "
            f"字符定位 { _pct(stats['location_rate']) }</p>"
            f"<p>章条号外泄 { _pct(stats['clause_number_leak_rate']) } · "
            f"无对应内容时的误报 { _pct(stats['absent_false_alarm_rate']) } · "
            f"思考泄漏 { _pct(stats['thinking_leak_rate']) }</p>"
            f"<p>时延中位 {stats['latency_p50_s']} 秒 · "
            f"发现 {stats['findings']} 条 · "
            f"视觉 token {stats.get('vl_tokens', 0)}</p>"
            + _jaccard_line(stats)
            + _gold_line(stats.get("gold"))
            + "</section>"
        )
    matrix = _matrix(summary, skill_names)
    details = _details(documents, jobs, skill_names)
    agreement = summary["agreement"]["mean_jaccard"]
    ref_note = ""
    if summary["agreement"].get("reference"):
        ref_note = f"，以 {escape(summary['agreement']['reference'])} 为对照"
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<meta charset="utf-8">
<title>基模审查对比</title>
<style>
body {{ font-family: "Source Han Sans SC", "Noto Sans SC", sans-serif; margin: 32px; color: #1c1917; background: #fafaf9; }}
h1 {{ font-size: 28px; margin-bottom: 4px; }}
.muted {{ color: #57534e; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
.card {{ background: white; border: 1px solid #e7e5e4; padding: 16px 18px; }}
table {{ border-collapse: collapse; width: 100%; background: white; margin: 16px 0 28px; }}
th, td {{ border: 1px solid #e7e5e4; padding: 6px 8px; font-size: 13px; vertical-align: top; }}
th {{ background: #f5f5f4; text-align: left; }}
.bar {{ height: 8px; background: #1d4ed8; }}
details {{ background: white; border: 1px solid #e7e5e4; margin: 8px 0; padding: 8px 12px; }}
</style>
<h1>基模审查对比</h1>
<p class="muted">每篇文档走生产审查代理：每个 Skill 默认跑两遍，再由代理做覆盖补查，结束后做复核、看图和字符定位。精确率和召回率相对已有生产报告计算。模型间引用重合 {_pct(agreement)}{ref_note}。</p>
<div class="grid">{''.join(cards)}</div>
<h2>Skill × 模型</h2>
{matrix}
<h2>分文档</h2>
{details}
</html>
"""


def _pct(value):
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def _gold_line(gold):
    if not gold:
        return "<p class='muted'>这批文档没有对应的生产报告，本卡不含精确率 / 召回率。</p>"
    return (
        f"<p>相对生产报告：精确率 {_pct(gold['precision'])}，"
        f"召回率 {_pct(gold['recall'])}（tp {gold['tp']} / fp {gold['fp']} / fn {gold['fn']}，"
        f"{gold.get('documents', 0)} 篇）</p>"
    )


def _jaccard_line(stats):
    jaccard = stats.get("jaccard_vs_reference")
    if jaccard is None:
        return ""
    return f"<p>相对对照模型原文 Jaccard：{_pct(jaccard)}</p>"


def _matrix(summary, skill_names):
    models = list(summary["models"])
    head = "".join(f"<th>{escape(model)}</th>" for model in models)
    rows = []
    for skill in skill_names:
        cells = []
        for model in models:
            stat = summary["models"][model]["by_skill"][skill]
            rate = (stat["grounded"] / stat["findings"]) if stat["findings"] else None
            width = 0 if rate is None else int(rate * 100)
            cells.append(
                "<td>"
                f"{stat['findings']} 条"
                f"<div class='bar' style='width:{width}px'></div>"
                "</td>"
            )
        rows.append(f"<tr><th>{escape(skill)}</th>{''.join(cells)}</tr>")
    return f"<table><tr><th>Skill</th>{head}</tr>{''.join(rows)}</table>"


def _details(documents, jobs, skill_names):
    titles = {doc.doc_id: doc.title for doc in documents}
    by_doc = {}
    for job in jobs:
        by_doc.setdefault(job["doc_id"], {})[job["model_id"]] = job
    blocks = []
    for doc_id, models in by_doc.items():
        parts = [f"<details><summary>{escape(titles.get(doc_id) or doc_id)}</summary>"]
        for model_id, job in models.items():
            parts.append(f"<h3>{escape(model_id)}</h3>")
            if job.get("error"):
                parts.append(f"<p>{escape(job['error'][:500])}</p>")
            if job.get("location_note"):
                parts.append(f"<p class='muted'>{escape(job['location_note'])}</p>")
            grouped = {name: [] for name in skill_names}
            for finding in job.get("findings") or []:
                if not isinstance(finding, dict):
                    continue
                names = [name for name in skill_names if name in str(finding.get("skill_used") or "")]
                if not names:
                    names = ["未标注"]
                    grouped.setdefault("未标注", [])
                for name in names:
                    grouped.setdefault(name, []).append(finding)
            requested = set(job.get("skills_requested") or [])
            parts.append("<table><tr><th>Skill</th><th>发现</th></tr>")
            for skill, findings in grouped.items():
                if skill != "未标注" and skill not in skill_names:
                    continue
                if not findings:
                    cell = "无问题" if skill in requested else "未调用"
                else:
                    lines = []
                    for finding in findings[:6]:
                        lines.append(
                            escape(str(finding.get("chapter") or ""))
                            + " "
                            + escape(str(finding.get("problem", ""))[:80])
                        )
                    cell = "<br>".join(lines)
                parts.append(f"<tr><th>{escape(skill)}</th><td>{cell}</td></tr>")
            parts.append("</table>")
        parts.append("</details>")
        blocks.append("".join(parts))
    return "\n".join(blocks)
