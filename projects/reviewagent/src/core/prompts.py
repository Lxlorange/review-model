"""分段审查的规则与证据提示。"""

from __future__ import annotations

import os


LAYOUT_RULES = (
    "版面旁证与待审正文分开提供，问题原文只从待审正文逐字引用。"
    "[图片]、[绘图对象]是解析器占位，不能从占位推断是否有图题、表题或认定违规。"
    "S 编号是该引文的 FODT 样式，父样式到子样式再到字符覆盖；-asian 对应东亚文字。"
    "列出的属性是转换后可读取的声明；相对值、字体替代和未列出的属性不能当作最终外观。"
    "R 编号给出与原文逐字对齐的 PDF 字体资源名、字号，反映 LibreOffice 本次渲染。"
    "P页号N区域号来自 PDF。框为左上原点的 PDF 点；与原文的对应关系来自文字及文序匹配。"
    "每个方向仅展示一个几何邻居，相交也只展示一个；没有列出其他区域不能证明它们不存在。"
    "文序前后项来自已定位的相邻 XML 段；可比较页码判断分页。邻接不证明语义归属。没有对应节点表示位置尚未核实。"
    "显示编号来自匹配行前缀。结合行文核对；未恢复编号不能证明原件漏编号。"
    "检查注、示例或脚注时，先查适用规则的前提和图表脚注豁免。"
    "单元格包含关系来自 XML；样式名和空间邻接都不足以单独确定脚注类型。"
    "缺少归属证据时不得假定是条文脚注或图表脚注，也不得据此报告违规。"
)


SYSTEM_RULES = (
    "逐段判断给定 Skill 的适用条件、豁免及违规事实。分配到本次调用仅表示需要审查。只输出 JSON："
    '{"checks":[...],"findings":[...]}\n'
    "只报告能在给定材料中直接核实的问题；无法确认时不报告。\n"
    "每条 finding 必须有：判断、所处位置、问题原文、存在的问题、修改建议、规则依据、错误类型、严重程度。错误类型填写具体缺陷类别，同类问题使用一致名称，不填 Skill 名。严重程度按规则效力填严重（必须遵守）、一般（推荐性要求）或建议（非强制优化）。\n"
    "问题原文必须逐字取自材料，不得改写。没有问题时 findings 为空数组。\n"
    "合规、豁免、证据不足和撤回的判断均不得写入 findings。"
    "每条 finding 的判断填违规，segment_id 填引文所在的待审单元编号。\n"
    "不要输出 Markdown 代码块。\n"
    "不审查标点、全半角及空格。Skill 明确涉及的样式和排版要求，应结合对应文字的属性与版面判断。"
    "区分强制要求、允许的写法和 Skill 明确排除的检查。自动编号可能未呈现在纯文本中，不能据此认定原件漏编号。\n"
    "你负责决定是否调用视觉核验。若规则结论依赖页面事实（如图表脚注归属、图内标号、公式上下标），"
    "且现有文字与结构旁证不足，必须以逐字引文或该单元结构旁证中的页面节点 ID 请求核验；文字足够时直接审查。"
    '需要核验的内容只放 JSON 顶层 need_vision 数组，每项为 {"segment_id":"单元编号","quote":"逐字锚点",'
    '"规则依据":"本次 Skill#编号","question":"需确认的具体视觉事实","page_context":"current|previous|next|both"}。引文重名时可加 before、after（紧邻的逐字原文）。也可使用 object_id 代替 quote，尤其是无题插图。不得单用解析占位符或纯标点定位。没有请求时省略或填 []。\n'
    "判断全篇缺项时参考索引，结合原文核实。索引含候选项，可能误识别、漏识别或截断。"
    "本段或索引未出现都不足以证明全篇缺失。"
    "全篇索引和目次只能帮助查找，不能据此对未出现在本批正文中的要素给出合规或违规。\n"
)


LAYOUT_SKILLS = frozenset({
    "11_figures", "12_tables", "13_values_formulas", "14_notes_examples_footnotes",
})


def checklist(text: str) -> str:
    mark = "## 检查要点"
    start = text.find(mark)
    if start < 0:
        return ""
    body = text[start:]
    stop = body.find("\n<!--")
    if stop >= 0:
        body = body[:stop]
    return body.strip()


def condense(text: str, limit: int = 1600) -> str:
    """旧版压缩：只留审查范围与检查项，其余章节丢弃。

    仅供对照实验用（SKILL_RULES=condensed），默认走全文。
    实测会丢掉「豁免/合法场景」章节，导致把合法写法报成违规。
    """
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


def load_skill_text(skill: str, get_skill) -> str:
    """按 SKILL_RULES 决定注入全文还是压缩版。"""
    raw = (get_skill(skill) or "").strip()
    if (os.environ.get("SKILL_RULES") or "full").strip().lower() == "condensed":
        return condense(raw)
    return raw


def build_prompt(batch, doc_index, skill_texts, focus_skill: str = "", doc=None, *, batch_skills=None) -> str:
    """构造审查 prompt。

    focus_skill 非空时只注入这一个 Skill 的全文规则（同 Skill 跨段批处理）。
    为空时退回旧行为：注入这批段涉及的所有 Skill。
    """
    if focus_skill:
        skills = [focus_skill]
    elif batch_skills is not None:
        skills = batch_skills
    else:
        skills = []
        for segment in batch:
            for skill in segment.skills:
                if skill not in skills:
                    skills.append(skill)
    parts = [SYSTEM_RULES, ""]
    if focus_skill:
        parts.append(f"本次只审查这一个 Skill：{focus_skill}。"
                     f"其余类别的规则不在本次范围内，即使发现问题也不要报。\n")
    for skill in skills:
        text = skill_texts.get(skill) or ""
        if text:
            parts.append(f"【Skill 全文】\n{text}\n")

    # 全篇结构先给，模型据此判断"某要素是否存在"
    summary = doc_index.summary()
    if summary:
        parts.append("【全篇结构候选索引（省略号表示截断）】")
        parts.append(summary + "\n")

    context = doc_index.context_for_ranges([(s.char_start, s.char_end) for s in batch])
    if context:
        parts.append(context + "\n")

    show_layout = not focus_skill or focus_skill in LAYOUT_SKILLS
    if doc is not None and doc.source == "docx" and show_layout:
        parts.append(LAYOUT_RULES)
        if doc.notes:
            parts.append("解析说明：" + "；".join(doc.notes))
    elif doc is not None and doc.notes:
        parts.append("解析说明：" + "；".join(doc.notes))
        if doc.source in ("markdown", "pdf"):
            parts.append("复杂 HTML 表格保留输入标记；标签和跨度属性是结构旁证，问题原文仅引用可见内容。")
    style_book = {}
    for segment in batch:
        if doc is not None and doc.source == "docx":
            section = doc.section_at(segment.char_start)
            head = f"【{segment.segment_id}】所属章节：{section or '未取得章节层级'}\n"
            if show_layout:
                layout = doc.layout_context(segment.char_start, segment.char_end, style_book)
                objects = sorted({kind for b in doc.blocks
                                  if b.char_start < segment.char_end and segment.char_start < b.char_end
                                  for kind in b.object_types})
                object_line = ("XML 对象类型：" + "、".join(objects) + "。名称仅标识结构。\n") if objects else ""
                parts.append(head + object_line + (layout or "此范围无已确认的局部版面旁证"))
            else:
                parts.append(head.rstrip())
        parts.append(f"【待审材料 {segment.segment_id}】\n{segment.text.strip()}\n")
    if style_book:
        parts.append("【本批引用的样式】\n" + "\n".join(
            f"{key} {value}" for key, value in list(style_book.items())[:5]))
    points = checklist(skill_texts.get(focus_skill) or "") if focus_skill else ""
    if points:
        parts.append("【对照刚读过的待审正文】\n"
                     "本批没有某要素正文时，不要对该要素下结论。\n"
                     "下面的情形若出现在本批正文中，必须写入 findings，不能只写 checks。\n"
                     + points + "\n")
    if focus_skill:
        parts.append(f"规则依据填 {focus_skill}#编号。")
    else:
        parts.append("规则依据填实际命中的 skill 与规则编号，例如 08_clause_types#1。")
    return "\n".join(parts)
