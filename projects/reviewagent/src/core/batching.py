"""按现有 Skill 分组和实际请求文本计算初审批次。"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

class PromptBudget:
    def __init__(self):
        self.context = int(os.environ["MODEL_CONTEXT_TOKENS"])
        self.output = int(os.environ.get("SEGMENT_MAX_TOKENS") or os.environ.get("MODEL_MAX_TOKENS") or 4096)
        reserve = max(self.output, int(os.environ.get("MODEL_OUTPUT_RESERVE", "0")))
        # 单条 user 消息的角色、分隔符、生成前缀等封装开销。
        self.limit = self.context - reserve - 64
        if self.output <= 0 or self.limit <= 0:
            raise ValueError(f"上下文窗口 {self.context} 无法容纳输出预留 {reserve} 和消息封装")
        self.tokenizer = None
        path = os.environ.get("REVIEW_TOKENIZER_FILE")
        if path:
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_file(path)
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()

    def count(self, prompt):
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(prompt, add_special_tokens=False).ids)
        # 无 tokenizer 时估算：中文约 1.5 token/字，ASCII 约 0.3 token/字节。
        # 直接数 UTF-8 字节会把中文高估数倍，批次切得过碎。
        wide = sum(1 for ch in prompt if "⺀" <= ch <= "鿿"
                   or "　" <= ch <= "〿" or "＀" <= ch <= "￯")
        ascii_bytes = len(prompt.encode("utf-8")) - wide * 3
        return int(wide * 1.5 + ascii_bytes * 0.3) + 1


@dataclass
class ReviewJob:
    skill: str
    batch: list
    prompt: str
    tokens: int


def divide_range(segment, doc):
    """超长单元沿原文切开；子范围沿用单元 ID，定位和报告仍落回原单元。"""
    start, end = segment.char_start, segment.char_end
    if end - start < 2:
        return []
    mid = (start + end) // 2
    radius = (end - start) // 4
    # 尽量保留表行或段落的完整性；极长单行按字符边界切分。
    breaks = [doc.text.rfind("\n", mid-radius, mid), doc.text.find("\n", mid, mid+radius)]
    cuts = [i + 1 for i in breaks if start < i + 1 < end and i >= 0]
    cut = min(cuts, key=lambda i: abs(i-mid)) if cuts else mid
    return [replace(segment, text=doc.text[a:b], char_start=a, char_end=b)
            for a, b in ((start, cut), (cut, end)) if doc.text[a:b].strip()]


def pack_group(group, make_job, budget, doc, max_segments, max_chars):
    def fit_one(job):
        seg = job.batch[0]
        over_chars = max_chars > 0 and len(seg.text) > max_chars
        if job.tokens <= budget.limit and not over_chars:
            yield job
            return
        empty = replace(seg, text="", char_end=seg.char_start)
        if not over_chars and make_job([empty]).tokens > budget.limit:
            yield job
            return
        parts = divide_range(seg, doc)
        if not parts:
            yield job  # 固定提示本身超限，调用端明确标为未完成。
            return
        children = [make_job([part]) for part in parts]
        # 只有缩短原文能实质减小提示词时才继续。固定规则本身超窗时避免反复切分。
        if not over_chars and all(child.tokens >= job.tokens for child in children):
            yield job
            return
        for child in children:
            yield from fit_one(child)

    current = None
    chars = 0
    for seg in group:
        if current:
            if ((not max_segments or len(current.batch) < max_segments)
                    and (not max_chars or chars + len(seg.text) <= max_chars)):
                trial = make_job(current.batch + [seg])
                if trial.tokens <= budget.limit:
                    current = trial
                    chars += len(seg.text)
                    continue
            yield current
        current = make_job([seg])
        chars = len(seg.text)
        if current.tokens > budget.limit or (max_chars > 0 and chars > max_chars):
            yield from fit_one(current)
            current = None
    if current:
        yield current


def review_jobs(segments, group_by, budget, doc, prompt_for):
    groups = {}
    for seg in segments:
        skills = tuple(seg.skills)
        if not skills:
            continue
        for key in ((skills,) if group_by == "segment" else skills):
            groups.setdefault(key, []).append(seg)
    max_segments = int(os.environ.get("SEGMENT_PER_CALL") or 0)
    max_chars = int(os.environ.get("SEGMENT_MAX_CHARS") or 0)
    if min(max_segments, max_chars) < 0:
        raise ValueError("合批段数和字数上限必须大于等于零")
    for key, group in sorted(groups.items()):
        focus = "" if group_by == "segment" else key
        def make_job(batch):
            prompt = prompt_for(batch, focus, key if not focus else None)
            return ReviewJob(focus, batch, prompt, budget.count(prompt))
        yield from pack_group(group, make_job, budget, doc, max_segments, max_chars)
