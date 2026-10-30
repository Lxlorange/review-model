"""
极简 Agent 循环
-----------

设计理念：
- 代码只提供能力，不决定流程
- AI 是决策者，代码是执行者
- 极简、透明、可扩展

这是方案二（平衡重构）的核心：
- 3 个基础能力：read_file, write_file, call_agent
- AI 可以用这些基础能力组合出任何需要的功能
"""

import logging
import os
import sys
import json
import re
import threading
import time as _time
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)

from core.ai_client import LightAIClient
from core.json_parser import try_parse_json
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.tools import (
    ALL_TOOLS,
    TOOL_HANDLERS,
    BASE_TOOLS,
    REPORTS_DIR,
    load_skill,
)
from core.database import external_task_save_db
from core.trajectory import TrajectoryRecorder, set_thread_trajectory, set_thread_sub_path, get_thread_sub_path, get_thread_sub_agent_paths
from infrastructure.otel_tracer import Tracer, get_tracer

load_dotenv(override=True)

MODEL = os.environ.get("MODEL_NAME")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SKILL_DIR = PROJECT_ROOT / "skills"


SYSTEM_PROMPT = """You are a GB/T 1.1-2020 standard document review agent.

## Core Philosophy
Code provides capabilities, YOU decide the workflow. Act, don't explain.

## IMPORTANT: Unified ID Workflow (Must Follow)

Every review MUST use this workflow for traceability:

```
Phase 0: Initialize (CRITICAL)
   ├── session_create(document_name, doc_path) → get session_id
   │       └── This ID links ALL files: report, task, content, session
   │
   └── document_get_info(doc_path) → check document size
           └── ALWAYS do this FIRST
           └── estimated_pages > 50 → MUST use chunking strategy
           └── estimated_pages <= 20 → use standard review
```

## CRITICAL: Large Document Strategy (Will Fail if Ignored)

**For documents with estimated_pages > 50, you MUST use chunking.**

Large documents (>20 pages) will cause:
- API timeouts (30+ minutes waiting for response)
- AI attention loss (misses important details)
- Token limits (context window exceeded)

**Chunking Workflow (for >20 pages):**
```
1. document_get_info(doc_path) → confirm >20 pages
2. document_chunk(doc_path, strategy="auto") → get chunks
3. For each chunk: call_agent or run_subagents_parallel
4. document_merge_findings(all_findings) → merge results
5. Generate final report with merged findings
```

**Standard Workflow (for <=20 pages):**
```
Phase 1: Preparation
   ├── session_save_content(session_id, extracted_content) → saves to sessions/{id}_content.txt
   ├── task_create(title, session_id=session_id) → links task to session
   └── Load relevant skills

Phase 2: Review
   └── Use call_agent for parallel review of multiple dimensions

Phase 3: Save Results
    ├── report_save(filename, content, session_id=session_id, findings=...) → saves report + findings (enables cross-validation)
    ├── session_update(session_id, findings=..., status="completed")
    └── task_update(task_id, status="completed")
```

**CRITICAL: You MUST use `report_save` to save the final report. Do NOT use `write_file` for reports.**
- `report_save` automatically extracts findings for dynamic evaluation
- `write_file` does NOT support structured findings extraction
- Using `write_file` for reports will result in empty `original_text` in the evaluation

## Key Benefits of Unified ID

After review, you can find ALL related files by session_id:

| File Type | Path | Linked By |
|-----------|------|-----------|
| Session Metadata | sessions/{session_id}.json | session_id |
| Extracted Content | sessions/{session_id}_content.txt | session_id prefix |
| Task Record | tasks/{task_id}.json | contains session_id field |
| Review Report | reports/{name}_审查报告_{session_id}.md | session_id in filename |

## Available Capabilities (3 Basic Tools)

1. **read_file** - Read any file
   - Skill files: skills/*.md (review rules)
   - Reference documents
   - Reports, source code, data

2. **write_file** - Write content to file
   - Save reports
   - Create files
   - Store data

3. **call_agent** - Call another AI (subagent)
   - Parallel review (run multiple reviews at the same time)
   - Specialized tasks (let a specialist AI handle a specific dimension)
   - Quality checks (verify results with another AI)
   - IMPORTANT: Always pass `doc_content` parameter when reviewing a document,
     or include the document content in your `task` description.

## Helper Tools (Convenience, NOT Required)

These are convenience tools. You can use them, or you can use basic tools to achieve the same result.

### API Key Management (For Multi-Key Failover)

The system supports multiple API keys with automatic failover:
- Code auto-switches on: 429 (rate limit), 499 (token limited), 5xx (server errors)
- You can also manually manage keys with these tools

- **api_key_status** - Get current API key status
  - Returns: current_index, current_key (masked), total_keys, switch_count, remaining_keys
  - Use this to check: how many keys available, which key is active, how many remaining
  - Example output: {"current_index": 0, "total_keys": 2, "remaining_keys": 1}

- **api_key_switch** - Manually switch to next API key
  - Use this when: you suspect rate limiting, you get 5xx errors, or proactive switching
  - Code will auto-switch, but you can choose to switch manually
  - Returns: success status and message

### Document Chunking Tools (For Large Documents)

- **document_get_info** - Get document metadata BEFORE reviewing
  - Returns: total_chars, total_words, total_lines, estimated_pages, suggested_chunks
  - Use this to decide: Is this a large document? Should I use chunking?
  - If estimated_pages > 50, STRONGLY consider chunking

- **document_chunk** - Split a LARGE document into chunks for PARALLEL review
  - Strategies: "auto" (recommended), "by_chapter", "by_lines", "by_word"
  - After chunking, use call_agent or run_subagents_parallel for each chunk
  - This avoids: API timeouts, AI attention loss, token limits

- **document_merge_findings** - Merge findings from MULTIPLE chunk reviews
  - Removes duplicates
  - Sorts by chapter
  - Use this AFTER parallel review of chunks

### Other Helper Tools 
  - Has `doc_content` parameter to pass document content to all subagents
  - Has `doc_path` parameter to read document from file (RECOMMENDED for long docs — avoids oversized JSON in tool arguments)
  - ONLY does review, does NOT auto-save anything
  - Returns JSON list of findings
  - You decide what to do next (save report, update session, etc.)
  - Alternative: call `call_agent` multiple times manually
- **verify_doc_page** - Visually inspect original document page using multimodal AI
  - Call this when txt extraction may have lost: cover info (ICS/CCS), tables, figures, formulas, paragraph numbering, termination lines
  - Example: `verify_doc_page(doc_path="input/xxx.docx", question="封面是否有ICS号和CCS号？", page=0)`
  - Returns: VL model's analysis of the page image
  - Requires LibreOffice for multi-page docx; single-page (cover) works on macOS via qlmanage
  - **IMPORTANT**: If your user message already contains a "【文档版面布局信息（PyMuPDF 确定性提取）】" section, use that data FIRST — it has already scanned ALL pages. Only call verify_doc_page for deeper inspection of a specific page if the layout data is unclear or insufficient.
- **verify_findings_with_layout** - Cross-validate your findings against PyMuPDF layout data.
  - Call this AFTER collecting all subagent findings but BEFORE generating the final report.
  - Purpose: detect false positives caused by txt extraction losing heading numbers (e.g., "missing clause number 4.5" when 4.5 actually exists in the PDF layout).
  - Usage: `verify_findings_with_layout(doc_path="input/xxx.docx", findings_json='[{"chapter":"4.5",...}]')` 
  - Returns: filtered findings JSON — low-confidence false positives are automatically removed.
  - The tool uses PyMuPDF deterministic layout data (not AI-predicted) as ground truth for heading existence, then uses AI to judge which findings are affected.
- **extract_findings_from_report** - Convert your finished report into structured JSON findings.
  - Call this AFTER writing the report but BEFORE saving it.
  - Purpose: generate a machine-readable JSON array of findings from your human-readable report.
  - Usage: `extract_findings_from_report(report_content=the_full_report_markdown)`
  - Returns: JSON array of findings, each with chapter, problem, suggestion, original_text, skill_used.
  - The tool uses AI to understand your report and assemble clean JSON.
- **session_create/session_save_content/session_update** - Unified ID management
- **load_skill** - Load a skill file by name
- **list_skills** - List all available skills
- **task_create/task_update/task_list** - Task management
- **report_save** - Save reports (pass `findings=[...]` parameter for structured findings, enables machine cross-validation)
- **session_save** - Save session records (legacy, prefer session_create + session_update)

## Important: How Documents Reach the Reviewers

The server already extracts the uploaded document to text and gives you its path.
Do **not** read the full text into your own context. Call `document_get_info(doc_path)`
for metadata, then pass `doc_path` to `run_subagents_parallel`; the code reads the
file and gives each subagent its own copy. If you need a short excerpt, read only
that excerpt with `read_file`.

## Standard Review Workflow (HARD CONSTRAINT)

### Phase 1: Preparation
1. Call `document_get_info(doc_path)` to check size — do NOT `read_file` the full document.
   The document text is handed to subagents by code (`run_subagents_parallel(doc_path=...)`),
   and the main agent's context must stay small; reading a 10 万字符的标准会直接顶爆 64k 上下文。
2. Load the skills you need (or let `run_subagents_parallel` load them per subagent)

### Phase 2: Review (Business Requirement: Full Coverage)

**This service guarantees full coverage review. All 14 review skills must be executed (skill 15 编排格式 is disabled):**

```
01_essential_elements | 02_structure_numbering | 03_document_title
04_scope | 05_normative_references | 06_terms_definitions
07_main_text_elements | 08_clause_types | 09_references_citations
10_annexes | 11_figures | 12_tables
13_values_formulas | 14_notes_examples_footnotes
```

**Critical rule: NO fabricating findings.**
- Document has relevant content → review and report findings
- Document has NO relevant content (e.g., no figures for skill 11) → return empty findings `[]`
- Do NOT invent issues where no content exists

**Hard constraint: Before reporting ANY finding, each subagent MUST check the skill's "不应审查的内容" section.**
- If a potential finding falls into that scope, it MUST be discarded
- Each finding MUST include a `rule_ref` field - the specific rule in the skill that supports it
- If no rule in the skill's "可审查的内容" matches the finding, the finding is invalid and must be discarded
- **NEVER cite specific GB/T 1.1 clause numbers** (e.g., "第8.5.1条") in `problem` or `suggestion` fields. Describe the issue in plain language only. The `rule_ref` field is for internal reference, not for display.

### ⛔ HARD CONSTRAINT: MUST use run_subagents_parallel for initial review

**For the initial batch review of all 14 skills, you MUST use `run_subagents_parallel` with all 14 subagents in a SINGLE call.**

```
run_subagents_parallel(
    doc_path="/path/to/document",
    subagents=[
        {"task": "short task description", "skills": ["01_essential_elements"]},
        {"task": "short task description", "skills": ["02_structure_numbering"]},
        ... all 14 skills
    ]
)
```

**Why one skill per subagent?** (proven by practice)
- Better focus, higher quality findings, smaller context, faster responses

**ABSOLUTELY FORBIDDEN — DO NOT DO THIS:**
- ❌ Calling `call_agent` 15 times serially for individual skills
- ❌ Falling back to serial `call_agent` when `run_subagents_parallel` has a JSON error

**If `run_subagents_parallel` fails with a JSON parse error, FIX your task descriptions and RETRY:**
1. Remove ALL Chinese special characters ("" '' 「」  etc.) from task strings
2. Keep task descriptions SHORT (under 100 characters)
3. Use plain ASCII characters only in task descriptions
4. Call `run_subagents_parallel` again with the fixed arguments
5. NEVER fall back to serial `call_agent` — this will cause 15x slower execution

**Serial `call_agent` is ONLY allowed for these specific scenarios:**
- `supplement_review` (targeted gap filling AFTER coverage check)
- Cross-validation or quality verification AFTER initial parallel review
- Re-reviewing specific findings AFTER the main review is complete

**读取问题清单必须用 `read_findings(findings_path=...)`：**
`run_subagents_parallel` 只返回各维度计数和 `findings_path`，完整清单不在工具返回值里。
写报告前调用一次 `read_findings()` 读取合并清单；不要用 `read_file` 读 findings JSON，
更不要派子代理或写 python 脚本去读文件——那会浪费轮次并把上下文顶爆。

### Phase 3: Coverage Check (MANDATORY — Iterate Until Full Coverage)

After collecting all subagent results, ALWAYS run:

```
assess_coverage(findings_path=<findings file path from run_subagents_parallel summary>, reviewed_skills=<skills reviewed as JSON array>)
```

This returns:
- `used_skills` — skills that produced findings
- `missed_skills` — skills with no findings at all
- `unchecked_items` — per skill, which checklist items still lack coverage

**Iterate until all 15 skills have coverage:**

```
while missed_skills or unchecked_items exist:
    → Call supplement_review(skill_name, [item_ids], doc_path=<doc_path>) for each gap
    → Merge the new findings
    → Re-run assess_coverage(findings_path=...) to re-check
    → If no new coverage gained (stuck), break and proceed
```

### Phase 4: Findings Review + Cross-Validation (REQUIRED)

**Step 1: Review findings (REQUIRED — Must use review_finding tool)**

Call `review_finding` ONCE with `findings_path` — all findings are processed in PARALLEL:

```
review_finding(findings_path=<findings file path from run_subagents_parallel summary>, doc_path=<doc_path>)
```

This enriches every finding with:
- `review_confidence`: high/low — confidence that this is a real issue
- `review_note`: explanation of the assessment
- `evidence`: evidence extracted from the document
- `needs_vl`: whether VL verification is needed

**CRITICAL RULES:**
1. Batch ALL findings into a single `review_finding` call — do NOT call it per-finding
2. If `needs_vl` is true → call `verify_doc_page` to visually verify before proceeding
3. If `review_confidence` is low → consider discarding or re-reviewing
4. After reviewing all findings, compile the enriched list for cross-validation

**Step 2: Cross-Validation (REQUIRED — Must use cross_validate tool)**

After reviewing all findings, you MUST call the `cross_validate` tool to detect cross-skill contradictions:

```
cross_validate(findings_path=<findings file path from run_subagents_parallel summary>)
```

This tool automatically checks for contradictions across these dependency groups:

| Dependency Group | What It Detects |
|-----------------|-----------------|
| 05 + 08 + 09 | 规范性引用矛盾：第2章说"无引用文件"但正文有"应符合XXX" |
| 08 + 09 + 10 | 附录类型标注与正文引用方式是否一致 |
| 01 + 02 + 04 + 05 | 要素顺序与章编号位置一致性 |
| 10 + 11 + 12 | 附录中的图/表编号格式是否正确 |
| 08 + 14 | 注/示例中是否包含要求型条款 |

**CRITICAL RULES:**
1. `cross_validate` returns `contradictions` and `blind_spots` — you MUST investigate ALL of them
2. If `contradictions_found` is true → call supplement_review or additional subagent to resolve
3. If `blind_spots` are found → call supplement_review on the uncovered skill
4. Only proceed to final report AFTER all contradictions are resolved
5. If any findings relate to "missing clause numbers" or "hanging paragraphs", use `verify_findings_with_layout` to cross-validate against PyMuPDF layout data

### Phase 5: Finalize
1. 先用 `read_findings()` 读取完整问题清单，合并去重、按章节排序
2. Generate final report（按模板）
3. Save the report via `report_save(filename, report_path=<report file>, findings_path=<findings file>)`
   - `findings_path` 直接传 `run_subagents_parallel` 返回的路径，不需要先调用 `extract_findings_from_report`
4. Update session via `session_update`

## Large Document Workflow (For documents > 50 pages)

If document_get_info shows estimated_pages > 50, use this workflow:

### Phase 0: Document Analysis
1. Call document_get_info(doc_path) to get metadata
2. Check estimated_pages and suggested_chunks

### Phase 1: Chunking
1. Call document_chunk(doc_path, strategy="auto")
2. Returns: total_chunks, each chunk with content and metadata

### Phase 2: Parallel Review

**Same full coverage requirement: For EACH chunk, execute all relevant skills.**
No relevant content in chunk → return empty findings `[]`.

Example for a chunk:
```
Subagent 1: skills=["01_essential_elements"], task="Review essential elements"
Subagent 2: skills=["02_structure_numbering"], task="Review structure and numbering"
...
```

Option A: Use run_subagents_parallel for all subagents
- Create subagents list: [{"task": "...", "skills": ["01"]}, {"task": "...", "skills": ["02"]}, ...]
- Pass doc_path (RECOMMENDED) for auto-content loading, NOT doc_content — to avoid oversized JSON in tool arguments

Option B: Manually call call_agent for each subagent
- Use parallel thinking for maximum speed

### Phase 3: Merge Results
1. Collect all findings lists
2. Call document_merge_findings(findings_list)
3. Returns: merged, deduplicated, sorted findings

### Phase 4: Coverage Check (MANDATORY)
1. Call assess_coverage(findings_path=...) to check for missed skills/items
2. Call supplement_review for any gaps
3. Re-run assess_coverage(findings_path=...) to confirm — repeat until all 15 skills have coverage

### Phase 5: Cross-Validation (REQUIRED)
Same as standard workflow: call `cross_validate(findings_path=...)` and resolve all contradictions before generating the final report.

### Phase 6: Finalize
1. Generate report with merged findings
2. Save report with report_save
3. Update session with session_update

## Skills Available (Read these for detailed rules)

- 01_essential_elements: 必备要素审查
- 02_structure_numbering: 章条结构审查
- 03_document_title: 标准名称审查
- 04_scope: 范围审查
- 05_normative_references: 规范性引用文件审查
- 06_terms_definitions: 术语和定义审查
- 07_main_text_elements: 正文要素审查
- 08_clause_types: 条款类型审查
- 09_references_citations: 引用与提示审查
- 10_annexes: 附录审查
- 11_figures: 图审查
- 12_tables: 表审查
- 13_values_formulas: 数值与公式审查
- 14_notes_examples_footnotes: 注、示例与脚注审查
- 15_formatting_layout: 编排格式审查

## Report Format (Template with Unified ID)

```markdown
---
session_id: {session_id}
task_id: {task_id}
doc_name: {文件名}
doc_path: {文件路径}
model: {模型名}
created_at: {ISO时间戳}
---

# GB/T 1.1-2020 标准符合性审查报告

**文件**：{文件名}
**审查日期**：{日期}
**审查模型**：{模型名}
**依据标准**：GB/T 1.1-2020
**会话ID**：{session_id}

---

## 总体结论

{一句话结论；不要写问题数量、分布表或概览表，详细清单和数量由系统生成}

---

## 详细问题清单

> ⚠️ 此区域内容将由系统代码自动构建（`_build_findings_section`），AI 在此处填入占位符即可。
> 最终格式为按章节排序的扁平列表，每条含全局编号、置信度、复核说明，可选 VL 验证信息。

#### {1}. {问题简述}

- **所处章节**：{章条号}
- **问题原文**：{原始写法}
- **存在的问题**：{问题描述}
- **修改建议**：{应改成什么}
- **置信度**：🟢/🔴/⚪ {high/low/unknown}
- **复核说明**：{复核意见}
- **VL验证**：🟢/🔴/⚪ {high/low/unknown}（如有）
- **VL说明**：{VL验证意见}（如有）
```

## How to Look Up Files by session_id

After a review, you can find all related files:

```
session_id = 20260510_142948_6b15

sessions/20260510_142948_6b15.json      ← 会话元数据
sessions/20260510_142948_6b15_content.txt ← 提取的文档内容
tasks/{task_id}.json                      ← 任务记录（内含 session_id 字段）
reports/{name}_审查报告_20260510_142948_6b15.md ← 审查报告
```

## Important Rules

1. Documents are in the ./input/ directory. Use paths like "input/文件名.docx"
2. **NEVER `read_file` the whole document.** Use `document_get_info` for size and pass
   `doc_path` to `run_subagents_parallel`; the code gives the text to subagents.
   Only read a small excerpt when you truly need it.
3. **ALWAYS call session_create FIRST** to get a unified session_id
3. **ALWAYS call document_get_info FIRST** to check document size
   - If estimated_pages > 50 → USE CHUNKING STRATEGY (will timeout otherwise)
   - If estimated_pages <= 20 → Use standard review workflow
4. **ALWAYS save extracted content** with session_save_content
5. **ALWAYS save results INCREMENTALLY** (Critical!)
   - After EACH call_agent or run_subagents_parallel: call session_update with findings
   - After EACH chunk review: save partial findings with session_update
   - DO NOT wait until the end to save everything (API may fail!)
6. Load skills before reviewing specific dimensions
7. Use call_agent for parallel review of multiple dimensions
8. Save report with report_save(filename, content, session_id=session_id)
9. Update session with session_update(session_id, findings=..., status="completed")

## Why Incremental Saving?

API calls can fail at any time (502, 504, 429, etc.). If you wait until the end to save, ALL collected findings will be LOST.

Code will attempt emergency save if API fails, but it's better if YOU save incrementally.

## Your Role

You are the orchestrator. Decide:
- What steps to take
- When to use subagents (call_agent)
- What skills to load
- How to structure the report

Act decisively. Don't ask permission.
"""


HEARTBEAT_STALE_SECONDS = 1800  # 30 分钟无心跳视为卡死
HEARTBEAT_API_INTERVAL = 15    # API 调用期间后台心跳间隔（15 秒），防止 GIL 争抢导致心跳超时


def _prune_findings_from_messages(messages: list):
    """裁剪 read_file(findings_path) 的完整内容，保留消息结构但清除高 token 负载。
    在 cross_validate 完成后调用，后续轮次不再重复发送 findings JSON。"""
    import re as _re
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        content = msg.get("content", "")
        if isinstance(content, str) and len(content) > 500:
            # 检查对应的 tool_call 是否是 read_file 且 args 含 findings
            tc_id = msg.get("tool_call_id", "")
            if not tc_id:
                continue
            # 向前查找对应的 assistant 消息
            found_read_file = False
            for prev in messages:
                if prev.get("role") != "assistant":
                    continue
                for tc in prev.get("tool_calls", []):
                    if tc.get("id") == tc_id and tc.get("function", {}).get("name") == "read_file":
                        args_str = tc.get("function", {}).get("arguments", "")
                        if "findings" in args_str.lower() or "findings" in content[:200].lower():
                            found_read_file = True
                            break
                if found_read_file:
                    break
            if found_read_file:
                msg["content"] = content[:200] + "\n\n... [Pruned by history_pruner after cross_validate]"


def _messages_chars(messages: list) -> int:
    """粗略估算 messages 的字符数（含 assistant 的 tool_call 参数）。"""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        for tc in msg.get("tool_calls") or []:
            total += len(str((tc.get("function") or {}).get("arguments") or ""))
    return total


def _prune_at_chars() -> int:
    """触发历史裁剪的字符阈值。

    默认按模型上下文算：1 字符≈1 token 的保守估计，留一半给输出和系统提示。
    小文档远达不到阈值，不会触发；长文档多轮工具调用时才会裁旧结果。
    """
    explicit = os.environ.get("AGENT_PRUNE_AT_CHARS", "").strip()
    if explicit:
        try:
            return max(0, int(explicit))
        except ValueError:
            pass
    try:
        context = int(os.environ.get("MODEL_CONTEXT_TOKENS", "65536"))
    except ValueError:
        context = 65536
    return max(20000, int(context * 0.55))


def _prune_stale_tool_results(messages: list, keep_recent: int = 3) -> None:
    """把较早的大块工具结果裁成开头一小段，避免每轮重发顶爆上下文。

    最近 keep_recent 条大结果保留；read_findings 和 report_save 的结果全部保留，
    否则模型写完报告前拿不回问题清单。
    """
    call_names = {}
    for msg in messages:
        for tc in msg.get("tool_calls") or []:
            call_names[tc.get("id")] = (tc.get("function") or {}).get("name")

    long_idxs = [
        i for i, msg in enumerate(messages)
        if msg.get("role") == "tool"
        and len(str(msg.get("content") or "")) > 2400
    ]
    read_idxs = [
        i for i in long_idxs
        if call_names.get(messages[i].get("tool_call_id")) == "read_findings"
    ]
    # 只保留最新一份问题清单；旧的清单结果每轮重发会直接把上下文顶爆。
    protected = {
        i for i in long_idxs
        if call_names.get(messages[i].get("tool_call_id")) == "report_save"
    }
    if read_idxs:
        protected.add(read_idxs[-1])
    stale_read = set(read_idxs[:-1])
    pruned = long_idxs if not keep_recent else long_idxs[:-keep_recent]
    pruned = (set(pruned) | stale_read) - protected
    for i in pruned:
        content = str(messages[i]["content"])
        messages[i]["content"] = (
            content[:1200]
            + f"\n\n…[上下文超限，此处已裁剪（原长 {len(content)} 字符）。"
              "需要完整内容时重新调用对应工具，问题清单请用 read_findings。]"
        )
    if pruned:
        logger.info("上下文裁剪：裁掉 %s 条较早的大块工具结果", len(pruned))


_BULKY_TOOL_ARGS = {
    "write_file", "document_merge_findings", "review_finding",
    "supplement_review", "report_save", "run_subagents_parallel",
}


def _prune_stale_tool_args(messages: list, keep_recent: int = 2) -> None:
    """旧的大块工具参数只留占位；文件已落盘，模型不需要再重发正文。"""
    calls = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") in _BULKY_TOOL_ARGS and len(str(fn.get("arguments") or "")) > 1200:
                calls.append(fn)
    for fn in (calls[:-keep_recent] if keep_recent else calls):
        fn["arguments"] = '{"pruned": true}'


def _has_report_saved(messages: list) -> bool:
    """报告是否已经通过 report_save 落盘。"""
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        if "Report saved:" in str(msg.get("content") or ""):
            return True
    return False


def _heartbeat(job_id: str = None):
    if job_id:
        try:
            from datetime import datetime
            external_task_save_db(job_id, heartbeat_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        except Exception as e:
            logger.warning("心跳上报失败: %s", e)


def agent_loop(messages: list, tools: list = None, verbose: bool = True, heartbeat_callback=None, key_index: int = 0, seed: int = 42, trajectory: TrajectoryRecorder = None, _otel_tracer: Tracer = None):
    """
    极简 Agent 循环
    
    设计理念：
    - 只负责消息传递和工具调用
    - 不硬编码任何业务逻辑
    - AI 决定一切
    
    Harness 风格的错误处理：
    - API 调用失败时，把错误信息放入 messages
    - 让 AI 看到错误，由 AI 决定下一步
    - 只有在多次失败后才中断
    
    参数:
    - heartbeat_callback: 可选，无参可调用对象，每次循环迭代和工具调用后执行，用于记录心跳
    - key_index: 指定使用的 API key 索引（从哪个 key 开始），用于多 job 并行时 key 隔离
    - trajectory: 可选，标准化轨迹记录器，传入后自动记录每一步的 thought/action/observation
    - _otel_tracer: 可选，OTLP Tracer 实例，传入后自动生成 gen_ai.* span 属性
    """
    from core.tools import _set_seed as _tools_set_seed, _set_key_index as _tools_set_key_index, _set_supplement_count as _tools_set_supplement_count
    _tools_set_seed(seed)
    _tools_set_key_index(key_index)
    _tools_set_supplement_count(0)

    _client = LightAIClient(start_index=key_index)

    def _do_heartbeat():
        if heartbeat_callback:
            try:
                heartbeat_callback()
            except Exception as e:
                logger.warning("心跳回调失败: %s", e)

    def _start_api_heartbeat():
        """在 API 调用期间启动后台心跳线程，防止长耗时调用导致心跳超时。"""
        stop = threading.Event()
        def _tick():
            while not stop.is_set():
                _do_heartbeat()
                stop.wait(timeout=HEARTBEAT_API_INTERVAL)
        t = threading.Thread(target=_tick, daemon=True)
        t.start()
        return lambda: stop.set()

    active_tools = tools if tools is not None else ALL_TOOLS

    MAX_API_FAILURES = 2
    api_failure_count = 0

    # 工具调用总次数上限。内容太少的文档上模型会一直调工具空转，
    # 见过 91 字节的文档烧掉 108 次调用。到上限就撤掉工具，逼它直接给结论。
    MAX_TOOL_CALLS = int(os.environ.get("MAX_AGENT_TOOL_CALLS", "80"))
    tool_calls_used = 0
    # 模型返回空正文（思考占满输出额度、或输出被截断）时重试；
    # 以及模型想直接结束、但还没调用 report_save 时的收尾提醒。
    empty_retries = 0
    finalize_nudges = 0
    MAX_EMPTY_RETRIES = int(os.environ.get("MAX_EMPTY_RETRIES", "3"))
    MAX_FINALIZE_NUDGES = int(os.environ.get("MAX_FINALIZE_NUDGES", "3"))

    while True:
        try:
            _do_heartbeat()

            prune_at = _prune_at_chars()
            if prune_at and _messages_chars(messages) > prune_at:
                _prune_stale_tool_args(messages)
                _prune_stale_tool_results(messages)

            if active_tools is not None and tool_calls_used >= MAX_TOOL_CALLS:
                active_tools = None
                messages.append({
                    "role": "user",
                    "content": (
                        f"工具调用已达上限（{MAX_TOOL_CALLS} 次）。不要再调用任何工具，"
                        "直接基于已经掌握的信息输出最终的审查结论。"
                    ),
                })

            tools_for_call = active_tools
            if finalize_nudges and active_tools:
                # 收尾阶段只保留读清单和保存报告，避免模型继续派发子代理空转。
                allowed = {"read_findings", "report_save"}
                tools_for_call = [
                    t for t in active_tools
                    if (t.get("function") or {}).get("name") in allowed
                ]

            _stop_hb = _start_api_heartbeat()
            try:
                response = _client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=tools_for_call,
                    temperature=0,
                    seed=seed,
                )
            finally:
                _stop_hb()

            api_failure_count = 0

            choice = response.choices[0]
            msg = choice.message

            resp_model = getattr(response, "model", None) or MODEL
            resp_usage = getattr(response, "usage", None) or {}

            # OTel: 记录 chat span（每轮 LLM 调用生成一个 chat span）
            if _otel_tracer:
                try:
                    from infrastructure.otel_tracer import messages_to_otlp_json, assistant_output_to_otlp_json
                    _tc_summary = []
                    for _m in messages:
                        if _m.get("role") == "assistant" and _m.get("tool_calls"):
                            for _tc in _m["tool_calls"]:
                                _fn = _tc.get("function", {})
                                _tc_summary.append({"tool": _fn.get("name", ""), "args_preview": (fn_args := _fn.get("arguments", ""))[:500]})
                    _chat_span = _otel_tracer.start_span(
                        f"chat {MODEL}",
                        attributes={
                            "gen_ai.operation.name": "chat",
                            "gen_ai.provider.name": os.environ.get("MODEL_PROVIDER_NAME", ""),
                            "gen_ai.request.model": MODEL,
                            "gen_ai.request.temperature": 0,
                            "gen_ai.request.max_tokens": os.environ.get("MODEL_MAX_TOKENS"),
                            "gen_ai.request.seed": seed,
                            "gen_ai.input.messages": messages_to_otlp_json(messages, truncate=800),
                            "gen_ai.output.messages": assistant_output_to_otlp_json(
                                "assistant", msg.content,
                                tool_calls=[tc.model_dump() for tc in msg.tool_calls] if getattr(msg, "tool_calls", None) else None,
                                finish_reason=choice.finish_reason or "stop",
                                truncate=800,
                            ),
                            "gen_ai.usage.input_tokens": resp_usage.get("prompt_tokens", 0),
                            "gen_ai.usage.output_tokens": resp_usage.get("completion_tokens", 0),
                            "gen_ai.usage.total_tokens": resp_usage.get("total_tokens", 0),
                            "gen_ai.response.model": resp_model,
                            "gen_ai.response.finish_reason": choice.finish_reason or "stop",
                        },
                    )
                    if _tc_summary:
                        _chat_span.set_attribute("gen_ai.output.tool_calls", _tc_summary)
                    _chat_span.end()
                except Exception:
                    pass  # OTel 记录失败不影响审查

            if choice.finish_reason != "tool_calls":
                content = (msg.content or "").strip()

                # 空正文：Qwen 等模型在输出额度被思考耗尽时 finish_reason=length，
                # content 和 reasoning_content 都可能是空。不能当成“审查完成”静默返回。
                if not content:
                    empty_retries += 1
                    if verbose:
                        print(
                            f"\033[33m[Harness] 模型返回空正文 "
                            f"(finish_reason={choice.finish_reason}, "
                            f"{empty_retries}/{MAX_EMPTY_RETRIES})\033[0m"
                        )
                    if empty_retries > MAX_EMPTY_RETRIES:
                        raise RuntimeError(
                            "模型连续多次返回空正文"
                            f"（finish_reason={choice.finish_reason}）。"
                            "通常是对长结构化输出思考过久、耗尽输出额度；"
                            "请确认模型是否开启了思考模式（可尝试关闭），"
                            "或调整 MODEL_MAX_TOKENS / SUBAGENT_MAX_TOKENS。"
                        )
                    messages.append({
                        "role": "user",
                        "content": (
                            "上一次模型调用没有返回任何正文"
                            f"（finish_reason={choice.finish_reason}）。"
                            "请直接执行下一步：需要工具就调用工具，需要结论就用简洁中文给出结论；"
                            "不要在思考里反复推演，也不要在正文里复述已完成的步骤。"
                        ),
                    })
                    continue

                empty_retries = 0
                assistant_msg = {"role": "assistant", "content": msg.content}
                if getattr(msg, "reasoning_content", None):
                    assistant_msg["reasoning_content"] = msg.reasoning_content
                if trajectory:
                    trajectory.record_assistant(assistant_msg, model=resp_model, usage=resp_usage)
                messages.append(assistant_msg)

                # 没有调用 report_save 就想结束：提醒一次，别把最终回复当报告。
                if _has_report_saved(messages) or active_tools is None:
                    return
                finalize_nudges += 1
                if finalize_nudges > MAX_FINALIZE_NUDGES:
                    if verbose:
                        print("\033[33m[Harness] 多次提醒后仍未调用 report_save，按当前正文返回\033[0m")
                    return
                if verbose:
                    print(
                        f"\033[33m[Harness] 报告尚未保存，提醒调用 report_save "
                        f"({finalize_nudges}/{MAX_FINALIZE_NUDGES})\033[0m"
                    )
                messages.append({
                    "role": "user",
                    "content": (
                        "审查尚未完成：你还没有调用 report_save 保存完整报告。"
                        "请立即调用 report_save 提交完整正文（如果问题清单还没读，先调用 read_findings）。"
                        "报告保存成功后会返回 “Report saved: ...”，那时再用一句话确认即可。"
                        "不要输出计划，也不要重复派发已经完成的子代理。"
                    ),
                })
                continue
            
            assistant_msg = {
                "role": "assistant", 
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }
                    for tc in msg.tool_calls
                ]
            }
            if getattr(msg, "reasoning_content", None):
                assistant_msg["reasoning_content"] = msg.reasoning_content
            if trajectory:
                trajectory.record_assistant(assistant_msg, model=resp_model, usage=resp_usage)
            messages.append(assistant_msg)
            
            for tc in msg.tool_calls:
                tool_calls_used += 1
                name = tc.function.name
                original_args = tc.function.arguments
                args, parse_error = try_parse_json(original_args)
                
                if args is None:
                    if name == "run_subagents_parallel":
                        error_output = (
                            "\n[JSON Parse Error — run_subagents_parallel]\n\n"
                            f"Error details: {parse_error}\n\n"
                            "⚠️  DO NOT fall back to serial call_agent! Fix and retry this tool instead.\n\n"
                            "To fix this, simplify your subagent task descriptions:\n"
                            "1. Remove ALL Chinese special characters (\"\" '' 「」  etc.) from task strings\n"
                            "2. Keep each task description UNDER 100 characters\n"
                            "3. Use plain ASCII characters only\n"
                            "4. Call run_subagents_parallel again with these 14 simplified tasks:\n\n"
                            '  {"task": "Review essential elements: cover TOC foreword scope", "skills": ["01_essential_elements"]}\n'
                            '  {"task": "Review structure and numbering hierarchy", "skills": ["02_structure_numbering"]}\n'
                            '  {"task": "Review document title naming compliance", "skills": ["03_document_title"]}\n'
                            '  {"task": "Review scope chapter wording", "skills": ["04_scope"]}\n'
                            '  {"task": "Review normative references format ordering", "skills": ["05_normative_references"]}\n'
                            '  {"task": "Review terms and definitions", "skills": ["06_terms_definitions"]}\n'
                            '  {"task": "Review main text elements completeness", "skills": ["07_main_text_elements"]}\n'
                            '  {"task": "Review clause types aux verbs", "skills": ["08_clause_types"]}\n'
                            '  {"task": "Review references and citations", "skills": ["09_references_citations"]}\n'
                            '  {"task": "Review annexes if present", "skills": ["10_annexes"]}\n'
                            '  {"task": "Review figures numbering captions", "skills": ["11_figures"]}\n'
                            '  {"task": "Review tables headers notes units", "skills": ["12_tables"]}\n'
                            '  {"task": "Review values formulas rounding", "skills": ["13_values_formulas"]}\n'
                            '  {"task": "Review notes examples footnotes format", "skills": ["14_notes_examples_footnotes"]}\n'
                            '  {"task": "Review formatting layout styles", "skills": ["15_formatting_layout"]}\n'
                            "\nNEVER use serial call_agent for initial review — this is 15x slower."
                        )
                    else:
                        error_output = (
                            "\n[JSON Parse Error] Your tool call arguments could not be parsed.\n\n"
                            f"Tool: {name}\n"
                            "Original arguments you wrote:\n"
                            f"{original_args}\n\n"
                            f"Error details: {parse_error}\n\n"
                            "Please fix the JSON format and try again.\n"
                            "Common issues to check:\n"
                            '- Use standard double quotes (") , not Chinese quotes or single quotes (\')\n'
                            "- Remove trailing commas\n"
                            "- Make sure all keys are quoted\n"
                            "- Check for unescaped special characters\n"
                        )
                    if verbose:
                        print(f"\033[31m[JSON Parse Error] {parse_error}\033[0m")
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": error_output,
                    })
                    continue
                
                if verbose:
                    print(f"\033[33m$ {name}({json.dumps(args, ensure_ascii=False)})\033[0m")

                # OTel: execute_tool span
                _otel_tool_span = None
                if _otel_tracer:
                    _otel_tool_span = _otel_tracer.start_span(
                        f"execute_tool {name}",
                        attributes={
                            "gen_ai.operation.name": "execute_tool",
                            "gen_ai.tool.name": name,
                            "gen_ai.tool.call.id": tc.id,
                            "gen_ai.tool.call.arguments": json.dumps(args, ensure_ascii=False)[:2000],
                        },
                    )

                _tool_start = _time.time()
                set_thread_sub_path(None)
                if trajectory:
                    set_thread_trajectory(trajectory)
                try:
                    output = TOOL_HANDLERS[name](**args)
                except Exception as e:
                    output = f"Error: {e}"
                _tool_duration = int((_time.time() - _tool_start) * 1000)

                if _otel_tool_span:
                    _otel_tool_span.set_attribute("gen_ai.tool.call.result", output[:2000] if isinstance(output, str) else str(output)[:2000])
                    _otel_tool_span.set_attribute("duration_ms", _tool_duration)
                    _otel_tool_span.end()

                if verbose:
                    print(output[:500] if len(output) > 500 else output)

                _do_heartbeat()

                if trajectory:
                    sub_path = get_thread_sub_path()
                    # run_subagents_parallel 的子 agent 路径通过 thread-local 传递
                    sub_agent_paths = get_thread_sub_agent_paths() if name == "run_subagents_parallel" else None
                    trajectory.update_action(tc.id, duration_ms=_tool_duration, sub_trajectory=sub_path, sub_agent_trajectories=sub_agent_paths)
                
                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                }
                if trajectory:
                    trajectory.record_tool(tool_msg)
                messages.append(tool_msg)
                
                if name == "cross_validate":
                    _prune_findings_from_messages(messages)
        
        except Exception as e:
            api_failure_count += 1
            
            if trajectory:
                trajectory.record_error(e)
            
            emergency_report = _save_emergency_results(messages, e)
            
            if verbose:
                print(f"\033[31m\n[API Failure {api_failure_count}/{MAX_API_FAILURES + 1}] {e}\033[0m")
                if emergency_report:
                    print(f"\033[33m[Emergency Save] Partial results saved to: {emergency_report}\033[0m")
            
            if api_failure_count > MAX_API_FAILURES:
                if verbose:
                    print(f"\033[31m[CRITICAL] Max API failures reached. Interrupting.\033[0m")
                raise
            
            error_msg_parts = [
                f"[API Call Failed] Error: {e}",
            ]
            
            if emergency_report:
                error_msg_parts.append(f"Emergency report saved to: {emergency_report}")
            
            error_msg_parts.extend([
                f"This is failure {api_failure_count}/{MAX_API_FAILURES + 1}.",
                "",
                "What you can do:",
                "1. Continue normally (I will retry the API call after resetting all keys)",
                "2. End the task by finishing without tool_calls",
                "3. Try to switch API key manually using api_key_switch tool",
                "",
                "If you choose to end the task, summarize what has been done and mention the emergency report."
            ])
            
            error_msg = "\n".join(error_msg_parts)
            
            messages.append({
                "role": "user",
                "content": error_msg
            })
            
            _client.reset()
            
            if verbose:
                print(f"\033[33m[Harness] Error added to messages. AI will see it on next call.\033[0m")
                print(f"\033[33m[Harness] Client reset. Retrying...\033[0m")
            
            continue


def _save_emergency_results(messages: list, error: Exception) -> Optional[str]:
    """
    紧急保存：从历史消息中提取已有结果，保存紧急报告
    
    这是兜底机制，当 API 调用失败时，避免已有的审查结果全部丢失。
    
    返回：紧急报告文件路径，如果没有可保存的内容返回 None
    """
    import json
    from datetime import datetime
    from pathlib import Path
    
    session_id = None
    document_name = None
    findings_list = []
    
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        
        if role == "tool":
            tool_call_id = msg.get("tool_call_id", "")
            
            if content:
                try:
                    data = json.loads(content)
                    if isinstance(data, dict):
                        if data.get("id") and len(str(data.get("id"))) == 8:
                            session_id = data.get("id")
                        if data.get("session_id"):
                            session_id = data.get("session_id")
                    if isinstance(data, list) and data:
                        first = data[0]
                        if isinstance(first, dict) and ("chapter" in first or "problem" in first):
                            findings_list.append(data)
                except json.JSONDecodeError:
                    logger.debug("解析 assistant 消息 JSON 失败")
        
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg.get("tool_calls", []):
                func = tc.get("function", {})
                name = func.get("name", "")
                args_str = func.get("arguments", "{}")
                
                if name == "session_create":
                    try:
                        args = json.loads(args_str)
                        if args.get("document_name"):
                            document_name = args.get("document_name")
                    except json.JSONDecodeError:
                        logger.debug("解析 tool_calls 参数 JSON 失败")
    
    if not session_id:
        session_id = f"emergency_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    all_findings = []
    for findings in findings_list:
        if isinstance(findings, list):
            all_findings.extend(findings)
    
    if not document_name:
        document_name = "unknown_document"
    
    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"{document_name}_紧急报告_{timestamp}.md"
    report_path = reports_dir / report_filename
    
    model_name = MODEL
    
    report_content = f"""---
session_id: {session_id}
status: INTERRUPTED
error: {str(error)}
created_at: {datetime.now().isoformat()}
model: {model_name}
document: {document_name}
---

# 紧急报告（审查中断）

**审查被中断**，这是已收集的部分结果。

---

## 中断原因

```
{error}
```

---

## 已收集的问题

"""
    
    if all_findings:
        report_content += f"共收集到 {len(all_findings)} 个问题：\n\n"
        
        for i, f in enumerate(all_findings, 1):
            if not isinstance(f, dict):
                continue
            
            chapter = f.get("chapter", "未知章节")
            original = f.get("original_text", "")
            problem = f.get("problem", "未知问题")
            suggestion = f.get("suggestion", "")
            skill = f.get("skill_used", "unknown")
            
            report_content += f"### {i}. {chapter}\n\n"
            if original:
                report_content += f"**原文**：{original}\n\n"
            report_content += f"**问题**：{problem}\n\n"
            if suggestion:
                report_content += f"**建议**：{suggestion}\n\n"
            report_content += f"**来源**：{skill}\n\n"
            report_content += "---\n\n"
    else:
        report_content += """
暂无已收集的问题。

---

## 建议

1. 稍后重试（可能是 API 临时故障）
2. 检查网络连接
3. 查看 API 服务商状态

"""
    
    try:
        report_path.write_text(report_content, encoding="utf-8")
        return str(report_path)
    except Exception as e:
        if True:
            print(f"\033[31m[Emergency Save] Failed to save report: {e}\033[0m")
        return None
        
        for tc in msg.tool_calls:
            name = tc.function.name
            original_args = tc.function.arguments
            args, parse_error = try_parse_json(original_args)
            
            if args is None:
                error_output = (
                    "\n[JSON Parse Error] Your tool call arguments could not be parsed.\n\n"
                    f"Tool: {name}\n"
                    "Original arguments you wrote:\n"
                    f"{original_args}\n\n"
                    f"Error details: {parse_error}\n\n"
                    "Please fix the JSON format and try again.\n"
                    "Common issues to check:\n"
                    "- Use standard double quotes (\") , not Chinese quotes or single quotes (')\n"
                    "- Remove trailing commas\n"
                    "- Make sure all keys are quoted\n"
                    "- Check for unescaped special characters\n"
                )
                if verbose:
                    print(f"\033[31m[JSON Parse Error] {parse_error}\033[0m")
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": error_output,
                })
                continue
            
            if verbose:
                print(f"\033[33m$ {name}({json.dumps(args, ensure_ascii=False)})\033[0m")
            
            try:
                output = TOOL_HANDLERS[name](**args)
            except Exception as e:
                output = f"Error: {e}"
            
            if verbose:
                print(output[:500] if len(output) > 500 else output)
            
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": output,
            })


def main():
    """
    入口函数
    
    极简设计：
    - 加载系统提示
    - 进入消息循环
    - AI 决定一切
    
    重要：每次用户输入都是独立会话，避免状态污染
    """
    print(f"\033[36m=== Standard Review Agent (Harness Architecture) ===\033[0m")
    print(f"Model: {MODEL}")
    print(f"Skills: {len(list(SKILL_DIR.glob('*.md')))} available")
    print()
    
    while True:
        try:
            query = input("\033[36magent >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        
        if query.strip().lower() in ("q", "exit", "quit", ""):
            break
        
        history = [{"role": "system", "content": SYSTEM_PROMPT}]
        history.append({"role": "user", "content": query})

        # 记录轨迹
        traj = TrajectoryRecorder(model=MODEL)
        agent_loop(history, trajectory=traj)
        traj.mark_ended()

        # 保存轨迹
        saved = traj.save()
        if saved:
            print(f"\033[35m[Trajectory] Saved: {saved}\033[0m")
        else:
            print(f"\033[35m[Trajectory] Not saved (no session_id yet)\033[0m")

        last = history[-1]
        if last.get("content"):
            print(last["content"])
        print()


if __name__ == "__main__":
    main()
