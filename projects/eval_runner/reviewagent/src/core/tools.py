"""
核心工具注册表
------------

设计理念：
- 提供最小的基础能力，让 AI 自己决定如何组合
- 不硬编码复杂工作流，只提供原子能力
- AI 是决策者，代码是执行者

基础工具（3 个原子能力）：
1. read_file: 读取文件
2. write_file: 写入文件
3. call_agent: 调用其他 AI

高级工具（可选，提供便利）：
- task_*: 任务管理
- report_*: 报告管理
- session_*: 会话管理
"""

import logging
import os
import re
import json
import uuid
import hashlib
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import defaultdict
from infrastructure.otel_tracer import get_tracer, Tracer


logger = logging.getLogger(__name__)

from core.json_parser import try_parse_json
from core.database import (
    task_create_db, task_update_db, task_list_db,
    session_create_db, session_update_db, session_get_db, session_list_db,
)
from core.document_chunk import (
    get_document_info,
    chunk_document,
    merge_findings,
    document_info_to_json,
    chunks_to_json,
)
from core.ai_client import (
    api_key_status,
    api_key_switch,
)
from core import skill_store
from core.reviewer import review_finding_single

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    logger.debug("python-dotenv 未安装，跳过 .env 配置加载")


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", "/var/data/reviewagent"))
TASKS_DIR = DATA_DIR / "tasks"
REPORTS_DIR = DATA_DIR / "reports"
SESSIONS_DIR = DATA_DIR / "sessions"
# 子代理原始结果与合并后的 findings。固定 UTF-8，放在 DATA_DIR 下，
# 不写系统临时目录：Windows 上 NamedTemporaryFile 默认 GBK，主代理用 UTF-8 读会失败。
FINDINGS_DIR = DATA_DIR / "findings"
# 模型用 write_file 写的报告草稿，默认落在 DATA_DIR/drafts，不污染代码目录。
DRAFTS_DIR = DATA_DIR / "drafts"

for d in [TASKS_DIR, REPORTS_DIR, SESSIONS_DIR, FINDINGS_DIR, DRAFTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 子代理单次输出上限。给小了会只输出思考、正文为空；给大了整轮事故的代价高。
SUBAGENT_MAX_TOKENS = int(os.environ.get("SUBAGENT_MAX_TOKENS", "16384"))
# 空正文重试时关闭思考的请求体；不支持的端点会忽略或报错，错误被吞掉。
try:
    _THINKING_OFF_BODY = json.loads(os.environ.get(
        "SUBAGENT_THINKING_OFF_BODY",
        '{"chat_template_kwargs": {"enable_thinking": false}}',
    ))
except json.JSONDecodeError:
    _THINKING_OFF_BODY = {}
# 单个子代理一次送审的原文上限（字符）。64k 上下文下，规则 + 原文 + 输出要一起算；
# 超过时按段落切块分别审查，避免 400 上下文超限（train 集最长约 15.5 万字符）。
SUBAGENT_DOC_CHARS = int(os.environ.get("SUBAGENT_DOC_CHARS", "32000"))
# 主代理读取子代理清单时的返回上限（字符）。64k 上下文、约 1.9 万字符系统提示下，
# 2 万字符的清单已占去 1/3；再多会挤掉最终报告的输出额度。超出时按 dimension 补读。
FINDINGS_READ_MAX_CHARS = int(os.environ.get("FINDINGS_READ_MAX_CHARS", "20000"))
# 本进程最近一次 run_subagents_parallel 的合并清单，供 read_findings 默认读取。
_LAST_FINDINGS_PATH = {"json": "", "dir": ""}



def read_file(path: str) -> str:
    """
    读取文件（基础能力 2/4）
    
    可以读取任何文本文件：
    - .md: skill 文件、参考文档、报告
    - .txt: 文本文件
    - .py: 源代码
    - .json: 配置、数据
    """
    p = Path(path)
    if not p.is_absolute():
        # 相对路径先看 drafts（write_file 默认目录），再看项目根（skills 等）。
        draft = DRAFTS_DIR / p
        p = draft if draft.exists() else (PROJECT_ROOT / p)

    if not p.exists():
        return f"Error: File not found: {path}"
    
    try:
        if p.suffix == ".pdf":
            try:
                import pdfplumber
                lines = []
                with pdfplumber.open(str(p)) as pdf:
                    for i, page in enumerate(pdf.pages[:50]):
                        text = page.extract_text() or ""
                        if text.strip():
                            lines.append(f"--- Page {i+1} ---")
                            lines.append(text)
                result = "\n".join(lines)
                return result[:100000] if result else "(empty pdf)"
            except ImportError:
                return "Error: pdfplumber not installed"
        
        for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
            try:
                content = p.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            return f"Error reading file: 无法识别编码 {path}"
        return content[:100000] if content else "(empty file)"
    except Exception as e:
        return f"Error reading file: {e}"


def write_file(path: str, content: str, overwrite: bool = True) -> str:
    """
    写入文件（基础能力 3/4）
    
    可以写入任何文件：
    - 报告
    - 配置
    - 数据
    - 等等
    
    参数：
    - path: 文件路径
    - content: 文件内容
    - overwrite: 是否覆盖已存在的文件（默认 True）
    """
    p = Path(path)
    if not p.is_absolute():
        # 草稿写到 DATA_DIR/drafts，避免把运行产物落到代码目录。
        p = DRAFTS_DIR / p

    if p.exists() and not overwrite:
        return f"Error: File already exists and overwrite is False: {path}"

    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"File written: {p}"
    except Exception as e:
        return f"Error writing file: {e}"


def _merge_ensemble_results(results: list) -> str:
    """合并多次 ensemble 调用的 findings，去重后返回 JSON 数组字符串。

    Args:
        results: 每次调用的原始返回字符串列表（每个应是 JSON 数组字符串）
    Returns:
        合并去重后的 JSON 数组字符串
    """
    import hashlib as _hl
    all_findings = []
    for r in results:
        if r.startswith("Error:"):
            continue
        parsed, _ = try_parse_json(r.strip())
        if isinstance(parsed, list):
            all_findings.extend(parsed)
    seen = set()
    deduped = []
    for f in all_findings:
        if not isinstance(f, dict):
            deduped.append(f)
            continue
        key = "|".join(str(f.get(k, "")) for k in ("chapter", "original_text", "problem", "skill_used"))
        h = _hl.md5(key.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            deduped.append(f)
    return json.dumps(deduped, ensure_ascii=False, indent=2)


_SUBAGENT_NO_ISSUE = "本维度未发现需要修订的问题"

# 单维子代理提示词：Markdown 问题清单，不用 JSON 模式。
# 实测 Qwen 在 response_format=json_object 下容易把输出额度全花在
# 思考上、正文为空；Markdown 逐条输出稳定得多，代码再解析成 findings。
_SUBAGENT_SYSTEM_TMPL = """# 角色

你是资深标准化文件审查专家，精通 GB/T 1.1-2020。本次审查只使用下方提供的 skill 规则，逐条核对被审文件。

# 通用审查原则

1. 只报告有明确规则依据、能在原文中找到证据的问题；禁止臆测，禁止输出主观优化意见。
2. 每条问题的「问题原文」必须与原文一字不差；必须能定位（章/节/条号或位置描述）。问题属“缺失必要内容”（应出现但全文未出现）时，「问题原文」写「原文缺失。」四个字，不得引用无关片段。
3. 宁可漏报，不可误报：不确定的问题不输出。
4. 严格遵守各 skill 的「审查范围限定」与「不应审查的内容」（豁免规则），不得越界审查。
5. 文档中可能出现 “--- Page N ---” 分页标记、目次引导点（……）、文本抽取噪声（丢空格等），不得据此报错。
6. 每条问题标注置信度：🟢 high（规则明确且证据确凿）、🟡 medium（规则适用但需人工确认）、🔴 low（疑似，可能与文本抽取有关）。
7. 同一类问题（同一规则条款在多处违反）合并为一条，在「所处章节」中列出全部位置（如「4.2.1、5.3、7.1」），不得按位置拆分成多条。
8. 不设置固定的问题数量：发现几条符合规则且证据充分的问题就输出几条，不要为了达到某个数量补充问题。
9. 不要在 problem / suggestion 中引用具体 GB/T 1.1 条款号，用平实语言描述问题；规则依据写 skill 名和该 skill 内的检查项。

# 本次审查的 skill 规则

{skills}

# 输出格式

只输出本维度发现的问题清单（Markdown），严格遵守以下格式，不要输出任何额外内容、不要用 ``` 包裹：

#### 1. （问题标题）

- **所处章节**：（章/节/条号或位置描述）
- **问题原文**：（原文片段，一字不差；缺失必要内容时写「原文缺失。」四个字）
- **存在的问题**：（说明问题并注明依据的 skill 与检查项）
- **修改建议**：（具体可执行的修改建议）
- **严重程度**：🔴 严重 / 🟡 一般 / 🟢 建议
- **置信度**：🟢 high / 🟡 medium / 🔴 low

若本维度未发现问题，只输出：{no_issue}
"""

_MD_FIELD_RE = re.compile(r"^\s*[-*]\s*\*\*(.+?)\*\*\s*[：:]\s*(.*)$")
_MD_TITLE_RE = re.compile(r"^####\s*(?:问题\s*)?\d+\s*[.、:：]?\s*(.*)$")

_MD_FIELD_MAP = {
    "所处章节": "chapter",
    "所在章节": "chapter",
    "章节": "chapter",
    "位置": "chapter",
    "问题原文": "original_text",
    "原文": "original_text",
    "存在的问题": "problem",
    "问题描述": "problem",
    "问题": "problem",
    "修改建议": "suggestion",
    "修改意见": "suggestion",
    "建议": "suggestion",
    "严重程度": "severity",
    "置信度": "confidence",
    "规则依据": "rule_ref",
    "审查规则": "rule_ref",
}


def _parse_markdown_findings(text: str) -> list:
    """把子代理的 Markdown 问题清单解析成 findings 列表。

    只认 ``#### N.`` 开头的块；每个块内 ``- **字段**：值`` 形式的行按中文标签映射。
    没有可解析块（例如模型只写了「本维度未发现...」）时返回 []。
    """
    text = (text or "").strip()
    if not text:
        return []
    blocks = re.split(r"(?m)^(?=####\s)", text)
    findings = []
    for block in blocks:
        block = block.strip()
        if not block.startswith("####"):
            continue
        lines = block.splitlines()
        title = ""
        m_title = _MD_TITLE_RE.match(lines[0].strip())
        if m_title:
            title = m_title.group(1).strip()
        item = {"title": title}
        for line in lines[1:]:
            m = _MD_FIELD_RE.match(line)
            if not m:
                continue
            key = _MD_FIELD_MAP.get(m.group(1).strip())
            if key:
                item[key] = m.group(2).strip()
        if not item.get("problem") and title:
            item["problem"] = title
        # 子代理已给出置信度时映射到复核字段，避免后处理失败后一律显示 unknown。
        conf_raw = (item.get("confidence") or "").lower()
        for level in ("high", "medium", "low"):
            if level in conf_raw:
                item["review_confidence"] = level
                break
        if item.get("problem") or item.get("original_text"):
            findings.append(item)
    return findings


def _parse_findings_result(text: str) -> list:
    """兼容两种子代理输出：JSON 数组（旧）与 Markdown 清单（新）。"""
    parsed, _ = try_parse_json((text or "").strip())
    if isinstance(parsed, list):
        return [f for f in parsed if isinstance(f, dict)]
    if isinstance(parsed, dict) and isinstance(parsed.get("findings"), list):
        return [f for f in parsed["findings"] if isinstance(f, dict)]
    return _parse_markdown_findings(text)


def _split_text_by_chars(text: str, cap: int) -> list:
    """按段落把原文切成不超过 cap 字符的块（保留原文，不重排）。

    优先在空行/换行处切；单段本身超长时硬切。中文文档没有空格分词，
    不能用按词切分的工具，否则会把段落粘成一行。
    """
    text = text or ""
    if cap <= 0 or len(text) <= cap:
        return [text]
    chunks = []
    current = []
    size = 0
    for line in text.splitlines(keepends=True):
        if size + len(line) > cap and current:
            chunks.append("".join(current))
            current, size = [], 0
        if len(line) > cap:
            # 单行超长：先冲刷已有内容，再按字符硬切
            if current:
                chunks.append("".join(current))
                current, size = [], 0
            for i in range(0, len(line), cap):
                chunks.append(line[i:i + cap])
            continue
        current.append(line)
        size += len(line)
    if current:
        chunks.append("".join(current))
    return chunks or [text]


def call_agent(
    task: str,
    skills: list = None,
    model: str = None,
    temperature: float = 0.1,
    doc_content: str = None,
    seed: int = None,
    runs: int = 1,
    _otel_tracer: 'Tracer' = None,
) -> str:
    """
    调用其他 AI（基础能力 4/4）
    
    这是 harness 哲学的核心：让 AI 调用 AI。
    
    用途：
    - 并行审查（多个 subagent 同时工作）
    - 专业任务（让专门的 AI 处理特定维度）
    - 质量检查（让另一个 AI 验证结果）
    
    参数：
    - task: 给 subagent 的任务描述
    - skills: 要加载的 skill 名称列表（如 ["02_structure_numbering"]）
    - model: 使用的模型（默认从环境变量读取）
    - temperature: 温度（默认 0）
    - doc_content: 待审查的文档内容（可选，如果提供会自动传递给 subagent）
    - seed: 随机种子（默认使用线程本地 seed）
    - runs: 运行次数，>1 时用不同 seed 多次调用后合并去重（默认 1）
    
    示例：
        call_agent(
            task="审查文档的章条结构",
            skills=["02_structure_numbering"],
            doc_content=extracted_text
        )
    """
    if not HTTPX_AVAILABLE:
        return "Error: httpx not installed"
    
    try:
        from core.ai_client import LightAIClient
        client = LightAIClient(start_index=_get_key_index())
    except Exception as e:
        return f"Error: Failed to create AI client - {e}"

    model_name = model or os.environ.get("MODEL_NAME")

    skill_parts = []
    if skills:
        for skill_name in skills:
            skill_content = _load_skill_content(skill_name)
            if not skill_content.startswith("Error"):
                skill_parts.append(f"## {skill_name}\n\n{skill_content}")
    skill_text = "\n\n---\n\n".join(skill_parts) or "（未指定 skill，按 GB/T 1.1-2020 通用要求审查）"

    messages = [
        {
            "role": "system",
            "content": _SUBAGENT_SYSTEM_TMPL.format(
                skills=skill_text,
                no_issue=_SUBAGENT_NO_ISSUE,
            ),
        }
    ]

    if doc_content:
        messages.append({
            "role": "user",
            "content": f"## 被审文件\n\n{doc_content}"
        })

    messages.append({"role": "user", "content": _enhance_task(task, skills)})

    # ── Subagent trajectory capture ──
    from core.trajectory import get_thread_trajectory, TrajectoryRecorder, set_thread_sub_path
    parent_traj = get_thread_trajectory()
    child_traj = None
    if parent_traj:
        child_traj = TrajectoryRecorder(
            session_id=parent_traj.session_id,
            model=model_name,
            auto_save=False,
        )
        task_summary = f"Task: {task[:200]} | Skills: {skills}" if skills else f"Task: {task[:200]}"
        child_traj.record_assistant({
            "content": f"调用 subagent 审查\n{task_summary}",
            "tool_calls": [{"id": "sub_req", "function": {"name": "subagent_api_call", "arguments": json.dumps({"model": model_name, "skills": skills})}}]
        }, model=model_name)
    
    try:
        runs_to_do = max(1, runs)

        all_raw_results = []
        response = None
        for run_i in range(runs_to_do):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature if runs_to_do == 1 else min(temperature + 0.1 * run_i, 0.3),
                    max_tokens=SUBAGENT_MAX_TOKENS,
                )

                # 思考耗尽输出额度时，关思考重试一次
                if response.choices:
                    first = response.choices[0]
                    if ((not (first.message.content or "").strip())
                            and first.finish_reason == "length"
                            and _THINKING_OFF_BODY):
                        try:
                            retry = client.chat.completions.create(
                                model=model_name,
                                messages=messages + [{
                                    "role": "user",
                                    "content": "上一次调用没有返回正文。不要思考，直接输出 Markdown 问题清单。",
                                }],
                                temperature=temperature,
                                max_tokens=SUBAGENT_MAX_TOKENS,
                                extra_body=_THINKING_OFF_BODY,
                            )
                            if retry.choices and (retry.choices[0].message.content or "").strip():
                                response = retry
                        except Exception as exc:
                            logger.warning("关思考重试失败 %s", exc)

                # OTel: 子 agent LLM span
                if _otel_tracer:
                    try:
                        from infrastructure.otel_tracer import messages_to_otlp_json, assistant_output_to_otlp_json
                        _sa_usage = getattr(response, "usage", None) or {}
                        _sa_out = ""
                        if response.choices:
                            _sa_out = response.choices[0].message.content or ""
                        _sa_span = _otel_tracer.start_span(
                            f"chat {model_name}",
                            attributes={
                                "gen_ai.operation.name": "chat",
                                "gen_ai.request.model": model_name,
                                "gen_ai.request.temperature": temperature,
                                "gen_ai.input.messages": messages_to_otlp_json(messages, truncate=800),
                                "gen_ai.output.messages": assistant_output_to_otlp_json("assistant", _sa_out, truncate=800),
                                "gen_ai.usage.input_tokens": _sa_usage.get("prompt_tokens", 0),
                                "gen_ai.usage.output_tokens": _sa_usage.get("completion_tokens", 0),
                                "gen_ai.usage.total_tokens": _sa_usage.get("total_tokens", 0),
                            },
                        )
                        _sa_span.end()
                    except Exception:
                        pass

                if response.choices:
                    choice = response.choices[0]
                    message = choice.message
                    raw = message.content or ""
                    if not raw.strip():
                        finish = getattr(choice, "finish_reason", "") or ""
                        reasoning = getattr(message, "reasoning_content", "") or ""
                        hint = "模型只返回了思考内容" if reasoning.strip() else "模型返回空正文"
                        all_raw_results.append(
                            f"Error: {hint}（finish_reason={finish or 'unknown'}，"
                            f"max_tokens={SUBAGENT_MAX_TOKENS}）"
                        )
                    else:
                        all_raw_results.append(raw)
                else:
                    all_raw_results.append("Error: 模型响应中没有 choices")
            except Exception as run_err:
                all_raw_results.append(f"Error: {run_err}")

        if runs_to_do > 1:
            if all(r.startswith("Error:") for r in all_raw_results):
                result = all_raw_results[0]
            else:
                parsed_runs = [
                    json.dumps(_parse_findings_result(r), ensure_ascii=False)
                    for r in all_raw_results
                    if not r.startswith("Error:")
                ]
                result = _merge_ensemble_results(parsed_runs)
        else:
            raw = all_raw_results[0] if all_raw_results else "Error: No response"
            if raw.startswith("Error:"):
                result = raw
            elif skills:
                # 子代理给 Markdown 清单，转成 findings JSON 交给主代理和落盘逻辑。
                result = json.dumps(_parse_findings_result(raw), ensure_ascii=False)
            else:
                result = raw
        
        if child_traj:
            resp_usage = {}
            resp_model = model_name
            if response:
                resp_usage = getattr(response, "usage", None) or {}
                resp_model = getattr(response, "model", None) or model_name
            child_traj.record_tool({"tool_call_id": "sub_req", "content": result[:3000]})
            child_traj.mark_ended()
            if child_traj.steps and child_traj.steps[0].get("type") == "thought":
                child_traj.steps[0]["usage"] = resp_usage
                child_traj.steps[0]["model"] = resp_model
            sub_dir = SESSIONS_DIR
            res_path = child_traj.resolve_save_path(str(sub_dir))
            sub_path = child_traj.save(filepath=res_path) if res_path else None
            if sub_path:
                set_thread_sub_path(sub_path)
            if parent_traj:
                child_total = child_traj.total_usage
                if child_total.get("total_tokens", 0) > 0:
                    parent_traj.record_sub_usage(child_total)
        
        return result
    except Exception as e:
        if child_traj:
            child_traj.record_error(e)
            child_traj.mark_ended()
            sub_path = child_traj.save()
            if sub_path:
                set_thread_sub_path(sub_path)
        return f"Error calling agent: {e}"


def document_get_info(doc_path: str) -> str:
    """
    Get document metadata information.
    
    Use this before reviewing to decide:
    - Is this a large document?
    - Should I use chunking?
    - How many chunks to split into?
    
    Returns: JSON with total_chars, total_words, total_lines, 
             estimated_pages, suggested_chunks, file_name
    """
    try:
        info = get_document_info(doc_path)
        return document_info_to_json(info)
    except Exception as e:
        return f"Error: {e}"


def document_chunk(
    doc_path: str,
    strategy: str = "auto",
    chunk_size: int = None,
    num_chunks: int = None,
) -> str:
    """
    Split a document into chunks for parallel review.
    
    This is useful for LARGE documents (50+ pages).
    After chunking, you can use call_agent or run_subagents_parallel
    to review each chunk in parallel.
    
    Strategies:
    - "auto": Automatically choose best strategy (recommended)
    - "by_chapter": Split by chapter/section boundaries
    - "by_lines": Split by line count
    - "by_word": Split by word count
    
    Parameters:
    - strategy: Chunking strategy
    - chunk_size: Size per chunk (optional)
    - num_chunks: Number of chunks (alternative to chunk_size)
    
    Returns: JSON with total_chunks and each chunk's content and metadata
    """
    try:
        chunks = chunk_document(
            doc_path=doc_path,
            strategy=strategy,
            chunk_size=chunk_size,
            num_chunks=num_chunks,
        )
        return chunks_to_json(chunks)
    except Exception as e:
        return f"Error: {e}"


def document_merge_findings(findings_list: list) -> str:
    """
    Merge findings from multiple chunk reviews into a single list.
    
    After reviewing chunks in parallel, use this to:
    1. Merge all findings
    2. Remove duplicates
    3. Sort by chapter
    
    Parameters:
    - findings_list: List of findings lists from each chunk review
                     Example: [[findings1], [findings2], ...]
    
    Returns: Merged findings list as JSON
    """
    try:
        merged = merge_findings(findings_list)
        return json.dumps(merged, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"Error: {e}"


def load_skill(name: str) -> str:
    """
    加载 skill 文件（简短确认，不含完整规则内容）
    
    skill 是规则层，告诉 AI 如何做审查。
    此函数仅返回确认信息，完整规则由 call_agent 自动传递给子 agent。
    这样做是为了避免主 agent 上下文中重复加载大量 skill 内容消耗 token。
    
    参数：
    - name: skill 名称或数字前缀（如 "01" 或 "01_essential_elements"）
    """
    available_skills = skill_store.list_skills()
    content = skill_store.get_skill(name)
    if content is not None:
        char_count = len(content)
        return f"✅ Skill '{name}' loaded ({char_count} chars). Full rules will be passed to sub-agents automatically."
    
    available = ", ".join(available_skills)
    return f"Error: Skill not found: {name}. Available: {available}"


def _load_skill_content(name: str) -> str:
    """内部函数：获取 skill 完整内容（供 call_agent 等内部使用）。"""
    content = skill_store.get_skill(name)
    if content is not None:
        return content
    available = ", ".join(skill_store.list_skills())
    return f"Error: Skill not found: {name}. Available: {available}"


def list_skills() -> str:
    """列出所有可用的 skill"""
    return "\n".join(skill_store.list_skills())


import threading

# ── Thread-local state for multi-run support ──
_local = threading.local()
_local.seed = 42
_local.key_index = 0
_local.supplement_count = 0

def _get_seed():
    return getattr(_local, 'seed', 42)

def _set_seed(seed):
    _local.seed = seed

def _get_supplement_count():
    return getattr(_local, 'supplement_count', 0)

def _set_supplement_count(n):
    _local.supplement_count = n

def _get_key_index():
    return getattr(_local, 'key_index', 0)

def _set_key_index(idx):
    _local.key_index = idx


def _record_sub_usage(usage: dict):
    """将工具内部 LLM 调用的 token 消耗累加到当前线程的父 trajectory。"""
    if not usage or usage.get("total_tokens", 0) == 0:
        return
    try:
        from core.trajectory import get_thread_trajectory
        traj = get_thread_trajectory()
        if traj:
            traj.record_sub_usage(usage)
    except Exception:
        pass

# 子代理并发上限。每种子代理要跑一两轮完整 agent 循环，不限并发会瞬间打爆 RPM。
# 撞限流的供应商可以调低，例如 SUBAGENT_CONCURRENCY=1。
SUBAGENT_CONCURRENCY = max(1, int(os.environ.get("SUBAGENT_CONCURRENCY", "2")))
_subagent_slots = threading.Semaphore(SUBAGENT_CONCURRENCY)

# 当前任务的文档路径。supplement_review 等工具用它读原文，避免模型把全文写进工具参数。
_local.doc_path = ""


def set_current_doc_path(path):
    """由审查入口写入；线程本地，避免同进程多任务互相覆盖。"""
    _local.doc_path = str(path) if path else ""


def get_current_doc_path():
    return getattr(_local, "doc_path", "") or os.environ.get("CURRENT_DOC_PATH", "")


def _read_document_text(path):
    """按后缀读待审文本，docx/doc/pdf/txt 都支持。"""
    p = Path(path)
    if p.suffix.lower() == ".docx":
        from infrastructure.docx_parser import read_docx
        return read_docx(str(p))
    if p.suffix.lower() == ".doc":
        from infrastructure.docx_parser import read_doc
        return read_doc(str(p))
    if p.suffix.lower() == ".pdf":
        try:
            import pdfplumber
            lines = []
            with pdfplumber.open(str(p)) as pdf:
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    if text.strip():
                        lines.append(text)
            return "\n".join(lines)
        except ImportError:
            from PyPDF2 import PdfReader
            with open(str(p), "rb") as f:
                return "\n".join(page.extract_text() or "" for page in PdfReader(f).pages)
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return p.read_text(encoding="gbk")
        except UnicodeDecodeError:
            return p.read_text(encoding="latin-1")


def run_subagents_parallel(subagents: list, doc_content: str = None, doc_path: str = None, ensemble: bool = False) -> str:
    """
    并行运行多个 subagent 进行审查。
    
    这是一个便利工具，只做并行审查，不自动保存任何东西。
    AI 完全控制后续流程（保存报告、更新会话等）。
    
    符合 harness 哲学：
    - 提供便利，但不强制
    - AI 可以选择使用这个工具，也可以选择手动多次调用 call_agent
    
    参数:
    - subagents: 列表，每个元素是 {"task": "描述", "skills": ["02", "03"], "model": "model_name"}
      - model: 可选，指定使用的模型（由环境变量 MODEL_NAME 配置）
    - doc_content: 文档内容（可选，对短内容可直接传；对长内容建议传 doc_path 避免 JSON 超长）
    - doc_path: 文档路径（推荐传此参数，工具自动读取文件内容，避免 AI 生成超长 JSON）
    - ensemble: 是否对不同 seed 运行两次以确保召回率（默认 True，提升召回）
    
    返回: 结构化摘要 JSON（固定长度），包含:
      - status: 状态
      - skills_reviewed: 所有被审查的 skill 列表
      - skills_with_findings: 有 findings 的 skill 列表
      - total_findings: findings 总数
      - findings_path: 完整 findings 的文件路径（用 read_file 读取）
      - summary_by_skill: 每个 skill 的 findings 数量
      - ensemble: 是否启用了 ensemble 模式
    完整 findings 已保存到 findings_path，需要使用 read_file(findings_path) 读取。
    """
    import json
    import sys
    
    if not subagents:
        return "Error: subagents list is empty"
    
    content_to_use = None
    
    # 优先从文件读取（推荐方式：避免 AI 生成带超长 doc_content 的 JSON）
    if doc_path:
        try:
            src_dir = Path(__file__).resolve().parent.parent
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            
            p = Path(doc_path)
            if p.suffix.lower() in (".docx",):
                from infrastructure.docx_parser import read_docx
                content_to_use = read_docx(str(p))
            elif p.suffix.lower() in (".doc",):
                from infrastructure.docx_parser import read_doc
                content_to_use = read_doc(str(p))
            elif p.suffix.lower() in (".txt",):
                try:
                    content_to_use = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    try:
                        content_to_use = p.read_text(encoding="gbk")
                    except UnicodeDecodeError:
                        content_to_use = p.read_text(encoding="latin-1")
            elif p.suffix.lower() in (".pdf",):
                try:
                    import pdfplumber
                    lines = []
                    with pdfplumber.open(str(p)) as pdf:
                        for page in pdf.pages:
                            text = page.extract_text() or ""
                            if text.strip():
                                lines.append(text)
                    content_to_use = "\n".join(lines)
                except ImportError:
                    try:
                        import PyPDF2
                        with open(str(p), "rb") as f:
                            reader = PyPDF2.PdfReader(f)
                            lines = [page.extract_text() or "" for page in reader.pages]
                        content_to_use = "\n".join(lines)
                    except ImportError:
                        return json.dumps({
                            "status": "error",
                            "error": "Cannot read PDF: install pdfplumber or PyPDF2. Use .docx path for best results."
                        })
                except Exception as e:
                    return json.dumps({
                        "status": "error",
                        "error": f"Failed to read PDF: {e}. Use .docx path for best results."
                    })
            if content_to_use:
                print(f"[run_subagents_parallel] Read doc from path ({len(content_to_use)} chars)")
        except Exception as e:
            print(f"[Warning] Failed to read doc from path: {e}")
    
    # 回退到 inline doc_content
    if content_to_use is None and doc_content:
        content_to_use = doc_content
        if len(doc_content) > 5000:
            print(f"[run_subagents_parallel] Using inline doc_content ({len(doc_content)} chars, consider using doc_path instead)")
    
    # 如果 inline content 超长且未提供 doc_path，自动保存为临时文件供后续读取
    if content_to_use is None and doc_content and len(doc_content) > 10000:
        try:
            import uuid as _uuid
            import tempfile as _tmp
            temp_path = Path(_tmp.mkdtemp()) / f"subagent_{_uuid.uuid4().hex}.txt"
            temp_path.write_text(doc_content, encoding="utf-8")
            doc_path = str(temp_path)
            # 重新读取（实际上 content_to_use 已经有了，存着备用）
            print(f"[run_subagents_parallel] Saved long inline doc to temp file: {temp_path}")
        except Exception as e:
            print(f"[Warning] Failed to save temp doc: {e}")
    
    results = [None] * len(subagents)
    errors = []
    _subagent_traj_paths = []
    
    # Capture thread-local state for worker threads
    _parent_key_index = _get_key_index()
    _parent_seed = _get_seed()
    _parent_doc_path = get_current_doc_path()
    _parent_trajectory = None
    _parent_otel_tracer = get_tracer()
    try:
        from core.trajectory import get_thread_trajectory
        _parent_trajectory = get_thread_trajectory()
    except ImportError:
        logger.debug("get_thread_trajectory 不可用")

    chunks = [content_to_use] if content_to_use else [""]
    if content_to_use:
        chunks = _split_text_by_chars(content_to_use, SUBAGENT_DOC_CHARS)
        if len(chunks) > 1:
            print(f"[run_subagents_parallel] 原文 {len(content_to_use)} 字符，"
                  f"按 {SUBAGENT_DOC_CHARS} 字符切成 {len(chunks)} 段分别审查", flush=True)

    def worker(idx: int, task: str, skills: list = None, model: str = None,
               use_ensemble: bool = False, chunks: list = None):
        try:
            _set_key_index(_parent_key_index)
            set_current_doc_path(_parent_doc_path)
            import hashlib as _hl
            seed_source = f"{task}|{'_'.join(skills) if skills else ''}"
            worker_seed = int(_hl.md5(seed_source.encode()).hexdigest(), 16) % (2**31)
            _set_seed(worker_seed)
            if _parent_trajectory:
                from core.trajectory import set_thread_trajectory
                set_thread_trajectory(_parent_trajectory)

            parts = []
            chunks = chunks or [""]
            total = len(chunks)
            for ci, chunk in enumerate(chunks):
                if chunk:
                    note = ""
                    if total > 1:
                        note = (
                            f"\n\n⚠️ 本次送审的是全文第 {ci + 1}/{total} 段（原文过长已按段落切分）。"
                            "只审查本段内容；不要因为本段缺少其他章节而报「缺失必要内容」。"
                        )
                    full_task = (
                        f"## 被审文件（第 {ci + 1}/{total} 段）\n\n{chunk}\n\n"
                        f"## 本次审查任务\n{task}{note}"
                    )
                else:
                    full_task = task
                with _subagent_slots:
                    parts.append(call_agent(
                        full_task, skills, model=model,
                        runs=(2 if use_ensemble else 1),
                        _otel_tracer=_parent_otel_tracer,
                    ))

            failed = [p for p in parts if str(p).startswith("Error:")]
            valid = [p for p in parts if not str(p).startswith("Error:")]
            if failed:
                errors.append(
                    f"subagent[{idx}] skills={skills}: {len(failed)}/{len(parts)} 段失败：{failed[0][:200]}"
                )
            if not valid:
                result = failed[0] if failed else "Error: 无响应"
            elif len(valid) == 1:
                result = valid[0]
            else:
                result = _merge_ensemble_results(valid)
            results[idx] = result
            # 收集子 agent trajectory 路径
            from core.trajectory import get_thread_sub_path
            sub_path = get_thread_sub_path()
            if sub_path:
                _subagent_traj_paths.append(sub_path)
        except Exception as e:
            results[idx] = f"Error: {e}"
            errors.append(f"subagent[{idx}] skills={skills}: {e}")

    threads = []
    for i, sa in enumerate(subagents):
        task = sa.get("task", "")
        skills = sa.get("skills")
        model = sa.get("model")

        t = threading.Thread(
            target=worker,
            args=(i, task, skills, model, ensemble, chunks),
            daemon=True,
        )
        threads.append(t)
        t.start()
    
    for t in threads:
        t.join()
    
    if errors:
        print(f"[run_subagents_parallel] {len(errors)} worker errors: {'; '.join(errors[:5])}")
    
    all_findings = []
    by_skill = {}

    for i, sa in enumerate(subagents):
        r = results[i]
        skill_name = "_".join(sa.get("skills", [])) or f"subagent_{i+1}"
        if r is None:
            print(f"[run_subagents_parallel] subagent[{i}] ({sa.get('skills', [])}) returned None")
            errors.append(f"{skill_name}: 无结果")
            continue
        if r.startswith("Error:"):
            print(f"[run_subagents_parallel] subagent[{i}] ({sa.get('skills', [])}) error: {r[:200]}")
            errors.append(f"{skill_name}: {r[:300]}")
            continue

        findings = _parse_findings_result(r)
        if not findings:
            print(f"[run_subagents_parallel] subagent[{i}] ({sa.get('skills', [])}) 未解析到问题")
        for f in findings:
            if not f.get("skill_used"):
                f["skill_used"] = skill_name
        by_skill[skill_name] = findings
        all_findings.extend(findings)

    # Dedup by content hash
    seen_hashes = set()
    import hashlib as _hashlib
    deduped = []
    for f in all_findings:
        if not isinstance(f, dict):
            deduped.append(f)
            continue
        key = "|".join(str(f.get(k, "")) for k in ("chapter", "original_text", "problem", "skill_used"))
        h = _hashlib.md5(key.encode()).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            deduped.append(f)

    # 落盘到 DATA_DIR/findings/<run>/，固定 UTF-8。
    # 旧实现用 NamedTemporaryFile 默认编码（中文 Windows 是 GBK），主代理用 UTF-8
    # 读取会报 "codec can't decode byte 0xb7"，进而卡在反复重试里。
    try:
        _run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        _findings_dir = FINDINGS_DIR / _run_id
        _findings_dir.mkdir(parents=True, exist_ok=True)
        _findings_path = _findings_dir / "_all.json"
        _findings_path.write_text(json.dumps(deduped, ensure_ascii=False, indent=2), encoding="utf-8")
        for _name, _items in by_skill.items():
            safe = re.sub(r"[^\w\-]+", "_", _name)[:80] or "skill"
            (_findings_dir / f"{safe}.json").write_text(
                json.dumps(_items, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        _LAST_FINDINGS_PATH["json"] = str(_findings_path)
        _LAST_FINDINGS_PATH["dir"] = str(_findings_dir)
    except Exception as _e:
        _findings_path = f"Error saving findings: {_e}"
        _findings_dir = None

    # Collect all reviewed skills from subagents
    _reviewed_skills = []
    for _sa in subagents:
        for _s in (_sa.get("skills") or []):
            if _s not in _reviewed_skills:
                _reviewed_skills.append(_s)

    # Count findings per skill
    from collections import Counter as _Counter
    _skill_counts = _Counter()
    for _f in deduped:
        _sk = _f.get("skill_used", "unknown") if isinstance(_f, dict) else "unknown"
        _skill_counts[_sk] += 1

    # ── Quality gate: verify zero-finding skills ──
    quality_warnings = []
    for _sa in subagents:
        _sk_name = "_".join(_sa.get("skills", []))
        _has_findings = False
        for _f in deduped:
            if isinstance(_f, dict) and _f.get("skill_used", "").startswith(_sk_name):
                _has_findings = True
                break
        if not _has_findings:
            _checklist = skill_store.parse_checklist(_sk_name)
            if _checklist and len(_checklist) > 0:
                quality_warnings.append({
                    "skill": _sk_name,
                    "finding_count": 0,
                    "checklist_size": len(_checklist),
                    "note": f"Skill '{_sk_name}' returned 0 findings but has {len(_checklist)} checklist items. May have missed issues — consider supplement_review.",
                })

    # Build summary_by_skill
    _summary_by_skill = {}
    for _sk in _reviewed_skills:
        _summary_by_skill[_sk] = {"findings": _skill_counts.get(_sk, 0), "reviewed": True}
    for _sk in _skill_counts:
        if _sk not in _summary_by_skill:
            _summary_by_skill[_sk] = {"findings": _skill_counts[_sk], "reviewed": False}

    _summary = {
        "status": "success" if not errors else "partial",
        "skills_reviewed": _reviewed_skills,
        "skills_with_findings": sorted(_sk for _sk, _cnt in _skill_counts.items() if _cnt > 0),
        "total_findings": len(deduped),
        "findings_path": str(_findings_path),
        "findings_dir": str(_findings_dir) if _findings_dir else "",
        "summary_by_skill": _summary_by_skill,
        "quality_warnings": quality_warnings if quality_warnings else None,
        "errors": errors or None,
        "ensemble": ensemble,
        "sub_agent_trajectories": _subagent_traj_paths,
        "next": (
            "完整问题清单已写入 findings_path，不在本条消息里。"
            "生成报告前调用 read_findings() 读取（可按 dimension 只读某个 skill）。"
            "不要用 read_file 或 python 读取 findings JSON。"
        ),
    }
    
    # 将子 agent 路径存入 thread-local，供 agent_loop 读取
    from core.trajectory import set_thread_sub_agent_paths
    set_thread_sub_agent_paths(_subagent_traj_paths)
    
    return json.dumps(_summary, ensure_ascii=False, indent=2)


def read_findings(path: str = "", dimension: str = "") -> str:
    """读取子代理问题清单（只允许读 DATA_DIR/findings 下的文件）。

    - 不传参数：读本次任务最近一次 run_subagents_parallel 的合并清单；
    - 传 dimension：按 skill 名/编号前缀读该维度单独的结果；
    - 传 path：读 run_subagents_parallel 返回的具体路径（文件或目录）。
    """
    raw = (path or "").strip().strip('"')
    base = None
    if raw:
        p = Path(raw)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        try:
            resolved = p.resolve()
            resolved.relative_to(FINDINGS_DIR.resolve())
            base = resolved
        except (ValueError, OSError):
            return f"Error: 只能读取 findings 目录下的文件：{raw}"
    else:
        last = _LAST_FINDINGS_PATH.get("json") or ""
        if not last:
            return "Error: 还没有可读的问题清单，请先调用 run_subagents_parallel"
        base = Path(last)

    if base.is_dir():
        if dimension:
            hits = sorted(base.glob(f"*{dimension}*.json"))
            if not hits:
                hits = sorted(base.glob(f"*{dimension.split('_')[0]}*.json"))
            if not hits:
                return f"Error: 未找到维度 {dimension} 的结果；目录：{base}"
            base = hits[0]
        else:
            base = base / "_all.json"

    if dimension and base.is_file():
        # 传入的是合并清单，但指定了维度：在目录里找单维度文件。
        hits = sorted(base.parent.glob(f"*{dimension}*.json"))
        if not hits:
            hits = sorted(base.parent.glob(f"*{dimension.split('_')[0]}*.json"))
        if hits:
            base = hits[0]

    if not base.is_file():
        return f"Error: findings 文件不存在：{base}"

    try:
        text = base.read_text(encoding="utf-8")
    except Exception as e:
        return f"Error: 读取 findings 失败：{e}"

    if len(text) > FINDINGS_READ_MAX_CHARS:
        cut = text.find("\n\n", FINDINGS_READ_MAX_CHARS)
        cut = cut if cut > 0 else FINDINGS_READ_MAX_CHARS
        text = text[:cut] + (
            "\n\n...[问题清单过长已截断。可按 dimension 读取单个 skill 的完整结果]"
        )
    return text


def task_create(title: str, deps: list = None, session_id: str = None) -> str:
    """
    创建持久化任务
    
    任务可以跨 session 保存，用于：
    - 追踪多个文档的审查进度
    - 任务间依赖管理
    - 历史记录
    
    参数:
    - session_id: 统一会话 ID（可选，用于关联）
    """
    tid = str(uuid.uuid4())[:8]
    task_create_db(
        task_id=tid, title=title, status="pending",
        deps=deps or [], session_id=session_id or "",
    )
    
    if session_id:
        try:
            session_update_db(session_id, task_id=tid, status="task_created")
        except Exception as e:
            logger.warning("关联 session %s 失败: %s", session_id, e)
    
    return f"Task created: {tid} - {title}"


def task_update(task_id: str, status: str, result: str = "", **kwargs) -> str:
    """更新任务状态"""
    ok = task_update_db(task_id, status=status, result=result, **kwargs)
    if not ok:
        return f"Error: Task {task_id} not found"
    return f"Task {task_id} → {status}"


def task_list(status: str = None) -> str:
    """列出所有任务"""
    tasks = task_list_db()
    if status:
        tasks = [t for t in tasks if t.get("status") == status]
    if not tasks:
        return "No tasks found"
    
    lines = [f"{'ID':<10} {'Status':<14} {'Title'}"]
    lines.append("-" * 60)
    for t in tasks:
        lines.append(f"{t['id']:<10} {t['status']:<14} {t['title'][:40]}")
    return "\n".join(lines)


def session_create(document_name: str = None, doc_path: str = None) -> str:
    """
    创建一个新的审查会话，生成统一的 session_id
    
    这是审查流程的第一步，所有后续文件（报告、任务、提取的文本）都使用这个 ID 关联。
    
    返回: session_id (格式: YYYYMMDD_HHMMSS_xxxx)
    """
    sid = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:4]
    
    session_create_db(
        session_id=sid,
        document=document_name or "",
        doc_path=doc_path or "",
        status="created",
        model=os.environ.get("MODEL_NAME"),
    )
    
    return sid


def session_save_content(session_id: str, content: str) -> str:
    """
    保存提取的文档内容到会话目录
    
    参数:
    - session_id: 从 session_create 获取的统一 ID
    - content: 从文档提取的文本内容
    """
    if not session_id:
        return "Error: session_id is required"
    
    content_path = SESSIONS_DIR / f"{session_id}_content.txt"
    content_path.write_text(content, encoding="utf-8")
    
    session_update_db(session_id, content_saved=True, content_file=f"{session_id}_content.txt")
    
    return f"Content saved: {content_path}"


def session_update(session_id: str, **kwargs) -> str:
    """
    更新会话元数据
    
    可以更新: task_id, report_name, status, findings 等
    """
    if not session_id:
        return "Error: session_id is required"
    
    ok = session_update_db(session_id, **kwargs)
    if not ok:
        return f"Error: Session not found: {session_id}"
    
    return f"Session updated: {session_id}"


def report_save(filename: str, content: str = "", session_id: str = None, findings: list = None, report_path: str = "", findings_path: str = "") -> str:
    """
    保存审查报告到 reports/ 目录
    
    参数:
    - filename: 报告文件名
    - content: 报告内容（report_path 未提供时使用）
    - session_id: 统一会话 ID（可选，用于关联和防覆盖）
    - findings: 结构化 findings 列表（可选，用于机器解析和交叉验证）
    - report_path: 报告 markdown 文件路径（RECOMMENDED，内容由 write_file 写入后传此路径，避免超长参数）
    - findings_path: findings JSON 文件路径（RECOMMENDED，来自 run_subagents_parallel summary，避免超长参数）
    """
    if report_path and not content:
        try:
            with open(report_path, encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            logger.warning("读取 report_path %s 失败: %s", report_path, e)
    if not findings and findings_path:
        findings = _load_findings_from_path(findings_path)
    if not (content or "").strip():
        return (
            "Error: report_save 需要报告正文。请传 content（完整 Markdown），"
            "或先用 write_file 写成文件再传 report_path；只传 findings_path 不会生成报告。"
        )
    if not filename.endswith(".md"):
        filename += ".md"
    
    # 仅接受 session_create 生成的真实会话 ID（%Y%m%d_%H%M%S_4hex）。
    # 防止模型幻觉的 session_id（如 20240515_123456_abc123）污染文件名/会话库，
    # 以及多个任务复用同一幻觉 ID 导致报告互相覆盖。
    _SESSION_ID_RE = re.compile(r"^\d{8}_\d{6}_[0-9a-f]{4}$")
    if not (session_id and _SESSION_ID_RE.match(session_id)):
        session_id = None
    if session_id:
        name_part = filename[:-3] if filename.endswith(".md") else filename
        if f"_审查报告_{session_id}" in name_part:
            filename = f"{name_part}.md"
        else:
            name_part = re.sub(r"_审查报告(_.*)?$", "", name_part)
            filename = f"{name_part}_审查报告_{session_id}.md"
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name_part = filename.replace(".md", "")
        filename = f"{name_part}_{ts}.md"
    
    path = REPORTS_DIR / filename
    path.write_text(content, encoding="utf-8")
    
    if session_id:
        if findings:
            session_update_db(session_id, findings=findings, report_name=filename, status="report_saved")
        else:
            session_update_db(session_id, report_name=filename, status="report_saved")
    
    return f"Report saved: {path}"


def session_save(
    document_name: str, 
    findings: list, 
    is_training: bool = False,
    session_id: str = None,
    document_content: str = None,
    **kwargs,
) -> str:
    """
    保存会话记录，用于学习和分析
    
    注意：推荐使用 session_create + session_update 模式来获得统一 ID 关联。
    此函数保留向后兼容。
    
    每次审查后保存，记录：
    - 发现的问题
    - 使用的模型
    - 时间戳
    - 等等
    """
    if session_id:
        sid = session_id
        existing = session_get_db(sid)
        if existing:
            session = existing
        else:
            session = {"session_id": sid, "findings": []}
    else:
        sid = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:4]
        session = {"session_id": sid, "findings": []}
    
    session.update({
        "document": document_name,
        "is_training": is_training,
        "created_at": session.get("created_at", datetime.now().isoformat()),
        "updated_at": datetime.now().isoformat(),
        "model": os.environ.get("MODEL_NAME"),
        "finding_count": len(findings),
        "findings": findings,
        "status": "completed",
    })
    
    for k, v in kwargs.items():
        session[k] = v
    
    session_create_db(**session)
    
    if document_content:
        content_path = SESSIONS_DIR / f"{sid}_content.txt"
        content_path.write_text(document_content, encoding="utf-8")
        session_update_db(sid, content_file=f"{sid}_content.txt")
    
    return sid


BASE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read any file. Use this for: skill files (.md), reference documents, reports (.md), source code (.py), data files (.json), PDFs, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file (relative to project root or absolute)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Use this for: saving reports, creating configuration files, storing data, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file"},
                    "content": {"type": "string", "description": "File content"},
                    "overwrite": {"type": "boolean", "description": "Whether to overwrite if file exists (default: true)"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_agent",
            "description": "Call another AI (subagent) with a specific task. Use this for: parallel review (run multiple reviews at the same time), specialized tasks (let a specialist AI handle a specific dimension), quality checks (verify results with another AI). IMPORTANT: Always pass doc_content when reviewing a document!",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Task description for the subagent"},
                    "skills": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of skill names to load (e.g. ['02_structure_numbering', '03_document_title'])",
                    },
                    "doc_content": {
                        "type": "string",
                        "description": "Document content to review. CRITICAL: You MUST pass this parameter when reviewing a document! The subagent cannot see the document unless you provide it.",
                    },
                    "temperature": {"type": "number", "description": "Temperature (default: 0)"},
                },
                "required": ["task"],
            },
        },
    },
]

HELPER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "api_key_status",
            "description": "Get current API key status. Use this to check: how many keys are available, which key is currently active, how many keys are remaining, how many times we've switched.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "api_key_switch",
            "description": "Manually switch to the next API key. Use this when: you suspect current key is rate limited, you get 5xx errors, or you want to proactively switch before hitting limits. Code will auto-switch on 429/499/5xx, but you can also choose to switch manually.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "document_get_info",
            "description": "Get document metadata BEFORE reviewing. Use this to decide: Is this a large document? Should I use chunking? How many chunks to split into?",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_path": {"type": "string", "description": "Path to the document file"},
                },
                "required": ["doc_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "document_chunk",
            "description": "Split a LARGE document into chunks for PARALLEL review. Use this when document_get_info shows more than 50 pages. After chunking, you can use call_agent or run_subagents_parallel to review each chunk in parallel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_path": {"type": "string", "description": "Path to the document file"},
                    "strategy": {
                        "type": "string",
                        "enum": ["auto", "by_chapter", "by_lines", "by_word"],
                        "description": "Chunking strategy: 'auto' (recommended), 'by_chapter' (by section boundaries), 'by_lines', 'by_word'",
                    },
                    "chunk_size": {"type": "integer", "description": "Size per chunk (optional, lines for by_lines, words for by_word)"},
                    "num_chunks": {"type": "integer", "description": "Number of chunks to create (alternative to chunk_size)"},
                },
                "required": ["doc_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "document_merge_findings",
            "description": "Merge findings from MULTIPLE chunk reviews into a SINGLE list. Use this AFTER parallel review of chunks. Removes duplicates and sorts by chapter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "findings_list": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "object"},
                        },
                        "description": "List of findings lists from each chunk review. Example: [[findings1], [findings2], ...]",
                    },
                },
                "required": ["findings_list"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "review_finding",
            "description": "Review findings to assign review_confidence (high/low). Supports BATCH: pass the findings file path from run_subagents_parallel summary — all findings are processed in PARALLEL. Returns enriched findings with review_confidence, review_note, evidence, needs_vl. REQUIRED for all findings before generating final report.",
            "parameters": {
                "type": "object",
                "properties": {
                    "findings_path": {"type": "string", "description": "Path to findings JSON file from run_subagents_parallel summary"},
                    "doc_path": {"type": "string", "description": "Path to document file (recommended for evidence extraction)"},
                    "key_index": {"type": "integer", "description": "API key index (optional)"},
                    "seed": {"type": "integer", "description": "Random seed for reproducibility (optional)"},
                },
                "required": ["findings_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
        "name": "run_subagents_parallel",
             "description": "Run multiple subagents in PARALLEL for review. Pass doc_path to load document (recommended). Returns a structured summary with skills_reviewed, skills_with_findings, summary_by_skill, and findings_path. Full findings are saved to findings_path - use read_findings(findings_path) to get them. This is a CONVENIENCE tool only - it does NOT auto-save anything. AI decides what to do with the results.",
             "parameters": {
                 "type": "object",
                 "properties": {
                      "subagents": {
                          "type": "array",
                          "items": {
                              "type": "object",
                              "properties": {
                                  "task": {"type": "string", "description": "Task description for this subagent"},
                                  "skills": {
                                      "type": "array",
                                      "items": {"type": "string"},
                                      "description": "Skill names to load (e.g. ['02_structure_numbering'])",
                                  },
                              },
                              "required": ["task"],
                          },
                          "maxItems": 14,
                           "description": "List of subagents to run in parallel (up to 14, one per skill). All subagents execute concurrently.",
                      },
                     "doc_path": {
                         "type": "string",
                         "description": "Path to document file. RECOMMENDED - avoids oversized tool arguments.",
                     },
                 },
                 "required": ["subagents"],
             },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_findings",
            "description": "Read the subagent findings list saved by run_subagents_parallel. Call this ONCE before writing the report (do NOT use read_file or python to read findings JSON). Omit arguments to read the merged list from the latest run; pass dimension to read a single skill's findings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "findings_path or findings_dir returned by run_subagents_parallel (optional)"},
                    "dimension": {"type": "string", "description": "Skill name or numeric prefix, e.g. '06_terms_definitions' or '06' (optional)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "session_create",
            "description": "Create a new review session with a unified session_id. Call this FIRST when starting a review. All subsequent files (report, task, extracted content) will use this ID for linking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_name": {"type": "string", "description": "Document name (e.g. '21-105 城市公共汽电车企业运营成本测算规范')"},
                    "doc_path": {"type": "string", "description": "Full path to document (e.g. 'input/21-105 城市公共汽电车企业运营成本测算规范-审定稿.docx')"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "session_save_content",
            "description": "Save extracted document content to the session. Use this after parsing the document, linking content to the unified session_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "The unified session_id from session_create"},
                    "content": {"type": "string", "description": "Extracted text content from the document"},
                },
                "required": ["session_id", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "session_update",
            "description": "Update session metadata (task_id, report_name, status, findings, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "The unified session_id"},
                    "task_id": {"type": "string", "description": "Task ID to link"},
                    "report_name": {"type": "string", "description": "Report filename to link"},
                    "status": {"type": "string", "description": "Session status: created, content_saved, task_created, reviewing, report_saved, completed"},
                    "findings": {"type": "array", "items": {"type": "object"}, "description": "List of findings"},
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "Load a skill file by name or numeric prefix.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_skills",
            "description": "List all available skills.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_create",
            "description": "Create a persistent task that survives across sessions. Pass session_id to link with the unified review session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "deps": {"type": "array", "items": {"type": "string"}},
                    "session_id": {"type": "string", "description": "Unified session_id from session_create (optional but recommended)"},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_update",
            "description": "Update a task's status and/or result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "failed"]},
                    "result": {"type": "string"},
                },
                "required": ["task_id", "status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_list",
            "description": "List all tasks, optionally filtered by status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "failed"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "report_save",
            "description": "Save a review report to the reports/ directory. Pass report_path (the file written by write_file) instead of inlining content — the report may be large. Pass findings_path from run_subagents_parallel summary to save structured findings. Pass session_id to auto-link and include session_id in filename.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "report_path": {"type": "string", "description": "Path to the report markdown file written by write_file"},
                    "content": {"type": "string", "description": "Report content (only if report_path not available)"},
                    "findings_path": {"type": "string", "description": "Path to findings JSON file from run_subagents_parallel summary"},
                    "session_id": {"type": "string", "description": "Unified session_id (recommended)"},
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "session_save",
            "description": "Save a structured review session record for learning/analysis. For backward compatibility. Prefer session_create + session_update pattern for unified ID linking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_name": {"type": "string"},
                    "findings": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "List of findings",
                    },
                    "is_training": {"type": "boolean"},
                    "session_id": {"type": "string", "description": "Existing session_id to update"},
                    "document_content": {"type": "string", "description": "Extracted document content to save"},
                },
                "required": ["document_name", "findings"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_doc_page",
            "description": "Use multimodal VL model to visually verify a document page. Call this when txt extraction may have lost tables, formulas, figures, cover info, paragraph numbering, termination lines, etc. The tool converts the docx/doc/pdf page to an image and asks the VL model your question. IMPORTANT: Page 0 = cover/first page. Requires LibreOffice for pages > 0 on docx/doc files (fallback to qlmanage for cover only on macOS). PDF files work directly via pdftoppm.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_path": {"type": "string", "description": "Path to the document file (.docx, .doc, or .pdf)"},
                    "question": {"type": "string", "description": "Your verification question, e.g. 'Does the cover have ICS and CCS numbers?' or 'What are the column headers in the table on page 5?'"},
                    "page": {"type": "integer", "description": "Page number (0 = cover/first page, 1 = second page, etc.)"},
                },
                "required": ["doc_path", "question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_findings_with_layout",
            "description": "Use PyMuPDF layout data (deterministic, not AI predicted) to cross-validate findings for false positives caused by txt extraction losing heading numbers. Call this AFTER collecting all subagent findings but BEFORE generating the final report. Pass findings_path from run_subagents_parallel summary. The tool extracts heading numbers from the PDF layout, then uses AI to judge which findings are about 'missing heading numbers' that actually exist in the document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_path": {"type": "string", "description": "Path to the original document file (.docx, .doc, or .pdf)"},
                    "findings_path": {"type": "string", "description": "Path to findings JSON file from run_subagents_parallel summary"},
                },
                "required": ["doc_path", "findings_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_findings_from_report",
            "description": "Convert the human-readable review report into structured JSON findings. Call this AFTER generating the final report but BEFORE saving it. Pass the report_path (file written by write_file) — the tool reads the report and extracts all findings as a structured JSON array. Each finding includes chapter, problem, suggestion, original_text, skill_used. The tool uses AI to understand the report content and assemble clean JSON.",
            "parameters": {
                "type": "object",
                "properties": {
                    "report_path": {"type": "string", "description": "Path to the report markdown file written by write_file"},
                },
                "required": ["report_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
        "name": "assess_coverage",
             "description": "Analyze which skills and checklist items have been covered by findings. Call this AFTER collecting all subagent results but BEFORE generating the final report. Returns which skills produced findings, which skills were missed entirely, and which checklist items within covered skills still lack coverage. Pass findings_path from run_subagents_parallel summary. Pass reviewed_skills from run_subagents_parallel summary for accurate coverage detection (distinguishes 'reviewed but 0 findings' from 'not reviewed').",
             "parameters": {
                 "type": "object",
                 "properties": {
                     "findings_path": {"type": "string", "description": "Path to findings JSON file from run_subagents_parallel summary"},
                     "reviewed_skills": {"type": "string", "description": "JSON array of skill names that were reviewed, from run_subagents_parallel summary (e.g. '['01_essential_elements', '02_structure_numbering']')"},
                 },
                 "required": ["findings_path"],
             },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cross_validate",
            "description": "Cross-validate findings across skill boundaries. Detects contradictions between different skill results (e.g., skill 05 says 'no normative references' but skill 08 found 'shall comply with XXXX'). Call this AFTER collecting ALL findings but BEFORE generating the final report. Pass findings_path from run_subagents_parallel summary. Returns contradictions and blind spots that require further review.",
            "parameters": {
                "type": "object",
                "properties": {
                    "findings_path": {"type": "string", "description": "Path to findings JSON file from run_subagents_parallel summary"},
                    "doc_path": {"type": "string", "description": "Document path (optional)"},
                },
                "required": ["findings_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "supplement_review",
            "description": "Run a focused review on specific checklist items of a skill. Use this when assess_coverage shows unchecked items. Pass the skill name, which checklist item IDs to re-check, and doc_path. The document text is read from doc_path by the harness - do NOT put the document text in doc_content. Returns findings JSON for only those items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {"type": "string", "description": "Skill name (e.g. '01_essential_elements')"},
                    "checklist_item_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Checklist item IDs to review (e.g. [3, 4])",
                    },
                    "doc_path": {"type": "string", "description": "待审文档路径（推荐）。省略时用当前任务的文件路径。"},
                    "doc_content": {"type": "string", "description": "仅在没有 doc_path 时使用。不要在这里重写整篇文档。"},
                },
                "required": ["skill_name", "checklist_item_ids"],
            },
        },
    },
]

ALL_TOOLS = BASE_TOOLS + HELPER_TOOLS


def verify_doc_page(doc_path: str, question: str, page: int = 0) -> str:
    """用多模态模型查看文档原始页面的视觉内容。

    当 txt 提取可能丢失封面信息、编号、表、图、公式、终结线等内容时，
    使用此工具查看文档的原始页面图片来验证。

    AI 自行判断何时调用：
    - 封面 ICS/CCS 号不确定时
    - 段落编号 vs 实际编号不一致时
    - 表格/公式/图片内容在 txt 中丢失时
    - 终结线等视觉元素需要确认时

    参数:
    - doc_path: 文档路径（.docx, .doc, .pdf）
    - question: 验证问题，如 "封面是否有 ICS 号和 CCS 号？", "第 5 页的表头各列是什么？"
    - page: 页码（0=封面/第1页）

    返回: 多模态模型的文字回答
    """
    try:
        from core.doc_verifier import verify_page as _verify
        from core.trajectory import get_thread_trajectory
        result = _verify(doc_path, question, page)
        if isinstance(result, tuple):
            content, vl_usage = result
            if vl_usage:
                traj = get_thread_trajectory()
                if traj:
                    traj.record_vl_usage(vl_usage)
            return content
        return result
    except Exception as e:
        return f"Error: {e}"


def _safe_parse_json(raw: str, default=None):
    """安全解析 AI 生成的 JSON，支持多层容灾恢复。
    
    策略：
    0. 去掉 markdown 包裹
    1. json.loads(raw) 直接解析（成功则返回）
    2. 中文引号 → 保留为原字符（它们本就不会破坏 JSON）
    3. 尝试修复未转义的 ASCII “ 号
    """
    s = raw.strip()
    if not s:
        return default

    # 去掉 markdown 包裹
    if "```" in s:
        s = re.sub(r'^```(?:json)?\s*|\s*```$', '', s, flags=re.MULTILINE)

    # 策略1：直接解析
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError) as e:
        logger.debug("JSON 直接解析失败，尝试修复: %s", e)

    # 策略2：中文引号中的 ASCII " 可能被当作中文引号用 → 转义为 \" 
    # 模式：中文前后的 " → \"（固定宽度 look-behind，避免 Python re 限制）
    s = re.sub(r'(?<=[\u4e00-\u9fff\uff00-\uffef])"(?=[\u4e00-\u9fff\uff00-\uffef])', r'\\"', s)
    s = re.sub(r'(?<=[\u4e00-\u9fff\uff00-\uffef])"(?=\s*[,\}\]"])', r'\\"', s)
    s = re.sub(r'([,\[\{]\s*)"(?=[\u4e00-\u9fff\uff00-\uffef])', r'\1\\"', s)
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError) as e:
        logger.debug("JSON 修复后仍解析失败: %s", e)

    return default


def _load_findings_from_path(path: str):
    """从 findings 文件（run_subagents_parallel 写入）加载 findings 数组。

    避免将大段 findings JSON 内联到工具参数中（部分模型 max_tokens 有限，
    内联会截断）。路径不存在或解析失败时返回空数组。
    """
    if not path or not str(path).strip():
        return []
    try:
        with open(str(path).strip(), encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("findings"), list):
            return data["findings"]
    except Exception as e:
        logger.warning("读取 findings_path %s 失败: %s", path, e)
    return []


def verify_findings_with_layout(doc_path: str, findings_json: str = "", findings_path: str = "") -> str:
    """用 PyMuPDF 布局数据交叉验证 findings，AI 自行判断哪些是 txt 丢编号导致的误报。

    Args:
        doc_path: 原始文档路径
        findings_json: findings 列表的 JSON 字符串（backward compatible）
        findings_path: findings JSON 文件路径（RECOMMENDED，来自 run_subagents_parallel summary）

    Returns:
        调整后的 findings JSON 字符串
    """
    findings = _load_findings_from_path(findings_path)
    if not findings:
        findings = _safe_parse_json(findings_json, default=None)
    if not isinstance(findings, list) or not findings:
        return findings_json

    try:
        from core.doc_verifier import extract_layout_pymupdf
        layout_data = extract_layout_pymupdf(doc_path)
        if not layout_data or "pages" not in layout_data:
            return findings_json

        heading_texts = []
        for page in layout_data["pages"]:
            for tb in page.get("text_blocks", []):
                if tb.get("is_heading"):
                    heading_texts.append(tb["text"].strip())
        if not heading_texts:
            return findings_json

        from core.ai_client import LightAIClient
        client = LightAIClient(start_index=_get_key_index())
        model = os.environ.get("MODEL_NAME")

        prompt = (
            "你是一个布局交叉验证助手。PyMuPDF 从 PDF 确定性提取了以下标题：\n\n"
            + "\n".join(heading_texts)
            + "\n\n"
            + "以下是审查 Agent 输出的 findings（JSON 数组）。请逐条判断：\n"
            + "1. 该 finding 是否涉及缺少编号/条编号/悬置段/条编号不连续等问题？\n"
            + "2. 如果涉及，finding 声称缺失的编号在 PyMuPDF 标题列表中存在吗？\n"
            + "3. 如果存在 → 输出 {\"index\": N, \"reason\": \"说明\"}\n\n"
            + "只输出 JSON 数组，只包含应降级的 finding，不要无关文字。\n"
            + "Example: [{\"index\": 0, \"reason\": \"PyMuPDF 确认编号 4.5 存在于文档中\"}]\n\n"
            + json.dumps(findings, ensure_ascii=False, indent=2)
        )

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            seed=_get_seed(),
        )
        _record_sub_usage(getattr(response, "usage", None) or {})
        content = response.choices[0].message.content

        json_match = re.search(r'\[[\s\S]*\]', content)
        if json_match:
            downgrades = _safe_parse_json(json_match.group(), default=[])
        else:
            downgrades = _safe_parse_json(content, default=[])

        if isinstance(downgrades, list):
            for item in downgrades:
                idx = item.get("index")
                reason = item.get("reason", "")
                if isinstance(idx, int) and 0 <= idx < len(findings):
                    findings[idx]["review_confidence"] = "low"
                    findings[idx]["review_note"] = reason

        findings = [f for f in findings if f.get("review_confidence") != "low"]
        return json.dumps(findings, ensure_ascii=False, indent=2)

    except Exception as e:
        return findings_json


def cross_validate(findings_json: str = "", doc_path: str = "", findings_path: str = "") -> str:
    """
    Cross-validate findings across skill boundaries.
    
    This tool automatically detects contradictions between different skill results.
    It uses pre-defined dependency groups (e.g., 05_normative_references + 08_clause_types)
    and calls AI to check for cross-skill inconsistencies.
    
    Call this AFTER collecting all findings but BEFORE generating the final report.
    If contradictions are found, they must be investigated and resolved.
    
    Parameters:
    - findings_path: path to the findings JSON file from run_subagents_parallel summary (RECOMMENDED - avoids oversized arguments)
    - findings_json: JSON string of ALL findings (from all skills, backward compatible)
    - doc_path: Document path (optional, for additional context)
    
    Returns: JSON with:
    - contradictions_found: bool
    - contradictions: list of contradiction details
    - blind_spots: list of potential missed issues (skill had 0 findings but related skill found issues)
    """
    findings = _load_findings_from_path(findings_path)
    if not findings:
        findings = _safe_parse_json(findings_json, default=[])
    if not isinstance(findings, list) or not findings:
        return json.dumps({
            "contradictions_found": False,
            "contradictions": [],
            "blind_spots": [],
            "requires_further_review": False,
        }, ensure_ascii=False)

    by_skill = defaultdict(list)
    for f in findings:
        sk = f.get("skill_used", "unknown")
        by_skill[sk].append(f)

    # ── Check each dependency group ──
    contradictions = []
    for dep in SKILL_DEPENDENCIES:
        matched_skills = []
        for sk_name in by_skill:
            for dep_sk in dep["skills"]:
                if dep_sk in sk_name or sk_name in dep_sk:
                    matched_skills.append(sk_name)
                    break
        matched_skills = list(set(matched_skills))
        if len(matched_skills) >= 2:
            relevant = []
            for sk in matched_skills:
                relevant.extend(by_skill[sk])
            if not relevant:
                continue
            from core.ai_client import LightAIClient
            client = LightAIClient(start_index=_get_key_index())
            model = os.environ.get("MODEL_NAME")
            prompt = (
                dep["prompt"]
                + "\n\n相关 findings:\n"
                + json.dumps(relevant, ensure_ascii=False, indent=2)
                + "\n\n判断是否存在矛盾。只输出JSON: "
                + '{"has_contradiction": bool, "description": "矛盾描述（中文）", "involved_skill_indices": [涉及到的finding索引（从0开始）]}'
            )
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    seed=_get_seed(),
                )
                _record_sub_usage(getattr(resp, "usage", None) or {})
                content = resp.choices[0].message.content or ""
                json_match = re.search(r'\{[\s\S]*\}', content)
                if json_match:
                    result = _safe_parse_json(json_match.group(), default={})
                else:
                    result = _safe_parse_json(content, default={})
                if isinstance(result, dict) and result.get("has_contradiction"):
                    contradictions.append({
                        "dependency_id": dep["id"],
                        "description": dep["description"],
                        "detail": result.get("description", ""),
                        "involved_skills": matched_skills,
                        "involved_finding_indices": result.get("involved_skill_indices", []),
                    })
            except Exception as e:
                logger.warning("解析依赖冲突 JSON 失败: %s", e)

    # ── Detect blind spots: skill with 0 findings but related skill found relevant issues ──
    blind_spots = []
    skills_with_findings = {_match_skill(sk) for sk in by_skill}
    for dep in SKILL_DEPENDENCIES:
        for dep_sk in dep["skills"]:
            matched = False
            for sk in skills_with_findings:
                if dep_sk in sk or sk in dep_sk:
                    matched = True
                    break
            if not matched:
                dep_skills_desc = ", ".join(dep["skills"])
                blind_spots.append({
                    "uncovered_skill": dep_sk,
                    "dependency_group": dep["id"],
                    "related_skills_that_have_findings": dep_skills_desc,
                    "suggestion": f"Skill '{dep_sk}' has no findings but has dependencies with skills that DO have findings. Consider supplement_review on '{dep_sk}'.",
                })

    return json.dumps({
        "contradictions_found": len(contradictions) > 0,
        "contradictions": contradictions,
        "blind_spots": blind_spots,
        "requires_further_review": len(contradictions) > 0 or len(blind_spots) > 0,
    }, ensure_ascii=False, indent=2)


def extract_findings_from_report(report_content: str = "", report_path: str = "") -> str:
    """用 LLM 从报告 prose 内容中提取结构化 findings JSON。

    AI 写完人类可读的审查报告后，调用此工具将报告中的问题逐条转为结构化 JSON，
    交由上层接口返回给客户端。AI 在转换过程中会修复 prose 表述中的模糊/不一致。

    Args:
        report_path: 报告 markdown 文件路径（RECOMMENDED - 避免超长参数，报告由 write_file 写入）
        report_content: 完整报告 markdown 内容（backward compatible）

    Returns:
        findings 的 JSON 数组字符串
    """
    if not report_content and report_path:
        try:
            with open(report_path, encoding="utf-8") as f:
                report_content = f.read()
        except Exception as e:
            logger.warning("读取 report_path %s 失败: %s", report_path, e)
    if not report_content or len(report_content) < 50:
        return "[]"

    try:
        from core.ai_client import LightAIClient
        client = LightAIClient(start_index=_get_key_index())
        model = os.environ.get("MODEL_NAME")

        prompt = (
            "你是一个审查结果提取助手。以下是一份 GB/T 1.1 审查报告（markdown 格式）。\n"
            "请逐条提取报告中的所有问题（issues），输出为 JSON 数组。\n\n"
            "每条 issue 必须包含以下字段：\n"
            '  - "chapter": 章节号（如 "4.2", "3.2", "参考文献[3]"，无法确定时填空字符串）\n'
            '  - "problem": 问题描述（1-2句话）\n'
            '  - "suggestion": 修改建议（如有，无则填空字符串）\n'
            '  - "original_text": 问题原文，必须是文档中的逐字原文片段（直接引用），不是问题描述或摘要\n'
            '  - "original_text_verbatim": 同上，与 original_text 保持一致\n'
            '  - "skill_used": 该问题由哪个 skill 发现的，从报告中的"来源"或"审查规则"字段提取，必须填写\n'
     '  - "rule_ref": 该问题依据的审查规则描述，从报告中的"审查规则"或 skill 描述中提取\n\n'
             "注意：\n"
             "- 只输出 JSON 数组，不要有任何前后的解释文字\n"
             '- 如果报告中某个问题是"已排除"或"误报"性质的，不要包含在输出中\n'
             "- 如果报告没有任何问题，输出空数组 []\n"
             '- 不得在 problem 或 suggestion 中出现具体的 GB/T 1.1 条款号（如"第8.5.1条"），仅用自然语言描述问题\n\n'
            "报告内容：\n\n"
            + report_content
        )

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            seed=_get_seed(),
        )
        _record_sub_usage(getattr(response, "usage", None) or {})
        content = response.choices[0].message.content
        if json_match:
            parsed = _safe_parse_json(json_match.group(), default=[])
        else:
            parsed = _safe_parse_json(content, default=[])

        if isinstance(parsed, list):
            return json.dumps(parsed, ensure_ascii=False, indent=2)
        return "[]"
    except Exception:
        return "[]"


# ── Cross-skill dependency matrix for cross_validate ──
SKILL_DEPENDENCIES = [
    {
        "id": "normative_ref_contradiction",
        "description": "规范性引用矛盾：如果 skill 05 说'无规范性引用文件'，但其他 skill 发现正文引用了外部标准，则存在矛盾",
        "skills": ["05_normative_references", "08_clause_types", "09_references_citations"],
        "prompt": (
            "检查以下 findings 之间是否存在矛盾：\n"
            "- skill 05 (规范性引用文件) 说没有规范性引用文件或第2章文件清单为空\n"
            "- 但 skill 08 (条款类型) 或 skill 09 (引用与提示) 发现正文中存在'应符合''应按照'等规范性引用外部标准的表述\n"
            "- 如果第2章声称无引用文件但正文有规范性引用 → 矛盾\n"
            "- 如果第2章未列出正文中引用的某个标准 → 矛盾\n"
            "- 如果第2章列出的标准在正文中未被规范性引用 → 问题(多余列出)"
        ),
    },
    {
        "id": "annex_type_mismatch",
        "description": "附录类型标注与正文引用方式是否一致：正文说'应符合附录A'但附录标注为'（资料性）'",
        "skills": ["10_annexes", "08_clause_types", "09_references_citations"],
        "prompt": (
            "检查以下 findings 之间是否存在矛盾：\n"
            "- skill 10 (附录) 发现某个附录标注为'（资料性）'\n"
            "- 但 skill 08 (条款类型) 或 skill 09 (引用与提示) 发现正文使用'应符合附录X'（要求型条款）引用该附录\n"
            "- 规范性引用的附录必须是'（规范性）'，资料性附录不能被'应符合'引用\n"
            "- 反之：正文用'参见附录X'（资料性引用）但附录标注为'（规范性）'也矛盾"
        ),
    },
    {
        "id": "structure_element_order",
        "description": "要素顺序与章编号一致性：检查要素是否在正确的章编号位置",
        "skills": ["01_essential_elements", "02_structure_numbering", "04_scope", "05_normative_references"],
        "prompt": (
            "检查以下 findings 之间是否存在矛盾：\n"
            "- skill 01 (必备要素) 发现必备要素的排列顺序\n"
            "- skill 02 (章条结构) 发现章节编号结构\n"
            "- skill 04 (范围) 发现范围的内容\n"
            "- skill 05 (规范性引用文件) 发现规范性引用文件的位置\n"
            "- 确认：第1章是否真的是'范围'？第2章是否真的是'规范性引用文件'？\n"
            "- 如果章节编号与要素不匹配 → 矛盾"
        ),
    },
    {
        "id": "figure_table_annex_numbering",
        "description": "附录中的图/表编号格式：附录中的图/表应使用'A.1'格式而非'图1'",
        "skills": ["10_annexes", "11_figures", "12_tables"],
        "prompt": (
            "检查以下 findings 之间是否存在矛盾：\n"
            "- skill 10 (附录) 检测到附录存在\n"
            "- skill 11 (图) 或 skill 12 (表) 发现在附录中的图/表\n"
            "- 附录中的图编号应为'图A.1'格式，表编号应为'表A.1'格式\n"
            "- 如果附录中的图/表编号为'图1'/'表1'而非'图A.1'/'表A.1' → 问题"
        ),
    },
    {
        "id": "notes_examples_clause_type",
        "description": "注/示例中不应包含要求型条款",
        "skills": ["08_clause_types", "14_notes_examples_footnotes"],
        "prompt": (
            "检查以下 findings 之间是否存在矛盾：\n"
            "- skill 14 (注/示例/脚注) 发现注或示例\n"
            "- skill 08 (条款类型) 发现在注或示例中存在'应''不得'等要求型条款措辞\n"
            "- 注和示例中不应包含要求型条款\n"
            "- 如果注/示例中出现要求型措辞 → 矛盾"
        ),
    },
]


_SKILL_NUM_MAP = {
    "01": "01_essential_elements",
    "02": "02_structure_numbering",
    "03": "03_document_title",
    "04": "04_scope",
    "05": "05_normative_references",
    "06": "06_terms_definitions",
    "07": "07_main_text_elements",
    "08": "08_clause_types",
    "09": "09_references_citations",
    "10": "10_annexes",
    "11": "11_figures",
    "12": "12_tables",
    "13": "13_values_formulas",
    "14": "14_notes_examples_footnotes",
}
_SKILL_KEYWORD_MAP = {
    # 按长度降序排列（更长=更精确，优先匹配）
    "规范性引用": "05", "引用文件": "05", "essential": "01",
    "章条": "02", "structure": "02",
    "名称": "03", "title": "03",
    "范围": "04", "scope": "04",
    "术语": "06", "定义": "06", "term": "06",
    "正文": "07", "main": "07",
    "条款": "08", "clause": "08",
    "引用与提示": "09", "citation": "09", "references": "09",
    "附录": "10", "annex": "10",
    "图": "11", "figure": "11",
    "表": "12", "table": "12",
    "数值": "13", "公式": "13", "value": "13",
    "示例": "14", "脚注": "14", "note": "14",
    "必备": "01", "要素": "01",                    # 短词靠后，作为兜底
    "结构": "02", "编号": "02",
    "引用": "09",                                   # "引用"优先匹配09而非05
    "注": "14",
}


def _match_skill(used_skill: str) -> str:
    """模糊匹配 skill_used 到标准技能名。

    策略：精确匹配 → 数字前缀 → 最长关键词匹配 → 逐词匹配 → 原样返回
    """
    s = used_skill.strip()
    if not s:
        return ""
    # 精确匹配
    if s in _SKILL_NUM_MAP.values():
        return s
    # 数字前缀匹配（如 "05_normative_references" 或 "05 规范性引用"）
    m = re.match(r"^(\d{2})", s)
    if m and m.group(1) in _SKILL_NUM_MAP:
        return _SKILL_NUM_MAP[m.group(1)]
    # 按关键词长度降序匹配（越长越精确）
    matched = None
    for keyword, num in sorted(_SKILL_KEYWORD_MAP.items(), key=lambda x: -len(x[0])):
        if keyword in s:
            matched = _SKILL_NUM_MAP[num]
            break
    if matched:
        return matched
    # 逐词匹配：用 skill 的关键词反向匹配
    skill_keywords = {
        "01": ["essential", "要素", "必备"],
        "02": ["structure", "章条", "结构", "编号"],
        "03": ["title", "名称"],
        "04": ["scope", "范围"],
        "05": ["reference", "引用", "规范性"],
        "06": ["term", "术语", "定义"],
        "07": ["main", "正文", "标题", "一般要求"],
        "08": ["clause", "条款", "类型"],
        "09": ["citation", "引用", "提示"],
        "10": ["annex", "附录"],
        "11": ["figure", "图"],
        "12": ["table", "表"],
        "13": ["value", "数值", "公式"],
        "14": ["note", "注", "示例", "脚注"],
    }
    for num, words in skill_keywords.items():
        for w in words:
            if w in s:
                return _SKILL_NUM_MAP[num]
    return s


def assess_coverage(findings_json: str = "[]", reviewed_skills: str = "[]", round: int = 1, findings_path: str = "") -> str:
    """
    Analyze which skills and checklist items have been covered.
    
    Uses reviewed_skills (from run_subagents_parallel summary) to determine
    which skills were checked. Falls back to inferring from findings_json
    if reviewed_skills is not provided (backward compatible).
    
    Call this AFTER collecting all subagent results but BEFORE generating
    the final report. Returns a JSON report of:
    - used_skills: skills that produced findings
    - missed_skills: skills with no findings at all
    - unchecked_items: per skill, which checklist items still lack coverage
    
    Use the result to decide if supplement_review is needed.
    
    Parameters:
    - findings_path: path to the findings JSON file from run_subagents_parallel summary (RECOMMENDED - avoids oversized arguments)
    - findings_json: JSON string of findings list (backward compatible, small lists only)
    - reviewed_skills: JSON array of skill names that were reviewed (from run_subagents_parallel summary)
    - round: current supplement round. No hard limit — keep iterating until coverage is complete.
    """
    findings = _load_findings_from_path(findings_path)
    if not findings:
        if isinstance(findings_json, str):
            findings = _safe_parse_json(findings_json, default=[])
        else:
            findings = findings_json
    if not isinstance(findings, list):
        findings = []

    # No hard limit on supplement rounds — iterate until coverage is complete.
    # The agent is guided by the system prompt to stop when no new coverage gained.

    _REVIEW_SKILL_PATTERN = re.compile(r"^(0[1-9]|1[0-4])_")  # 15_formatting_layout is disabled
    all_skills = set(
        s for s in skill_store.list_skills()
        if _REVIEW_SKILL_PATTERN.match(s)
    )

    # Determine which skills were reviewed
    reviewed = set()
    if reviewed_skills and reviewed_skills.strip() and reviewed_skills != "[]":
        _parsed_rs = _safe_parse_json(reviewed_skills, default=[])
        if isinstance(_parsed_rs, list):
            for _s in _parsed_rs:
                matched = _match_skill(str(_s))
                if matched in all_skills:
                    reviewed.add(matched)

    # Also infer from findings (fallback / supplement results)
    for f in findings:
        raw = (f.get("skill_used") or "").strip()
        if not raw:
            continue
        matched = _match_skill(raw)
        if matched in all_skills:
            reviewed.add(matched)

    missed_skills = sorted(all_skills - reviewed)
    used = sorted(reviewed & all_skills)

    unchecked_items = {}
    for skill_name in used:
        checklist = skill_store.parse_checklist(skill_name)
        if not checklist:
            continue
        covered_ids = set()
        for f in findings:
            if _match_skill(f.get("skill_used") or "") == skill_name:
                rule = f.get("rule_ref") or ""
                for item in checklist:
                    if rule in item["title"]:
                        covered_ids.add(item["id"])
        unchecked = [item for item in checklist if item["id"] not in covered_ids]
        if unchecked:
            unchecked_items[skill_name] = unchecked

    result = {
        "used_skills": used,
        "missed_skills": missed_skills,
        "unchecked_items": unchecked_items,
        "summary": {
            "total_skills": len(all_skills),
            "used_count": len(used),
            "missed_count": len(missed_skills),
        }
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


MAX_SUPPLEMENT_CALLS = 200

def supplement_review(
    skill_name: str,
    checklist_item_ids: list = None,
    doc_content: str = "",
    doc_path: str = None,
) -> str:
    """
    Run a focused review on specific checklist items of a skill.

    Use this when assess_coverage shows unchecked items.
    Returns findings JSON for only those items.
    """
    count = _get_supplement_count()
    if count >= MAX_SUPPLEMENT_CALLS:
        return json.dumps({
            "error": f"Max supplement calls ({MAX_SUPPLEMENT_CALLS}) reached. "
                     f"No more supplement reviews allowed."
        })
    _set_supplement_count(count + 1)

    if checklist_item_ids is None:
        checklist_item_ids = []

    if not doc_content:
        resolved = doc_path or get_current_doc_path()
        if resolved:
            try:
                doc_content = _read_document_text(resolved)
            except Exception as e:
                return json.dumps({"error": f"读取文档失败: {e}"})
    if not doc_content:
        return json.dumps({
            "error": "缺少文档内容。请传 doc_path（推荐），不要重写整篇文档。"
        })

    skill_text = skill_store.get_skill(skill_name)
    if skill_text is None:
        return json.dumps({"error": f"Skill not found: {skill_name}"})

    checklist = skill_store.parse_checklist(skill_name)
    target_items = [item for item in checklist if item["id"] in checklist_item_ids]
    if not target_items:
        return json.dumps({"error": f"No matching checklist items found", "available": checklist})

    items_text = "\n".join(
        f"{item['id']}. {item['title']}" for item in target_items
    )

    task = (
        f"Review the document focusing ONLY on these checklist items from "
        f"skill \"{skill_name}\":\n\n{items_text}\n\n"
        f"按系统提示中的 Markdown 问题清单格式输出；未发现问题时只输出“{_SUBAGENT_NO_ISSUE}”。"
    )

    seed_source = f"{task}|{skill_name}"
    worker_seed = int(hashlib.md5(seed_source.encode()).hexdigest(), 16) % (2**31)

    result = call_agent(
        task=task,
        skills=[skill_name],
        doc_content=doc_content,
        seed=worker_seed,
    )

    if result.startswith("Error"):
        return json.dumps({"error": result})

    return result


def _enhance_task(task: str, skills: list = None) -> str:
    """Enhance short/generic task with skill-specific review templates.

    If the AI-provided task is too short (<=80 chars), append the
    structured review template from each skill so subagents get
    concrete checklist items to examine.
    """
    if not skills or len(task) > 80:
        return task
    template_parts = []
    for sk_name in skills:
        template = skill_store.get_review_template(sk_name)
        if template:
            template_parts.append(template)
    if template_parts:
        return task + "\n\n===== 逐项检查以下内容 =====\n" + "\n\n---\n".join(template_parts)
    return task


def _review_one_finding(finding: dict, doc_content: str, key_index: int = 0, seed: int = None) -> dict:
    """Review a single finding via LLM."""
    result = review_finding_single(finding, doc_content, key_index=key_index, seed=seed)
    finding["review_confidence"] = result.get("review_confidence", "unknown")
    finding["review_note"] = result.get("review_note", "")
    finding["evidence"] = result.get("evidence", "")
    finding["needs_vl"] = result.get("needs_vl", False)
    usage = result.get("_usage")
    if usage:
        from core.trajectory import get_thread_trajectory
        traj = get_thread_trajectory()
        if traj:
            traj.record_sub_usage(usage)
    return finding


def review_finding(findings_json: str = "", doc_path: str = None, key_index: int = 0, seed: int = None, findings_path: str = "") -> str:
    """Review findings to assign review_confidence and severity. Supports batch.

    Accepts a JSON array of findings OR a single finding. Reads doc_content
    once (shared across all), processes findings in PARALLEL via ThreadPool,
    and returns the enriched findings as a JSON array.
    """
    data = _load_findings_from_path(findings_path)
    if not data:
        try:
            data = json.loads(findings_json)
        except json.JSONDecodeError:
            return json.dumps({"error": "Invalid findings_json: not valid JSON"})
    if not isinstance(data, list):
        data = [data]
    doc_content = ""
    if doc_path:
        try:
            with open(doc_path, "r", encoding="utf-8") as f:
                doc_content = f.read()
        except Exception as e:
            doc_content = f"[无法读取文档: {e}]"
    MAX_CHARS = 40000
    if len(doc_content) > MAX_CHARS:
        doc_content = doc_content[:MAX_CHARS] + "\n\n[...文档过长，已截断]"
    # 并发压到 2：一次五路请求容易撞上硅基流动的 RPM 限流
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(_review_one_finding, f, doc_content, key_index, seed)
            for f in data
        ]
        enriched = [future.result() for future in futures]
    return json.dumps(enriched, ensure_ascii=False)


TOOL_HANDLERS = {
    "read_file": read_file,
    "write_file": write_file,
    "call_agent": call_agent,
    "api_key_status": api_key_status,
    "api_key_switch": api_key_switch,
    "document_get_info": document_get_info,
    "document_chunk": document_chunk,
    "document_merge_findings": document_merge_findings,
    "run_subagents_parallel": run_subagents_parallel,
    "read_findings": read_findings,
    "session_create": session_create,
    "session_save_content": session_save_content,
    "session_update": session_update,
    "load_skill": load_skill,
    "list_skills": list_skills,
    "task_create": task_create,
    "task_update": task_update,
    "task_list": task_list,
    "report_save": report_save,
    "session_save": session_save,
    "verify_doc_page": verify_doc_page,
    "verify_findings_with_layout": verify_findings_with_layout,
    "extract_findings_from_report": extract_findings_from_report,
    "assess_coverage": assess_coverage,
    "supplement_review": supplement_review,
    "cross_validate": cross_validate,
    "review_finding": review_finding,
}
