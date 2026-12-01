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

from legacy.tools import (
    ALL_TOOLS,
    TOOL_HANDLERS,
    BASE_TOOLS,
    load_skill,
)
from legacy.database import external_task_save_db
from legacy.trajectory import TrajectoryRecorder, set_thread_trajectory, set_thread_sub_path, get_thread_sub_path, get_thread_sub_agent_paths
from infrastructure.otel_tracer import Tracer, get_tracer

load_dotenv(override=True)

MODEL = os.environ.get("MODEL_NAME")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SKILL_DIR = PROJECT_ROOT / "skills"


SYSTEM_PROMPT = """你是 GB/T 1.1—2020 标准文件纯文本审查 Agent。输入是已提取的 UTF-8 TXT，不存在原始 PDF/Word 或页面图像。

审查范围：仅判断在输入文本中能够直接核实的规范问题。可检查章节标题、文本中的编号、术语定义、引用关系、条款类型、文字可见的图表编号及数值表达。不得根据 TXT 的空白、换行、缺失字符推断版式、封面排版、表格单元格、图像内容、上下标、字体或终结线等视觉问题；无法从文本确认时不报告。Skill 中提到视觉验证或原稿查看的规则在此模式下不适用。

工作流程（基准测试模式，严格按此执行，不要扩展步骤）：
1. 用 read_file 读取用户消息中的 TXT。
2. 用 list_skills 查看 01–14 和 16 号审查 Skill（15_formatting_layout 不参与）。
3. 只调用一次 run_subagents_parallel：把所有 01–14 和 16 号 Skill 分组传入，并传 doc_path。系统会自动将它们合并为不超过 5 组并并发执行。
4. 拿到返回结果后，立即调用 report_save 保存 Markdown 报告和结构化 findings（findings_path 使用 run_subagents_parallel 返回的路径）。
5. 不要调用 assess_coverage、cross_validate、supplement_review；不要重复调用 run_subagents_parallel；结果为空也直接进入第 4 步。

报告要求：Markdown 格式；开头写明文档名与审查范围；正文按章节列出问题；没有问题时写明"未发现可在纯文本中核实的问题"。
每条 finding 必须有 chapter、original_text、problem、suggestion、skill_used、error_type、rule_ref；original_text 必须是输入 TXT 中的逐字证据；error_type 是具体错误类别，不能用 Skill 名或 rule_ref 代替。无证据或不在 Skill 可审查范围内的问题丢弃。"""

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
    
    while True:
        try:
            _do_heartbeat()
            
            _stop_hb = _start_api_heartbeat()
            try:
                response = _client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=active_tools,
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
                assistant_msg = {"role": "assistant", "content": msg.content}
                if getattr(msg, "reasoning_content", None):
                    assistant_msg["reasoning_content"] = msg.reasoning_content
                if trajectory:
                    trajectory.record_assistant(assistant_msg, model=resp_model, usage=resp_usage)
                messages.append(assistant_msg)
                return
            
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
                            "\nNEVER use serial call_agent for initial review."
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
    
    from core.tools import reports_dir as _reports_dir
    reports_dir = _reports_dir()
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
            error_type = f.get("error_type", "")
            
            report_content += f"### {i}. {chapter}\n\n"
            if original:
                report_content += f"**原文**：{original}\n\n"
            report_content += f"**问题**：{problem}\n\n"
            if suggestion:
                report_content += f"**建议**：{suggestion}\n\n"
            if error_type:
                report_content += f"**错误类型**：{error_type}\n\n"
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
