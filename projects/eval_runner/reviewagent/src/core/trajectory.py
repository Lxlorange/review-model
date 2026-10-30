"""
标准化 Thought/Action/Observation 轨迹记录模块

设计目标：把 agent 的 messages 列表转化为可回放、可调试的结构化轨迹。

每步格式：
  {
    "step": 0,
    "type": "thought" | "action" | "observation" | "error",
    "timestamp": "2026-06-15T10:30:00.123456",
    "content": "...",
    // thought 专用字段：
    "model": "<MODEL_NAME>",             // 产生该步的模型
    "usage": {"prompt_tokens":100, "completion_tokens":50, "total_tokens":150},
    // action 专用字段：
    "tool_name": "session_create",
    "tool_arguments": {...},
    "tool_call_id": "call_xxx",
    "duration_ms": 1234,          // 工具执行耗时（毫秒）
    "sub_trajectory": "sessions/..._sub_0.json",  // 子 agent 轨迹文件路径
    // observation 专用字段：
    "tool_result_preview": "..."   // 内容前 500 字符
  }

会话级元数据：
  {
    "session_id": "20260615_103000_abcd",
    "started_at": "...",
    "ended_at": "...",
    "model": "<MODEL_NAME>",
    "document": "xxx.docx",
    "stats": { ... },
    "trajectory": [ ... ]
  }
"""

import logging
import json
import os
import re
import threading
import time as _time
from datetime import datetime
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)


def _get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _sessions_dir() -> Path:
    data_dir = os.environ.get("DATA_DIR")
    return (Path(data_dir) / "sessions") if data_dir else (_get_project_root() / "sessions")


SESSION_ID_KEYWORDS = ["session_id", "id"]


def _find_session_id_in_messages(messages: list) -> Optional[str]:
    for msg in messages:
        content = msg.get("content", "") or ""
        cleaned = content.strip().strip('"').strip("'")
        if re.match(r'^\d{8}_\d{6}_[a-z0-9]+$', cleaned):
            return cleaned
        try:
            data = json.loads(content)
            if isinstance(data, dict):
                sid = data.get("session_id") or data.get("id")
                if sid and len(str(sid)) >= 8:
                    return str(sid)
        except (json.JSONDecodeError, TypeError) as e:
            logger.debug("解析 content JSON 失败: %s", e)

    for msg in messages:
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        for tc in msg.get("tool_calls", []):
            func = tc.get("function", {})
            if func.get("name") == "session_create":
                try:
                    args = json.loads(func.get("arguments", "{}"))
                    return args.get("session_id")
                except (json.JSONDecodeError, TypeError) as e:
                    logger.debug("解析 tool 参数 JSON 失败: %s", e)
    return None


def _find_session_id_in_trajectory_steps(steps: list) -> Optional[str]:
    for step in steps:
        if step.get("type") == "observation":
            try:
                data = json.loads(step.get("content", "{}"))
                if isinstance(data, dict):
                    sid = data.get("session_id") or data.get("id")
                    if sid and len(str(sid)) >= 8:
                        return str(sid)
            except (json.JSONDecodeError, TypeError) as e:
                logger.debug("解析 step content JSON 失败: %s", e)
        if step.get("type") == "action" and step.get("tool_name") == "session_create":
            args = step.get("tool_arguments", {})
            if isinstance(args, dict) and args.get("session_id"):
                return args["session_id"]
    return None


# ── Thread-local for subagent trajectory capture ──
_local = threading.local()


def set_thread_trajectory(traj: Optional["TrajectoryRecorder"]):
    _local.trajectory = traj


def get_thread_trajectory() -> Optional["TrajectoryRecorder"]:
    return getattr(_local, "trajectory", None)


def set_thread_sub_path(path: Optional[str]):
    _local.sub_trajectory_path = path


def get_thread_sub_path() -> Optional[str]:
    return getattr(_local, "sub_trajectory_path", None)


def set_thread_sub_agent_paths(paths: list):
    """存储子 agent trajectory 路径列表（run_subagents_parallel 使用）"""
    _local.sub_agent_paths = paths


def get_thread_sub_agent_paths() -> list:
    """获取子 agent trajectory 路径列表"""
    return getattr(_local, "sub_agent_paths", None) or []


class TrajectoryRecorder:
    """实时轨迹记录器。

    用法：
        recorder = TrajectoryRecorder()
        recorder.record_assistant(assistant_msg, model="<MODEL_NAME>", usage={...})
        recorder.record_tool(tool_response_msg)
        recorder.update_action("call_xxx", duration_ms=1234, sub_trajectory="path")
        recorder.save()
    """

    def __init__(self, session_id: str = None, model: str = None, document: str = None, auto_save: bool = False, run_index: int = None):
        self.session_id = session_id
        self.model = model or os.environ.get("MODEL_NAME")
        self.document = document or ""
        self.auto_save = auto_save
        self.run_index = run_index
        self._filepath: Optional[str] = None
        self.steps: list = []
        self._step_counter = 0
        self._started_at = datetime.now().isoformat()
        self._ended_at: Optional[str] = None
        self._pending_actions: dict = {}  # tool_call_id → step_index
        self.vl_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.sub_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _tag_step(self, step: dict):
        if self.run_index is not None:
            step["run_index"] = self.run_index

    def record_vl_usage(self, usage: dict):
        """记录 VL（视觉语言模型）的 token 消耗。
        
        LLM 调用通过 record_assistant 自动记录 usage，但 VL 模型调用
        （verify_doc_page 等）需要手动调用此方法记录。
        
        Args:
            usage: token 消耗 {prompt_tokens, completion_tokens, total_tokens}
        """
        if usage:
            for k in self.vl_usage:
                self.vl_usage[k] = self.vl_usage.get(k, 0) + usage.get(k, 0)
            self._auto_save()

    def record_sub_usage(self, usage: dict):
        """记录子 Agent / reviewer / 辅助工具的 LLM token 消耗。
        
        call_agent、review_finding、cross_validate 等工具内部发起的
        LLM 调用不会经过 record_assistant，需要调用此方法将 tokens 
        累加到父 trajectory 中，确保 total_usage 反映真实消耗。
        
        Args:
            usage: token 消耗 {prompt_tokens, completion_tokens, total_tokens}
        """
        if usage:
            for k in self.sub_usage:
                self.sub_usage[k] = self.sub_usage.get(k, 0) + usage.get(k, 0)
            self._auto_save()

    def record_assistant(self, msg: dict, model: str = None, usage: dict = None):
        """记录 assistant 消息。

        msg 可能同时包含：
        - content: 思考内容 (thought)
        - reasoning_content: 推理过程
        - tool_calls: 要执行的动作 (actions)

        额外参数：
        - model: 产生该响应的模型名
        - usage: token 消耗 {prompt_tokens, completion_tokens, total_tokens}
        """
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content")

        thought_parts = []
        if reasoning:
            thought_parts.append(f"[推理过程]\n{reasoning}")
        if content:
            thought_parts.append(f"[回复]\n{content}")

        if thought_parts:
            step = {
                "step": self._step_counter,
                "type": "thought",
                "timestamp": datetime.now().isoformat(),
                "content": "\n\n".join(thought_parts),
            }
            if model:
                step["model"] = model
            if usage:
                step["usage"] = usage
            self._tag_step(step)
            self.steps.append(step)
            self._step_counter += 1
            self._auto_save()

        for tc in msg.get("tool_calls", []):
            func = tc.get("function", {})
            raw_args = func.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed_args = raw_args

            step = {
                "step": self._step_counter,
                "type": "action",
                "timestamp": datetime.now().isoformat(),
                "content": "",
                "tool_name": func.get("name", ""),
                "tool_arguments": parsed_args,
                "tool_call_id": tc.get("id", ""),
            }
            if model:
                step["model"] = model
            self._tag_step(step)
            self.steps.append(step)
            self._pending_actions[tc.get("id", "")] = self._step_counter
            self._step_counter += 1
            self._auto_save()

    def update_action(self, tool_call_id: str, duration_ms: int = None, sub_trajectory: str = None, sub_agent_trajectories: list = None):
        """更新已记录的 action step（补充 tool 执行后的信息）。

        Args:
            tool_call_id: 对应 action 的 tool_call_id
            duration_ms: 工具执行耗时（毫秒）
            sub_trajectory: 子 agent 轨迹文件路径
            sub_agent_trajectories: 子 agent 轨迹文件路径列表（run_subagents_parallel 使用）
        """
        for step in reversed(self.steps):
            if step.get("type") == "action" and step.get("tool_call_id") == tool_call_id:
                if duration_ms is not None:
                    step["duration_ms"] = duration_ms
                if sub_trajectory is not None:
                    step["sub_trajectory"] = sub_trajectory
                if sub_agent_trajectories is not None:
                    step["sub_agent_trajectories"] = sub_agent_trajectories
                self._auto_save()
                return True
        return False

    def record_tool(self, msg: dict):
        """记录 tool 响应（observation）。"""
        call_id = msg.get("tool_call_id", "")
        content = msg.get("content", "") or ""
        step_index = self._pending_actions.pop(call_id, None)

        step = {
            "step": self._step_counter,
            "type": "observation",
            "timestamp": datetime.now().isoformat(),
            "content": content,
            "tool_call_id": call_id,
        }
        if step_index is not None:
            step["action_step"] = step_index

        if not self.session_id:
            cleaned = content.strip().strip('"').strip("'")
            if re.match(r'^\d{8}_\d{6}_[a-z0-9]+$', cleaned):
                self.session_id = cleaned
            else:
                try:
                    data = json.loads(content)
                    if isinstance(data, dict):
                        sid = data.get("session_id") or data.get("id")
                        if sid and len(str(sid)) >= 8:
                            self.session_id = str(sid)
                except (json.JSONDecodeError, TypeError) as e:
                    logger.debug("解析 step content JSON 失败: %s", e)

        self._tag_step(step)
        self.steps.append(step)
        self._step_counter += 1
        self._auto_save()

    def record_error(self, error: Exception):
        """记录错误事件。"""
        step = {
            "step": self._step_counter,
            "type": "error",
            "timestamp": datetime.now().isoformat(),
            "content": str(error),
        }
        self._tag_step(step)
        self.steps.append(step)
        self._auto_save()
        self._step_counter += 1

    def mark_ended(self):
        if self._ended_at is None:
            self._ended_at = datetime.now().isoformat()

    def to_dict(self) -> dict:
        self.mark_ended()
        run_indices = set(s.get("run_index") for s in self.steps if s.get("run_index") is not None)
        stats = {
            "total_steps": len(self.steps),
            "thoughts": sum(1 for s in self.steps if s["type"] == "thought"),
            "actions": sum(1 for s in self.steps if s["type"] == "action"),
            "observations": sum(1 for s in self.steps if s["type"] == "observation"),
            "errors": sum(1 for s in self.steps if s["type"] == "error"),
        }
        if run_indices:
            stats["runs"] = sorted(run_indices)
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for s in self.steps:
            u = s.get("usage")
            if u:
                for k in total_usage:
                    total_usage[k] = total_usage.get(k, 0) + u.get(k, 0)
        for k in total_usage:
            total_usage[k] = total_usage.get(k, 0) + self.sub_usage.get(k, 0)
        return {
            "session_id": self.session_id or "",
            "model": self.model,
            "document": self.document,
            "started_at": self._started_at,
            "ended_at": self._ended_at or "",
            "stats": stats,
            "total_usage": total_usage,
            "llm_usage": total_usage,
            "vl_usage": self.vl_usage,
            "sub_usage": self.sub_usage,
            "trajectory": self.steps,
        }

    def resolve_save_path(self, base_dir: str = None) -> Optional[str]:
        if self._filepath:
            return self._filepath
        if self.session_id:
            d = Path(base_dir) if base_dir else _sessions_dir()
            d.mkdir(parents=True, exist_ok=True)
            import uuid as _uuid
            suffix = _uuid.uuid4().hex[:8]
            self._filepath = str(d / f"{self.session_id}_sub_{suffix}.json")
            return self._filepath
        return None

    def _auto_save(self):
        if not self.auto_save or not self.session_id:
            return
        if self._filepath is None and self.session_id:
            sessions_dir = _sessions_dir()
            sessions_dir.mkdir(exist_ok=True)
            self._filepath = str(sessions_dir / f"{self.session_id}_trajectory.json")
        if self._filepath:
            try:
                data = self.to_dict()
                Path(self._filepath).write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8"
                )
            except Exception as e:
                logger.warning("轨迹保存失败 %s: %s", self._filepath, e)

    def save(self, filepath: str = None) -> Optional[str]:
        self.mark_ended()
        if filepath is None and self.session_id:
            sessions_dir = _sessions_dir()
            sessions_dir.mkdir(exist_ok=True)
            filepath = str(sessions_dir / f"{self.session_id}_trajectory.json")
        elif filepath is None:
            return None
        if not filepath or filepath.strip() == "":
            return None

        self._filepath = filepath
        try:
            data = self.to_dict()
            Path(filepath).write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            return filepath
        except Exception as e:
            print(f"[Trajectory] Save failed: {e}")
            return None

    def load(self, filepath: str) -> bool:
        try:
            data = json.loads(Path(filepath).read_text(encoding="utf-8"))
            self.session_id = data.get("session_id", "")
            self.model = data.get("model", "")
            self.document = data.get("document", "")
            self._started_at = data.get("started_at", "")
            self._ended_at = data.get("ended_at", "")
            self.steps = data.get("trajectory", [])
            self._step_counter = len(self.steps)
            loaded_sub = data.get("sub_usage")
            if isinstance(loaded_sub, dict):
                for k in self.sub_usage:
                    self.sub_usage[k] = loaded_sub.get(k, 0)
            loaded_vl = data.get("vl_usage")
            if isinstance(loaded_vl, dict):
                for k in self.vl_usage:
                    self.vl_usage[k] = loaded_vl.get(k, 0)
            return True
        except Exception:
            return False

    def merge(self, other: "TrajectoryRecorder") -> "TrajectoryRecorder":
        merged = TrajectoryRecorder(
            session_id=self.session_id or other.session_id,
            model=self.model,
            document=self.document or other.document,
        )
        merged._started_at = min(self._started_at, other._started_at) if self._started_at and other._started_at else (self._started_at or other._started_at)
        merged.steps = self.steps + other.steps
        merged._step_counter = len(merged.steps)
        for k in self.vl_usage:
            merged.vl_usage[k] = self.vl_usage.get(k, 0) + other.vl_usage.get(k, 0)
        for k in self.sub_usage:
            merged.sub_usage[k] = self.sub_usage.get(k, 0) + other.sub_usage.get(k, 0)
        return merged

    @property
    def total_usage(self) -> dict:
        """LLM token 消耗（主 Agent + 子 Agent/工具调用，不含 VL 模型）"""
        u = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for s in self.steps:
            step_u = s.get("usage")
            if step_u:
                for k in u:
                    u[k] = u.get(k, 0) + step_u.get(k, 0)
        for k in u:
            u[k] = u.get(k, 0) + self.sub_usage.get(k, 0)
        return u

    @property
    def all_usage(self) -> dict:
        """总 token 消耗（LLM + VL）"""
        llm = self.total_usage
        vl = self.vl_usage
        return {
            "prompt_tokens": llm.get("prompt_tokens", 0) + vl.get("prompt_tokens", 0),
            "completion_tokens": llm.get("completion_tokens", 0) + vl.get("completion_tokens", 0),
            "total_tokens": llm.get("total_tokens", 0) + vl.get("total_tokens", 0),
        }

    @property
    def total_duration_ms(self) -> int:
        return sum(s.get("duration_ms", 0) for s in self.steps if s.get("duration_ms"))


def extract_from_messages(messages: list, session_id: str = None, model: str = None) -> TrajectoryRecorder:
    recorder = TrajectoryRecorder(session_id=session_id, model=model)

    for msg in messages:
        role = msg.get("role", "")
        if role == "system" or role == "user":
            continue
        if role == "assistant":
            recorder.record_assistant(msg)
        elif role == "tool":
            recorder.record_tool(msg)
        elif role == "system" and "Error" in (msg.get("content", "")):
            recorder.record_error(Exception(msg.get("content", "")))

    if not recorder.session_id:
        sid = _find_session_id_in_messages(messages)
        if sid:
            recorder.session_id = sid

    return recorder


def save_trajectory(messages: list, session_id: str = None, model: str = None, filepath: str = None) -> Optional[str]:
    recorder = extract_from_messages(messages, session_id=session_id, model=model)
    return recorder.save(filepath=filepath)
