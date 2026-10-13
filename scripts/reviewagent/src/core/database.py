import logging
import json
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

_project_root = Path(__file__).resolve().parent.parent.parent
DB_PATH = None
_local = threading.local()


def get_db_path():
    if DB_PATH is not None:
        return DB_PATH
    data_dir = os.environ.get("DATA_DIR")
    if data_dir:
        p = Path(data_dir) / "reviewagent.db"
    else:
        p = _project_root / "data" / "reviewagent.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def get_conn():
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(get_db_path(), check_same_thread=False)
        _local.conn.row_factory = sqlite3.Row
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA busy_timeout=5000")
    return _local.conn


def init_db():
    conn = get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            document TEXT DEFAULT '',
            doc_path TEXT DEFAULT '',
            status TEXT DEFAULT 'created',
            created_at TEXT DEFAULT '',
            model TEXT DEFAULT '',
            task_id TEXT DEFAULT '',
            report_name TEXT DEFAULT '',
            finding_count INTEGER DEFAULT 0,
            findings TEXT DEFAULT '[]',
            content_saved INTEGER DEFAULT 0,
            content_file TEXT DEFAULT '',
            updated_at TEXT DEFAULT '',
            is_training INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            title TEXT DEFAULT '',
            status TEXT DEFAULT 'pending',
            deps TEXT DEFAULT '[]',
            result TEXT DEFAULT '',
            session_id TEXT DEFAULT '',
            created_at TEXT DEFAULT '',
            updated_at TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS external_tasks (
            job_id TEXT PRIMARY KEY,
            status TEXT DEFAULT 'pending',
            progress TEXT DEFAULT '{}',
            created_at TEXT DEFAULT '',
            updated_at TEXT DEFAULT '',
            heartbeat_at TEXT DEFAULT '',
            result TEXT DEFAULT '{}',
            report_path TEXT DEFAULT '',
            error TEXT DEFAULT '',
            error_message TEXT DEFAULT '',
            completed_at TEXT DEFAULT '',
            llm_tokens INTEGER DEFAULT 0,
            vl_tokens INTEGER DEFAULT 0,
            source_job_id TEXT DEFAULT ''
        );
    """)
    # migration: add token tracking columns if missing (for databases created before this update)
    columns = [row[1] for row in conn.execute("PRAGMA table_info(external_tasks)").fetchall()]
    if "llm_tokens" not in columns:
        conn.execute("ALTER TABLE external_tasks ADD COLUMN llm_tokens INTEGER DEFAULT 0")
    if "vl_tokens" not in columns:
        conn.execute("ALTER TABLE external_tasks ADD COLUMN vl_tokens INTEGER DEFAULT 0")
    if "source_job_id" not in columns:
        conn.execute("ALTER TABLE external_tasks ADD COLUMN source_job_id TEXT DEFAULT ''")
    conn.commit()


# ---- Session operations ----

def session_create_db(session_id: str, document: str = "", doc_path: str = "",
                      status: str = "created", model: str = "",
                      **kwargs) -> dict:
    init_db()
    now = datetime.now().isoformat()
    row = {
        "session_id": session_id,
        "document": document,
        "doc_path": doc_path,
        "status": status,
        "created_at": now,
        "model": model,
        "task_id": kwargs.get("task_id", ""),
        "report_name": kwargs.get("report_name", ""),
        "finding_count": kwargs.get("finding_count", 0),
        "findings": json.dumps(kwargs.get("findings", []), ensure_ascii=False),
        "content_saved": 0,
        "content_file": kwargs.get("content_file", ""),
        "updated_at": now,
        "is_training": 1 if kwargs.get("is_training") else 0,
    }
    conn = get_conn()
    conn.execute("""INSERT OR REPLACE INTO sessions
        (session_id, document, doc_path, status, created_at, model,
         task_id, report_name, finding_count, findings,
         content_saved, content_file, updated_at, is_training)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        tuple(row.values()))
    conn.commit()
    return row


def session_update_db(session_id: str, **kwargs) -> bool:
    init_db()
    conn = get_conn()
    row = conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    if row is None:
        return False
    row = dict(row)
    row["updated_at"] = datetime.now().isoformat()
    for k, v in kwargs.items():
        if k == "findings":
            row["findings"] = json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
            row["finding_count"] = len(v) if isinstance(v, list) else 0
        elif k == "is_training":
            row["is_training"] = 1 if v else 0
        elif k == "content_saved":
            row["content_saved"] = 1 if v else 0
        else:
            row[k] = v
    conn.execute("""UPDATE sessions SET
        document=?, doc_path=?, status=?, model=?, task_id=?, report_name=?,
        finding_count=?, findings=?, content_saved=?, content_file=?,
        updated_at=?, is_training=?
        WHERE session_id=?""",
        (row["document"], row["doc_path"], row["status"], row["model"],
         row["task_id"], row["report_name"], row["finding_count"],
         row["findings"], row["content_saved"], row["content_file"],
         row["updated_at"], row["is_training"], session_id))
    conn.commit()
    return True


def session_get_db(session_id: str) -> Optional[dict]:
    init_db()
    row = get_conn().execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["findings"] = json.loads(d.get("findings", "[]"))
    return d


def session_list_db(limit: int = 50) -> list:
    init_db()
    rows = get_conn().execute(
        "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["findings"] = json.loads(d.get("findings", "[]"))
        result.append(d)
    return result


# ---- Task operations ----

def task_create_db(task_id: str, title: str = "", status: str = "pending",
                   deps: list = None, result: str = "", session_id: str = "",
                   **kwargs) -> dict:
    init_db()
    now = datetime.now().isoformat()
    row = {
        "id": task_id,
        "title": title,
        "status": status,
        "deps": json.dumps(deps or [], ensure_ascii=False),
        "result": result,
        "session_id": session_id,
        "created_at": now,
        "updated_at": now,
    }
    conn = get_conn()
    conn.execute("""INSERT OR REPLACE INTO tasks
        (id, title, status, deps, result, session_id, created_at, updated_at)
        VALUES (?,?,?,?,?,?,?,?)""",
        tuple(row.values()))
    conn.commit()
    return row


def task_update_db(task_id: str, **kwargs) -> bool:
    init_db()
    conn = get_conn()
    row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
    if row is None:
        return False
    row = dict(row)
    row["updated_at"] = datetime.now().isoformat()
    for k, v in kwargs.items():
        if k == "deps":
            row["deps"] = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
        elif k == "result":
            row["result"] = str(v)[:2000]
        else:
            row[k] = v
    conn.execute("""UPDATE tasks SET
        title=?, status=?, deps=?, result=?, session_id=?, updated_at=?
        WHERE id=?""",
        (row["title"], row["status"], row["deps"], row["result"],
         row["session_id"], row["updated_at"], task_id))
    conn.commit()
    return True


def task_list_db(session_id: str = None) -> list:
    init_db()
    if session_id:
        rows = get_conn().execute(
            "SELECT * FROM tasks WHERE session_id=? ORDER BY created_at DESC", (session_id,)
        ).fetchall()
    else:
        rows = get_conn().execute(
            "SELECT * FROM tasks ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


# ---- External task operations ----

_heartbeat_lock = threading.Lock()


def external_task_heartbeat_db(job_id: str) -> None:
    """轻量级心跳写入：只更新 heartbeat_at 和 updated_at，跳过 SELECT + 全量 UPDATE。"""
    try:
        with _heartbeat_lock:
            conn = get_conn()
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                "UPDATE external_tasks SET heartbeat_at=?, updated_at=? WHERE job_id=?",
                (now, now, job_id),
            )
            conn.commit()
    except Exception as e:
        logger.warning("心跳写入失败 %s: %s", job_id, e)


def external_task_save_db(job_id: str, **kwargs) -> dict:
    init_db()
    conn = get_conn()
    existing = conn.execute("SELECT * FROM external_tasks WHERE job_id=?", (job_id,)).fetchone()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if existing:
        row = dict(existing)
        for k, v in kwargs.items():
            if k == "progress":
                row["progress"] = json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v
            elif k == "result":
                row["result"] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
            else:
                row[k] = v
        row["updated_at"] = now
        placeholders = ", ".join(f"{k}=?" for k in row.keys())
        conn.execute(f"UPDATE external_tasks SET {placeholders} WHERE job_id=?",
                     tuple(row.values()) + (job_id,))
    else:
        row = {
            "job_id": job_id,
            "status": kwargs.get("status", "pending"),
            "progress": json.dumps(kwargs.get("progress", {}), ensure_ascii=False),
            "created_at": now,
            "updated_at": now,
            "heartbeat_at": kwargs.get("heartbeat_at", ""),
            "result": json.dumps(kwargs.get("result", {}), ensure_ascii=False),
            "report_path": kwargs.get("report_path", ""),
            "error": kwargs.get("error", ""),
            "error_message": kwargs.get("error_message", ""),
            "completed_at": kwargs.get("completed_at", ""),
            "llm_tokens": kwargs.get("llm_tokens", 0),
            "vl_tokens": kwargs.get("vl_tokens", 0),
            "source_job_id": kwargs.get("source_job_id", ""),
        }
        conn.execute("""INSERT INTO external_tasks
            (job_id, status, progress, created_at, updated_at, heartbeat_at,
             result, report_path, error, error_message, completed_at, llm_tokens, vl_tokens, source_job_id)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            tuple(row.values()))
    conn.commit()
    return row


def external_task_load_db(job_id: str) -> Optional[dict]:
    init_db()
    row = get_conn().execute("SELECT * FROM external_tasks WHERE job_id=?", (job_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    for f in ("progress", "result"):
        try:
            d[f] = json.loads(d.get(f, "{}"))
        except (json.JSONDecodeError, TypeError):
            d[f] = {}
    return d


def external_task_list_db(status: str = None) -> list:
    init_db()
    if status:
        rows = get_conn().execute(
            "SELECT * FROM external_tasks WHERE status=? ORDER BY created_at DESC", (status,)
        ).fetchall()
    else:
        rows = get_conn().execute(
            "SELECT * FROM external_tasks ORDER BY created_at DESC"
        ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        for f in ("progress", "result"):
            try:
                d[f] = json.loads(d.get(f, "{}"))
            except (json.JSONDecodeError, TypeError):
                d[f] = {}
        result.append(d)
    return result


def external_task_cleanup_stale_db() -> None:
    init_db()
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM external_tasks WHERE status IN ('running', 'reviewing', 'pending')"
    ).fetchall()
    now = datetime.now()
    cleaned = 0
    for r in rows:
        d = dict(r)
        hb = d.get("heartbeat_at", "")
        created = d.get("created_at", "")
        job_id = d["job_id"]

        # 计算任务已运行时间
        age_seconds = None
        if created:
            try:
                ct = datetime.strptime(created, "%Y-%m-%d %H:%M:%S")
                age_seconds = (now - ct).total_seconds()
            except ValueError:
                pass

        # 超过 60 分钟的 running 任务直接清理
        if age_seconds is not None and age_seconds > 3600:
            conn.execute(
                "UPDATE external_tasks SET status='stale', error_message='Timeout: exceeded 60 minutes', updated_at=? WHERE job_id=?",
                (now.strftime("%Y-%m-%d %H:%M:%S"), job_id)
            )
            cleaned += 1
            continue

        if hb:
            try:
                hbt = datetime.strptime(hb, "%Y-%m-%d %H:%M:%S")
                if (now - hbt).total_seconds() > 3600:
                    conn.execute(
                        "UPDATE external_tasks SET status='stale', error_message='Heartbeat timeout', updated_at=? WHERE job_id=?",
                        (now.strftime("%Y-%m-%d %H:%M:%S"), job_id)
                    )
                    cleaned += 1
            except ValueError:
                logger.debug("解析心跳时间失败 %s，跳过", hb)
        else:
            conn.execute(
                "UPDATE external_tasks SET status='stale', error_message='No heartbeat', updated_at=? WHERE job_id=?",
                (now.strftime("%Y-%m-%d %H:%M:%S"), job_id)
            )
            cleaned += 1

    if cleaned:
        conn.commit()
        logger.info("cleaned %d zombie tasks", cleaned)


def init_db_from_env():
    global DB_PATH
    data_dir = os.environ.get("DATA_DIR")
    if data_dir:
        DB_PATH = str(Path(data_dir) / "reviewagent.db")
    init_db()


def migrate_from_json_files():
    """快速从原有 JSON 文件导入数据到 SQLite（一次性迁移用）"""
    init_db()
    conn = get_conn()

    project_root = _project_root
    sessions_dir = project_root / "sessions"
    tasks_dir = project_root / "tasks"
    data_dir = os.environ.get("DATA_DIR")
    ext_tasks_dir = Path(data_dir) / "tasks" if data_dir else None

    count = {"sessions": 0, "tasks": 0, "external": 0}

    if sessions_dir.exists():
        for f in sorted(sessions_dir.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("session_id"):
                    session_create_db(**data)
                    count["sessions"] += 1
            except Exception as e:
                logger.warning("迁移 session 数据失败 %s: %s", f, e)

    if tasks_dir.exists():
        for f in sorted(tasks_dir.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("id"):
                    task_create_db(**data)
                    count["tasks"] += 1
            except Exception as e:
                logger.warning("迁移 task 数据失败 %s: %s", f, e)

    if ext_tasks_dir and ext_tasks_dir.exists():
        for f in sorted(ext_tasks_dir.glob("*.json")):
            if f.name.endswith("_messages.json"):
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("job_id"):
                    external_task_save_db(**data)
                    count["external"] += 1
            except Exception as e:
                logger.warning("迁移外部任务数据失败 %s: %s", f, e)

    return count
