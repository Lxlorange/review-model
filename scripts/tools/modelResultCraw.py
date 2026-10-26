# -*- coding: utf-8 -*-
"""
审查历史数据爬虫
================
目标站点: http://:26001/

原理说明
--------
该网站的表格页面本身由前端 JS 渲染，数据来自后端 JSON 接口，
因此不需要解析 HTML，直接调用接口即可 100% 保留字段对应关系：

  GET /api/svc-list                                        服务列表
  GET /<svc>/api/v1/external/review/list?limit=N&status=S  任务列表(表格数据源)
  GET /<svc>/api/v1/external/review/original/<job_id>      原文   (JSON, content 字段)
  GET /<svc>/api/v1/external/review/report/<job_id>        审查报告 (Markdown 纯文本)
  GET /<svc>/api/v1/external/review/trajectory/<job_id>    trace  (JSON)

输出结构(保留表格中 job_id / 源job_id / 状态 / 文件 的对应关系)
---------------------------------------------------------------
  输出目录/
  ├── 总索引.csv                     全部服务的任务清单 + 本地文件路径
  └── <服务id>_<服务名>/
      ├── 任务清单.csv               该服务的明细(与网页表格列一一对应)
      ├── 原文/<job_id>.txt
      ├── 报告/<job_id>.md
      └── trace/<job_id>.json

用法
----
  python3 modelResultCraw.py                          # 全量抓取所有服务
  python3 modelResultCraw.py --services core prod     # 只抓指定服务
  python3 modelResultCraw.py --status completed       # 只抓 completed 状态
  python3 modelResultCraw.py --no-files               # 只抓清单, 不下载文件
  python3 modelResultCraw.py --workers 8              # 并发数(默认 6)
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL_DEFAULT = "http://:26001"

# 网页表格列 -> 接口字段, 抓取的 CSV 保持同样的列序
LIST_COLUMNS = [
    "created_at", "job_id", "source_job_id", "status",
    "progress", "has_original", "report_available", "trajectory_available",
    "completed_at", "updated_at", "error_message", "report_path",
]


def make_session() -> requests.Session:
    """带自动重试的会话"""
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=1.0,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset(["GET"]))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "review-history-crawler/1.0"})
    return s


def get_services(sess, base):
    r = sess.get(f"{base}/api/svc-list", timeout=30)
    r.raise_for_status()
    return r.json().get("services", [])


def get_job_list(sess, base, svc_id, status=None, limit=5000):
    """拉取某服务的任务列表. limit 调大即可, offset 参数服务端不支持."""
    qs = f"limit={limit}"
    if status:
        qs += f"&status={status}"
    r = sess.get(f"{base}/{svc_id}/api/v1/external/review/list?{qs}", timeout=60)
    r.raise_for_status()
    return r.json().get("items", [])


def fmt_progress(p):
    p = p or {}
    if p.get("percent") is not None:
        return f"{p['percent']}%"
    if p.get("completed") is not None:
        return f"{p.get('completed')}/{p.get('total')}"
    return "-"


def fetch_one_file(sess, base, svc_id, job_id, kind):
    """
    下载单个文件. kind: original / report / trajectory
    返回 (相对路径建议, 文本内容); 失败返回 (None, None)
    """
    url = f"{base}/{svc_id}/api/v1/external/review/{kind}/{job_id}"
    try:
        r = sess.get(url, timeout=120)
        if not r.ok:
            return None, None
        if kind == "original":                      # JSON 包装, 取 content
            text = r.json().get("content", "")
            return f"原文/{job_id}.txt", text
        if kind == "report":                        # 纯 Markdown 文本
            return f"报告/{job_id}.md", r.text
        # trajectory: 原始 JSON, 美化后保存便于阅读
        data = r.json()
        return f"trace/{job_id}.json", json.dumps(data, ensure_ascii=False, indent=2)
    except Exception:
        return None, None


def save_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def crawl_service(sess, base, svc, args, out_root: Path):
    svc_id, svc_name = svc["id"], svc.get("name", svc["id"])
    safe_name = "".join(c if c not in r'\/:*?"<>|' else "_" for c in svc_name)
    svc_dir = out_root / f"{svc_id}_{safe_name}"

    items = get_job_list(sess, base, svc_id, status=args.status)
    print(f"[{svc_id}] 任务数: {len(items)}")

    # ---- 任务清单 CSV (列与网页表格一一对应) ----
    rows = []
    for it in items:
        row = {k: it.get(k, "") for k in LIST_COLUMNS}
        row["progress"] = fmt_progress(it.get("progress"))
        rows.append(row)

    # ---- 下载关联文件 ----
    if not args.no_files:
        tasks = []  # (job_id, kind)
        for it in items:
            jid = it.get("job_id")
            if not jid:
                continue
            if it.get("has_original"):
                tasks.append((jid, "original"))
            if it.get("report_available"):
                tasks.append((jid, "report"))
            if it.get("trajectory_available"):
                tasks.append((jid, "trajectory"))

        print(f"[{svc_id}] 待下载文件: {len(tasks)} 个 "
              f"(并发 {args.workers})")
        done, fail = 0, 0
        file_map = {}  # (job_id, kind) -> 相对路径

        def work(t):
            jid, kind = t
            rel, text = fetch_one_file(sess, base, svc_id, jid, kind)
            return jid, kind, rel, text

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(work, t): t for t in tasks}
            for fut in as_completed(futs):
                jid, kind, rel, text = fut.result()
                if rel and text is not None:
                    save_text(svc_dir / rel, text)
                    file_map[(jid, kind)] = rel
                    done += 1
                else:
                    fail += 1
                if (done + fail) % 50 == 0:
                    print(f"[{svc_id}] 进度 {done + fail}/{len(tasks)}")
        print(f"[{svc_id}] 下载完成: 成功 {done}, 失败 {fail}")

        # 把本地文件路径回填到清单, 对应关系落到磁盘
        for row in rows:
            jid = row["job_id"]
            row["原文文件"] = file_map.get((jid, "original"), "")
            row["报告文件"] = file_map.get((jid, "report"), "")
            row["trace文件"] = file_map.get((jid, "trajectory"), "")

    # ---- 写该服务清单 ----
    svc_dir.mkdir(parents=True, exist_ok=True)
    cols = LIST_COLUMNS + (["原文文件", "报告文件", "trace文件"]
                           if not args.no_files else [])
    list_path = svc_dir / "任务清单.csv"
    with open(list_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # 返回总行(带服务信息)供总索引使用
    for row in rows:
        row["_svc_id"] = svc_id
        row["_svc_name"] = svc_name
    return rows


def main():
    ap = argparse.ArgumentParser(description="审查历史数据爬虫")
    ap.add_argument("--base-url", default=BASE_URL_DEFAULT)
    default_out = Path(__file__).resolve().parents[2] / "data" / "inputs" / "review_data"
    ap.add_argument("--out", default=str(default_out), help="输出目录")
    ap.add_argument("--services", nargs="*", default=None,
                    help="只抓指定服务 id, 如: --services core prod")
    ap.add_argument("--status", default=None,
                    help="按状态过滤: completed/running/pending/failed/stale")
    ap.add_argument("--no-files", action="store_true",
                    help="只抓任务清单, 不下载原文/报告/trace")
    ap.add_argument("--workers", type=int, default=6, help="下载并发数")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    sess = make_session()
    t0 = time.time()

    services = get_services(sess, base)
    print(f"发现 {len(services)} 个服务: "
          + ", ".join(f"{s['id']}({s.get('name','')})" for s in services))
    if args.services:
        services = [s for s in services if s["id"] in args.services]
        print(f"本次抓取: {[s['id'] for s in services]}")

    all_rows = []
    for svc in services:
        try:
            all_rows.extend(crawl_service(sess, base, svc, args, out_root))
        except Exception as e:
            print(f"[{svc['id']}] 抓取失败: {e}", file=sys.stderr)

    # ---- 总索引.csv ----
    if all_rows:
        cols = (["服务id", "服务名称"] + LIST_COLUMNS +
                (["原文文件", "报告文件", "trace文件"] if not args.no_files else []))
        idx_path = out_root / "总索引.csv"
        with open(idx_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in all_rows:
                out = {"服务id": row.pop("_svc_id"), "服务名称": row.pop("_svc_name")}
                out.update(row)
                w.writerow(out)
        print(f"\n总索引: {idx_path}  (共 {len(all_rows)} 条任务)")

    print(f"全部完成, 耗时 {time.time() - t0:.1f}s, 输出目录: {out_root.resolve()}")


if __name__ == "__main__":
    main()