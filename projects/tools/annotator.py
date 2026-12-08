# -*- coding: utf-8 -*-
"""网页标注器：把 findings 和原文并排展示，专家逐条判定。

    python -m projects.tools.annotator --findings x.jsonl --docs data/inputs/review
    python -m projects.tools.annotator --findings x.jsonl --docs data/inputs/review --port 8770

左栏原文（问题处高亮），右栏 findings。判定写入同目录 annotate.json，
`/export` 导出 xlsx。只依赖标准库 + openpyxl。
"""

from __future__ import annotations

import argparse
import html
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]

LABELS = ("真问题", "误报", "转换误差", "不确定")


def find_text(docs_dir: Path, doc_id: str) -> str:
    for suffix in (".docx", ".md", ".txt"):
        candidate = docs_dir / f"{doc_id}{suffix}"
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="ignore")
    return ""


def build_page(items: list[dict], docs_dir: Path, state_path: Path) -> str:
    state = {}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}

    cards = []
    for index, item in enumerate(items):
        doc_id = item.get("doc_id") or item.get("job_id") or ""
        text = find_text(docs_dir, doc_id)
        start = int(item.get("char_start") or item.get("char_offset") or 0)
        end = int(item.get("char_end") or (start + len(item.get("original_text") or "")))
        left = max(0, start - 220)
        right = min(len(text), end + 220)
        piece = text[left:right] if text else ""
        ms, me = start - left, end - left
        before = html.escape(piece[:ms])
        marked = html.escape(piece[ms:me])
        after = html.escape(piece[me:])
        key = item.get("sample_id") or f"{doc_id}:{start}:{item.get('skill_used','')}"
        chosen = state.get(key, "")
        buttons = "".join(
            f'<button class="lab{" on" if chosen == label else ""}" '
            f'data-key="{html.escape(key)}" data-label="{html.escape(label)}">'
            f'{html.escape(label)}</button>'
            for label in LABELS)
        cards.append(f"""
<article class="card" data-key="{html.escape(key)}">
  <header>
    <span class="idx">#{index + 1}</span>
    <span class="skill">{html.escape(str(item.get('skill_used') or ''))}</span>
    <span class="doc">{html.escape(doc_id[:28])}</span>
    <span class="agree">{html.escape(str(item.get('agreement') or ''))}</span>
  </header>
  <div class="ctx">{before}<mark>{marked}</mark>{after}</div>
  <div class="claim">
    <div class="label">模型指出的问题</div>
    <p>{html.escape(str(item.get('problem') or ''))}</p>
    <div class="label">修改建议</div>
    <p class="muted">{html.escape(str(item.get('suggestion') or '')[:300])}</p>
  </div>
  <footer>{buttons}
    <input class="note" placeholder="备注（可选）" value="{html.escape(state.get(key + ':note', ''))}">
  </footer>
</article>""")

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>审查结果标注</title>
<style>
:root {{ color-scheme: light; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
        background:#f6f7f9; color:#1f2328; }}
header.bar {{ position:sticky; top:0; z-index:9; background:#fff;
  border-bottom:1px solid #d8dde3; padding:10px 16px; display:flex; gap:14px;
  align-items:center; flex-wrap:wrap; }}
header.bar h1 {{ font-size:15px; margin:0; font-weight:600; }}
.progress {{ font-variant-numeric:tabular-nums; color:#57606a; }}
main {{ max-width:1080px; margin:0 auto; padding:16px; }}
.card {{ background:#fff; border:1px solid #d8dde3; border-radius:8px;
         margin-bottom:12px; overflow:hidden; }}
.card header {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap;
  padding:8px 12px; background:#f6f8fa; border-bottom:1px solid #eaeef2;
  font-size:12px; color:#57606a; }}
.idx {{ font-weight:600; color:#1f2328; }}
.skill {{ background:#ddf4ff; color:#0969da; padding:1px 6px; border-radius:4px; }}
.agree {{ background:#fff8c5; color:#7d4e00; padding:1px 6px; border-radius:4px; }}
.ctx {{ padding:12px; white-space:pre-wrap; word-break:break-word;
        font-family:ui-monospace,"Cascadia Mono",Consolas,monospace; font-size:13px;
        line-height:1.75; max-height:260px; overflow:auto; background:#fcfcfd; }}
mark {{ background:#ffe58f; padding:0 2px; border-radius:2px; font-weight:600; }}
.claim {{ padding:10px 12px 0; }}
.label {{ font-size:11px; color:#8c959f; margin-top:6px; }}
.claim p {{ margin:2px 0 0; }}
.muted {{ color:#57606a; }}
footer {{ display:flex; gap:6px; align-items:center; padding:10px 12px;
          border-top:1px solid #eaeef2; flex-wrap:wrap; }}
button.lab {{ border:1px solid #d0d7de; background:#fff; padding:4px 12px;
  border-radius:6px; cursor:pointer; font-size:13px; }}
button.lab:hover {{ background:#f3f4f6; }}
button.lab.on {{ background:#1f883d; border-color:#1f883d; color:#fff; }}
button.lab.on[data-label="误报"] {{ background:#cf222e; border-color:#cf222e; }}
button.lab.on[data-label="转换误差"] {{ background:#bf8700; border-color:#bf8700; }}
button.lab.on[data-label="不确定"] {{ background:#6e7781; border-color:#6e7781; }}
input.note {{ flex:1; min-width:200px; border:1px solid #d0d7de; border-radius:6px;
  padding:4px 8px; font-size:13px; }}
</style></head><body>
<header class="bar">
  <h1>审查结果标注</h1>
  <span class="progress" id="stat">已标 0 / {len(items)}</span>
  <button class="lab" id="filter">只看未标</button>
  <a href="/export"><button class="lab">导出 xlsx</button></a>
</header>
<main>{''.join(cards)}</main>
<script>
const KEY_PREFIX = "";
function update() {{
  const cards = document.querySelectorAll('.card');
  let done = 0;
  cards.forEach(c => {{ if (c.querySelector('.lab.on')) done++; }});
  document.getElementById('stat').textContent = `已标 ${{done}} / ${{cards.length}}`;
}}
document.addEventListener('click', async e => {{
  const btn = e.target.closest('button.lab[data-label]');
  if (!btn) return;
  const card = btn.closest('.card');
  card.querySelectorAll('button.lab').forEach(b => b.classList.remove('on'));
  btn.classList.add('on');
  const note = card.querySelector('input.note').value;
  await fetch('/save', {{ method:'POST', headers: {{'Content-Type':'application/json'}},
    body: JSON.stringify({{ key: btn.dataset.key, label: btn.dataset.label, note }}) }});
  update();
}});
document.addEventListener('change', async e => {{
  if (!e.target.classList.contains('note')) return;
  const card = e.target.closest('.card');
  const on = card.querySelector('button.lab.on');
  const key = card.dataset.key;
  await fetch('/save', {{ method:'POST', headers: {{'Content-Type':'application/json'}},
    body: JSON.stringify({{ key, label: on ? on.dataset.label : '', note: e.target.value }}) }});
}});
let filtering = false;
document.getElementById('filter').onclick = () => {{
  filtering = !filtering;
  document.getElementById('filter').textContent = filtering ? '显示全部' : '只看未标';
  document.querySelectorAll('.card').forEach(c => {{
    c.style.display = (filtering && c.querySelector('.lab.on')) ? 'none' : '';
  }});
}};
update();
</script></body></html>"""


def make_server(items, docs_dir, state_path, site_dir):
    lock = threading.Lock()

    def load_state():
        if state_path.is_file():
            try:
                return json.loads(state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def save_state(state):
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, ctype="text/html; charset=utf-8", code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = build_page(items, docs_dir, state_path).encode("utf-8")
                self._send(body)
            elif parsed.path == "/export":
                data = export_xlsx(items, load_state(), site_dir / "标注结果.xlsx")
                self._send(json.dumps({"file": str(data)}, ensure_ascii=False).encode(),
                           "application/json; charset=utf-8")
            else:
                self._send(b"not found", code=404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw.decode("utf-8", errors="replace") or "{}")
            except json.JSONDecodeError:
                payload = {}
            with lock:
                state = load_state()
                key = str(payload.get("key") or "")
                label = str(payload.get("label") or "")
                note = str(payload.get("note") or "")
                if key:
                    if label in LABELS:
                        state[key] = label
                    else:
                        state.pop(key, None)
                    if note:
                        state[key + ":note"] = note
                    else:
                        state.pop(key + ":note", None)
                    save_state(state)
            self._send(b'{"ok":true}', "application/json; charset=utf-8")

    return ThreadingHTTPServer(("127.0.0.1", make_server.port), Handler)


def export_xlsx(items, state, path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "标注"
    ws.append(["序号", "文档", "Skill", "轮数", "原文字符位置", "原文片段",
               "模型指出的问题", "修改建议", "判定", "备注"])
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
    for index, item in enumerate(items, 1):
        key = item.get("sample_id") or (
            f"{item.get('doc_id','')}:{item.get('char_start',0)}:{item.get('skill_used','')}")
        ws.append([
            index,
            item.get("doc_id") or item.get("job_id") or "",
            item.get("skill_used") or "",
            item.get("agreement") or "",
            f"{item.get('char_start')}-{item.get('char_end')}",
            (item.get("original_text") or "")[:200],
            item.get("problem") or "",
            (item.get("suggestion") or "")[:200],
            state.get(key, ""),
            state.get(key + ":note", ""),
        ])
    for i, width in enumerate([5, 28, 24, 8, 14, 60, 60, 40, 12, 24], 1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.freeze_panes = "A2"
    wb.save(path)
    return path


def load_items(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="网页标注器")
    parser.add_argument("--findings", required=True, help="finding 的 jsonl 或 json")
    parser.add_argument("--docs", required=True, help="原文目录")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--once", action="store_true", help="导出 xlsx 后退出，不启服务")
    args = parser.parse_args()

    items = load_items(Path(args.findings))
    docs_dir = Path(args.docs)
    site_dir = Path(args.findings).parent
    state_path = site_dir / "annotate.json"

    if args.once:
        out = export_xlsx(items, {}, site_dir / "待标注.xlsx")
        print(f"已导出 {len(items)} 条 -> {out}")
        return

    make_server.port = args.port
    server = make_server(items, docs_dir, state_path, site_dir)
    done = len(json.loads(state_path.read_text(encoding="utf-8"))) if state_path.is_file() else 0
    print(f"{len(items)} 条待标注，已标 {done} 条")
    print(f"打开 http://127.0.0.1:{args.port}/")
    print(f"进度保存在 {state_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n退出")


if __name__ == "__main__":
    main()