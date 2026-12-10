# -*- coding: utf-8 -*-
"""独立的标注程序。只读 manifest.json，不依赖任何审查流水线。

    python -m projects.tools.annotator --manifest runs/r1/manifest.json
    python -m projects.tools.annotator --manifest runs/r1/manifest.json --port 8770
    python -m projects.tools.annotator --manifest runs/r1/manifest.json --pack out.zip

三种用法共用同一份代码：
  服务    逐条展示，点击判定，实时保存
  导出    把判定结果合并回 manifest，生成 xlsx
  打包    生成一个可直接发给专家的 zip（含原文、结果、启动脚本）
"""

from __future__ import annotations

import argparse
import html
import io
import json
import re
import shutil
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

LABELS = ("真问题", "误报", "转换误差", "不确定")
PAGE_MARK = re.compile(r"<!--\s*page\s*(\d+)\s*-->")


# ---------------------------------------------------------------- 数据


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (Path.cwd() / path if (Path.cwd() / path).is_file()
                                            else base.parent / path)


def collect_items(manifest: dict, manifest_path: Path) -> list[dict]:
    """把 manifest 摊平成标注项，每条带原文路径与页信息。"""
    items = []
    base = manifest_path.parent
    for entry in manifest.get("items") or []:
        if entry.get("status") != "ok":
            continue
        findings_path = resolve(base, entry.get("findings") or "")
        if not findings_path.is_file():
            continue
        payload = json.loads(findings_path.read_text(encoding="utf-8"))
        text_path = resolve(base, entry.get("parsed_text") or "")
        original_path = resolve(base, entry.get("input") or "")
        stem = Path(entry.get("input_name") or findings_path.stem).stem
        for index, finding in enumerate(payload.get("findings") or []):
            items.append({
                "doc": stem,
                "doc_index": entry.get("index"),
                "input": str(original_path),
                "text": str(text_path),
                "char_start": int(finding.get("char_offset") or 0),
                "char_end": int(finding.get("char_end") or 0),
                "skill_used": finding.get("skill_used") or "",
                "original_text": finding.get("original_text") or "",
                "problem": finding.get("problem") or "",
                "suggestion": finding.get("suggestion") or "",
                "finding_index": index,
                "sample_id": f"{stem}#{index}",
                "agreement": finding.get("agreement") or "",
                "rounds": finding.get("rounds") or [],
            })
    return items


def page_of(text: str, offset: int) -> int | None:
    """MinerU 的 Markdown 没有分页标记时返回 None。"""
    marks = [(m.start(), int(m.group(1))) for m in PAGE_MARK.finditer(text)]
    if not marks:
        return None
    page = marks[0][1]
    for position, number in marks:
        if position <= offset:
            page = number
        else:
            break
    return page


# ---------------------------------------------------------------- 页面


def build_page(items: list[dict], state: dict) -> str:
    text_cache: dict[str, str] = {}
    cards = []
    for index, item in enumerate(items):
        text = text_cache.get(item["text"])
        if text is None:
            path = Path(item["text"])
            text = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
            text_cache[item["text"]] = text
        start = item["char_start"]
        end = item["char_end"] or (start + len(item["original_text"]))
        left = max(0, start - 240)
        right = min(len(text), end + 240)
        piece = text[left:right]
        ms, me = start - left, end - left
        key = item["sample_id"]
        chosen = state.get(key, "")
        buttons = "".join(
            f'<button class="lab{" on" if chosen == label else ""}" '
            f'data-key="{html.escape(key)}" data-label="{html.escape(label)}">'
            f'{html.escape(label)}</button>'
            for label in LABELS)
        page = page_of(text, start)
        page_badge = (f'<span class="page">第 {page} 页</span>' if page else
                      '<span class="page warn">无页码</span>')
        agree = item.get("agreement") or ""
        agree_badge = (f'<span class="reflect">出现 {html.escape(agree)}</span>'
                       if agree else "")
        cards.append(f"""
<article class="card" data-key="{html.escape(key)}" data-doc="{html.escape(item['doc'])}">
  <header>
    <span class="idx">#{index + 1}</span>
    <span class="doc">{html.escape(item['doc'])}</span>
    <span class="skill">{html.escape(item['skill_used'])}</span>
    {page_badge}{agree_badge}
  </header>
  <div class="ctx">{html.escape(piece[:ms])}<mark>{html.escape(piece[ms:me])}</mark>{html.escape(piece[me:])}</div>
  <div class="claim">
    <div class="label">模型指出的问题</div><p>{html.escape(item['problem'])}</p>
    <div class="label">修改建议</div><p class="muted">{html.escape(item['suggestion'][:300])}</p>
  </div>
  <footer>{buttons}<input class="note" placeholder="备注（可选）"
    value="{html.escape(state.get(key + ':note', ''))}"></footer>
</article>""")

    docs = sorted({item["doc"] for item in items})
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>审查结果标注</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;font:14px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
     background:#f6f7f9;color:#1f2328}}
header.bar{{position:sticky;top:0;z-index:9;background:#fff;border-bottom:1px solid #d8dde3;
  padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}
header.bar h1{{font-size:15px;margin:0;font-weight:600}}
.progress{{font-variant-numeric:tabular-nums;color:#57606a}}
select{{border:1px solid #d0d7de;border-radius:6px;padding:3px 6px;font-size:13px}}
main{{max-width:1080px;margin:0 auto;padding:16px}}
.card{{background:#fff;border:1px solid #d8dde3;border-radius:8px;margin-bottom:12px;overflow:hidden}}
.card header{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:8px 12px;
  background:#f6f8fa;border-bottom:1px solid #eaeef2;font-size:12px;color:#57606a}}
.idx{{font-weight:600;color:#1f2328}}
.skill{{background:#ddf4ff;color:#0969da;padding:1px 6px;border-radius:4px}}
.page{{background:#eaeef2;padding:1px 6px;border-radius:4px}}
.page.warn{{background:#fff1e5;color:#953800}}
.reflect{{background:#e6f4ea;color:#116329;padding:1px 6px;border-radius:4px;font-weight:600}}
.ctx{{padding:12px;white-space:pre-wrap;word-break:break-word;
  font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:13px;line-height:1.75;
  max-height:240px;overflow:auto;background:#fcfcfd}}
mark{{background:#ffe58f;padding:0 2px;border-radius:2px;font-weight:600}}
.claim{{padding:8px 12px 0}}
.label{{font-size:11px;color:#8c959f;margin-top:6px}}
.claim p{{margin:2px 0 0}}
.muted{{color:#57606a}}
footer{{display:flex;gap:6px;align-items:center;padding:10px 12px;border-top:1px solid #eaeef2;
  flex-wrap:wrap}}
button.lab{{border:1px solid #d0d7de;background:#fff;padding:4px 12px;border-radius:6px;
  cursor:pointer;font-size:13px}}
button.lab:hover{{background:#f3f4f6}}
button.lab.on{{background:#1f883d;border-color:#1f883d;color:#fff}}
button.lab.on[data-label="误报"]{{background:#cf222e;border-color:#cf222e}}
button.lab.on[data-label="转换误差"]{{background:#bf8700;border-color:#bf8700}}
button.lab.on[data-label="不确定"]{{background:#6e7781;border-color:#6e7781}}
input.note{{flex:1;min-width:180px;border:1px solid #d0d7de;border-radius:6px;padding:4px 8px;
  font-size:13px}}
</style></head><body>
<header class="bar">
  <h1>审查结果标注</h1>
  <span class="progress" id="stat"></span>
  <select id="doc"><option value="">全部文档</option>
    {''.join(f'<option>{html.escape(d)}</option>' for d in docs)}</select>
  <button class="lab" id="filter">只看未标</button>
  <a href="/export"><button class="lab">导出 xlsx</button></a>
</header>
<main>{''.join(cards)}</main>
<script>
function update(){{
  const cards=[...document.querySelectorAll('.card')];
  const done=cards.filter(c=>c.querySelector('.lab.on')).length;
  document.getElementById('stat').textContent=`已标 ${{done}} / ${{cards.length}}`;
}}
document.addEventListener('click',async e=>{{
  const btn=e.target.closest('button.lab[data-label]'); if(!btn)return;
  const card=btn.closest('.card');
  const wasOn=btn.classList.contains('on');
  card.querySelectorAll('button.lab').forEach(b=>b.classList.remove('on'));
  if(wasOn){{ await send(btn.dataset.key,'',card.querySelector('input.note').value); update(); return; }}
  btn.classList.add('on');
  await send(btn.dataset.key,btn.dataset.label,card.querySelector('input.note').value);
  update();
}});
document.addEventListener('change',async e=>{{
  if(!e.target.classList.contains('note'))return;
  const card=e.target.closest('.card'); const on=card.querySelector('button.lab.on');
  await send(card.dataset.key,on?on.dataset.label:'',e.target.value);
}});
async function send(key,label,note){{
  await fetch('/save',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{key,label,note}})}});
}}
let filtering=false;
document.getElementById('filter').onclick=()=>{{
  filtering=!filtering;
  document.getElementById('filter').textContent=filtering?'显示全部':'只看未标';
  document.querySelectorAll('.card').forEach(c=>{{
    c.style.display=(filtering&&c.querySelector('.lab.on'))?'none':'';
  }});
}};
document.getElementById('doc').onchange=e=>{{
  const v=e.target.value;
  document.querySelectorAll('.card').forEach(c=>{{
    c.style.display=(!v||c.dataset.doc===v)?'':'none';
  }});
}};
update();
</script></body></html>"""


# ---------------------------------------------------------------- 服务


def make_server(items, state_path: Path, port: int):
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
            path = urlparse(self.path).path
            if path == "/":
                self._send(build_page(items, load_state()).encode("utf-8"))
            elif path == "/export":
                out = export_xlsx(items, load_state(), state_path.parent / "标注结果.xlsx")
                self._send(json.dumps({"file": str(out)}, ensure_ascii=False).encode(),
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
            key = str(payload.get("key") or "")
            label = str(payload.get("label") or "")
            note = str(payload.get("note") or "")
            with lock:
                state = load_state()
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

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


# ---------------------------------------------------------------- 导出


def export_xlsx(items: list[dict], state: dict, path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "标注"
    ws.append(["序号", "文档", "Skill", "页码", "原文位置", "原文片段",
               "模型指出的问题", "修改建议", "判定", "备注"])
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")

    text_cache = {}
    for index, item in enumerate(items, 1):
        text = text_cache.get(item["text"])
        if text is None:
            path_text = Path(item["text"])
            text = path_text.read_text(encoding="utf-8", errors="ignore") if path_text.is_file() else ""
            text_cache[item["text"]] = text
        page = page_of(text, item["char_start"]) or ""
        key = item["sample_id"]
        ws.append([
            index, item["doc"], item["skill_used"], page,
            f"{item['char_start']}-{item['char_end']}",
            item["original_text"][:200], item["problem"], item["suggestion"][:200],
            state.get(key, ""), state.get(key + ":note", ""),
        ])
    for i, width in enumerate([5, 26, 22, 7, 13, 58, 58, 38, 12, 22], 1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.freeze_panes = "A2"
    wb.save(path)
    return path


def build_pack(manifest_path: Path, out_zip: Path) -> Path:
    """把运行目录打成自包含 zip，专家解压后双击即可标注。

    只收必要文件：原始输入、解析文本、finding、manifest。
    跳过 work/ 与任何 .zip，避免把自己压进去。
    """
    run_dir = manifest_path.parent
    out_zip = out_zip.resolve()
    keep_dirs = {"inputs", "outputs"}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(run_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.resolve() == out_zip:
                continue
            if path.suffix.lower() in (".zip", ".pyc") or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(run_dir)
            if len(rel.parts) > 1 and rel.parts[0] not in keep_dirs:
                continue
            zf.write(path, rel)
        zf.writestr("启动标注.bat",
                    "@echo off\r\nchcp 65001 >nul\r\n"
                    "python -m projects.tools.annotator --manifest manifest.json\r\n"
                    "pause\r\n")
        zf.writestr("说明.txt",
                    "1. 解压到任意目录\n"
                    "2. 双击 启动标注.bat（需在 review-model 仓库根目录运行）\n"
                    "3. 浏览器打开 http://127.0.0.1:8770/\n"
                    "4. 逐条点击判定，进度自动保存到 annotate.json\n"
                    "5. 完成后点「导出 xlsx」，或把 annotate.json 发回\n")
    return out_zip


# ---------------------------------------------------------------- 入口


def main():
    parser = argparse.ArgumentParser(description="标注程序（独立，不依赖流水线）")
    parser.add_argument("--manifest", required=True, help="审查产出的 manifest.json")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--pack", default="", help="打包成 zip 后退出")
    parser.add_argument("--export", default="", help="直接导出 xlsx 后退出")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.is_file():
        raise SystemExit(f"manifest 不存在：{manifest_path}")

    manifest = load_manifest(manifest_path)
    items = collect_items(manifest, manifest_path)
    if not items:
        raise SystemExit("manifest 里没有可标注的 finding")
    state_path = manifest_path.parent / "annotate.json"

    if args.pack:
        out = build_pack(manifest_path, Path(args.pack))
        print(f"已打包 {out}（{out.stat().st_size // 1024} KB，含 {len(items)} 条）")
        return

    if args.export:
        state = {}
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
        out = export_xlsx(items, state, Path(args.export))
        print(f"已导出 {len(items)} 条 -> {out}")
        return

    done = 0
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        done = len([k for k in state if not k.endswith(":note")])
    print(f"{len(items)} 条待标注，已标 {done} 条")
    print(f"打开 http://127.0.0.1:{args.port}/")
    print(f"进度保存在 {state_path}")
    server = make_server(items, state_path, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n退出")


if __name__ == "__main__":
    main()