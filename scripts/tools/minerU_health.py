# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """天枢 API 健康检查 - 多地址批量测试"""

# import json
# import sys
# import urllib.request
# import urllib.error

# BASE_URLS = [
#     "http://10.100.100.99:8000",

#     "",
#     "http://10.212.74.29:8001",

#     "http://203.205.90.105:8001",
#     "http://10.212.74.28:8001",

#     "http://220.154.140.153:8001",
#     "http://10.212.74.27:8001",

#     "http://220.154.140.205:8001",
#     "http://10.212.74.26:8001",
# ]

# HEALTH_PATH = "/api/v1/health"
# TIMEOUT = 5


# def check(base):
#     url = base.rstrip("/") + HEALTH_PATH
#     try:
#         with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
#             body = r.read().decode("utf-8", "replace")
#             try:
#                 detail = json.dumps(json.loads(body), ensure_ascii=False)
#             except ValueError:
#                 detail = body[:200]
#             return base, True, f"HTTP {r.status} {detail}"
#     except urllib.error.HTTPError as e:
#         return base, False, f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
#     except Exception as e:
#         return base, False, f"连接失败: {e}"


# def main():
#     ok = 0
#     for base in BASE_URLS:
#         base, success, msg = check(base)
#         print(f"[{'OK ' if success else 'FAIL'}] {base}{HEALTH_PATH}  {msg}")
#         ok += success

#     print(f"\n汇总: {ok}/{len(BASE_URLS)} 可用")
#     return 0 if ok == len(BASE_URLS) else 1


# if __name__ == "__main__":
#     sys.exit(main())


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import json
import os
import time
import uuid
import urllib.request
import urllib.error
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
# ==================== 全局配置区 ====================
# 1. 目标 API 地址
DEFAULT_BASE = ""

# 2. 测试文件路径（请直接在这里填写你的真实 PDF 路径，或者运行时用 -f 覆盖）
TEST_FILE_PATH = "D:/Code/ZJXK/platfrom-classify/platform-data/part06/1790040333767.pdf"

# 3. 解析引擎 (pipeline 或 vlm-engine)
DEFAULT_BACKEND = "vlm-engine"

# 4. 并发数量 (测 3 worker 就填 3)
DEFAULT_CONCURRENCY = 3
# ====================================================

def _http(method, url, body=None, headers=None, timeout=30):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        raise ConnectionError(f"{method} {url} 连接失败: {e}")

def _build_multipart(fields, files):
    boundary = "----TianShuTest" + uuid.uuid4().hex
    body = b""
    for k, v in fields.items():
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode()
        body += str(v).encode() + b"\r\n"
    for k, (filename, content, ctype) in files.items():
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="{k}"; filename="{filename}"\r\n'.encode()
        body += f"Content-Type: {ctype}\r\n\r\n".encode()
        body += content + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"

def submit_and_poll(base_url, file_bytes, filename, backend, idx):
    try:
        fields = {
            "backend": backend,
            "lang": "ch",
            "method": "auto",
            "formula_enable": "true",
            "table_enable": "true",
            "priority": "100",
        }
        body, ctype = _build_multipart(fields, {"file": (filename, file_bytes, "application/pdf")})
        
        # 1. 提交
        status, resp = _http("POST", f"{base_url}/api/v1/tasks/submit", body=body, headers={"Content-Type": ctype})
        if status != 200:
            return f"[任务{idx}] 提交失败 HTTP {status}: {resp[:100]}"
        
        task_id = json.loads(resp)["task_id"]
        print(f"[任务{idx}] 提交成功 (ID: {task_id})，开始轮询...")
        
        # 2. 轮询
        start_time = time.time()
        while time.time() - start_time < 300:  # 5分钟超时
            st, dat = _http("GET", f"{base_url}/api/v1/tasks/{task_id}")
            t_info = json.loads(dat)
            st_val = t_info.get("status")
            
            if st_val == "completed":
                # 3. 取结果
                _, r_data = _http("GET", f"{base_url}/api/v1/tasks/{task_id}/data")
                res_json = json.loads(r_data)
                base_dir = Path(__file__).resolve().parent
                out_file = base_dir / "res.json"

                with open(out_file, "w", encoding="utf-8") as f:
                    json.dump(res_json, f, ensure_ascii=False, indent=2)

                print(f"已保存到: {out_file}")
                md_len = len(res_json.get("data", {}).get("markdown", {}).get("content", ""))
                cost = time.time() - start_time
                return f"[任务{idx}] ✅ 成功! 耗时: {cost:.1f}s | markdown长度: {md_len}"
            elif st_val == "failed":
                return f"[任务{idx}] ❌ 解析失败"
            
            time.sleep(2)
        return f"[任务{idx}] ⏰ 轮询超时"
    except Exception as e:
        return f"[任务{idx}] 💥 异常: {e}"

def main():
    parser = argparse.ArgumentParser(description="MinerU VLM 引擎并发测试")
    parser.add_argument("--base", default=DEFAULT_BASE, help="API 地址")
    parser.add_argument("-f", "--file", default=TEST_FILE_PATH, help="测试文件路径 (会覆盖代码顶部的全局变量)")
    parser.add_argument("-b", "--backend", default=DEFAULT_BACKEND, help="解析引擎: pipeline 或 vlm-engine")
    parser.add_argument("-c", "--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="并发测试数量")
    args = parser.parse_args()

    # 检查文件是否存在
    if not os.path.exists(args.file):
        print(f"❌ 错误: 找不到文件 '{args.file}'")
        print("请修改代码顶部的 TEST_FILE_PATH 变量，或者使用 -f 参数指定正确路径。")
        sys.exit(1)

    print(f"--- 开始测试 {args.base} ---")
    print(f"文件: {args.file}")
    print(f"引擎: {args.backend} | 并发数: {args.concurrency}")
    
    # 读取文件
    with open(args.file, "rb") as f:
        file_bytes = f.read()
    filename = os.path.basename(args.file)

    # 并发执行
    start_total = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(submit_and_poll, args.base.rstrip("/"), file_bytes, filename, args.backend, i+1) 
                   for i in range(args.concurrency)]
        for future in futures:
            print(future.result())

    print(f"--- 测试结束，总耗时: {time.time() - start_total:.1f}s ---")

if __name__ == "__main__":
    main()