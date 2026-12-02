# -*- coding: utf-8 -*-
"""按 config.json 的 serve 段拼出 vLLM 启动命令。

    python -m projects.tools.serve           # 打印命令
    python -m projects.tools.serve --run     # 后台启动，日志写 config.serve.log
"""

import argparse
import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("config.json")


def build(serve: dict, base_name: str, lora_name: str) -> str:
    # --served-model-name 只能给 base；LoRA 名字由 --lora-modules 自带，否则两者命名冲突
    return " ".join([
        serve["vllm_bin"], "serve", serve["model_path"],
        "--served-model-name", base_name,
        "--host", serve["host"],
        "--port", str(serve["port"]),
        "--tensor-parallel-size", str(serve["tensor_parallel_size"]),
        "--gpu-memory-utilization", str(serve["gpu_memory_utilization"]),
        "--max-model-len", str(serve["max_model_len"]),
        "--enable-lora",
        "--lora-modules", f"{lora_name}={serve['adapter_path']}",
        "--max-lora-rank", str(serve["max_lora_rank"]),
        "--trust-remote-code",
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--run", action="store_true", help="后台启动")
    args = parser.parse_args()

    serve = json.loads(Path(args.config).read_text(encoding="utf-8"))["serve"]
    client = json.loads(Path(args.config).read_text(encoding="utf-8"))["client"]
    command = build(serve, client["base_model"], client["lora_model"])
    prefix = f"CUDA_VISIBLE_DEVICES={serve['cuda_visible_devices']} "

    if not args.run:
        print(prefix + command)
        return

    log = ROOT / serve["log"]
    with log.open("wb") as handle:
        process = subprocess.Popen(
            command, shell=True, cwd=ROOT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(serve["cuda_visible_devices"])},
            stdout=handle, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"started pid={process.pid} log={log}")


if __name__ == "__main__":
    main()