# -*- coding: utf-8 -*-
"""SFT test 评测入口：Qwen 推理 + 生产模型语义裁判。

    cd projects/eval_compare
    python compare.py --profile base --limit 20
    python compare.py --profile sft --limit 20
"""

import argparse

from sft_eval import DEFAULT_TEST, PROFILE_OUT, run


def main():
    parser = argparse.ArgumentParser(description="SFT test 评测")
    parser.add_argument("--profile", choices=tuple(PROFILE_OUT), default="base")
    parser.add_argument("--test", default=DEFAULT_TEST)
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.profile, args.test, args.out, args.limit, args.resume, args.dry_run)


if __name__ == "__main__":
    main()
