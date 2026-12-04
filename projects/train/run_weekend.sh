#!/usr/bin/env bash
# 周末训练-评测流水线：降 transformers → 训练 → 恢复环境 → 评测 → 分 Skill 报告
#   bash projects/train/run_weekend.sh
#   SEED=43 RUN_DIR=data/runs/train_sft_v2_seed43 OUT_DIR=data/runs/train_sft_v2_seed43/checkpoints bash projects/train/run_weekend.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

SEED=${SEED:-42}
RUN_DIR=${RUN_DIR:-data/runs/train_sft_v2}
OUT_DIR=${OUT_DIR:-$RUN_DIR/checkpoints}
LOG_DIR=data/runs/logs
mkdir -p "$LOG_DIR"
STAMP=$(date +%Y%m%d_%H%M)
LOG="$LOG_DIR/run_${STAMP}_seed${SEED}.log"
PIPFREEZE="$LOG_DIR/pipfreeze_${STAMP}.txt"
PIPCLEAN="$LOG_DIR/pipfreeze_${STAMP}.clean.txt"

pip freeze > "$PIPFREEZE"
grep -vE '^(-e |--|#)|@ file://' "$PIPFREEZE" > "$PIPCLEAN" || true

restore_env() {
  echo "[$(date '+%F %T')] restore environment"
  pip install -q --disable-pip-version-check -r "$PIPCLEAN" \
    || pip install -q --disable-pip-version-check \
         "transformers==5.22.2" "tokenizers==0.23.3" "huggingface_hub==2.4.0" \
    || true
}
trap restore_env EXIT

set_config() {
python - "$SEED" "$RUN_DIR" "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
seed, run_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
path = Path("projects/train/config.json")
config = json.loads(path.read_text(encoding="utf-8"))
config["seed"] = int(seed)
config["run_dir"] = run_dir
config["output_dir"] = out_dir
config["adapter_name_or_path"] = out_dir
path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

{
  echo "[$(date '+%F %T')] config seed=$SEED run=$RUN_DIR out=$OUT_DIR"
  set_config

  echo "[$(date '+%F %T')] prepare"
  python -m projects.train prepare

  echo "[$(date '+%F %T')] switch transformers to 5.8.0"
  pip install -q --disable-pip-version-check "transformers==5.8.0"
  python -c "import transformers; print('transformers', transformers.__version__)"

  echo "[$(date '+%F %T')] train"
  python -m projects.train train

  echo "[$(date '+%F %T')] restore environment before evaluation"
  restore_env
  python -c "import transformers, vllm; print('transformers', transformers.__version__, '| vllm', vllm.__version__)"

  echo "[$(date '+%F %T')] evaluate"
  python -m projects.train.evaluate

  echo "[$(date '+%F %T')] skill report"
  python -m projects.tools.skill_report

  echo "[$(date '+%F %T')] done"
} 2>&1 | tee -a "$LOG"
