#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RUN_NAME="${RUN_NAME:-bucket_999m_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo 'RUN_NAME must contain only letters, digits, underscores and hyphens.' >&2
  exit 2
fi
if [[ -e /jfs-public ]] || ! mountpoint -q /juice-output; then
  echo 'Do not mount JFS; explicitly mount a writable local directory at /juice-output.' >&2
  exit 2
fi
export RUN_ROOT="/juice-output/$RUN_NAME"
mkdir "$RUN_ROOT"
export HOME=/tmp
export HF_HOME="$RUN_ROOT/hf-cache"
export XDG_CACHE_HOME="$RUN_ROOT/cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 JUICE_MIN_FREE_GPU_GIB=30
export JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small
export JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224

finish() {
  status=$?
  trap - EXIT
  printf '{"exit_code": %s}\n' "$status" > "$RUN_ROOT/process_exit.json"
  exit "$status"
}
trap finish EXIT

cp training_submit/5090/configs/mixed_1b_bucket_smoke.yaml "$RUN_ROOT/requested_config.yaml"
cp training_submit/5090/trajectory_tasks/abc130k_va_bucket_smoke.yaml "$RUN_ROOT/task_rules.yaml"
cp data/trajectory_datasets/abc130k_wam.yaml "$RUN_ROOT/trajectory_source.yaml"
python training_submit/5090/preflight.py "$RUN_ROOT/runtime.json" 2>&1 | tee "$RUN_ROOT/preflight.log"
python -m scripts.train.train --config training_submit/5090/configs/mixed_1b_bucket_smoke.yaml --dry-run \
  --set "output_dir=$RUN_ROOT" run_name=train > "$RUN_ROOT/preflight.json"
timeout --signal=TERM --kill-after=60s 1200s \
  python -m scripts.train.train --config training_submit/5090/configs/mixed_1b_bucket_smoke.yaml \
    --set "output_dir=$RUN_ROOT" run_name=train 2>&1 | tee "$RUN_ROOT/console.log"
python - "$RUN_ROOT/train/result.json" <<'PY'
import json
from pathlib import Path
import sys

result = json.loads(Path(sys.argv[1]).read_text())
if result["step"] != 16 or result["reason"] != "num_steps":
    raise RuntimeError(f"Bucket smoke did not complete 16 steps: {result}")
PY
