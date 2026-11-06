#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RUN_NAME="${RUN_NAME:-full_999m_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo 'RUN_NAME must contain only letters, digits, underscores and hyphens.' >&2
  exit 2
fi
RUN_PARENT=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/5090
export RUN_ROOT="$RUN_PARENT/$RUN_NAME"
mkdir -p "$RUN_PARENT"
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
  python training_submit/5090/analyze_loss.py "$RUN_ROOT" || true
  exit "$status"
}
trap finish EXIT

cp training_submit/5090/configs/mixed_1b_full.yaml "$RUN_ROOT/requested_config.yaml"
cp training_submit/5090/trajectory_tasks/abc130k_va_full.yaml "$RUN_ROOT/task_rules.yaml"
if [[ -f /opt/juice-requirements.txt ]]; then
  cp /opt/juice-requirements.txt "$RUN_ROOT/requirements.txt"
fi
python training_submit/5090/preflight.py "$RUN_ROOT/runtime.json" 2>&1 | tee "$RUN_ROOT/preflight.log"
python -m scripts.train.train --config training_submit/5090/configs/mixed_1b_full.yaml --dry-run \
  --set "output_dir=$RUN_ROOT" run_name=train > "$RUN_ROOT/preflight.json"
timeout --signal=TERM --kill-after=60s 11400s \
  python -m scripts.train.train --config training_submit/5090/configs/mixed_1b_full.yaml \
    --set "output_dir=$RUN_ROOT" run_name=train 2>&1 | tee "$RUN_ROOT/console.log"
