#!/usr/bin/env bash
set -Eeuo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
previous=${1:?previous joint run root required}
root=${2:?new run root required}
stats="$root/stats/xyz_minmax.json"
status_file="$root/queue_exit.json"
finish() {
  local status=$?
  printf '{"exit_code":%s,"finished":"%s"}\n' "$status" "$(date -Iseconds)" > "$status_file"
}
trap finish EXIT

printf 'Waiting for joint run and XYZ statistics: %s\n' "$(date -Iseconds)"
while [[ ! -f "$previous/policy/process_exit.json" ]]; do
  pid=$(cat "$previous/launch.pid")
  if ! ps -p "$pid" -o args= | grep -Fq "$previous/source/training_submit/H20/run_robotwin2_local.sh"; then
    printf 'Joint launcher exited without a result; refusing to start.\n' >&2
    exit 1
  fi
  sleep 60
done
python - "$previous/policy/process_exit.json" "$previous/policy/smoke/result.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    process = json.load(stream)
with open(sys.argv[2]) as stream:
    result = json.load(stream)
if process["exit_code"] != 0 or result["step"] != 20000 or result["reason"] != "num_steps":
    raise SystemExit("joint run did not complete successfully; refusing to start")
PY
while [[ ! -f "$stats" ]]; do
  pid=$(cat "$root/stats/pid")
  if ! ps -p "$pid" -o args= | grep -Fq 'training_submit.H20.robotwin2_xyz_stats'; then
    printf 'Statistics process exited without a complete result; refusing to start.\n' >&2
    exit 1
  fi
  sleep 60
done
python - "$stats" "$previous/policy/smoke/validation_split.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    stats = json.load(stream)
with open(sys.argv[2]) as stream:
    validation = json.load(stream)
if stats["validation_episodes"] != validation["trajectory"] or stats["validation_seed"] != validation["seed"]:
    raise SystemExit("statistics validation exclusion mismatch; refusing to start")
PY
while ! nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits |
  awk -F, '$1 == 4 || $1 == 5 {found++; if ($2 > 1024 || $3 < 81920) bad=1}
    END {exit (found != 2 || bad)}'; do
  printf 'Waiting for GPU 4 and 5 to become free: %s\n' "$(date -Iseconds)"
  sleep 60
done

export UFLOW_GPU_DEVICES=4,5 UFLOW_STAGE=posttrain UFLOW_ACTION=eef8 UFLOW_STATE=none
export UFLOW_SOURCES=robotwin2_0 UFLOW_EPISODES_PER_SOURCE=full UFLOW_TASKS=action_policy
export UFLOW_MICRO=32 UFLOW_ACCUM=2 UFLOW_STEPS=15000 UFLOW_WARMUP_STEPS=1000
export UFLOW_NUM_WORKERS=16 UFLOW_PREFETCH=16
export UFLOW_VALIDATION_EVERY=1000 UFLOW_VALIDATION_EPISODES=100
export UFLOW_SAVE_CHECKPOINTS=true UFLOW_CKPT_EVERY=15000 UFLOW_CKPT_MILESTONES='[]'
export UFLOW_LOG_EVERY=20 UFLOW_TIMEOUT_SECONDS=86400 UFLOW_EEF8_XYZ_STATS="$stats"
printf 'Starting EEF8 training: %s\n' "$(date -Iseconds)"
bash "$repo/training_submit/H20/run_robotwin2_local.sh" "$root/policy"
python - "$root/policy/smoke/result.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
if result["step"] != 15000 or result["reason"] != "num_steps":
    raise SystemExit("EEF8 training did not complete 15000 steps")
PY
printf 'EEF8 training completed: %s\n' "$(date -Iseconds)"
