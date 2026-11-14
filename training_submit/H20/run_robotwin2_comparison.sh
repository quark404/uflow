#!/usr/bin/env bash
set -Eeuo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
source "$repo/training_submit/H20/optimization/run_paths.sh"
root=${1:-$(h20_experiment_output robotwin2_policy_vs_all)}
if [[ -e "$root" ]]; then
  printf 'Refusing to overwrite: %s\n' "$root" >&2
  exit 1
fi
mkdir -p "$root/source/training_submit" "$root/source/data"
root="$(cd "$root" && pwd)"
cp -a "$repo/juice" "$repo/scripts" "$root/source/"
cp -a "$repo/training_submit/H20" "$root/source/training_submit/"
cp -a "$repo/data/trajectory_datasets" "$root/source/data/"
cp -a "$repo/pyproject.toml" "$root/source/"

export UFLOW_GPU_DEVICES=4,5 UFLOW_STAGE=posttrain UFLOW_ACTION=eef7 UFLOW_STATE=none
export UFLOW_SOURCES=robotwin2_0 UFLOW_EPISODES_PER_SOURCE=full
export UFLOW_MICRO=32 UFLOW_ACCUM=2 UFLOW_STEPS=15000 UFLOW_WARMUP_STEPS=1000
export UFLOW_NUM_WORKERS=16 UFLOW_PREFETCH=16
export UFLOW_VALIDATION_EVERY=1000 UFLOW_VALIDATION_EPISODES=100
export UFLOW_SAVE_CHECKPOINTS=true UFLOW_CKPT_EVERY=15000 UFLOW_CKPT_MILESTONES='[]'
export UFLOW_LOG_EVERY=20 UFLOW_TIMEOUT_SECONDS=86400

printf 'Output: %s\n' "$root"
printf 'Starting policy: %s\n' "$(date -Iseconds)"
UFLOW_TASKS=action_policy bash "$root/source/training_submit/H20/run_robotwin2_local.sh" "$root/policy"
python - "$root/policy/smoke/result.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
if result["step"] != 15000 or result["reason"] != "num_steps":
    raise SystemExit("policy training did not complete 15000 steps; not starting all-task training")
PY
printf 'Starting all tasks: %s\n' "$(date -Iseconds)"
UFLOW_TASKS= bash "$root/source/training_submit/H20/run_robotwin2_local.sh" "$root/all_tasks"
printf 'Finished both runs: %s\n' "$(date -Iseconds)"
