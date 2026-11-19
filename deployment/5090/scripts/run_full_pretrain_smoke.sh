#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export USER="${USER:-juice}" LOGNAME="${LOGNAME:-juice}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd "$(dirname "$0")/../../.."
run_name="${1:?Provide a unique run name}"
task_cache_dir="${2:?Provide the published bucket trajectory task index directory}"
[[ "$task_cache_dir" == /horizon-bucket/* ]] || { echo "Trajectory task indexes must be read from bucket" >&2; exit 1; }
python -u -m deployment.5090.submit.launcher robotwin \
  --stage pretrain --action eef8 --state none --gpus 2 --run-name "$run_name" \
  --task-cache-dir "$task_cache_dir" \
  --merged-catalog /horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_catalog/merged_20261117T125000Z/catalog.sqlite \
  --eef8-xyz-stats /horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/xyz_minmax/robotwin_pretrain/v2_20261115/pretrain.yaml \
  --set num_steps=500 micro_batch_size=8 grad_accum_steps=16 num_workers=16 prefetch=32 \
  validation_every=250 ckpt_every=250 'ckpt_milestones=[250,500]' save_keep=2 \
  tensorboard=true tensorboard_dir=/job_tboard log_every=1
