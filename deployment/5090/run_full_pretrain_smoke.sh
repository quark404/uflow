#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export USER="${USER:-juice}" LOGNAME="${LOGNAME:-juice}"
cd "$(dirname "$0")/../.."
run_name="${1:?Provide a unique run name}"
python -u deployment/5090/train_robotwin2.py \
  --stage pretrain --action eef8 --state none --gpus 2 --run-name "$run_name" \
  --eef8-xyz-stats /horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/xyz_minmax/robotwin_pretrain/v2_20261115/pretrain.yaml \
  --set num_steps=500 micro_batch_size=8 grad_accum_steps=8 num_workers=2 prefetch=4 \
  validation_every=250 ckpt_every=250 'ckpt_milestones=[250,500]' save_keep=2 \
  tensorboard=true tensorboard_dir=/job_tboard log_every=1
