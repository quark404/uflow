#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
for bucket in robot_lab robot_lab2; do
  findmnt -n -o OPTIONS --mountpoint "/horizon-bucket/$bucket" | tr ',' '\n' | grep -qx ro
done
test ! -e /jfs-public
source deployment/5090/submit/cluster_storage.sh
export USER=juice LOGNAME=juice
export PYTHONPATH="$HOME/runtime:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=2
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export JUICE_MIN_FREE_GPU_GIB=28
export JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small
export JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224
python -m pip install --no-index --no-deps --target "$HOME/runtime" /offline/*.whl
run_dir="/job_data/juice_train/$JUICE_RUN_NAME"
test ! -e "$run_dir/recipe"
mkdir -p "$run_dir"
finish() {
  status=$?
  trap - EXIT
  kill "${monitor_pid:-}" 2>/dev/null || true
  printf '{"exit_code": %s}\n' "$status" > "$run_dir/process_exit.json"
  exit "$status"
}
trap finish EXIT
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw \
  --format=csv -lms 1000 > "$run_dir/gpu.csv" &
monitor_pid=$!
state_args=(--state joint)
if [[ "${ROBOT_DATASET:-robotwin2}" == abc130k ]]; then
  state_args=()
fi
episode_args=()
if [[ "${ROBOT_EPISODES:-4}" != full ]]; then
  episode_args=(--episodes-per-source "${ROBOT_EPISODES:-4}")
fi
cache_args=()
if [[ -n "${ROBOT_TASK_CACHE_DIR:-}" ]]; then
  cache_args=(--task-cache-dir "$ROBOT_TASK_CACHE_DIR")
fi
timeout --signal=TERM --kill-after=60s "${ROBOT_TIMEOUT_SECONDS:-3600}s" python -m deployment.5090.submit.launcher robotwin \
  --dataset "${ROBOT_DATASET:-robotwin2}" --action "${ROBOT_ACTION:?}" "${state_args[@]}" \
  --stage "${ROBOT_STAGE:-posttrain}" --gpus 2 --run-name "$JUICE_RUN_NAME" \
  "${episode_args[@]}" "${cache_args[@]}" \
  --set num_steps=10 micro_batch_size=8 grad_accum_steps=8 \
  data_preparation_ranks=32 data_preparation_threads=16 num_workers=16 prefetch=32 \
  validation_every=5 validation_vqa_samples=20 validation_trajectory_episodes=5 \
  ckpt_every=10 save_keep=1 'ckpt_milestones=[10]' "$@"
