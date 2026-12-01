#!/usr/bin/env bash
set -Eeuo pipefail

repo="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo/deployment/H20/optimization/run_paths.sh"
source "$repo/scripts/launch/local_cache.sh"
root=${1:-$(h20_experiment_output robotwin2_trajectory)}
runtime_site=${UFLOW_RUNTIME_SITE:?Set UFLOW_RUNTIME_SITE to the APSW and TensorBoard dependencies}
eef_site=${UFLOW_EEF_SITE:?Set UFLOW_EEF_SITE to the Python 3.10 EEF dependencies}
image=${UFLOW_H20_IMAGE:-docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1}
gpu_devices=${UFLOW_GPU_DEVICES:-4,5}
IFS=, read -r -a devices <<< "$gpu_devices"
gpu_count=${#devices[@]}
if (( gpu_count < 1 || gpu_count > 2 )); then
  printf 'This local smoke supports one or two GPUs: %s\n' "$gpu_devices" >&2
  exit 1
fi
for device in "${devices[@]}"; do
  if ! nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits |
    awk -F, -v device="$device" '$1 == device {found=1; if ($2 > 1024 || $3 < 81920) bad=1}
      END {exit (!found || bad)}'; then
    printf 'GPU %s is occupied or lacks 80 GiB free; choose another pair.\n' "$device" >&2
    exit 1
  fi
done
if [[ -e "$root" ]]; then
  printf 'Refusing to overwrite: %s\n' "$root" >&2
  exit 1
fi
mkdir -p "$root"
root="$(cd "$root" && pwd)"
runtime="${TMPDIR:-$HOME/uflow-scratch/t}/uflow-h20-robotwin-$(id -u)-$$"
mkdir -p "$runtime"
hf_home="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$hf_home"
episodes=()
if [[ "${UFLOW_EPISODES_PER_SOURCE:-1000}" != full ]]; then
  episodes=(--episodes-per-source "${UFLOW_EPISODES_PER_SOURCE:-1000}")
fi
selection=()
extra_mounts=()
if [[ -n "${UFLOW_EEF8_XYZ_STATS:-}" ]]; then
  extra_mounts=(-v "$UFLOW_EEF8_XYZ_STATS:/eef8-xyz-stats.json:ro")
  selection+=(--eef8-xyz-stats /eef8-xyz-stats.json)
fi
if [[ -n "${UFLOW_TRAJECTORY_TASK_CACHE_DIR:-}" ]]; then
  extra_mounts+=(-v "$UFLOW_TRAJECTORY_TASK_CACHE_DIR:/trajectory-task-cache:ro")
  selection+=(--task-cache-dir /trajectory-task-cache)
fi
if [[ -n "${UFLOW_SOURCES:-}" ]]; then
  read -r -a sources <<< "$UFLOW_SOURCES"
  selection+=(--sources "${sources[@]}")
fi
if [[ -n "${UFLOW_TASKS:-}" ]]; then
  read -r -a tasks <<< "$UFLOW_TASKS"
  selection+=(--tasks "${tasks[@]}")
fi
if [[ -n "${UFLOW_TASK_WEIGHTS:-}" ]]; then
  read -r -a task_weights <<< "$UFLOW_TASK_WEIGHTS"
  selection+=(--task-weights "${task_weights[@]}")
fi
printf 'Output: %s\n' "$root"
set +e
timeout --signal=TERM --kill-after=60s "${UFLOW_TIMEOUT_SECONDS:-604800}s" \
  docker run --rm --gpus "\"device=$gpu_devices\"" --user "$(id -u):$(id -g)" \
  --network host --shm-size=32g --ulimit nofile=65535:524288 --entrypoint python -w /workspace \
  -v "$repo:/workspace:ro" -v "$root:/runout" -v "$runtime:/runtime" \
  -v "$hf_home:/shared-hf" -v "$TORCHINDUCTOR_CACHE_DIR:/shared-inductor" -v "$TRITON_CACHE_DIR:/shared-triton" \
  -v "$runtime_site:/runtime-site:ro" -v "$eef_site:/eef-site:ro" \
  "${extra_mounts[@]}" \
  -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro \
  -v /horizon-bucket/robot_lab2:/horizon-bucket/robot_lab2:ro \
  -e PYTHONPATH=/workspace:/eef-site:/runtime-site -e HOME=/runtime -e TMPDIR=/runtime \
  -e USER=uflow -e LOGNAME=uflow -e HF_HOME=/shared-hf -e XDG_CACHE_HOME=/runtime/cache \
  -e TORCH_HOME=/runtime/torch -e TRITON_CACHE_DIR=/shared-triton -e TORCHINDUCTOR_CACHE_DIR=/shared-inductor -e CUDA_CACHE_PATH=/runtime/cuda \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo -e NCCL_IB_DISABLE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e JUICE_MIN_FREE_GPU_GIB=80 \
  -e JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small \
  -e JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224 \
  "$image" -m deployment.H20.submit.launcher \
  --stage "${UFLOW_STAGE:-posttrain}" --action "${UFLOW_ACTION:-eef7}" --state "${UFLOW_STATE:-same}" \
  --gpus "$gpu_count" --run-name smoke --output-root /runout "${episodes[@]}" "${selection[@]}" \
  --set num_steps="${UFLOW_STEPS:-15000}" warmup_steps="${UFLOW_WARMUP_STEPS:-1000}" micro_batch_size="${UFLOW_MICRO:-64}" \
  learning_rate="${UFLOW_LEARNING_RATE:-0.0001}" lr_schedule="${UFLOW_LR_SCHEDULE:-cosine}" min_learning_rate="${UFLOW_MIN_LEARNING_RATE:-0.000001}" \
  grad_accum_steps="${UFLOW_ACCUM:-2}" data_preparation_ranks=32 data_preparation_threads=16 \
  num_workers="${UFLOW_NUM_WORKERS:-16}" prefetch="${UFLOW_PREFETCH:-16}" compile_model="${UFLOW_COMPILE_MODEL:-true}" tensorboard=true \
  save_checkpoints="${UFLOW_SAVE_CHECKPOINTS:-true}" ckpt_every="${UFLOW_CKPT_EVERY:-5000}" \
  ckpt_milestones="${UFLOW_CKPT_MILESTONES:-[]}" log_every="${UFLOW_LOG_EVERY:-20}" \
  validation_every="${UFLOW_VALIDATION_EVERY:-1000}" validation_trajectory_episodes="${UFLOW_VALIDATION_EPISODES:-100}" \
  > "$root/console.log" 2>&1
status=$?
set -e
printf '{"exit_code":%s,"finished":"%s"}\n' "$status" "$(date -Iseconds)" > "$root/process_exit.json"
printf 'Finished: exit=%s; log=%s/console.log\n' "$status" "$root"
exit "$status"
