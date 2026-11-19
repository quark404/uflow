#!/usr/bin/env bash
set -Eeuo pipefail

experiment_dir="$(cd "$(dirname "$0")/.." && pwd)/optimization"
source "$experiment_dir/run_paths.sh"
source_dir=${UFLOW_SOURCE_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)}
image=${UFLOW_H20_IMAGE:-docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1}
gpu_devices=${UFLOW_GPU_DEVICES:-6,7}
IFS=, read -r -a devices <<< "$gpu_devices"
training_gpus=${#devices[@]}
if (( training_gpus != 2 && training_gpus != 4 )); then
  printf 'Expected two or four GPU devices, got: %s\n' "$gpu_devices" >&2
  exit 1
fi
root=${1:-$(h20_experiment_output "local_1b_${training_gpus}gpu")}
if (( $# )); then shift; fi
printf 'Experiment output: %s\n' "$root"
steps=${UFLOW_STEPS:-200}
accum=${UFLOW_ACCUM:-2}
profile_steps=${UFLOW_PROFILE_STEPS:-0}
data_profile_every=${UFLOW_DATA_PROFILE_EVERY:-0}
runtime_site=${UFLOW_RUNTIME_SITE:-$root/apsw}
workers=${UFLOW_WORKERS:-16}
prefetch=${UFLOW_PREFETCH:-16}
shm_size=${UFLOW_SHM_SIZE:-128g}
read -r -a micro_batches <<< "${UFLOW_MICROS:-64}"

for micro in "${micro_batches[@]}"; do
  run_name="micro${micro}_accum${accum}_${steps}_bucket"
  run_dir="$root/$run_name"
  if [[ -e "$run_dir" ]]; then
    printf 'Refusing to overwrite existing run: %s\n' "$run_dir" >&2
    exit 1
  fi
  mkdir -p "$run_dir"
  runtime="${TMPDIR:-/tmp}/uflow-h20-$(id -u)-$$-m$micro"
  container_name="uflow-h20-$(id -u)-$$-m$micro"
  mkdir -p "$runtime"
  started=$(date -Iseconds)
  printf '\n[%s] Starting %s on GPUs %s\n' "$started" "$run_name" "$gpu_devices"
  nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.free,power.draw \
    --format=csv -lms 1000 > "$run_dir/gpu.csv" &
  monitor_pid=$!
  (
    while true; do
      printf '\n[%s]\n' "$(date -Is)"
      free -b | head -2
      docker stats --no-stream --format '{{json .}}' "$container_name" 2>/dev/null || true
      docker exec "$container_name" df -B1 /dev/shm 2>/dev/null || true
      sleep 15
    done
  ) > "$run_dir/resources.log" 2>&1 &
  resource_pid=$!
  trap 'kill "$monitor_pid" "$resource_pid" 2>/dev/null || true' EXIT
  set +e
  timeout --signal=TERM --kill-after=60s 10800s \
    docker run --rm --name "$container_name" --gpus "\"device=$gpu_devices\"" --user "$(id -u):$(id -g)" \
    --network host --shm-size="$shm_size" --ulimit nofile=65535:524288 --entrypoint python -w /workspace \
    -v "$source_dir:/workspace:ro" -v "$root:/runout" -v "$runtime:/runtime" \
    -v "$runtime_site:/runtime-site:ro" \
    -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro \
    -v /horizon-bucket/robot_lab2:/horizon-bucket/robot_lab2:ro \
    -e PYTHONPATH=/workspace:/runtime-site -e HOME=/runtime -e TMPDIR=/runtime \
    -e USER=uflow -e LOGNAME=uflow \
    -e XDG_CACHE_HOME=/runtime/cache -e TORCH_HOME=/runtime/torch -e HF_HOME=/runtime/huggingface \
    -e TRITON_CACHE_DIR=/runtime/triton -e CUDA_CACHE_PATH=/runtime/cuda \
    -e TORCHINDUCTOR_CACHE_DIR=/runtime/inductor \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 \
    -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo -e NCCL_IB_DISABLE=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e TORCHINDUCTOR_COMPILE_THREADS=2 -e JUICE_MIN_FREE_GPU_GIB=80 \
    -e JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small \
    -e JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224 \
    "$image" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=32 -m scripts.train.train \
    --config deployment/H20/configs/local_1b_bucket.yaml \
    --training-world-size "$training_gpus" --set "run_name=$run_name" output_dir=/runout \
    tensorboard_dir=/runout/tensorboard "micro_batch_size=$micro" "grad_accum_steps=$accum" \
    "batch_size=$((micro * accum * training_gpus))" "num_steps=$steps" "profile_steps=$profile_steps" \
    "num_workers=$workers" "prefetch=$prefetch" "data_profile_every=$data_profile_every" save_checkpoints=false "$@" \
    > "$run_dir/console.log" 2>&1
  status=$?
  set -e
  kill "$monitor_pid" "$resource_pid" 2>/dev/null || true
  wait "$monitor_pid" "$resource_pid" 2>/dev/null || true
  trap - EXIT
  printf '{"exit_code":%s,"started":"%s","finished":"%s"}\n' \
    "$status" "$started" "$(date -Iseconds)" > "$run_dir/process_exit.json"
  printf '[%s] Finished %s: exit=%s\n' "$(date -Iseconds)" "$run_name" "$status"
  if (( status != 0 )); then
    exit "$status"
  fi
done
