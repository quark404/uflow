#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
source "$script_dir/run_paths.sh"

if [[ ${1:-} != --group ]]; then
  repo_root="$(cd "$script_dir/../../.." && pwd)"
  root=${1:-$(h20_experiment_output accum4_matrix)}
  runtime_site=${UFLOW_RUNTIME_SITE:?Set UFLOW_RUNTIME_SITE to the existing APSW and TensorBoard dependencies}
  if [[ -e "$root" ]]; then
    printf 'Refusing to overwrite existing output: %s\n' "$root" >&2
    exit 1
  fi
  mkdir -p "$root/source" "$root/group45" "$root/group67"
  root="$(cd "$root" && pwd)"
  printf 'Experiment output: %s\n' "$root"
  tar -C "$repo_root" --exclude=.git --exclude=.codex --exclude=outputs --exclude='__pycache__' \
    --exclude='*.pyc' -cf - . | tar -C "$root/source" -xf -
  git -C "$repo_root" rev-parse HEAD > "$root/git_head.txt"
  git -C "$repo_root" status --short > "$root/git_status.txt"
  docker image inspect "${UFLOW_H20_IMAGE:-docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1}" \
    --format '{{.Id}}' > "$root/image_id.txt"
  group_script="$root/source/training_submit/H20/optimization/run_accum4_matrix.sh"
  for group in group45 group67; do
    setsid -f env UFLOW_RUNTIME_SITE="$runtime_site" \
      UFLOW_H20_IMAGE="${UFLOW_H20_IMAGE:-docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1}" \
      bash "$group_script" --group "$root" "$group" > "$root/$group/driver.log" 2>&1 < /dev/null
  done
  printf 'Started group45 and group67; progress: %s/group{45,67}/driver.log\n' "$root"
  exit 0
fi

root=$2
group=$3
runtime_site=${UFLOW_RUNTIME_SITE:?Set UFLOW_RUNTIME_SITE}
case "$group" in
  group45)
    devices=4,5
    experiments=(baseline_unprofiled vision_merge async_copy)
    ;;
  group67)
    devices=6,7
    experiments=(baseline_unprofiled defer_metrics bucket200 trace)
    sleep 90
    ;;
  *) printf 'Unknown group: %s\n' "$group" >&2; exit 1 ;;
esac
printf '%s\n' "$$" > "$root/$group/driver.pid"
runner="$root/source/training_submit/H20/run_local_1b_2gpu.sh"
summarizer="$root/source/training_submit/H20/optimization/summarize_compute_matrix.py"
IFS=, read -r -a device_list <<< "$devices"
for experiment in "${experiments[@]}"; do
  for device in "${device_list[@]}"; do
    if ! nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits |
      awk -F, -v device="$device" '$1 == device {found=1; if ($2 > 1024 || $3 < 81920) bad=1}
        END {exit (!found || bad)}'; then
      printf '[%s] GPU %s is occupied or lacks 80 GiB free; stopping %s.\n' "$(date -Is)" "$device" "$group" >&2
      exit 1
    fi
  done
  profile=0
  options=(mixed_merge_vision=false)
  case "$experiment" in
    baseline_unprofiled) ;;
    vision_merge) options=(mixed_merge_vision=true) ;;
    async_copy) options+=(mixed_pin_memory=true mixed_non_blocking=true mixed_copy_stream=true) ;;
    defer_metrics) options+=(mixed_defer_metrics=true) ;;
    bucket200) options+=(ddp_bucket_cap_mb=200) ;;
    trace) profile=200; options+=(profile_trace_steps=2) ;;
  esac
  printf '[%s] Starting %s on GPUs %s, profile_steps=%s options=%s\n' \
    "$(date -Is)" "$experiment" "$devices" "$profile" "${options[*]}"
  if UFLOW_SOURCE_DIR="$root/source" UFLOW_RUNTIME_SITE="$runtime_site" UFLOW_GPU_DEVICES="$devices" \
    UFLOW_WORKERS=16 UFLOW_PREFETCH=16 UFLOW_MICROS=64 UFLOW_ACCUM=4 \
    UFLOW_STEPS=200 UFLOW_PROFILE_STEPS="$profile" UFLOW_DATA_PROFILE_EVERY=0 UFLOW_SHM_SIZE=128g \
    bash "$runner" "$root/$group/$experiment" "${options[@]}"; then
    status=0
  else
    status=$?
  fi
  python3 "$summarizer" "$root/$group" summary_full
  printf '[%s] %s finished with exit=%s\n' "$(date -Is)" "$experiment" "$status"
  if [[ "$experiment" == baseline_unprofiled && "$status" != 0 ]]; then
    exit "$status"
  fi
  sleep 5
done
