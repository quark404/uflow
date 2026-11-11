#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
source "$script_dir/run_paths.sh"
repo_root="$(cd "$script_dir/../../.." && pwd)"
root=${1:-$(h20_experiment_output accum_comparison)}
gpu_devices=${UFLOW_GPU_DEVICES:-6,7}
runtime_site=${UFLOW_RUNTIME_SITE:?Set UFLOW_RUNTIME_SITE to the existing APSW and TensorBoard dependencies}
if [[ -e "$root" ]]; then
  printf 'Refusing to overwrite existing output: %s\n' "$root" >&2
  exit 1
fi
mkdir -p "$root/source" "$root/results"
root="$(cd "$root" && pwd)"
exec > >(tee -a "$root/driver.log") 2>&1
printf 'Experiment output: %s\n' "$root"
tar -C "$repo_root" --exclude=.git --exclude=.codex --exclude=outputs --exclude='__pycache__' \
  --exclude='*.pyc' -cf - . | tar -C "$root/source" -xf -
git -C "$repo_root" rev-parse HEAD > "$root/git_head.txt"
git -C "$repo_root" status --short > "$root/git_status.txt"
docker image inspect "${UFLOW_H20_IMAGE:-docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1}" \
  --format '{{.Id}}' > "$root/image_id.txt"

runner="$root/source/training_submit/H20/run_local_1b_2gpu.sh"
summarizer="$root/source/training_submit/H20/optimization/summarize_compute_matrix.py"
IFS=, read -r -a devices <<< "$gpu_devices"
if (( ${#devices[@]} != 2 )); then
  printf 'Expected exactly two GPU devices, got: %s\n' "$gpu_devices" >&2
  exit 1
fi
for accum in 2 4; do
  for device in "${devices[@]}"; do
    if ! nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits |
      awk -F, -v device="$device" '$1 == device {found=1; if ($2 > 1024 || $3 < 81920) bad=1}
        END {exit (!found || bad)}'; then
      printf '[%s] GPU %s is occupied or lacks 80 GiB free; stopping.\n' "$(date -Is)" "$device" >&2
      exit 1
    fi
  done
  printf '[%s] Starting accum=%s on GPUs %s\n' "$(date -Is)" "$accum" "$gpu_devices"
  if UFLOW_SOURCE_DIR="$root/source" UFLOW_RUNTIME_SITE="$runtime_site" UFLOW_GPU_DEVICES="$gpu_devices" \
    UFLOW_WORKERS=16 UFLOW_PREFETCH=16 UFLOW_MICROS=64 UFLOW_ACCUM="$accum" \
    UFLOW_STEPS=200 UFLOW_PROFILE_STEPS=200 UFLOW_DATA_PROFILE_EVERY=0 UFLOW_SHM_SIZE=128g \
    bash "$runner" "$root/results/accum$accum"; then
    status=0
  else
    status=$?
  fi
  python3 "$summarizer" "$root/results" summary_full
  printf '[%s] accum=%s finished with exit=%s\n' "$(date -Is)" "$accum" "$status"
  if (( status != 0 )); then
    exit "$status"
  fi
done
