#!/usr/bin/env bash
set -euo pipefail

if [[ ! "${JUICE_RUN_NAME:-}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo 'A unique JUICE_RUN_NAME is required.' >&2
  exit 2
fi
if [[ ! -d /job_data ]]; then
  echo 'Training requires platform /job_data.' >&2
  exit 2
fi
IFS=, read -ra input_buckets <<< "${JUICE_INPUT_BUCKETS:-robot_lab,robot_lab2}"
for bucket in "${input_buckets[@]}"; do
  [[ "$bucket" =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
  mountpoint -q "/horizon-bucket/$bucket" || exit 2
done
output_root="${JUICE_OUTPUT_ROOT:-/job_data/juice_train}"
cache_root=$(readlink -m "${JUICE_NODE_CACHE_ROOT:-/tmp}")
case "$cache_root" in
  /tmp|/tmp/*) ;;
  *) echo "Node cache root must stay on local storage: $cache_root" >&2; exit 2 ;;
esac
platform_root=$(readlink -f /job_data)
for forbidden_root in /horizon-bucket /jfs-public; do
  forbidden_root=$(readlink -m "$forbidden_root")
  case "$platform_root" in
    "$forbidden_root"|"$forbidden_root"/*)
      echo "Platform /job_data must not resolve to JFS or bucket storage: $platform_root" >&2
      exit 2
      ;;
  esac
done
resolved_output=$(readlink -m "$output_root/$JUICE_RUN_NAME")
if [[ "$resolved_output" != "$platform_root/juice_train/$JUICE_RUN_NAME" ]]; then
  echo "The job_data output must not be redirected below the platform root: $resolved_output" >&2
  exit 2
fi
if [[ -n "${JUICE_NEW_RUN_MARKER:-}" ]]; then
  run_root="$output_root/$JUICE_RUN_NAME"
  marker="$run_root/$JUICE_NEW_RUN_MARKER"
  if [[ "${MACHINE_RANK:-0}" == 0 ]]; then
    mkdir -p "$output_root"
    mkdir "$run_root"
    touch "$marker"
  else
    for ((attempt=0; attempt<120; attempt++)); do
      [[ ! -f "$marker" ]] || break
      sleep 1
    done
    test -f "$marker"
  fi
else
  mkdir -p "$output_root/$JUICE_RUN_NAME"
fi
printf 'Job output: %s -> %s\n' "$output_root/$JUICE_RUN_NAME" "$resolved_output"
if [[ "${JUICE_LOCAL_CACHE:-0}" == 1 ]]; then
  source scripts/launch/local_cache.sh
  export TMPDIR="${TMPDIR:-$HOME/uflow-scratch/t}"
  mkdir -p "$TMPDIR"
else
  export HOME="$cache_root/juice-$JUICE_RUN_NAME"
  export TMPDIR="$(mktemp -d "$cache_root/juice-ipc.XXXXXXXX")"
  export HF_HOME="$HOME/huggingface"
  export XDG_CACHE_HOME="$HOME/cache"
  export TORCH_HOME="$HOME/torch"
  export TRITON_CACHE_DIR="$HOME/triton"
  export CUDA_CACHE_PATH="$HOME/cuda"
  export HF_HUB_CACHE="$HF_HOME/hub"
  export HF_ASSETS_CACHE="$HF_HOME/assets"
  export HF_DATASETS_CACHE="$HF_HOME/datasets"
  export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
  export TORCHINDUCTOR_CACHE_DIR="$HOME/torchinductor"
  mkdir -p "$HOME" "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$HF_HUB_CACHE" "$HF_ASSETS_CACHE" "$HF_DATASETS_CACHE" "$TORCHINDUCTOR_CACHE_DIR"
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec > >(tee "$output_root/$JUICE_RUN_NAME/node_${MACHINE_RANK:-0}.console.log") 2>&1
