#!/usr/bin/env bash
# Sequentially evaluate released JUICE directories or native uflow checkpoints on one device.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash evaluation/vqa/scripts/run_batch.sh [--checkpoint PATH ...] [VQA options]

Without --checkpoint, uses the local JUICE-2B-SigLIP2-Base 60k release.
Repeat --checkpoint to run models sequentially. Release directories use the
juice_release profile; .pt files use the uflow profile. Other options are
passed to evaluation.vqa.run, e.g. --bench all --batch 16 --weights ema_fast
--result-root /writable/results --device cuda --dry-run. Set PYTHON to choose
the interpreter and CUDA_VISIBLE_DEVICES to select one GPU.
EOF
}

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
caller=$PWD
checkpoints=()
options=()
while (($#)); do
  case "$1" in
    --checkpoint)
      if (($# < 2)) || [[ -z "$2" ]]; then echo 'Missing value for --checkpoint' >&2; exit 2; fi
      checkpoints+=("$2"); shift 2 ;;
    --checkpoint=*)
      if [[ -z "${1#*=}" ]]; then echo 'Missing value for --checkpoint' >&2; exit 2; fi
      checkpoints+=("${1#*=}"); shift ;;
    --config|--result-root|--probe-root|--image-root|--new-probe-root|--full-probe-root)
      if (($# < 2)) || [[ -z "$2" ]]; then echo "Missing value for $1" >&2; exit 2; fi
      value=$2
      [[ "$value" = /* ]] || value="$caller/$value"
      options+=("$1" "$value"); shift 2 ;;
    --config=*|--result-root=*|--probe-root=*|--image-root=*|--new-probe-root=*|--full-probe-root=*)
      value=${1#*=}
      if [[ -z "$value" ]]; then echo "Missing value for ${1%%=*}" >&2; exit 2; fi
      [[ "$value" = /* ]] || value="$caller/$value"
      options+=("${1%%=*}" "$value"); shift ;;
    --help|-h) usage; exit 0 ;;
    *) options+=("$1"); shift ;;
  esac
done
if ((${#checkpoints[@]} == 0)); then
  checkpoints=(/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/language_reference/JUICE-2B-SigLIP2-Base_ea2ac702)
fi
cd -- "$repo"
for checkpoint in "${checkpoints[@]}"; do
  [[ "$checkpoint" = /* ]] || checkpoint="$caller/$checkpoint"
  if [[ -d "$checkpoint" ]]; then
    config=evaluation/vqa/configs/juice_release.yaml
  else
    config=evaluation/vqa/configs/uflow.yaml
  fi
  echo "Evaluating $checkpoint with $config"
  "${PYTHON:-python}" -m evaluation.vqa.run --config "$config" --checkpoint "$checkpoint" "${options[@]}"
done
