#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
GPUS="${GPUS:-4,5}"
RUN_NAME="${RUN_NAME:-launch-local-$(date -u +%Y%m%dT%H%M%SZ)}"
MAX_STEPS="${MAX_STEPS:-}"
PYTHON="${PYTHON:-python}"
if [[ -z "${CONFIG:-}" ]]; then
    CONFIG="$HOME/uflow-operations/clean2500-uf1118-60k-single-top-all2500-30k-local-20261125-r1/recipe/train.yaml"
    MAX_STEPS="${MAX_STEPS:-200}"
    EXTRA_OVERRIDES="${EXTRA_OVERRIDES-$'data_preparation_ranks=2\nwarmup_steps=20\nsave_checkpoints=false'}"
fi
mapfile -t EXTRA_OVERRIDES < <(printf '%s' "${EXTRA_OVERRIDES:-}")

fail() { printf '%s\n' "$*" >&2; exit 2; }
mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --submit ) ]] ||
    fail "Usage: $0 [--dry-run|--submit]"
[[ "$GPUS" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || fail "GPUS must contain comma-separated GPU ordinals"
IFS=, read -r -a devices <<< "$GPUS"
declare -A seen=()
for device in "${devices[@]}"; do
    [[ ! -v "seen[$device]" ]] || fail "Duplicate GPU ordinal: $device"
    seen[$device]=1
done
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || fail "Use a simple RUN_NAME"
[[ -z "$MAX_STEPS" || "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || fail "MAX_STEPS must be positive"
settings=("run_name=!!str $RUN_NAME")
[[ -z "$MAX_STEPS" ]] || settings+=("num_steps=$MAX_STEPS")
for override in "${EXTRA_OVERRIDES[@]}"; do
    [[ "$override" =~ ^[a-z_][a-z_0-9]*= ]] || fail "EXTRA_OVERRIDES requires one KEY=VALUE per line"
    [[ "${override%%=*}" != run_name && "${override%%=*}" != num_steps ]] ||
        fail "Use RUN_NAME and MAX_STEPS for these settings"
    settings+=("$override")
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
[[ -f "$CONFIG" && -r "$CONFIG" ]] || fail "Set CONFIG to a readable training YAML"
source scripts/launch/local_cache.sh
export PYTHONDONTWRITEBYTECODE=1
scratch="${TMPDIR:-$HOME/uflow-scratch/t}"
mkdir -p -- "$scratch"
export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
args=(-m scripts.train.train --config "$CONFIG" --set "${settings[@]}")
preflight=("$PYTHON" "${args[@]}" --dry-run --world-size "${#devices[@]}")
command=("$PYTHON" -m torch.distributed.run --standalone --nproc-per-node "${#devices[@]}" "${args[@]}")
printf 'CUDA_VISIBLE_DEVICES=%q ' "$GPUS"; printf '%q ' "${command[@]}"; printf '\n'
printf '%q ' "${preflight[@]}"; printf '\n'
CUDA_VISIBLE_DEVICES='' "${preflight[@]}"
if [[ "$mode" == --submit ]]; then
    CUDA_VISIBLE_DEVICES="$GPUS" exec "${command[@]}"
fi
