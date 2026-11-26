#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
CHECKPOINT="${CHECKPOINT:-/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/posttrain/clean2500-mixstate-fp32ddp-15k/v1_20261126/checkpoint_015000.pt}"
RUN_NAME="${RUN_NAME:-launch-robotwin-$(date -u +%Y%m%dT%H%M%SZ)}"
QUEUE="${QUEUE:-project-5090-horizon-labs-aidc}"
EMA_KEY="${EMA_KEY:-ema_fast}"
SEED_CACHE="${SEED_CACHE:-/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json}"
PYTHON="${PYTHON:-python}"
mapfile -t EXTRA_ARGS < <(printf '%s' "${EXTRA_ARGS:-}")

fail() { printf '%s\n' "$*" >&2; exit 2; }
mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --submit ) ]] ||
    fail "Usage: $0 [--dry-run|--submit]"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || fail "Use a simple RUN_NAME"
for arg in "${EXTRA_ARGS[@]}"; do
    case "${arg%%=*}" in
        --|-h|--help|--dry-run|--debug) fail "Not a full-evaluation override: $arg" ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
[[ "$CHECKPOINT" == /horizon-bucket/* && -f "$CHECKPOINT" && -r "$CHECKPOINT" ]] ||
    fail "Set CHECKPOINT to a readable /horizon-bucket/ checkpoint"
[[ -f "$SEED_CACHE" && -r "$SEED_CACHE" ]] || fail "Set SEED_CACHE to a readable prepared cache"
export PYTHONDONTWRITEBYTECODE=1
command=("$PYTHON" -m evaluation.simulation submit "${EXTRA_ARGS[@]}"
         --checkpoint "$CHECKPOINT" --run-name "$RUN_NAME" --directory "$HOME/uflow-operations/$RUN_NAME"
         --queue "$QUEUE" --weights "$EMA_KEY" --prepared-seed-cache "$SEED_CACHE"
         --preset cluster-full --gpus-per-node 8 --nodes 1)
printf '%q ' "${command[@]}" --dry-run; printf '\n'
"${command[@]}" --dry-run
if [[ "$mode" == --submit ]]; then
    [[ -z "$(git status --porcelain -- juice evaluation deployment/model_server deployment/__init__.py)" ]] ||
        fail "RoboTwin packages the worktree; resolve changes in its source scope before submitting"
    scratch=/tmp/yaoting.huang-labs/uflow/launch
    mkdir -p -- "$scratch"
    export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
    printf '%q ' "${command[@]}"; printf '\n'
    "${command[@]}"
fi
