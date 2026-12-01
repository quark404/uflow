#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
CHECKPOINT="${CHECKPOINT:-/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/posttrain/clean2500-mixstate-fp32ddp-15k/v1_20261126/checkpoint_015000.pt}"
RUN_NAME="${RUN_NAME:-launch-robotwin-$(date -u +%Y%m%dT%H%M%SZ)}"
QUEUE="${QUEUE:-project-5090-horizon-labs-aidc}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
EMA_KEY="${EMA_KEY:-ema_fast}"
SEED_CACHE="${SEED_CACHE-/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json}"
SOURCE_REF="${SOURCE_REF:-}"
PYTHON="${PYTHON:-python}"
mapfile -t EXTRA_ARGS < <(printf '%s' "${EXTRA_ARGS:-}")

fail() { printf '%s\n' "$*" >&2; exit 2; }
mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --submit ) ]] ||
    fail "Usage: $0 [--dry-run|--submit]"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || fail "Use a simple RUN_NAME"
[[ "$GPUS_PER_NODE" =~ ^[1-9][0-9]*$ ]] || fail "GPUS_PER_NODE must be a positive integer"
for arg in "${EXTRA_ARGS[@]}"; do
    case "${arg%%=*}" in
        --prepared-seed-cache) fail "Set SEED_CACHE instead of passing $arg in EXTRA_ARGS" ;;
        --|-h|--help|--dry-run|--debug) fail "Not a full-evaluation override: $arg" ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source scripts/launch/local_cache.sh
[[ "$CHECKPOINT" == /horizon-bucket/* && -f "$CHECKPOINT" && -r "$CHECKPOINT" ]] ||
    fail "Set CHECKPOINT to a readable /horizon-bucket/ checkpoint"
[[ -f "$SEED_CACHE" && -r "$SEED_CACHE" ]] || fail "SEED_CACHE must be a readable prepared cache: $SEED_CACHE"
printf 'RoboTwin prepared seed cache: %s\n' "$SEED_CACHE"
export PYTHONDONTWRITEBYTECODE=1
scratch=/tmp/yaoting.huang-labs/uflow/launch
if [[ -n "$SOURCE_REF" ]]; then
    source_commit="$(git rev-parse --verify --end-of-options "$SOURCE_REF^{commit}")"
    SEED_CACHE="$(realpath -- "$SEED_CACHE")"
    if [[ "$PYTHON" == */* && "$PYTHON" != /* ]]; then PYTHON="$PWD/$PYTHON"; fi
    mkdir -p -- "$scratch"
    work="$(mktemp -d "$scratch/robotwin.XXXXXXXX")"
    trap 'rm -rf -- "$work"' EXIT
    export TMPDIR="$work" TEMP="$work" TMP="$work"
    git clone --quiet --shared --no-checkout -- "$PWD" "$work/checkout"
    git -C "$work/checkout" -c core.hooksPath=/dev/null checkout --quiet --detach "$source_commit"
    cd -- "$work/checkout"
    export PYTHONPATH="$PWD"
    printf 'RoboTwin source: %s (committed snapshot; excludes worktree changes)\n' "$source_commit"
fi
command=("$PYTHON" -m evaluation.simulation submit "${EXTRA_ARGS[@]}"
         --checkpoint "$CHECKPOINT" --run-name "$RUN_NAME" --directory "$HOME/uflow-operations/$RUN_NAME"
         --queue "$QUEUE" --weights "$EMA_KEY" --prepared-seed-cache "$SEED_CACHE"
         --preset cluster-full --gpus-per-node "$GPUS_PER_NODE" --nodes 1)
printf '%q ' "${command[@]}" --dry-run; printf '\n'
"${command[@]}" --dry-run
if [[ "$mode" == --submit ]]; then
    if [[ -z "$SOURCE_REF" ]]; then
        [[ -z "$(git status --porcelain -- juice evaluation deployment/model_server deployment/__init__.py)" ]] ||
            fail "RoboTwin source scope has uncommitted changes; set SOURCE_REF=HEAD to submit committed code only"
        mkdir -p -- "$scratch"
        export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
    fi
    printf '%q ' "${command[@]}"; printf '\n'
    "${command[@]}"
fi
