#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
CHECKPOINT="${CHECKPOINT:-/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/pretrain/uf_1118_234250_32h20/v1_20261123T062847Z/checkpoint_060000.pt}"
RUN_NAME="${RUN_NAME:-launch-vqa-$(date -u +%Y%m%dT%H%M%SZ)}"
QUEUE="${QUEUE:-h20}"
NODES="${NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-2}"
BENCHES="${BENCHES:-vqav2_n1000}"
CANVAS_POLICY="${CANVAS_POLICY:-bucket}"
PYTHON="${PYTHON:-python}"
mapfile -t EXTRA_ARGS < <(printf '%s' "${EXTRA_ARGS:-}")

fail() { printf '%s\n' "$*" >&2; exit 2; }
mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --submit ) ]] ||
    fail "Usage: $0 [--dry-run|--submit]"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || fail "Use a simple RUN_NAME"
[[ -n "$CHECKPOINT" ]] || fail "Set CHECKPOINT to the evaluation checkpoint"
for arg in "${EXTRA_ARGS[@]}"; do
    case "${arg%%=*}" in
        --|-h|--help|--dry-run|--execute) fail "Use the wrapper's --dry-run or --submit instead of $arg" ;;
        --preview-worktree|--job-data-mirror)
            [[ "$mode" == --dry-run ]] || fail "$arg is only for preview" ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source scripts/launch/local_cache.sh
export PYTHONDONTWRITEBYTECODE=1
scratch=/tmp/yaoting.huang-labs/uflow/launch
mkdir -p -- "$scratch"
work="$(mktemp -d "$scratch/vqa.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" TEMP="$work" TMP="$work"
directory="$HOME/uflow-operations/$RUN_NAME"
if [[ "$mode" == --dry-run ]]; then directory="$work/preflight"; fi
command=("$PYTHON" -m evaluation.vqa.submit)
preflight=("${command[@]}" "${EXTRA_ARGS[@]}" --checkpoint "$CHECKPOINT" --run-name "$RUN_NAME"
           --queue "$QUEUE" --nodes "$NODES" --gpus-per-node "$GPUS_PER_NODE" --bench "$BENCHES"
           --canvas-policy "$CANVAS_POLICY" --directory "$directory" --dry-run)
printf '%q ' "${preflight[@]}"; printf '\n'
"${preflight[@]}"
if [[ "$mode" == --submit ]]; then
    printf '%q ' "${command[@]}" --execute "$directory"; printf '\n'
    "${command[@]}" --execute "$directory"
fi
