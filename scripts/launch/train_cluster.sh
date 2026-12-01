#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
PLATFORM="${PLATFORM:-h20}"
QUEUE="${QUEUE:-}"
NODES="${NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-}"
RUN_NAME="${RUN_NAME:-launch-train-$(date -u +%Y%m%dT%H%M%SZ)}"
MAX_STEPS="${MAX_STEPS:-}"
DDP_BF16_COMPRESS="${DDP_BF16_COMPRESS:-false}"
INIT_FROM="${INIT_FROM:-}"
POSTTRAIN_FROM="${POSTTRAIN_FROM:-}"
PYTHON="${PYTHON:-python}"
APSW_WHEEL="${APSW_WHEEL:-}"
if [[ -z "${CONFIG:-}" && "$PLATFORM" == 5090 ]]; then
    CONFIG=deployment/5090/configs/v0_local_4gpu_smoke.yaml
    MAX_STEPS="${MAX_STEPS:-10000}"
    if [[ "$NODES" == 4 ]]; then
        EXTRA_OVERRIDES="${EXTRA_OVERRIDES-batch_size=2048}"
    else
        EXTRA_OVERRIDES="${EXTRA_OVERRIDES-batch_size=512}"
    fi
fi
CONFIG="${CONFIG:-$HOME/uflow-operations/clean2500-mixstate-lr-ablation-30k-lf-20261125/peak5e-5/recipe/train.yaml}"
mapfile -t EXTRA_OVERRIDES < <(printf '%s' "${EXTRA_OVERRIDES:-}")

fail() { printf '%s\n' "$*" >&2; exit 2; }
mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --submit ) ]] ||
    fail "Usage: $0 [--dry-run|--submit]"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || fail "Use a simple RUN_NAME"
[[ -z "$MAX_STEPS" || "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || fail "MAX_STEPS must be positive"
[[ "$DDP_BF16_COMPRESS" == true || "$DDP_BF16_COMPRESS" == false ]] ||
    fail "DDP_BF16_COMPRESS must be true or false"
[[ -z "$INIT_FROM" || -z "$POSTTRAIN_FROM" ]] || fail "Choose INIT_FROM or POSTTRAIN_FROM, not both"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source scripts/launch/local_cache.sh
case "$PLATFORM" in
    h20)
        QUEUE="${QUEUE:-project-h20-robot-lab-acloud-langfang}"
        GPUS_PER_NODE="${GPUS_PER_NODE:-2}"
        case "$QUEUE" in
            project-h20-robot-lab-acloud-langfang) target=langfang ;;
            project-h20-robot-lab-tcloud-bj) target=beijing ;;
            *) fail "Unsupported H20 QUEUE: $QUEUE" ;;
        esac
        [[ "$NODES" =~ ^[1-9][0-9]*$ && ( "$GPUS_PER_NODE" == 8 ||
            ( "$GPUS_PER_NODE" == 2 && "$NODES" == 1 ) ) ]] || fail "H20 expects 1x2 or Nx8 GPUs"
        ;;
    5090)
        GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
        [[ "$GPUS_PER_NODE" == 8 && ( "$NODES" == 1 || "$NODES" == 4 ) ]] ||
            fail "The 5090 full-training submitter supports 1x8 or 4x8 GPUs"
        ;;
    *) fail "PLATFORM must be h20 or 5090" ;;
esac
[[ -n "$CONFIG" && -f "$CONFIG" ]] || fail "Set CONFIG to a readable training YAML"
CONFIG="$(realpath -- "$CONFIG")"
if [[ -n "$APSW_WHEEL" ]]; then APSW_WHEEL="$(realpath -- "$APSW_WHEEL")"; fi

settings=()
for override in "${EXTRA_OVERRIDES[@]}"; do
    [[ "$override" =~ ^[a-z_][a-z_0-9]*= ]] || fail "EXTRA_OVERRIDES requires one KEY=VALUE per line"
    case "${override%%=*}" in
        run_name|num_steps|output_dir|tensorboard_dir|ddp_bf16_compress|init_from|posttrain_from)
            fail "Use the named settings instead of overriding ${override%%=*}" ;;
    esac
    settings+=("$override")
done
settings+=("run_name=!!str $RUN_NAME" "ddp_bf16_compress=$DDP_BF16_COMPRESS"
           "output_dir=/job_data/juice_train" "tensorboard_dir=/job_tboard")
[[ -z "$MAX_STEPS" ]] || settings+=("num_steps=$MAX_STEPS")
[[ -z "$INIT_FROM" ]] || settings+=("init_from=$INIT_FROM" "posttrain_from=null")
[[ -z "$POSTTRAIN_FROM" ]] || settings+=("posttrain_from=$POSTTRAIN_FROM" "init_from=null")
settings=("num_workers=8" "prefetch=8" "trajectory_io_threads=8"
          "trajectory_persistent_workers=true" "trajectory_worker_sharing_strategy=file_system" "${settings[@]}")

export PYTHONDONTWRITEBYTECODE=1
scratch=/tmp/yaoting.huang-labs/uflow/launch
mkdir -p -- "$scratch"
work="$(mktemp -d "$scratch/train.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" TEMP="$work" TMP="$work"
directory="$HOME/uflow-operations/$RUN_NAME"
if [[ "$mode" == --dry-run ]]; then directory="$work/preflight"; fi
if [[ "$PLATFORM" == h20 ]]; then
    if [[ "$mode" == --submit && -n "$(git status --porcelain -- juice scripts deployment/H20 data pyproject.toml)" ]]; then
        fail "H20 packages the worktree; resolve changes in its source scope before submitting"
    fi
    mkdir -- "$work/recipe"
    if [[ "$CONFIG" != "$PWD/"* ]]; then
        cp -a -- "$(dirname -- "$CONFIG")/." "$work/recipe/"
    fi
    recipe="$work/recipe/train.yaml"
    "$PYTHON" - "$CONFIG" "$recipe" "${settings[@]}" <<'PY'
from pathlib import Path
import sys

import yaml

from juice.training.cli import parse_config_overrides
from juice.training.config import TrainConfig

base, destination = map(Path, sys.argv[1:3])
config = TrainConfig.from_yaml(base, **parse_config_overrides(sys.argv[3:])).to_dict()
for key in ("trajectory_config", "dataset_info_path"):
    if not config[key] or base.is_relative_to(Path.cwd()):
        continue
    path = Path(config[key])
    if path.is_relative_to(base.parent):
        config[key] = str(Path("run_recipe") / path.relative_to(base.parent))
    elif not path.is_absolute() and not path.is_relative_to("run_recipe") and (base.parent / path).is_file():
        config[key] = str(Path("run_recipe") / path)
Path(destination).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY
    command=("$PYTHON" -m deployment.H20.submit.submit "$target"
             --config "$recipe" --directory "$directory" --nodes "$NODES" --gpus-per-node "$GPUS_PER_NODE")
    printf '%q ' "${command[@]}" --dry-run; printf '\n'
    "${command[@]}" --dry-run
    if [[ "$mode" == --submit ]]; then
        printf '%q ' "${command[@]}" --reuse-prepared; printf '\n'
        "${command[@]}" --reuse-prepared
    fi
else
    [[ "$CONFIG" == "$PWD/deployment/5090/"* ]] ||
        fail "5090 requires a base CONFIG under deployment/5090"
    [[ -z "$(git status --porcelain -- "$CONFIG")" ]] || fail "5090 base CONFIG must be committed"
    rendered="$work/train.yaml"
    effective="$work/effective.yaml"
    budget="$("$PYTHON" - "$CONFIG" "$rendered" "$effective" "$NODES" "$QUEUE" "${settings[@]}" <<'PY'
from importlib import import_module
from pathlib import Path
import sys

import yaml

from juice.training.cli import parse_config_overrides
from juice.training.config import TrainConfig

base, rendered, effective, nodes, queue, *overrides = sys.argv[1:]
submit = import_module("deployment.5090.submit.submit")
nodes = int(nodes)
queue = queue or submit.FULL_QUEUES[nodes][0]
if queue not in submit.FULL_QUEUE_TARGETS or submit.FULL_QUEUE_TARGETS[queue][0] != nodes:
    raise SystemExit("5090 QUEUE does not match the requested full-training topology")
config = TrainConfig.from_yaml(base, **parse_config_overrides(overrides))
if config.micro_batch_size != 8:
    raise SystemExit("5090 full-training submitter requires micro_batch_size=8")
if not config.mixed_training or config.data_preparation_ranks != 32:
    raise SystemExit("5090 full-training submitter requires mixed_training and data_preparation_ranks=32")
config.validate_batch_size(nodes * 8)
Path(rendered).write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
submit.CONFIG = rendered
ready, _, preset = submit.training_config(config.run_name, full_nodes=nodes,
                                         global_batch_size=config.batch_size, num_steps=config.num_steps)
for key in parse_config_overrides(overrides):
    if key in preset and preset[key] != getattr(config, key):
        raise SystemExit(f"5090 full-training preset owns {key}; the requested override would be lost")
Path(effective).write_text(yaml.safe_dump(ready.to_dict(), sort_keys=False), encoding="utf-8")
print(f"5090 queue: {queue}; batch: {config.batch_size}; steps: {config.num_steps}", file=sys.stderr)
print(f"5090 preset settings: {preset}", file=sys.stderr)
print(config.batch_size, config.num_steps)
PY
    )"
    read -r batch steps <<< "$budget"
    command=("$PYTHON" -m deployment.5090.submit.submit submit --config deployment/5090/launch_recipe.yaml
             --run-name "$RUN_NAME"
             --directory "$directory/submission" --full-nodes "$NODES" --global-batch-size "$batch"
             --num-steps "$steps" --apsw-wheel "${APSW_WHEEL:-<verified-wheel>}")
    [[ -z "$QUEUE" ]] || command+=(--full-queue "$QUEUE")
    preflight=("$PYTHON" -m scripts.train.train --config "$effective" --dry-run --world-size "$((NODES * 8))")
    printf '%q ' "${preflight[@]}"; printf '\n'
    CUDA_VISIBLE_DEVICES='' "${preflight[@]}"
    printf '5090 submission uses RUN_NAME=%s for the job and training output.\n' "$RUN_NAME"
    printf '%q ' "${command[@]}"; printf '\n'
    if [[ "$mode" == --submit ]]; then
        [[ -f "$APSW_WHEEL" ]] || fail "Set APSW_WHEEL to the verified offline wheel"
        mkdir -p -- "$HOME/uflow-operations"
        mkdir -m 700 -- "$directory"
        mkdir -- "$directory/checkout"
        source_commit="$(git rev-parse HEAD)"
        printf '%s\n' "$source_commit" > "$directory/git-head.txt"
        git archive "$source_commit" | tar -xf - -C "$directory/checkout"
        submitter=deployment/5090/submit/submit.py
        git diff --no-ext-diff "$source_commit" -- "$submitter" > "$directory/submitter.patch"
        if [[ -s "$directory/submitter.patch" ]]; then
            printf 'Including the local 5090 submitter only; diff: %s\n' "$directory/submitter.patch"
            cp -- "$submitter" "$directory/checkout/$submitter"
        fi
        cp -- "$rendered" "$directory/checkout/deployment/5090/launch_recipe.yaml"
        cp -- "$effective" "$directory/effective.yaml"
        unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
        cd -- "$directory/checkout"
        PYTHONPATH="$PWD" "${command[@]}"
    fi
fi
