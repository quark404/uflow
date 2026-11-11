#!/usr/bin/env bash
set -Eeuo pipefail

source "$(dirname "$0")/run_paths.sh"
root=${1:-$(h20_experiment_output loader_cpu)}
printf 'Experiment output: %s\n' "$root"
source_dir=${UFLOW_SOURCE_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)}
runtime_site=${UFLOW_RUNTIME_SITE:?Set UFLOW_RUNTIME_SITE to the validated runtime dependencies}
image=${UFLOW_H20_IMAGE:-docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1}
workers=${UFLOW_WORKERS:-4}
prefetch=${UFLOW_PREFETCH:-4}
abc_lmdb_max_open=${UFLOW_ABC_LMDB_MAX_OPEN:-4}
abc_image_readahead=${UFLOW_ABC_IMAGE_READAHEAD:-0}
abc_reuse_read_txn=${UFLOW_ABC_REUSE_READ_TXN:-0}
abc_io_experiment=${UFLOW_ABC_IO_EXPERIMENT:-none}
steps=${UFLOW_STEPS:-50}
compute_seconds=${UFLOW_SIMULATED_COMPUTE_SECONDS:-0}
shm_size=${UFLOW_SHM_SIZE:-8g}
timeout_seconds=${UFLOW_TIMEOUT_SECONDS:-10800}
run_dir="$root/loader_w${workers}_p${prefetch}_lmdb${abc_lmdb_max_open}_readahead${abc_image_readahead}_s${steps}_compute${compute_seconds}"
case "$abc_io_experiment" in
  none) data_profile_every=${UFLOW_DATA_PROFILE_EVERY:-16} ;;
  parallel) run_dir="${run_dir}_io_${abc_io_experiment}"; data_profile_every=${UFLOW_DATA_PROFILE_EVERY:-16} ;;
  batch) run_dir="${run_dir}_io_${abc_io_experiment}"; data_profile_every=0 ;;
  *) printf 'UFLOW_ABC_IO_EXPERIMENT must be none, parallel or batch\n' >&2; exit 1 ;;
esac
if [[ "$abc_reuse_read_txn" == 1 ]]; then
  run_dir="${run_dir}_reuse_txn"
elif [[ "$abc_reuse_read_txn" != 0 ]]; then
  printf 'UFLOW_ABC_REUSE_READ_TXN must be 0 or 1\n' >&2
  exit 1
fi
if [[ -e "$run_dir" ]]; then
  printf 'Refusing to overwrite existing run: %s\n' "$run_dir" >&2
  exit 1
fi
mkdir -p "$run_dir"
cp "$(dirname "$0")/benchmark_loader.py" "$run_dir/benchmark_loader.py"
cp "$(dirname "$0")/trajectory_io_experiments.py" "$run_dir/trajectory_io_experiments.py"
runtime="${TMPDIR:-/tmp}/uflow-h20-loader-$(id -u)-$$"
mkdir -p "$runtime"
started=$(date -Iseconds)
readahead_args=()
if [[ "$abc_image_readahead" == 1 ]]; then
  readahead_args+=(--abc-image-readahead)
elif [[ "$abc_image_readahead" != 0 ]]; then
  printf 'UFLOW_ABC_IMAGE_READAHEAD must be 0 or 1\n' >&2
  exit 1
fi
transaction_args=()
if [[ "$abc_reuse_read_txn" == 1 ]]; then
  transaction_args+=(--abc-reuse-read-txn)
fi
sample_trace_args=()
if [[ "${UFLOW_SAMPLE_TRACE:-0}" == 1 ]]; then
  sample_trace_args+=(--sample-trace)
fi
printf '[%s] Starting data-only benchmark workers=%s prefetch=%s lmdb_max_open=%s image_readahead=%s reuse_txn=%s shm=%s timeout=%s\n' \
  "$started" "$workers" "$prefetch" "$abc_lmdb_max_open" "$abc_image_readahead" "$abc_reuse_read_txn" "$shm_size" "$timeout_seconds"
set +e
timeout --signal=TERM --kill-after=60s "${timeout_seconds}s" \
  docker run --rm --user "$(id -u):$(id -g)" --network host --shm-size="$shm_size" \
  --ulimit nofile=65535:524288 --entrypoint python -w /workspace \
  -v "$source_dir:/workspace:ro" -v "$run_dir/benchmark_loader.py:/benchmark_loader.py:ro" \
  -v "$run_dir/trajectory_io_experiments.py:/trajectory_io_experiments.py:ro" \
  -v "$runtime:/runtime" -v "$runtime_site:/runtime-site:ro" \
  -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro \
  -v /horizon-bucket/robot_lab2:/horizon-bucket/robot_lab2:ro \
  -e PYTHONPATH=/workspace:/runtime-site -e HOME=/runtime -e TMPDIR=/runtime \
  -e USER=uflow -e LOGNAME=uflow -e XDG_CACHE_HOME=/runtime/cache -e HF_HOME=/runtime/huggingface \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
  -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 -e GLOO_SOCKET_IFNAME=lo \
  -e JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small \
  "$image" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=32 \
  /benchmark_loader.py --config training_submit/H20/configs/local_1b_bucket.yaml \
  --steps "$steps" --simulate-step-seconds "$compute_seconds" \
  --abc-lmdb-max-open "$abc_lmdb_max_open" --abc-io-experiment "$abc_io_experiment" "${readahead_args[@]}" "${transaction_args[@]}" "${sample_trace_args[@]}" \
  --set micro_batch_size=64 grad_accum_steps=2 batch_size=256 \
  "num_workers=$workers" "prefetch=$prefetch" "data_profile_every=$data_profile_every" \
  > "$run_dir/console.log" 2>&1
status=$?
set -e
printf '{"exit_code":%s,"started":"%s","finished":"%s"}\n' \
  "$status" "$started" "$(date -Iseconds)" > "$run_dir/process_exit.json"
printf '[%s] Finished data-only benchmark: exit=%s\n' "$(date -Iseconds)" "$status"
exit "$status"
