#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
for bucket in robot_lab robot_lab2; do
  if ! findmnt -n -o OPTIONS --mountpoint "/horizon-bucket/$bucket" | tr ',' '\n' | grep -qx ro; then
    echo "The $bucket input mount must be read-only." >&2
    exit 2
  fi
done
if [[ -e /jfs-public ]]; then
  echo 'Local validation must not mount JFS.' >&2
  exit 2
fi
export JUICE_LOCAL_CACHE=1
source deployment/5090/submit/cluster_storage.sh
export USER="${USER:-juice}" LOGNAME="${LOGNAME:-juice}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export JUICE_MIN_FREE_GPU_GIB=30
export JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small
export JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224
run_dir="/job_data/juice_train/$JUICE_RUN_NAME"

finish() {
  status=$?
  trap - EXIT
  if [[ -n "${monitor_pid:-}" ]]; then
    kill "$monitor_pid" "$process_monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    wait "$process_monitor_pid" 2>/dev/null || true
  fi
  printf '{"exit_code": %s}\n' "$status" > "$run_dir/process_exit.json"
  exit "$status"
}
trap finish EXIT

/opt/juice-5090/bin/python - <<'PY'
import getpass
from pathlib import Path
from torch._inductor.runtime.cache_dir_utils import cache_dir

directory = Path(cache_dir())
directory.mkdir(parents=True, exist_ok=True)
probe = directory / "write_probe"
probe.write_text(getpass.getuser())
probe.unlink()
print(f"Compile cache ready: {directory}", flush=True)
PY
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw \
  --format=csv -lms 1000 > "$run_dir/gpu.csv" &
monitor_pid=$!
nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,process_name,used_memory \
  --format=csv -lms 1000 > "$run_dir/gpu_processes.csv" &
process_monitor_pid=$!
timeout --signal=TERM --kill-after=60s 14400s \
  /opt/juice-5090/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=32 -m scripts.train.train \
  --config deployment/5090/configs/v0_local_4gpu_smoke.yaml \
  --training-world-size 2 --set "run_name=$JUICE_RUN_NAME" \
  output_dir=/job_data/juice_train tensorboard_dir=/job_data/tensorboard \
  micro_batch_size=8 grad_accum_steps=8 batch_size=128 num_steps=500 \
  validation_every=250 ckpt_every=250 save_checkpoints=true save_keep=8 \
  'ckpt_milestones=[250,500]' "$@"
