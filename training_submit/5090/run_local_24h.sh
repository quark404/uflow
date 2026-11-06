#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -e /jfs-public ]] || ! mountpoint -q /job_data; then
  echo 'Local training requires an explicit local /job_data bind and no JFS mount.' >&2
  exit 2
fi
for bucket in robot_lab robot_lab2; do
  if ! findmnt -n -o OPTIONS --mountpoint "/horizon-bucket/$bucket" | tr ',' '\n' | grep -qx ro; then
    echo "The $bucket input mount must be read-only." >&2
    exit 2
  fi
done
source training_submit/5090/cluster_storage.sh
export WORKING_PATH="$PWD" PYTHONPATH="$PWD" JUICE_CLUSTER_IO_CONFIRMED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export JUICE_MIN_FREE_GPU_GIB=30
export JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small
export JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224
run_dir="/job_data/juice_train/$JUICE_RUN_NAME"
started_at=$(date -u +%FT%TZ)

finish() {
  status=$?
  trap - EXIT
  printf '{"exit_code": %s, "started_at": "%s", "finished_at": "%s"}\n' \
    "$status" "$started_at" "$(date -u +%FT%TZ)" > "$run_dir/process_exit.json"
  /opt/juice-5090/bin/python training_submit/5090/local_report.py "$run_dir" || true
  exit "$status"
}
trap finish EXIT

timeout --signal=TERM --kill-after=60s 87000s \
  /opt/juice-5090/bin/python -m torch.distributed.run \
  --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc-per-node=4 \
  training_submit/5090/cluster_train.py --local-4gpu-24h --run-name "$JUICE_RUN_NAME"
