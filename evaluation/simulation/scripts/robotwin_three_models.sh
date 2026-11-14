#!/usr/bin/env bash
set -Eeuo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
root="${RESULT_ROOT:?Set RESULT_ROOT to a new directory under evaluation/.result/robotwin}"
python="${UFLOW_PYTHON:-/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python}"
model_gpu="${MODEL_GPU:-4}"
port="${POLICY_PORT:-15806}"
service_pid=""

cleanup() {
  if [[ -n "$service_pid" ]]; then
    kill "$service_pid" 2>/dev/null || true
    wait "$service_pid" 2>/dev/null || true
    service_pid=""
  fi
}
trap cleanup EXIT

cd "$repo"
mkdir "$root"
export HWM_ROOT="${HWM_ROOT:-/home/users/yaoting.huang-labs/hwm}"
export UFLOW_ROBOTWIN_EEF_URDF="${UFLOW_ROBOTWIN_EEF_URDF:-/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/robotwin/aloha/arx5_description_isaac.pruned.urdf}"
export JUICE_T5_DIR="${JUICE_T5_DIR:-/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small}"
export JUICE_SIGLIP2_DIR="${JUICE_SIGLIP2_DIR:-/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 SIM_GPU="${SIM_GPU:-5}"

names=(joint_no_state_20k eef8_no_state_15k eef8_state_15k)
checkpoints=("${JOINT_CHECKPOINT:?}" "${EEF8_CHECKPOINT:?}" "${EEF8_STATE_CHECKPOINT:?}")
failed=0
for index in "${!names[@]}"; do
  name="${names[$index]}"
  echo "$(date -Is) starting $name"
  CUDA_VISIBLE_DEVICES="$model_gpu" "$python" -u -B -m evaluation.simulation.scripts.serve \
    --checkpoint "${checkpoints[$index]}" --unnorm-key robotwin2_0 --weights model --device cuda \
    --steps 20 --seed 0 --host 127.0.0.1 --port "$port" > "$root/${name}.service.log" 2>&1 &
  service_pid=$!
  ready=0
  for attempt in $(seq 1 300); do
    if ! kill -0 "$service_pid" 2>/dev/null; then break; fi
    if "$python" -c 'import socket,sys; s=socket.socket(); s.settimeout(.2); rc=s.connect_ex(("127.0.0.1",int(sys.argv[1]))); s.close(); sys.exit(rc != 0)' "$port"; then
      ready=1
      break
    fi
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then
    echo "$(date -Is) service failed: $name"
    failed=1
    cleanup
    continue
  fi
  if RESULT_ROOT="$root/$name" bash evaluation/simulation/scripts/robotwin2.sh \
    --host 127.0.0.1 --port "$port" --tasks adjust_bottle --modes demo_clean \
    --episodes 1 --seed 0 --seed-offset 0 --execute-horizon 16 \
    --instruction "Use the right arm to grab the brown bottle head-up." \
    --trace-actions --physics-summary --task-timeout 1800 --save-video --skip-render-check \
    > "$root/${name}.run.log" 2>&1; then
    mapfile -d '' videos < <(find "$root/$name/demo_clean/adjust_bottle/native" -name 'episode0.mp4' -print0)
    if [[ ${#videos[@]} == 1 ]]; then
      cp -n -- "${videos[0]}" "$root/$name/right_arm_episode.mp4"
    else
      echo "$(date -Is) expected one video, found ${#videos[@]} for $name"
      failed=1
    fi
  else
    echo "$(date -Is) evaluation failed: $name"
    failed=1
  fi
  cleanup
  echo "$(date -Is) finished $name"
done
printf '{"exit_code":%s,"finished":"%s"}\n' "$failed" "$(date -Is)" > "$root/comparison_status.json"
exit "$failed"
