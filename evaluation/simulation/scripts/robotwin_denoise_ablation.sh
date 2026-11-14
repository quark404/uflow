#!/usr/bin/env bash
set -Eeuo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python="${UFLOW_PYTHON:-/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python}"
checkpoint="${UFLOW_CHECKPOINT:?set UFLOW_CHECKPOINT}"
root="${RESULT_ROOT:?set RESULT_ROOT to a new directory under evaluation/.result/robotwin}"
model_gpu="${MODEL_GPU:-6}"
sim_gpu="${SIM_GPU:-7}"
port="${POLICY_PORT:-15806}"
service_pid=""

cleanup() {
  if [[ -n "$service_pid" ]]; then
    kill "$service_pid" 2>/dev/null || true
    wait "$service_pid" 2>/dev/null || true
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
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export SIM_GPU="$sim_gpu"
read -r -a steps <<< "${DENOISE_STEPS:-$(seq -s ' ' 1 20)}"
failed=0

for count in "${steps[@]}"; do
  echo "$(date -Is) starting denoise_steps=$count"
  CUDA_VISIBLE_DEVICES="$model_gpu" "$python" -u -B -m evaluation.simulation.scripts.serve \
    --checkpoint "$checkpoint" --unnorm-key robotwin2_0 --weights model --device cuda \
    --steps "$count" --seed 0 --host 127.0.0.1 --port "$port" \
    > "$root/service_${count}.log" 2>&1 &
  service_pid=$!
  ready=0
  for attempt in $(seq 1 180); do
    if ! kill -0 "$service_pid" 2>/dev/null; then
      break
    fi
    if "$python" -c 'import socket,sys; s=socket.socket(); s.settimeout(.2); rc=s.connect_ex(("127.0.0.1",int(sys.argv[1]))); s.close(); sys.exit(rc != 0)' "$port"; then
      ready=1
      break
    fi
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then
    echo "$(date -Is) service failed for steps=$count"
    failed=1
    cleanup
    service_pid=""
    continue
  fi
  if RESULT_ROOT="$root/steps_$count" bash evaluation/simulation/scripts/robotwin2.sh \
    --host 127.0.0.1 --port "$port" --tasks adjust_bottle --modes demo_clean \
    --episodes 1 --seed 0 --seed-offset 0 --execute-horizon 16 \
    --instruction "Use the right arm to grab the brown bottle head-up." \
    --experimental-self-collision-guard --experimental-short-path-fallback \
    --experimental-chunk-blend-steps 4 --trace-actions --physics-summary \
    --task-timeout 1800 --save-video --skip-render-check \
    > "$root/run_${count}.log" 2>&1; then
    mapfile -d '' videos < <(find "$root/steps_$count/demo_clean/adjust_bottle/native" -name 'episode0.mp4' -print0)
    if [[ ${#videos[@]} == 1 ]]; then
      cp -n -- "${videos[0]}" "$root/steps_$count/right_arm_episode.mp4"
    else
      echo "$(date -Is) expected one video, found ${#videos[@]} for steps=$count"
      failed=1
    fi
  else
    echo "$(date -Is) evaluation failed for steps=$count"
    failed=1
  fi
  cleanup
  service_pid=""
  "$python" -B -m evaluation.simulation.scripts.robotwin_denoise_summary "$root" "${steps[@]}" \
    > "$root/summary.json"
  echo "$(date -Is) finished denoise_steps=$count"
done

printf '{"status":"%s","finished":"%s"}\n' "$([[ $failed == 0 ]] && echo complete || echo failed)" \
  "$(date -Is)" > "$root/ablation_status.json"
exit "$failed"
