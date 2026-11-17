#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HWM_ROOT="${HWM_ROOT:-$(dirname "${ROOT}")/hwm-main}"
IMAGE="docker.hobot.cc/imagesys/starvla-robotwin:20260806"
if [[ "${1:-}" == "--prepare" ]]; then
  shift
  cd "${ROOT}"
  for argument in "$@"; do
    if [[ "${argument}" == "--dry-run" ]]; then
      exec python -B -m evaluation.simulation.robotwin2.prepare "$@"
    fi
  done
  cache=""
  args=("$@")
  for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[i]}" == "--cache-dir" ]]; then
      (( i + 1 < ${#args[@]} )) || { echo '--cache-dir needs a path' >&2; exit 2; }
      cache="${args[i+1]}"
    fi
  done
  [[ -n "${cache}" ]] || { echo '--cache-dir is required' >&2; exit 2; }
  : "${SIM_GPU:?select an idle local simulator GPU explicitly}"
  cache="$(realpath -m "${cache}")"
  parent="$(dirname "${cache}")"
  mkdir -p "${parent}"
  image_id="$(docker image inspect "${IMAGE}" --format '{{.Id}}')"
  exec docker run --rm --user "$(id -u):$(id -g)" --gpus "device=${SIM_GPU}" \
    --network host --shm-size=1g \
    --mount "type=bind,src=${ROOT},dst=${ROOT},readonly" \
    --mount "type=bind,src=${parent},dst=${parent}" \
    --workdir "${ROOT}" --env "PYTHONPATH=${ROOT}" --env "ROBOTWIN_CLIENT_IMAGE_ID=${image_id}" \
    --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1 \
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    --env OMP_NUM_THREADS=2 --env OPENBLAS_NUM_THREADS=2 \
    --entrypoint /bin/bash "${IMAGE}" -c '
      set -euo pipefail
      SAPIEN_DIR="$(python3 -B -c "import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec(\"sapien\").origin).parent)")"
      export VK_ICD_FILENAMES="${SAPIEN_DIR}/vulkan_library/nvidia_icd.json"
      export __EGL_VENDOR_LIBRARY_FILENAMES="${SAPIEN_DIR}/vulkan_library/10_nvidia.json"
      exec python3 -u -B -m evaluation.simulation.robotwin2.prepare "$@"
    ' seed-preparation "$@"
fi
RESULT_BASE="${ROOT}/evaluation/.result/robotwin"
RESULT_ROOT="${RESULT_ROOT:-${RESULT_BASE}/$(date -u +%Y%m%dT%H%M%SZ)}"
MODULE=evaluation.simulation.scripts.robotwin2_suite
if [[ "${1:-}" == "--smoke" ]]; then
  MODULE=evaluation.simulation.scripts.robotwin2_smoke
  shift
fi
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
cd "${ROOT}"

for argument in "$@"; do
  if [[ "${argument}" == "--dry-run" || ( "${argument}" == "--list-tasks" && "${MODULE}" == *robotwin2_suite ) ]]; then
    exec env PYTHONDONTWRITEBYTECODE=1 python -B -m "${MODULE}" \
      --hwm-root "${HWM_ROOT}" --result-root "${RESULT_ROOT}" "$@"
  fi
done

: "${SIM_GPU:?set SIM_GPU to one explicitly selected idle simulator GPU}"
IMAGE_ID="$(docker image inspect "${IMAGE}" --format '{{.Id}}')"
mkdir -p "${RESULT_BASE}"
eef_mount=()
if [[ -n "${UFLOW_ROBOTWIN_EEF_URDF:-}" ]]; then
  eef_mount=(--mount "type=bind,src=${UFLOW_ROBOTWIN_EEF_URDF},dst=/tmp/uflow-robotwin-training.urdf,readonly"
             --env UFLOW_ROBOTWIN_EEF_URDF=/tmp/uflow-robotwin-training.urdf)
fi
docker run --rm \
  --user "$(id -u):$(id -g)" \
  --gpus "device=${SIM_GPU}" \
  --network host --shm-size=1g \
  --mount "type=bind,src=${ROOT},dst=${ROOT},readonly" \
  --mount "type=bind,src=${HWM_ROOT},dst=${HWM_ROOT},readonly" \
  --mount "type=bind,src=${RESULT_BASE},dst=${RESULT_BASE}" \
  "${eef_mount[@]}" \
  --workdir "${ROOT}" \
  --env "ROBOTWIN_CLIENT_IMAGE_ID=${IMAGE_ID}" \
  --env "ROBOTWIN_MODULE=${MODULE}" \
  --env "PYTHONPATH=${ROOT}" \
  --env HOME=/tmp \
  --env OMP_NUM_THREADS=4 \
  --env OPENBLAS_NUM_THREADS=4 \
  --env "ROBOTWIN_EPISODE_MAX_RETRIES=${ROBOTWIN_EPISODE_MAX_RETRIES:-0}" \
  --env "ROBOTWIN_CACHED_SEED_MAX_RETRIES=${ROBOTWIN_CACHED_SEED_MAX_RETRIES:-0}" \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  --entrypoint /bin/bash "${IMAGE}" -c '
    set -euo pipefail
    SAPIEN_DIR="$(python3 -B -c "import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec(\"sapien\").origin).parent)")"
    export VK_ICD_FILENAMES="${SAPIEN_DIR}/vulkan_library/nvidia_icd.json"
    export __EGL_VENDOR_LIBRARY_FILENAMES="${SAPIEN_DIR}/vulkan_library/10_nvidia.json"
    export XDG_RUNTIME_DIR="/tmp/juice-robotwin-$(id -u)"
    mkdir -p "${XDG_RUNTIME_DIR}"
    chmod 700 "${XDG_RUNTIME_DIR}"
    exec python3 -u -B -m "${ROBOTWIN_MODULE}" "$@"
  ' robotwin-client --hwm-root "${HWM_ROOT}" --result-root "${RESULT_ROOT}" "$@"
