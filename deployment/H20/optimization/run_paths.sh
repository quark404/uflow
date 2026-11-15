#!/usr/bin/env bash

h20_experiment_output() {
  local name=$1
  local base=${UFLOW_EXPERIMENT_ROOT:-/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training}
  printf '%s/%s/%s_%s_%s\n' "$base" "$(date +%F)" "$name" "$(date +%H%M%S)" "$$"
}
