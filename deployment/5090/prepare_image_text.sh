#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
cd "$(dirname "$0")/../.."
directory="${1:?Provide a fresh owned JFS evidence directory}"
mkdir -p "$directory"
python -u -m scripts.data.vqa.publish_converted --wait --evidence "$directory/publication"
python -u -m scripts.data.vqa.deduplicate \
  --catalog deployment/5090/configs/v0_bucket_dataset_info.json \
  --working-directory "/tmp/yaoting.huang-labs/uflow/dedup-$(basename "$directory")" \
  --output "$directory/dedup.sqlite" \
  --publish-root /horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/vqa_extended/v2_lmdb_20261115
