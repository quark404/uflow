#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
cd "$(dirname "$0")/../../.."
directory="${1:?Provide a JFS output directory}"
cache_dir="${2:?Provide a persistent JFS dataset-index directory}"
shift 2
mkdir -p "$directory"
python -u -m scripts.data.vqa.deduplicate \
  --catalog deployment/5090/configs/v0_bucket_dataset_info.json \
  --cache-dir "$cache_dir" \
  --working-directory "$directory" \
  --output "$directory/dedup.sqlite" "$@"
