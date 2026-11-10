#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
snapshot="${1:?Pass the collected training snapshot directory}"
results="${2:?Pass a new evaluation result directory}"
snapshot="$(realpath "$snapshot")"
results="$(realpath -m "$results")"
test ! -e "$results"
mkdir -p "$results/source"
cp -a .output/v0_five_tasks_20261107/source/juice "$results/source/"
cp -a .output/v0_five_tasks_20261107/source/scripts "$results/source/"
cp -a evaluation "$results/source/"
find "$results/source" -type d -name __pycache__ -prune -exec rm -rf {} +

gpu=1
for label in aidc langfang; do
    for steps in 1 16; do
        name="vqav2_report_${label}_s${steps}_20261109"
        mkdir -p "$results/$label"
        docker run -d --name "$name" --gpus "device=$gpu" \
            --user "$(id -u):$(id -g)" --memory 40g --cpus 8 --shm-size 2g \
            -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro \
            -v "$results/source:/workspace:ro" \
            -v "$results/$label:/results:rw" \
            -v "$snapshot/$label/checkpoints:/checkpoints:ro" \
            -w /workspace \
            -e HOME=/results -e PYTHONPATH=/workspace \
            -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
            -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
            -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
            -e TOKENIZERS_PARALLELISM=false -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
            -e JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224 \
            -e JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small \
            docker.hobot.cc/imagesys/juice:m-n_1.1 \
            bash -c '
                set -euo pipefail
                deadline=$((SECONDS + 3600))
                files=()
                for step in 005000 010000 015000 020000 025000 030000 035000 040000; do
                    file="/checkpoints/checkpoint_${step}.pt"
                    while ! test -f "$file"; do
                        if (( SECONDS > deadline )); then
                            echo "Checkpoint download did not finish: $file" >&2
                            exit 1
                        fi
                        sleep 10
                    done
                    files+=("$file")
                done
                exec /opt/juice-5090/bin/python -m evaluation.vqa.checkpoints \
                    --checkpoints "${files[@]}" --result-root "/results/sampling_'"$steps"'" \
                    --weights model --batch 32 --steps "'"$steps"'"
            '
        printf '%s gpu=%s steps=%s\n' "$name" "$gpu" "$steps"
        gpu=$((gpu + 1))
    done
done
printf 'Frozen evaluation source: %s/source\n' "$results"
printf 'Refresh report: %s/miniconda3/envs/juice/bin/python evaluation/training_curves.py --snapshot %q --evaluation-root %q --report evaluation/TRAINING_REPORT_20261109.md\n' \
    "/home/users/yaoting.huang-labs" "$snapshot" "$results"
