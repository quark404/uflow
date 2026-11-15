#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
checkpoint="$(realpath "${1:?Pass the completed AIDC 40k checkpoint}")"
results="$(realpath -m "${2:?Pass a new result directory under evaluation/.result}")"
mode="${3:-grid}"
case "$mode" in
    grid) workers="1 2 3 4" ;;
    w3-dense) workers="1 4 5" ;;
    *) printf 'Unknown ablation mode: %s\n' "$mode" >&2; exit 2 ;;
esac
test ! -e "$results"
mkdir -p "$results/source"
cp -a .output/evaluation/vqav2_cluster_checkpoints_20261109/source/{juice,scripts,evaluation} "$results/source/"
cp evaluation/vqa/guidance_ablation.py "$results/source/evaluation/vqa/"

for worker in $workers; do
    steps="1 2 4 8 16"
    if [[ "$mode" == w3-dense ]]; then
        guidance="3"
        case "$worker" in
            1) steps="3 15 14" ;;
            4) steps="5 13 12 6" ;;
            5) steps="7 9 10 11" ;;
        esac
    else
        case "$worker" in
            1) guidance="1 0.5" ;;
            2) guidance="1.5 2" ;;
            3) guidance="3 5" ;;
            4) guidance="1.25 1.75 2.25 2.5"; steps="1" ;;
        esac
    fi
    docker run -d --name "vqav2_guidance_$(basename "$results")_$worker" \
        --gpus "device=$worker" --user "$(id -u):$(id -g)" \
        --memory 40g --cpus 4 --shm-size 2g \
        -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro \
        -v "$results/source:/workspace:ro" \
        -v "$results:/results:rw" \
        -v "$checkpoint:/checkpoints/checkpoint_040000.pt:ro" \
        -w /workspace -e HOME=/results -e PYTHONPATH=/workspace \
        -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
        -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
        -e JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224 \
        -e JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small \
        docker.hobot.cc/imagesys/juice:m-n_1.1 \
        /opt/juice-5090/bin/python -m evaluation.vqa.guidance_ablation \
        --checkpoint /checkpoints/checkpoint_040000.pt --result-root "/results/worker$worker" \
        --guidance $guidance --steps $steps --batch 32
done
printf 'Frozen source and results: %s\n' "$results"
