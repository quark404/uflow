---
name: trajectory-vision
description: Generate and inspect qualitative model-predicted held-out trajectory images for VL2V and VA2V tasks. Trigger when running trajectory visual rollouts, world-model/goal-prediction image generation, or inspecting VL2V/VA2V overview grids.
---

# Trajectory Image Generation SOP

> **Script Rule:** Use `examples/predict_trajectory_vision.py` for model predictions (**not** `examples/generate.py`, which only exports ground-truth dataset samples). Pass the checkpoint's matching trajectory source config explicitly via `--source`; the command below uses ABC-130K only as an example.

## 1. Pre-Flight & Environment Setup

- **Alignment:** Select an explicit checkpoint, its matching `validation_split.json` (the script verifies split fingerprint and task compatibility), a compatible frozen source snapshot, and the checkpoint's saved action normalization. Sample complete held-out episodes only.
- **Env Vars & GPU:** Point `JUICE_T5_DIR`, `JUICE_SIGLIP2_DIR`, and `JUICE_SIGLIP2_DECODER_DIR` to local model directories. Check GPU availability first (`runtime.md` §2); never disturb active training jobs or modify checkpoints.

## 2. Run Generation & Manage Artifacts

Execute from the frozen source directory with an explicit, unused `--output` under `examples/.vision/runs/`:

```bash
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$FROZEN_SOURCE" \
  python "$REPO_ROOT/examples/predict_trajectory_vision.py" \
  --checkpoint "$CHECKPOINT" --validation-split "$VALIDATION_SPLIT" \
  --source "$FROZEN_SOURCE/data/trajectory/sources/abc130k_subtasks.yaml" \
  --output "$REPO_ROOT/examples/.vision/runs/$RUN_ID" \
  --weights ema_fast --count 10 --steps 25 --seed 4242
```

- **Artifact Hygiene:** Keep outputs in the Git-ignored `examples/.vision/runs/$RUN_ID` folder, never in the tracked `examples/.vision/abc130k/` reference snapshot. Remove failed or incomplete run directories rather than overwriting them.
