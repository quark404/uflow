---
name: posttraining
description: Initialize and run posttraining from a compatible pretrained uflow checkpoint. Load when configuring or launching posttraining.
---

# Posttraining SOP

## 1. Initialize

- Set `posttrain_from` to a complete, verified checkpoint. Cluster inputs must be published under an owned, versioned bucket path.
- Initialize the complete raw `model` from the checkpoint, never `ema` or `ema_fast`. Strictly load every model parameter; do not use backbone-only initialization or discard task embeddings.
- Start a fresh optimizer, both EMAs, learning-rate schedule, and step counter. Use `--resume` only to continue a posttraining run and restore its complete state.
- Inherit the checkpoint's `use_task_embedding` and `num_objectives` when unspecified; reject explicit conflicts. Legacy trajectory checkpoints without the flag use task embeddings. Resume follows the same rule. Check action/state representation, horizon, language protocol and objective order; use the target dataset's own train-only normalization.

## 2. Clean2500 Baseline

- Reuse `deployment/H20/scripts/clean2500_flow/submit.py`: EEF8 action and state, five tasks at `6:1:1:1:1`, V/L/A weights `1/0.25/1`, and cosine LR.
- Follow `training.md` and `cluster.md` for fixed validation, TensorBoard, checkpoints, inputs, snapshot, submission and live verification. Confirm the full recipe before starting.
