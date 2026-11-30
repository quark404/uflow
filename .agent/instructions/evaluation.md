---
name: evaluation-operations
description: Run, monitor, and report uflow VQA benchmarks, RoboTwin simulation campaigns, and VL2V/VA2V qualitative trajectory image rollouts via canonical CLIs without editing repo code. Load for any evaluation campaign, visual rollout, or score report.
---

# Evaluation & Qualitative Rollout SOP

Benchmarks and protocols: `evaluation/README.md`, `evaluation/simulation/README.md`. Authorization, storage, and code-freeze rules: `cluster.md`.

## 1. Entry Points (Zero Code-Edit Launch)

- Use the canonical CLI under `evaluation/vqa/` or `evaluation/simulation/`. **Never edit tracked files or create one-off submission scripts** to launch, parameterize, or resume an evaluation.
- **RoboTwin (5090 & H20):** Single-node multi-GPU campaign entry:

  ```bash
  # Dry-run preflight (default 10,000 episodes / 1,000 interleaved shards)
  python -m evaluation.simulation run --checkpoint <checkpoint> --dry-run

  # Cluster submission (bounded debug smoke or full 10k campaign)
  python -m evaluation.simulation submit --checkpoint <checkpoint> \
    --run-name <unique_run_name> --directory <snapshot_dir> --gpus-per-node 8 \
    --preset cluster-smoke --debug --dry-run

  # Freeze expert-verified instructions; add --submit for a cluster build
  python -m evaluation.simulation build-cache --result-root <new_work_dir> \
    --output-file <frozen_cache.json> --dry-run
  ```

- Pass all run variations (checkpoint, tasks, seeds, `--seed-policy`, `--resume`, `--debug`, `--gpus-per-node`, `--clients-per-gpu`) strictly via CLI flags or an external spec under `~/uflow-operations/<run_id>/`.

## 2. Queue & Concurrency

- Select queue via `submit --queue` (default 5090 AIDC); one job requests one node and `--gpus-per-node` GPUs (one long-lived Policy Server per GPU).
- `--clients-per-gpu` defaults to `4` (check server load/VRAM before raising); Policy Server defaults to `--max-batch-size 4` (`1` for serial inference; batched vs. serial need not be bitwise identical).
- Long jobs use `20,160` min; `--debug` limits to `240` min and requires bounded tasks/seeds or a smoke preset (defaults to bcloud debug queue if `--queue` is omitted). Multi-node execution is rejected until cross-node receipt aggregation is verified.

## 3. Protocol Integrity

- Default full protocol: built-in frozen HWM 100-seed cache (`50 tasks × clean/randomized × 100 seeds = 10,000 episodes`, `episode_shard_size=10` interleaved). `--seeds` / `--seed-range` / `--seed-file` are for debug/targeted runs only.
- Default `--seed-policy strict` never silently swaps failed seeds; `--seed-policy hwm_fallback` is opt-in only. Built-in HWM seeds have no frozen instructions and require online expert checks; in `strict` mode, only episodes matching a frozen instruction in `--prepared-seed-cache` skip online checks (unless `--online-expert-check` is set).
- Published 10k prepared cache: `/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json` (9,804 strict + 196 fallback, 123 seeds replaced — not the original fixed HWM seed protocol). Verify readability per cluster on first use.
- Preserve deterministic per-episode server RNG `(episode_seed, replan_idx)` and instruction selection; never change normalization or success criteria to improve scores; do not screen new seeds unless asked.
- Keep `env_error` strictly separate from `policy_fail`; `--resume` only fills pending/interrupted items and **never** reruns completed `policy_fail`.
- Always report both `success / completed` and `completed / total_manifest`; never report an incomplete campaign as an official 10k score or extrapolate from partial completion.

## 4. Outputs & Reports

- Write new results and videos to a new isolated subdirectory under `evaluation/.result/`; keep existing runs, active snapshots, and legacy ledgers untouched.
- Keep the campaign controller running to reconcile worker receipts into `ledger.sqlite` and `summary.json`; resume strictly against the same frozen manifest.
- Regenerate a report without overwriting existing ones:

  ```bash
  python -m evaluation.simulation report <summary.json> [--output <report.md>]
  ```

## 5. Trajectory Visual Rollouts (VL2V / VA2V)

- Use `examples/predict_trajectory_vision.py` for model predictions (**not** `examples/generate.py`, which only exports ground-truth samples).
- Align an explicit checkpoint, its matching `validation_split.json`, a compatible frozen source snapshot, and the checkpoint's saved action normalization; sample complete held-out episodes only.
- Set `JUICE_T5_DIR`, `JUICE_SIGLIP2_DIR`, and `JUICE_SIGLIP2_DECODER_DIR` to local model dirs; check GPU availability first (`cluster.md` §1).
- Write outputs to an unused Git-ignored dir under `examples/.vision/runs/$RUN_ID` (never touch the tracked `examples/.vision/abc130k/` reference); remove failed/incomplete dirs instead of overwriting.

```bash
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$FROZEN_SOURCE" \
  python "$REPO_ROOT/examples/predict_trajectory_vision.py" \
  --checkpoint "$CHECKPOINT" --validation-split "$VALIDATION_SPLIT" \
  --source "$FROZEN_SOURCE/data/trajectory/sources/abc130k_subtasks.yaml" \
  --output "$REPO_ROOT/examples/.vision/runs/$RUN_ID" \
  --weights ema_fast --count 10 --steps 25 --seed 4242
```