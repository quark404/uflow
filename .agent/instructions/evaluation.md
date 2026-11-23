---
name: evaluation-operations
description: Run, monitor, and report uflow VQA and RoboTwin simulation evaluations on H20/5090 via canonical CLI without editing repo code or changing benchmark contracts. Load for any evaluation campaign, result reconciliation, or score reporting.
---

# Evaluation Operations

Benchmarks and protocols: `evaluation/README.md`. Job submission & code-freeze rules: `cluster.md` (authorization required, `runtime.md` §1).

## 1. Entry Points (Zero Code-Edit Launch)

- Use the matching canonical CLI under `evaluation/vqa/` or `evaluation/simulation/`. **Never edit tracked files or create one-off submission scripts** just to launch, parameterize, or resume an evaluation.
- **RoboTwin (both 5090 and H20):** single-node multi-GPU campaign entry (`evaluation/simulation/README.md`):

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

- Select the queue with `submit --queue` (default 5090 AIDC); one job requests one node and `--gpus-per-node` GPUs (one long-lived Policy Server per GPU).
- `--clients-per-gpu` defaults to `4` (configurable; do not raise blindly without checking server load/VRAM).
- Policy Server defaults to `--max-batch-size 4`; use `--max-batch-size 1` for serial inference. Batched and serial floating-point results need not be bitwise identical.
- Long jobs use `20,160` minutes; `--debug` limits runs to `240` minutes and requires explicit bounded tasks and seeds or a smoke preset. Without `--queue`, debug uses the bcloud debug queue.
- Multi-node execution is rejected until cross-node receipt aggregation is verified.

## 3. Protocol Integrity

- Default full protocol uses the built-in frozen HWM 100-seed cache (`50 tasks × clean/randomized × 100 seeds = 10,000 episodes`, `episode_shard_size=10` interleaved). `--seeds` / `--seed-range` / `--seed-file` are for debug/targeted runs only.
- Default `--seed-policy strict` never silently swaps failed seeds; `--seed-policy hwm_fallback` is opt-in only.
- The built-in HWM seed list contains no frozen instructions, so its episodes require online expert checks. In `strict` mode, only episodes matching a frozen instruction from `--prepared-seed-cache` skip that check, unless `--online-expert-check` is set.
- Published 10k prepared cache: `/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json`. It contains 9,804 strict and 196 fallback entries, with 123 seeds actually replaced; this is not the original fixed HWM seed protocol. Verify readability in each cluster location on first use.
- Preserve deterministic per-episode server RNG `(episode_seed, replan_idx)` and deterministic instruction selection; record checkpoint, training domain, task, scenario, seed policy, and actual instruction in receipts.
- **Never** change normalization or success criteria to improve scores; do not screen new seeds unless asked.
- Keep execution/environment errors (`env_error`) strictly separate from policy failures (`policy_fail`); `--resume` only fills pending/interrupted items and **never** reruns completed `policy_fail`.
- Always report both `success / completed` and `completed / total_manifest`; never report an incomplete campaign as an official 10,000-episode score or extrapolate from partial completion.

## 4. Outputs & Reports

- New results and videos go under a new isolated subdirectory in `evaluation/.result/`; preserve existing runs, active snapshots, and legacy ledgers untouched.
- Keep the campaign controller running; it reconciles worker receipts into `ledger.sqlite` and `summary.json` under its new result directory. Resume strictly against the same frozen manifest.
- Regenerate a report without overwriting existing ones:

  ```bash
  python -m evaluation.simulation report <summary.json> [--output <report.md>]
  ```
