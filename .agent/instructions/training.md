---
name: training-runs
description: Invariants and defaults for configuring, launching, and debugging uflow training runs (local or cluster) — AdamW, DDP, V/L/A loss weights, global batch math, fixed validation, TensorBoard, checkpoints, data feeding, OOM triage. Load when editing training configs or the training loop, or before starting any training run including smoke tests.
---

# Training Run SOP

Human guides: `docs/train.md`, `docs/loss.md`, `docs/architecture.md`. Cluster submission & code-freeze rules: `cluster.md`. Starting any run requires authorization (`runtime.md` §1).

## 1. Non-Negotiable Invariants

- **Optimizer:** AdamW only.
- **Distributed:** keep DDP `gradient_as_bucket_view`, the matching zero-grad logic, and independent `PrefixStore` process groups.
- **Loss:** Baseline V/L/A modality loss weights are **`1 / 0.25 / 1`**; `domain_window_v1` valid-target reduction and independent noise timesteps per modality. Explicitly requested experiments may change the relevant loss settings; record the recipe. Dataset **sampling** weights are a separate knob from modality **loss** weights.
- **Checkpoints:** full checkpoints contain model, AdamW states, and both EMAs; save on rank 0 only.
- **Engine:** one training engine for all routes (image-text + trajectory, trajectory-only); never fork a trainer per experiment.

## 2. Configuration Defaults & Parameterized Launches

- Base configs live in `deployment/H20/configs/` or `deployment/5090/configs/` and act as **read-only baselines during submission**.
- **No per-experiment submit scripts in Git:** Do not duplicate `submit.py` folders or edit tracked baseline configs in-place just to launch an ablation or post-training sweep. Render per-run merged configs/overrides under `~/uflow-operations/<run_id>/`. For locked recipes, follow the [canonical submit command](../../scripts/launch/README.md#1-集群训练).
- **Global batch = GPUs × micro × accumulation.** Recompute and record it whenever `micro` or `accumulation` changes.

| Preset | micro | accumulation | Extra |
| :--- | ---: | ---: | :--- |
| H20 4×8 | 64 | 2 | `global_batch=4096`, `trajectory_checkpoint_every=0` |
| H20 1×2 | 64 | 2 | `global_batch=256`, `trajectory_checkpoint_every=0` |
| 5090 test | 8 | 16 | `mmrit_sdpa_backend=cudnn`, `trajectory_checkpoint_every=2` |

- For 2–32 GPUs, use the same [trajectory DataLoader defaults](../../docs/train.md) per rank: `8w/p8/t8`, persistent workers and `file_system` sharing. Check CPU, `/dev/shm` and FD capacity before launch.
- CPU preparation ranks, loader workers, and GPUs are independent settings — never derive one from another.

## 3. Data Feeding

- Image-text: stream LMDB with live tokenizer filtering.
- Trajectory (all sources): read the pre-built offline per-source task indexes; never rebuild at runtime. Rebuild manually only after task-window or filter code changes (`data.md` §3B).
- **Source selection:** the active image-text and trajectory sources are whatever the frozen recipe declares — verify them in the submission config, never infer from registration or a past baseline; ignore legacy `D04`. Sampled readability checks ≠ training acceptance.
- Recipe ledger for large-scale runs: `training-data-versions.md`. Registered/converted data is not active until declared in the recipe.

## 4. Observability (Every New Run, Including Smoke Tests)

- Enable **TensorBoard** (cluster: `/job_tboard/<run_name>`).
- Enable **fixed holdout validation**, default every **1,000** steps. Holdout is isolated at startup (trajectory by episode, image-text by image) and never trained on.
- Validation loss ≠ VQA accuracy or robot success rate; use `evaluation.md` for those.

## 5. OOM & Failure Triage

- **OOM:** profile parameters, optimizer states, EMA, gradients, and activations first. Never mask OOM by switching to SGD, shrinking the backbone, or dropping modalities.
- **Failures:** stop the run once an issue is confirmed, diagnose with `.codex/skills/debug/`, and **report root cause before modifying tracked code or relaunching** (no silent hotfix-and-resubmit).
- Logs/checkpoints go to personal JFS `uflow-training/` or cluster `/job_data`; never into Git.

## 6. Local Dry Run

```bash
conda activate uflow-h20
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2 \
  --set batch_size=256 micro_batch_size=64 grad_accum_steps=2 trajectory_checkpoint_every=0
```
