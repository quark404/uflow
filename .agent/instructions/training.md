---
name: training-runs
description: Invariants, defaults, posttraining initialization, and OOM/failure triage for uflow training runs (local or cluster). Load when editing training configs or the training loop, or before starting any pretraining, posttraining, or smoke run.
---

# Training & Posttraining SOP

Human guides: `docs/train.md`, `docs/loss.md`, `docs/architecture.md`. Authorization, storage, and cluster submission: `cluster.md`.

## 1. Non-Negotiable Invariants

- **Optimizer:** AdamW only.
- **Distributed:** Keep DDP `gradient_as_bucket_view`, matching zero-grad logic, and independent `PrefixStore` process groups.
- **Loss:** Baseline V/L/A modality loss weights are **`1 / 0.25 / 1`** with `domain_window_v1` valid-target reduction and independent noise timesteps per modality. Explicitly requested ablations may change loss weights; record the recipe. Dataset **sampling** weights are separate from modality **loss** weights.
- **Checkpoints:** Full checkpoints contain model, AdamW states, and both EMAs; save on rank 0 only.
- **Engine:** One training engine for all routes (image-text + trajectory, trajectory-only); never fork a trainer per experiment.

## 2. Configuration Defaults & Parameterized Launches

- Base configs in `deployment/{H20,5090}/configs/` and `scripts/launch/cluster_profiles.yaml` are **read-only baselines during submission**. Never duplicate `submit.py` or edit tracked configs in-place to launch a run; render per-run overrides strictly under `~/uflow-operations/<run_id>/`.
- **Global batch = GPUs × micro × accumulation.** Recompute and record whenever `micro` or `accumulation` changes.

| Preset | micro | accumulation | Extra |
| :--- | ---: | ---: | :--- |
| H20 4×8 | 64 | 2 | `global_batch=4096`, `trajectory_checkpoint_every=0` |
| H20 1×2 | 64 | 2 | `global_batch=256`, `trajectory_checkpoint_every=0` |
| 5090 test | 8 | 16 | `mmrit_sdpa_backend=cudnn`, `trajectory_checkpoint_every=2` |

- Keep DataLoader defaults consistent with `scripts/launch/cluster_profiles.yaml` and `docs/train.md` (persistent workers, `file_system` sharing; check CPU, `/dev/shm`, and FD capacity before launch). CPU preparation ranks, loader workers, and GPUs are independent — never derive one from another.

## 3. Data Feeding & Observability

- **Image-text:** Stream LMDB with live tokenizer filtering.
- **Trajectory:** Read pre-built offline per-source task indexes; never rebuild at runtime. Rebuild manually only after task-window or filter code changes (`data.md` §3B).
- **Source selection:** Active sources are strictly whatever the frozen recipe declares — verify in the submission config, never infer from registration or past baselines; ignore legacy `D04`. Sampled readability ≠ training acceptance. Large-scale recipe ledger: `data.md` §5.
- **Observability (every new run, including smoke tests):** Enable TensorBoard (cluster: `/job_tboard/<run_name>`) and fixed holdout validation (default every **1,000** steps; isolated at startup by episode/image). Validation loss ≠ VQA accuracy or robot success rate (`evaluation.md`).

## 4. OOM & Failure Triage

- **OOM:** Profile parameters, optimizer states, EMA, gradients, and activations first. Never mask OOM by switching to SGD, shrinking the backbone, or dropping modalities.
- **Failures:** Stop the run once confirmed, diagnose with `.codex/skills/debug/`, and **report root cause before modifying tracked code or relaunching** (no silent hotfix-and-resubmit).
- Logs/checkpoints go to personal JFS `uflow-training/` or cluster `/job_data`; never into Git.

## 5. Posttraining

- Set `posttrain_from` to a complete, verified checkpoint (cluster inputs must be under an owned, versioned `/horizon-bucket/` path).
- Initialize the complete raw `model` from the checkpoint — **never** `ema` or `ema_fast`. Strictly load every model parameter (no backbone-only init, no discarding task embeddings).
- Start a fresh optimizer, both EMAs, LR schedule, and step counter. Use `--resume` only to continue an existing posttraining run with full state restore.
- Inherit the checkpoint's objective-embedding setting and `num_objectives`; verify action/state representation, horizon, language protocol, and objective order; fit normalization on the target dataset's `train` split only.
- **Clean2500 baseline:** EEF8 action/state, five tasks at `6:1:1:1:1`, V/L/A weights `1 / 0.25 / 1`, cosine LR (`deployment/H20/scripts/clean2500_flow/submit.py`). Confirm full recipe before launch.

## 6. Local Dry Run

```bash
conda activate uflow-h20
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2 \
  --set batch_size=256 micro_batch_size=64 grad_accum_steps=2 trajectory_checkpoint_every=0
```