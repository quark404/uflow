# Project Instructions & Agent Operations Guide (`uflow`)

> **Golden Rule:** Read this file before acting, then load only the task-specific files routed in §3 (index: `.agent/README.md`). The user's latest prompt takes precedence. **Repo access does NOT grant authorization** to submit/restart/cancel cluster jobs, publish to `/horizon-bucket/`, modify recipes, install packages, or delete unverified data/checkpoints.

---

## 1. Project Snapshot

- **What:** unified Vision / Language / Action flow-matching training framework (image-text + trajectory co-training, trajectory-only training, separate VQA / simulation evaluation).
- **Names:** project `uflow`, Python package `juice` (install: `docs/install.md`). Default branch: `juice-v0`.
- **Map:** `juice/` library · `scripts/` CLIs · `deployment/{H20,5090,model_server}/` configs, images, submit, serving · `data/` registries & ledgers (no Python) · `evaluation/` benchmarks · `tests/` regression · `examples/` small demos · `docs/` human guides. Details: `docs/layout.md`.
- **Source of truth:** code > docs. Dataset facts live in `data/`; procedures live in `.agent/instructions/`; never duplicate one into the other.

## 2. Redlines (Always Apply)

One line each; the owning file holds the detail.

| # | Rule | Owner |
| :-- | :--- | :--- |
| 1 | **Verify live state first:** `git status`, branch, live PIDs, GPU usage, completion markers (`TRANSFER_COMPLETED.json`, `conversion_status.json`, `COMPLETED.json`). Never launch duplicate downloads, conversions, or jobs. | `runtime.md` §2 |
| 2 | **Never** `reset`, `clean`, commit, branch, push, or overwrite unknown local edits without explicit authorization. | `git.md` |
| 3 | `/horizon-bucket/robot_lab{,2}/` is **read-only**. Publish (approved only) to new versioned paths under your user dir; never `rsync --delete`. | `runtime.md` §4–5 |
| 4 | No credentials, tokens, or download URLs in code, configs, docs, receipts, or logs. | `runtime.md` §3 |
| 5 | No datasets, checkpoints, traces, TensorBoard events, or `.planning/` in Git. Preserve `outputs` symlink and `juice.egg-info`. | `git.md` |
| 6 | Validate external inputs **once** at boundaries; no internal defensive boilerplate; no custom hashing / fingerprints / `.sha256` sidecars. | `engineering.md` §2 |
| 7 | Training defaults: **AdamW**, DDP `gradient_as_bucket_view`, baseline **V/L/A loss weights `1 / 0.25 / 1`**, TensorBoard + fixed holdout validation (every 1,000 steps) on every run, full checkpoints (model + AdamW + dual EMA) on rank 0. Explicitly requested loss ablations may change weights. | `training.md` |
| 8 | Never mask OOM by swapping optimizer, shrinking backbone, or dropping modalities — profile first. | `training.md` §5 |
| 9 | Cluster jobs run from a frozen snapshot in `~/uflow-operations/`; never edit an active snapshot; query by run name / `job_id` instead of resubmitting. | `cluster.md` |
| 10 | Never assume `state[t] = action[t-1]`; split train/val by complete episode; fit normalization on train only. | `data.md` §3B |

## 3. Task Routing

All instruction files live in `.agent/instructions/`. **Core** files load for every change; see `.agent/instructions/engineering.md` and `.agent/instructions/testing.md` for engineering and test rules.

| Task | Load |
| :--- | :--- |
| **Any change (core)** | `engineering.md` + `runtime.md` + `git.md` |
| Training config / loop, any training run | + `training.md` (human guide: `docs/train.md`, `docs/loss.md`) |
| Cluster packaging, submission, monitoring | + `training.md` + `cluster.md` (`deployment/H20/README.md`, `deployment/5090/README.md`) |
| Dataset onboarding, conversion, loading, normalization, publication | + `data.md` (`data/README.md`, `data/vqa/datasets.json`, `data/vqa/processing.json`) |
| Large-scale recipe revision | + `training-data-versions.md` (`data/readiness.md`) |
| Tests and test cleanup | + `testing.md` (`tests/README.md`) |
| VQA / simulation evaluation | + `evaluation.md` (`evaluation/README.md`) |
| VL2V / VA2V trajectory images | + `trajectory-vision.md` (outputs: `examples/.vision/`) |
| Architecture questions | `docs/architecture.md`, `docs/layout.md`, `docs/loading.md` |
| Diagnosis, metrics, loss reports | `.codex/skills/{debug,tensorboard,results-analysis}/SKILL.md` → Chinese reports in `docs/.report/<date>/<run-id>/` |

## 4. Quick Commands

```bash
make test            # full offline suite (CPU, no bucket, no cluster)
make test-data       # dataloader tests
make test-training   # training tests
python -m scripts.train.train --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2
```

## 5. Definition of Done

1. Change is minimal, placed in the owning module (`engineering.md` §4), with affected docs updated.
2. Relevant tests added/updated (docstring stamped `Last modified: YYYY-MM-DD`) and executed.
3. Report lists exact commands + results, anything skipped, and residual risk. Never claim unexecuted checks passed.
