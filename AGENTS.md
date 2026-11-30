# Project Instructions & Agent Operations Guide (`uflow`)

> **Golden Rule:** Read this file before acting, then load only the task-specific files routed in §3. The user's latest prompt takes precedence. **Repo access does NOT grant authorization** to submit/restart/cancel cluster jobs, publish to `/horizon-bucket/`, modify recipes, install packages, or delete unverified data/checkpoints. **Execution Mode is code-read-only:** requests to submit, smoke-test, run evaluation, resume, or monitor must **not** edit Git-tracked files; stop and ask to switch to Dev Mode if a CLI knob is missing or code fixes are needed.

---

## 1. Project Snapshot

- **What:** Unified Vision / Language / Action flow-matching training framework (image-text + trajectory co-training, trajectory-only training, separate VQA / simulation evaluation).
- **Names:** Project `uflow`, Python package `juice` (install: `docs/install.md`). Default branch: `juice-v0`.
- **Map:** `juice/` library · `scripts/` CLIs · `deployment/{H20,5090,model_server}/` configs, images, submit, serving · `data/` registries & ledgers (no Python) · `evaluation/{vqa,simulation}/` benchmarks · `tests/` regression · `examples/` small demos · `docs/` human guides. Details: `docs/layout.md`.
- **Source of truth:** Code > docs. Procedures live in `.agent/instructions/`; human architecture/usage guides live in `docs/`; dataset facts live in `data/`. State each rule once in its owning file.

## 2. Redlines (Always Apply)

One line each; the owning file holds the detail.

| # | Rule | Owner |
| :-- | :--- | :--- |
| 1 | **Verify live state first:** check `git status`, branch, live PIDs, GPU usage, and completion markers before acting; never launch duplicate jobs or transfers. | `cluster.md` §1 |
| 2 | **Never** `reset`, `clean`, commit, branch, push, or overwrite unknown local edits without explicit authorization. | `engineering.md` §4 |
| 3 | `/horizon-bucket/robot_lab{,2}/` is **read-only**. Approved publishes go to new versioned paths under your user dir; never `rsync --delete`. | `cluster.md` §2 |
| 4 | Zero credentials, tokens, or download URLs in code, configs, docs, or logs. | `cluster.md` §1 |
| 5 | No datasets, checkpoints, traces, TensorBoard events, or `.planning/` in Git. Preserve the `outputs` symlink and `juice.egg-info`. | `engineering.md` §4 |
| 6 | Validate external inputs **once** at boundaries; no internal defensive boilerplate; no unrequested hashing / `.sha256` sidecars. | `engineering.md` §2 |
| 7 | Preserve training invariants (optimizer, loss weights, validation cadence, full rank-0 checkpoint) unless explicitly overridden; never mask OOM by shrinking backbone, swapping optimizer, or dropping modalities. | `training.md` |
| 8 | All AIDI submissions must run via `scripts/launch/aidi_common.py` from a clean checkout / frozen snapshot in `~/uflow-operations/`; query by run name / `job_id` instead of blindly resubmitting. | `cluster.md` §4 |
| 9 | **Code-freeze on submit (Execution Mode):** never edit Git-tracked code, base configs, or submit templates (even temporarily); render per-run specs strictly under `~/uflow-operations/<run_id>/`. | `cluster.md` §3 |
| 10 | Never assume `state[t] = action[t-1]`; split train/val by complete episode; fit normalization on train only. | `data.md` |
| 11 | Never write scratch files directly under `/tmp/`; isolate under `/tmp/yaoting.huang-labs/` and clean up after validation (sole exception: `aidi_common.py`'s `<20B` SDK `TMPDIR`). | `cluster.md` §2 |

## 3. Task Routing

All instruction files live in `.agent/instructions/` (5 files total). **Core** files apply to every change.

| Task | Load |
| :--- | :--- |
| **Any change (core)** | `engineering.md` + `cluster.md` (§1–2 for auth/storage/runtime) |
| Training config / loop, pretraining, posttraining, smoke runs | + `training.md` (human guides: `docs/train.md`, `docs/loss.md`) |
| Cluster packaging, submission, monitoring | + `cluster.md` (+ `training.md` for training / + `evaluation.md` for eval) |
| Dataset onboarding, conversion, loading, normalization, publication, recipe ledger | + `data.md` (`data/README.md`, `data/vqa/datasets.json`, `data/readiness.md`) |
| VQA / simulation evaluation, VL2V / VA2V visual rollouts | + `evaluation.md` (+ `cluster.md` when submitting) |
| Architecture questions | `docs/architecture.md`, `docs/layout.md`, `docs/loading.md` |
| Diagnosis, metrics, loss reports | `.codex/skills/{debug,tensorboard,results-analysis}/SKILL.md` → Chinese reports in `docs/.report/<date>/<run-id>/` |

## 4. Quick Commands

```bash
make test             # full offline suite (CPU, no bucket, no cluster)
make test-data        # dataloader tests
make test-training    # training tests
make test-evaluation  # VQA + simulation evaluation tests
```

## 5. Definition of Done

1. **Dev Mode:** Change is minimal, placed in the owning module (`engineering.md` §3), with affected docs updated.
2. Relevant tests added/updated (docstring stamped `Last modified: YYYY-MM-DD`) and executed.
3. **Execution / Submission Mode:** Git-tracked files remain untouched (`git status --short` verified) and the report includes `job_id`, `git rev-parse HEAD`, and key run settings (zero credentials).
4. Report exact commands + pass/fail results, anything skipped, and residual risk. Never claim unexecuted checks passed.
5. When experiment results are finalized or an ineffective ablation is removed, update `docs/experiments/` in Dev Mode or with explicit doc-edit approval.