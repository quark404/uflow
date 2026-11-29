---
name: cluster-submission
description: End-to-end SOP to package, submit, and verify uflow AIDI cluster jobs (training and evaluation) on H20 and 5090 without repo edits, packaging errors, permission issues, or duplicate submissions. Load before any cluster submission, resubmission, or job monitoring.
---

# Cluster Submission SOP

Prerequisites: authorization (`runtime.md` §1), run settings (`training.md`), evaluation rules (`evaluation.md`). Platform specifics: `deployment/H20/README.md`, `deployment/5090/README.md`. Use the matching canonical entry point; never copy an unrelated recipe.

## 0. Code-Freeze Contract (Read-Only Repo on Submit)

- **Zero repo edits to submit:** Submitting, smoke-testing, resuming, or monitoring a job must **not** modify Git-tracked code, configs, or launchers, and must **not** add per-experiment `submit.py` files into Git.
- **Parameterize externally:** Pass run-specific fields (`checkpoint`, `run_name`, `queue`, `gpus`, overrides) via canonical CLI flags or render per-run config/spec files strictly inside `~/uflow-operations/<run_id>/`.
- **Missing knob rule:** If a required parameter is not exposed by the canonical CLI/launcher, **stop** and propose adding it once in Dev Mode — never hardcode it into a tracked file or fork a launcher during submission.
- **No silent hotfix-and-resubmit:** If a dry-run or cluster job fails due to code/config bugs, fail fast and report the root cause. Do not silently edit tracked code and relaunch without explicit approval.

## 1. Lock the Run

Confirm and record: queue, image, GPU topology, model/checkpoint, data sources, representation, task weights, `GPUs × micro × accumulation` (training) or shard/seed policy (eval), fixed validation split, checkpoint/output path, TensorBoard path, and a **unique run name**.

## 2. Verify Inputs

- Inputs must be published `/horizon-bucket/` paths, including matching per-source task indexes and normalization stats.
- Check readability and directory traversal (`+x`) as the job user — `0700` local caches fail on the cluster.
- Check `git status --short` before submission; report any unexpected dirty tracked files instead of silently bundling them.

## 3. Freeze & Package

1. Write per-run rendered specs/overrides and copy the exact source, config, and image declaration (plus required dependencies) into a new private directory under `~/uflow-operations/<run_id>/`. Never edit an active run's snapshot or mutate tracked repo templates. Do **not** generate hash/checksum scripts or sidecar files.
2. Verify Python, PyTorch/CUDA/NCCL, and imports in the target image; ensure `PYTHONPATH` covers separately uploaded dependencies.
3. Compilation caches: short per-job paths under node-local `/tmp` (never JFS or bucket).
4. Inspect the AIDI upload layout. Example: if `deployment/H20` uploads as top-level `H20`, create `deployment/` and `cp -r H20 deployment/H20` (`mv` fails on read-only snapshots). Verify paths and permissions before launch.

## 4. Submit Idempotently

- **Locked training:** Once `recipe.lock.yaml` is compiled and published, run `python -B -m scripts.launch.train_recipe submit --recipe "$RECIPE_LOCK" --profile "$PROFILE"` from a clean checkout. It checks the lock, Profile, global batch and Git state, then packages `HEAD` without reading a training batch. `--dry-run` is optional and only prints the plan.
- **Other workflows:** Run the entry point's `--dry-run` first to verify queue duration, GPU count, checkpoint/input paths, and isolated output directory.
- **Canonical entry points only:** Use `train_recipe` for locked training and the appropriate platform wrapper for legacy training or evaluation. Custom SDK scripts still require explicit approval and must stay outside Git. All SDK submissions must pass through `scripts/launch/aidi_common.py`, which clears proxy variables.
- Write a submission-start marker **before** calling the SDK; save a sanitized receipt (`job_id`, `git rev-parse HEAD`, `git status --short`, rendered settings, zero credentials) after acceptance.
- Ambiguous response → query AIDI by run name / `job_id` and inspect the receipt. **Never** blindly resubmit.

## 5. Verify Real Execution

Queue status (`SUCCESS` / `RUNNING`) is not proof of execution. Check and report separately:

- Rank-0 logs and actually allocated CPUs/GPUs.
- Source-index reuse and fixed validation split loading (training), or SAPIEN renderer preflight, active policy servers, and shard receipts (evaluation).
- `tensorboard_ready` and event mapping under `/job_tboard/<run_name>` (training).
- Checkpoint/receipt creation and `/job_data` or `evaluation/.result/` persistence.
