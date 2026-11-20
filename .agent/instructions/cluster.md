---
name: cluster-submission
description: End-to-end SOP to package, submit, and verify uflow AIDI cluster jobs (training and evaluation) on H20 and 5090 without packaging, permission, or duplicate-submission failures. Load before any cluster submission, resubmission, or job monitoring.
---

# Cluster Submission SOP

Prerequisites: authorization (`runtime.md` §1), run settings (`training.md`). Platform specifics: `deployment/H20/README.md`, `deployment/5090/README.md`. Use the matching platform entry point; never copy an unrelated recipe.

## 1. Lock the Run

Confirm and record: queue, image, GPU topology, model, data sources, representation, task weights, `GPUs × micro × accumulation`, fixed validation split, checkpoint interval, TensorBoard path, and a **unique run name**.

## 2. Verify Inputs

- Inputs must be published `/horizon-bucket/` paths, including matching per-source task indexes and normalization stats.
- Check readability and directory traversal (`+x`) as the job user — `0700` local caches fail on the cluster.

## 3. Freeze & Package

1. Copy the exact source, config, and image declaration (plus required dependencies) into a new private directory under `~/uflow-operations/`. Never edit an active run's snapshot. Do **not** generate hash/checksum scripts or sidecar files.
2. Verify Python, PyTorch/CUDA/NCCL, and imports in the target image; ensure `PYTHONPATH` covers separately uploaded dependencies.
3. Compilation caches: short per-job paths under node-local `/tmp` (never JFS or bucket).
4. Inspect the AIDI upload layout. Example: if `deployment/H20` uploads as top-level `H20`, create `deployment/` and `cp -r H20 deployment/H20` (`mv` fails on read-only snapshots). Verify paths and permissions before launch.

## 4. Submit Idempotently

- Before invoking AIDI, run `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY` in the submitting shell or remove these variables from the submitter process environment.
- Entry points: `deployment/H20/submit/submit.py` or the matching platform entry. Custom SDK submissions use `JobSubmitParamForAIDI`, `AIDIJobSubmitter`, `protect_launcher` from `deployment/5090/submit/sdk.py`.
- Write a submission-start marker **before** calling the SDK; save a sanitized receipt (job ID + settings, zero credentials) after acceptance.
- Ambiguous response → query AIDI by run name / `job_id` and inspect the receipt. **Never** blindly resubmit.

## 5. Verify Real Execution

Queue status (`SUCCESS` / `RUNNING`) is not proof of training. Check and report separately:

- Rank-0 logs and actually allocated CPUs/GPUs.
- Source-index reuse and fixed validation split loading.
- `tensorboard_ready` and event mapping under `/job_tboard/<run_name>`.
- Checkpoint creation (rank 0) and `/job_data` export/persistence policy.
