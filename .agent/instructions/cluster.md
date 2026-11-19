---
name: cluster-submission
description: End-to-end SOP to package, submit, and verify uflow AIDI cluster jobs (training and evaluation) without packaging, permission, or duplicate-submission failures.
---

# Cluster Submission SOP

Follow `runtime.md` for authorization redlines, bucket paths, and hardware defaults. Select the matching H20 or 5090 entry point rather than copying an unrelated recipe.

## 1. Pre-Flight & Packaging

1. **Lock Recipe & Resources:** Confirm queue, image, GPU topology, model, data sources, representation, task weights, `GPUs × micro × accumulation`, fixed validation split, checkpoint interval, and TensorBoard path. *(Note: CPU preparation ranks, loader workers, and GPUs are separate settings—never infer CPU ranks from GPU count).*
2. **Verify Bucket Inputs:** Use published `/horizon-bucket/` paths for cluster inputs, including matching per-source task indexes and normalization stats. Verify file readability and directory traversal (`+x`) permissions from the job user (`0700` local caches will fail on cluster).
3. **Freeze Code Snapshot:** Copy the exact source and required dependencies into a private, persistent run directory under `~/uflow-operations/` outside Git. Never edit an active run's snapshot.
4. **Check Runtime & Upload Layout:**
   - Verify Python, PyTorch/CUDA/NCCL, and required imports in the target image; ensure `PYTHONPATH` includes any separately uploaded dependencies.
   - Use short, per-job local `/tmp` paths for compilation caches (never JFS or bucket).
   - Inspect the AIDI upload layout: e.g., if `deployment/H20` uploads as top-level `H20`, create `deployment/` and run `cp -r H20 deployment/H20` (`mv` fails on read-only snapshots). Verify resulting paths and permissions before launch.

## 2. Submit & Verify

1. **Select Entry Point:** Reuse `deployment/H20/submit/submit.py` or the matching platform entry point after checking its recipe. For custom AIDI SDK submissions, use `JobSubmitParamForAIDI`, `AIDIJobSubmitter`, and `protect_launcher` from `deployment/5090/submit/sdk.py`.
2. **Idempotent Submission:** Use a unique run name and private submission directory. Write a submission-start marker *before* invoking the SDK, and save a sanitized receipt (job ID + settings, zero credentials) after acceptance. If the response is ambiguous, query AIDI for the run name and inspect the receipt before retrying to avoid duplicate jobs.
3. **Verify Actual Execution:** Queue acceptance (`SUCCESS`/`RUNNING`) is **not** proof of training. Inspect and report separately:
   - Rank-0 logs and actual allocated CPUs/GPUs.
   - Source-index reuse and fixed validation split loading.
   - `tensorboard_ready` and event mapping under `/job_tboard/<run_name>`.
   - Checkpoint creation and `/job_data` export/persistence policy.
