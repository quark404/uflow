---
name: runtime-storage-policy
description: Infrastructure guardrails, authorization rules, storage hierarchy, and H20/5090 hardware defaults for uflow. Trigger whenever accessing storage paths (/horizon-bucket, JFS, /tmp), configuring batch/loader parameters, or checking operational permissions.
---

# Runtime, Storage & Hardware Policy

Global infrastructure rules governing permissions, storage routing, and hardware defaults. For step-by-step cluster submission, see `cluster.md`.

## 1. Hard Guardrails (Authorization & Security)

- **Strict Authorization Required:** **NEVER** perform the following without explicit user approval:
  - Submit, restart, or cancel cluster jobs.
  - Disturb other users' GPUs or active processes.
  - Publish objects to `/horizon-bucket/` or delete existing model weights/checkpoints.
  - Install new system or Python dependencies.
- **Zero-Credential Policy:** **NEVER** hardcode, print, or commit credentials, tokens, or download URLs in code, configs, receipts, docs, or terminal logs.
- **Immutability:** **NEVER** modify running jobs' frozen snapshots, rewrite historical run outputs, or overwrite existing bucket objects.
- **No Ad-Hoc Integrity/Hash Tooling:** **NEVER** write custom hash/checksum verification scripts or emit extra `.sha256`/`.md5` sidecar files during local runs, snapshot freezing, or scratch caching (bucket publication verification in `data.md` is the sole exception).

## 2. Storage & Directory Topology

Strictly route files to their designated storage tiers:

| Storage / Path | Access Mode | Allowed Contents & Rules |
| :--- | :--- | :--- |
| **`/horizon-bucket/`** | **Read-Only** | Shared production datasets. Never overwrite, delete, rename, move, or cross-copy. Publish only to a **new version** under your own bucket directory (with approval) and verify checksums. *(Cluster inputs must be published bucket objects, not JFS-only paths).* |
| **JFS (Dataset Dir)** | Read / Write | Download and convert raw datasets under `/jfs-public/smartauto/users/yaoting.huang-labs/<dataset>/`. |
| **`~/uflow-operations/`** | Private Workspace | Submission tools, receipts, and frozen source snapshots outside Git. |
| **`/tmp/yaoting.huang-labs/uflow/`** | Node Scratch | Short-lived compilation caches and intermediate files. Never move or clean paths used by active jobs. |
| **`/job_tboard/<run_name>`** | Platform Managed | Target mount path for TensorBoard events during cluster runs. |
| **`docs/.report/<date>/<run-id>/`** | Local Output | Analysis reports and trend charts (Git-ignored). |
| **`evaluation/.result/`** | Local Output | Evaluation outputs, simulation videos, and per-seed receipts (Git-ignored). |

## 3. Hardware & Training Defaults (H20 / 5090)

- **Deployment Ownership:** H20 and 5090 configs live in `deployment/H20/` and `deployment/5090/`.
- **H20 Environment:** Use PyTorch 2.8.0+cu128 with cuDNN 9.10.2 (`uflow-h20` or the H20 image), **not** the legacy 2.7 `juice` environment.
- **5090 Settings:**
  - Set `mmrit_sdpa_backend=cudnn` and `trajectory_checkpoint_every=2`.
  - Set `num_workers=16` and `prefetch=32` per DataLoader for every training run/test (verify CPU, `/dev/shm`, and `ulimit -n` capacity before launch).
- **Global Batch Formula:** $\text{Global Batch} = \text{GPUs} \times \text{micro} \times \text{accumulation}$.
  - **H20 tests:** Explicitly set `micro=64`, `accum=2`.
  - **5090 tests:** Explicitly set `micro=8`, `accum=16`.
  - Record Global Batch changes whenever modifying `micro` or `accumulation`.
- **Mandatory Observability:** Every new training run (including short smoke tests) must enable **TensorBoard** and a **fixed validation set** (excluded from training, typically evaluated every `1,000` steps).
- **Fail-Fast Debugging:** Stop a test run immediately once an issue is confirmed; diagnose from logs and fix before launching another run.