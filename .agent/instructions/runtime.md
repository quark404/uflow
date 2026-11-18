---
name: runtime-storage-ops
description: Infrastructure, storage hierarchy, hardware configs (H20/5090), code-freeze discipline, and cluster job submission rules for uflow. Trigger whenever managing storage paths (/horizon-bucket, JFS, /tmp), configuring GPU batch sizes, submitting/monitoring cluster jobs, or handling checkpoints and artifacts.
---

# Runtime, Storage & Cluster Operations Policy

Global infrastructure rules governing storage permissions, repository hygiene, hardware configurations, and cluster execution.

---

## 1. Hard Guardrails (Authorization & Security)

- **Strict Authorization Required:** **NEVER** perform any of the following without explicit task approval:
  - Submit, restart, or cancel cluster jobs.
  - Disturb other users' GPUs or processes.
  - Publish objects to `/horizon-bucket/` or delete existing model weights/checkpoints.
  - Install new system/Python dependencies.
- **Zero-Credential Policy:** **NEVER** hardcode, print, or commit credentials, tokens, or download URLs in code, configs, docs, or logs.
- **Immutability:** **NEVER** rewrite historical runs, frozen snapshots, or existing bucket objects.

---

## 2. Storage & Directory Topology

Strictly route files to their designated storage tiers:

| Storage / Path | Access Mode | Allowed Contents & Rules |
| :--- | :--- | :--- |
| **`/horizon-bucket/`** | **Read-Only** | Shared production datasets. Never overwrite, delete, rename, move, or cross-copy. Publish only to a **new version** under your own bucket directory (with approval) and verify checksums. *(Cluster training inputs must be published bucket objects, not JFS-only paths).* |
| **JFS (Dataset Dir)** | Read / Write | Download and convert raw datasets into a new dataset-specific JFS directory. |
| **`/tmp/yaoting.huang-labs/uflow/`** | Scratch | Temporary tools, scripts, and intermediate sources. Clean up only confirmed unused personal artifacts. |
| **`/job_tboard`** | Platform Managed | Preserve the platform TensorBoard mount path during cluster runs. |
| **`docs/.report/<date>/<run-id>/`** | Local Output | Analysis reports and trend charts (keep out of Git). |
| **`evaluation/.result/`** | Git-Ignored | Evaluation outputs, simulation videos, and per-seed receipts. |

- For local and cluster training, keep temporary compilation caches in short per-run paths under each node's local `/tmp`, not JFS or bucket storage.

---

## 3. Code Freeze & Repository Hygiene

- **Git Repository Cleanliness:**
  - **DO NOT** store datasets, checkpoints, TensorBoard events, traces, temporary conversions, `.planning` folders, or per-experiment logs inside the Git repo.
  - Preserve **all** checkpoints unless explicitly authorized to delete weights.
- **Live Job Isolation:**
  - **NEVER** modify a running job's frozen source snapshot, historical outputs, or mounted paths.
  - Always launch new jobs from a frozen source snapshot; check for active jobs before editing shared working-tree files.
- Rebuild affected trajectory task indexes manually after changes to task-window or filtering logic, since source changes are not checked automatically.

---

## 4. Cluster Submission & Hardware Configs

### A. Hardware & Training Defaults (H20 / 5090)
- **Deployment Ownership:** H20 and 5090 configs live in `deployment/H20/` and `deployment/5090/`.
- Use `mmrit_sdpa_backend=cudnn` on 5090.
- On 5090, use `trajectory_checkpoint_every=2` for trajectory activation checkpointing.
- For every 5090 training run and training test, use `num_workers=16` and `prefetch=32` per DataLoader; check CPU, shared memory, and file-descriptor capacity before launch.
- **Global Batch Formula:** $\text{Global Batch} = \text{GPUs} \times \text{micro} \times \text{accumulation}$.
  - **5090 Defaults:** `micro = 8`, retaining the selected `accumulation` (e.g., for Global Batch `4096`: use `accum = 16` on 32 GPUs, or `accum = 64` on 8 GPUs).
  - Always record Global Batch changes whenever modifying `micro` or `accumulation`.
- **Mandatory Observability:** Every new training run (including short smoke tests) must enable **TensorBoard** and a **fixed validation set** (excluded from training, typically evaluated every `1,000` steps).
- During debugging, stop the test run as soon as the issue is confirmed; investigate and fix it before starting another run.

### B. Submission & Health Verification
- Reuse a working launcher's environment and mounts, changing only the experiment variables; verify local model/tokenizer loading before reserving GPUs.
1. **Pre-Flight Checks:**
   - Use the matching platform entry point, a unique run name, and a private submission directory.
   - Check for existing/pending jobs before retrying an ambiguous submission.
   - Inspect the selected launcher and actual CPU/I/O settings—**never** infer CPU preparation-rank count directly from GPU count.
   - Verify resource topology, global batch, data mounts, and `/job_data` export/persistence policy against the frozen config.
2. **Post-Submission Verification:**
   - Queue acceptance (`SUCCESS`/`RUNNING` in queue) is **not** proof that training started. Always inspect **rank-0 logs**, validation outputs, TensorBoard events, and checkpoint creation.
