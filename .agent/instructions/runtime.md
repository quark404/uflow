---
name: runtime-storage-policy
description: Authorization redlines, code-freeze on submission, live-state checks, credential/integrity policy, storage tiers, bucket publishing rules, and H20/5090 environments for uflow. Load for every change and whenever touching /horizon-bucket, JFS, /tmp, /job_* paths, environments, GPUs, or permissions.
---

# Runtime, Storage & Environment Policy

Training-run settings live in `training.md`; submission steps in `cluster.md`; evaluation rules in `evaluation.md`.

## 1. Authorization Redlines

Repository access is **not** authorization. Get explicit user approval before:

- Submitting, restarting, or cancelling cluster jobs (including bounded smoke tests).
- Editing any Git-tracked code, config, or template during a submit, smoke-test, resume, or monitoring request (**execution requests are code-read-only by default**).
- Touching other users' GPUs or processes, or active training jobs.
- Publishing anything to `/horizon-bucket/`.
- Modifying training recipes.
- Installing system/Python packages or creating/changing shared environments.
- Deleting checkpoints, model weights, or unverified data.

## 2. Live-State Pre-Flight

- Anchor paths to the current checkout; never act on stale logs or memory.
- Before acting, verify live PIDs, GPU usage, command lines, and completion markers (`TRANSFER_COMPLETED.json`, `conversion_status.json`, `COMPLETED.json`).
- Never launch a duplicate download, conversion, or cluster job.
- **Fail fast:** stop a test run as soon as an issue is confirmed; diagnose and report before editing code or relaunching.

## 3. Security & Integrity

- **Zero credentials:** never hardcode, print, or commit credentials, tokens, or download URLs (code, configs, receipts, docs, terminal logs).
- **Immutability:** never modify frozen snapshots of running jobs, rewrite historical outputs, or overwrite bucket objects.
- **Immutable repo templates:** never mutate Git-tracked submit templates, base YAMLs, or launchers in-place to parameterize a run (even temporarily with restore). Render per-run configs, overrides, and launch specs strictly under `~/uflow-operations/<run_id>/`.
- **No ad-hoc integrity tooling:** no custom hash/checksum scripts and no `.sha256` / `.md5` sidecars for local runs, snapshots, or caches. Sole exception: read-back verification during approved bucket publication (`data.md` §4).

## 4. Storage Tiers

| Location | Mode | Contents & rules |
| :--- | :--- | :--- |
| `/horizon-bucket/robot_lab{,2}/` | **Read-only** | Shared production data. Never overwrite, delete, rename, move, or cross-copy. Readers must not write locks or caches here. Cluster inputs must be published bucket objects, not JFS-only paths. |
| `/horizon-bucket/` (own user dir) | Append-only, approved | New versioned paths only — see §5. |
| `<user-labs>/catalog/<collection>/<version>/` | Versioned | Trajectory catalogs; published configs pin immutable bucket versions (never JFS or mutable `latest`). Never run `prepare.py` against live bucket configs. |
| `/jfs-public/smartauto/users/yaoting.huang-labs/<dataset>/` | Read/write | Downloaded and converted raw datasets. |
| Personal JFS `uflow-data/`, `uflow-training/` | Read/write | Datasets; training logs and checkpoints. |
| `~/uflow-operations/` | Private | Per-run rendered configs/specs, submission scripts, sanitized receipts, frozen source snapshots (outside Git). |
| `/job_data/juice_train/<unique_run_name>/` | Platform | 5090 cluster run output. |
| `/job_tboard/<run_name>` | Platform | Cluster TensorBoard events. |
| `/tmp/yaoting.huang-labs/` (e.g. `/tmp/yaoting.huang-labs/uflow/`) | Node scratch | Keep temporary scripts, logs, test data, caches and intermediates under this root; never create them directly under `/tmp/`. Clean up after validation, but never clean paths used by active jobs. |
| Repo checkout | Git | Code, base configs, concise docs (read-only during submission). Preserve the `outputs` JFS symlink and `juice.egg-info`. Git-ignored outputs: `evaluation/.result/`, `examples/.vision/`, `docs/.report/`. |

Set `TMPDIR` to a directory under the personal scratch root before running tools that generate temporary files.

## 5. Bucket Publishing (Approved Only)

- Write only to a **new versioned** path under your user dir: `<dataset>/{images_01,images_02,video}/`.
- Keep single-image, multi-image (≥2), and video strictly separate — no collages, no first-frame slicing of videos.
- Never use `rsync --delete`. Publish only complete, accepted outputs; then update the registry.

## 6. Environments

- **Platform ownership:** `deployment/H20/` and `deployment/5090/` (images, configs, submit entry points).
- **H20:** PyTorch 2.8.0+cu128, cuDNN 9.10.2 (`uflow-h20` env or the H20 image) — **not** the legacy 2.7 `juice` env. Local H20 library paths: `docs/install.md`.
- **5090:** use the platform image declared in `deployment/5090/`; training defaults in `training.md` §2.
