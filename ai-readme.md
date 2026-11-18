# AI Agent Takeover & Operations Guide

> **Golden Rule:** Read this guide first, then consult domain docs. The user's latest prompt takes precedence. **Takeover does NOT grant authorization** to restart jobs, submit training, resume runs, modify recipes, or delete unverified data.

---

## 1. Pre-Flight & Repo Rules
- **Verify Live State:** Anchor paths to the current checkout (project `uflow`, Python package `juice`; see `docs/install.md`). Run `git status` and check active branches—never guess from stale logs. Do not `reset`, `clean`, `commit`, `push`, or overwrite unknown changes.
- **Check Real Processes:** Verify live PIDs, commands, and completion markers (`TRANSFER_COMPLETED.json`, `conversion_status.json`) before acting. Never launch duplicate downloads, conversions, or migrations.
- **Artifact Hygiene:** Never create `.planning/` or duplicate progress trackers. Write reports and run evidence to JFS or `docs/.report/`. Never put credentials in Git, docs, images, or logs.

### Canonical Entry Points
| Domain | Single Source of Truth |
| :--- | :--- |
| **Documentation & Architecture** | `docs/README.md`, `docs/architecture.md`, `docs/layout.md`; outstanding work in `docs/roadmap.md` |
| **Data Onboarding & Ledgers** | `data/README.md`, `data/vqa/datasets.json`, `data/vqa/processing.json` |
| **Data Status & Recipes** | `data/vqa/README.md`, `data/trajectory/README.md` |
| **Training & Loss Contracts** | `docs/train.md`, `docs/loss.md`, `docs/loading.md`; experiment evidence in `docs/.report/` |
| **Evaluation** | `evaluation/README.md` *(Never report regression tests as benchmark scores)* |
| **Cluster & Alignment** | `deployment/H20/README.md`, `deployment/5090/README.md`, `deployment/5090/optimization/LANGUAGE_ALIGNMENT.md` |
| **Analysis Skills** | `.codex/skills/{debug,tensorboard,results-analysis}/` → outputs to `docs/.report/` |

---

## 2. Storage & Bucket Guardrails

| Location | Policy & Constraints |
| :--- | :--- |
| **`/horizon-bucket/robot_lab{,2}/`** | **Strictly Read-Only.** Never overwrite, delete, rename, or copy media to unify formats. Readers must not write locks or caches here. |
| **Bucket Publishing *(Approved Only)*** | Write **only** to new versioned paths under your user dir (`<dataset>/{images_01,images_02,video}/`). Keep single-image, multi-image (`>=2`), and video strictly separate—no collages or first-frame slicing. Never use `rsync --delete`. |
| **Trajectory Catalogs** | Stored under `<user-labs>/catalog/<collection>/<version>/`. Published configs must pin immutable bucket versions (never JFS or mutable `latest`). Do not run `prepare.py` against live bucket configs. |
| **Personal JFS (`uflow-data/`, `uflow-training/`)** | Store downloaded/derived datasets, logs, checkpoints, frozen source snapshots, and run receipts. |
| **Cluster Output** | Platform-defined (5090: `/job_data/juice_train/<unique_run_name>/`). Do not assume cross-node sharing, persistence, or auto-sync to JFS. |
| **Local Repo / Home** | Code, configs, and concise docs only. **Preserve** `outputs` (JFS symlink) and `juice.egg-info` (editable install metadata). `evaluation/.result/` is Git-ignored and symlinked to JFS. |

---

## 3. Data & Background Pipelines
- **Registry Structure:** `data/vqa/datasets.json` (v2) registers one entry per dataset; modality (`images_01`/`images_02`/`video`) and splits are partitions, not separate datasets. Load via `load_catalog()`. Keep captioning under `vqa/` without altering its supervision type.
- **Active Migrations:** Check `data/vqa/processing.json` (`bucket_dataset_lmdb_v1`, `cambrian10m_image_count_v1`, `dataset_1k_training_v1.migration_status`) before touching pipelines. Legacy Cambrian-7M is deprecated.
- **5090 V0 Baseline:** Uses 10-source full VQA + captioning + full ABC train across 5 trajectory tasks (verify actual sources in the frozen submission config; ignore legacy `D04`). Readability checks ≠ training acceptance.
- **ABC Trajectory Contract:** Main camera only, English only, `H16` horizon. Actions use source-specific HWM affine scaling zero-padded to 32D (no global `[-1, 1]` clipping). Never assume `state[t] = action[t-1]`. Stream image-text with live tokenizer filtering; read pre-built offline task indices for ABC without rebuilding at runtime.

---

## 4. Cluster Submission Rules *(Requires Explicit Authorization)*
1. **Platform Isolation:** Use `deployment/5090/v0_cluster_smoke.py` for 5090 and H20's dedicated template for H20. Never mix topologies, images, or mounts. Use verified images only—no tag overrides or runtime `pip install`.
2. **Frozen Snapshots:** Freeze source, config, image, and hashes in a unique run directory before SDK submission. Preserve `torchrun`, `WORKING_PATH`, FD limits, and cache settings (do not nest `torchrun` if the platform already assigns ranks).
3. **Network & Mounts:** Strip `HTTP/HTTPS/ALL_PROXY` **only** for internal OSS subprocesses (never alter download job environments). Query by `job_id` on ambiguous receipts rather than resubmitting. Note: dev-box JFS visibility ≠ container JFS mount.
4. **Execution Discipline:** Run continuous training from scratch—no unrequested 100-step pilots, auto-resumes, or extra checkpoints. Save checkpoints on rank-0 only; verify `/job_data` export policies. Never restart active jobs for doc edits.

---

## 5. Non-Negotiable Training Invariants
- **Optimizer & OOM:** Keep **AdamW** (never swap to SGD, shrink backbones, or drop modalities to mask OOM; profile params, optimizer, EMA, grads, and activations first).
- **Distributed & Loss:** Preserve DDP `gradient_as_bucket_view`, matching zero-grad logic, independent `PrefixStore` process groups, `domain_window_v1` valid-target reduction, **V/L/A loss weights (`1 / 0.25 / 1`)**, and independent noise timesteps. *(Dataset sampling weights ≠ modality loss weights).*
- **Checkpoints & Validation:** Full checkpoints must save model, AdamW states, and dual EMAs. Every new training run must enable **TensorBoard** and **fixed holdout validation** (default every 1,000 steps). Always recompute `global_batch = GPUs × micro × accum` when changing `micro`.

---

## 6. Code Layout & Verification
- **Module Boundaries:** `juice/model/` (models), `juice/dataloader/` (readers/tasks), `juice/training/` (loops), `scripts/data/` (ETL), `deployment/` (cluster), `data/` (registries/docs only). Never duplicate trainers for single experiments or mutate active frozen snapshots.
- **Unit Tests:** Run `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -t .` and log outputs to JFS. Clean only confirmed dead, unreferenced debug artifacts.
