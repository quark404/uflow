# Project Instructions & Agent Operations Guide (`uflow`)

> **Golden Rule:** Every agent must read this file before acting. Load task-specific SOPs from `.agent/instructions/` on demand. The user's latest prompt takes precedence. **Repo access does NOT grant authorization** to submit/restart/cancel cluster jobs, publish to `/horizon-bucket/`, modify recipes, install packages, or delete unverified data/checkpoints.

---

## 1. Pre-Flight & Repo Rules

- **Verify Live State:** Anchor paths to the current checkout (project `uflow`, Python package `juice`; see `docs/install.md`). Inspect `git status` and active branches first—never guess from stale logs. Never `reset`, `clean`, `commit`, `push`, or overwrite unknown local edits.
- **Check Real Processes:** Verify live PIDs, GPU usage, commands, and completion markers (`TRANSFER_COMPLETED.json`, `conversion_status.json`, `COMPLETED.json`) before acting. Never launch duplicate downloads, conversions, or cluster jobs.
- **Artifact & Security Hygiene:** Never create `.planning/` or duplicate progress trackers. Keep datasets, checkpoints, traces, and TensorBoard events out of Git. Never hardcode, print, or commit credentials, tokens, or download URLs.

---

## 2. Task-Specific Routing (Load On Demand)

Load **only** the instructions relevant to your current task:

| Task / Domain | Authoritative Guide |
| :--- | :--- |
| **Every Code / Config Change** | `.agent/instructions/engineering.md` & `.agent/instructions/runtime.md` |
| **Git & Repository Hygiene** | `.agent/instructions/git.md` |
| **Cluster Submission & Monitoring** | `.agent/instructions/cluster.md` (`deployment/H20/README.md`, `deployment/5090/README.md`) |
| **Dataset Onboarding & Normalization** | `.agent/instructions/data.md` (`data/README.md`, `data/vqa/datasets.json`, `data/vqa/processing.json`) |
| **Large-Scale Recipe Versions** | `.agent/instructions/training-data-versions.md` (`data/readiness.md`) |
| **Tests & Regression Cleanup** | `.agent/instructions/testing.md` |
| **Simulation & VQA Evaluation** | `.agent/instructions/evaluation.md` (`evaluation/README.md`) |
| **VL2V / VA2V Trajectory Vision** | `.agent/instructions/trajectory-vision.md` (outputs to `examples/.vision/`) |
| **Architecture & Contracts** | `docs/layout.md`, `docs/architecture.md`, `docs/train.md`, `docs/loss.md`, `docs/loading.md` |
| **Diagnostics & Analysis Skills** | `.codex/skills/{debug,tensorboard,results-analysis}/SKILL.md` → Chinese reports in `docs/.report/<date>/<run-id>/` |

---

## 3. Storage & Bucket Guardrails

| Location | Policy & Constraints |
| :--- | :--- |
| **`/horizon-bucket/robot_lab{,2}/`** | **Strictly Read-Only.** Never overwrite, delete, rename, move, or cross-copy media. Readers must not write locks or caches here. |
| **Bucket Publishing *(Approved Only)*** | Write **only** to new versioned paths under your user dir (`<dataset>/{images_01,images_02,video}/`). Keep single-image, multi-image (`>=2`), and video strictly separate—no collages or first-frame slicing. Never use `rsync --delete`. |
| **Trajectory Catalogs** | Stored under `<user-labs>/catalog/<collection>/<version>/`. Published configs must pin immutable bucket versions (never JFS or mutable `latest`). Do not run `prepare.py` against live bucket configs. |
| **Personal JFS (`uflow-data/`, `uflow-training/`)** | Store downloaded/converted raw datasets (`/jfs-public/smartauto/users/yaoting.huang-labs/<dataset>/`), training logs, and checkpoints. |
| **Private Operations (`~/uflow-operations/`)** | Store cluster submission scripts, sanitized receipts, and frozen source snapshots outside Git. |
| **Cluster Output & Node Scratch** | Platform output (5090: `/job_data/juice_train/<unique_run_name>/`, TensorBoard: `/job_tboard/<run_name>`). Keep compilation caches in short per-job paths under node-local `/tmp` (never JFS or bucket). |
| **Local Repo / Home** | Code, configs, and concise docs only. **Preserve** `outputs` (JFS symlink) and `juice.egg-info` (editable install metadata). `evaluation/.result/`, `examples/.vision/`, and `docs/.report/` are Git-ignored. |

---

## 4. Data & Pipeline Contracts

- **Registry Structure:** `data/vqa/datasets.json` (v2) registers one entry per logical dataset; modality (`images_01`/`images_02`/`video`) and splits are partitions, not separate datasets. Load via `load_catalog()`. Keep captioning under `vqa/` without altering its supervision type.
- **Active Migrations:** Check `data/vqa/processing.json` (`bucket_dataset_lmdb_v1`, `cambrian10m_image_count_v1`, `dataset_1k_training_v1.migration_status`) before touching pipelines. Legacy Cambrian-7M is deprecated.
- **5090 V0 Baseline:** Uses 10-source full VQA + captioning + full ABC train across 5 trajectory tasks (verify actual sources in the frozen submission config; ignore legacy `D04`). Sampled readability checks ≠ training acceptance.
- **ABC Trajectory Contract:** Main camera only, English only, `H16` horizon. Actions use source-specific HWM affine scaling zero-padded to 32D (no global `[-1, 1]` clipping). Never assume `state[t] = action[t-1]`. Stream image-text with live tokenizer filtering; read pre-built offline task indices for ABC without rebuilding at runtime (rebuild manually only after task-window/filter code changes).

---

## 5. Non-Negotiable Training & Cluster Invariants

- **Optimizer & OOM:** Keep **AdamW** (never swap to SGD, shrink backbones, or drop modalities to mask OOM; profile params, optimizer, EMA, grads, and activations first).
- **Distributed & Loss:** Preserve DDP `gradient_as_bucket_view`, matching zero-grad logic, independent `PrefixStore` process groups, `domain_window_v1` valid-target reduction, **V/L/A loss weights (`1 / 0.25 / 1`)**, and independent noise timesteps. *(Dataset sampling weights ≠ modality loss weights).*
- **Checkpoints & Validation:** Full checkpoints must save model, AdamW states, and dual EMAs. Every new training run must enable **TensorBoard** and **fixed holdout validation** (default every 1,000 steps). Always recompute `global_batch = GPUs × micro × accum` when changing `micro` (`H20 test: 64×2`, `5090 test: 8×16`).
- **Cluster Isolation & Snapshots:** Follow `.agent/instructions/cluster.md` and `runtime.md`. Freeze source, config, and image declaration in a unique private directory under `~/uflow-operations/` before SDK submission—**do not** generate custom hash/checksum scripts or sidecar `.sha256`/`.md5` files. Query by run name / `job_id` on ambiguous receipts rather than resubmitting; save checkpoints on rank-0 only.

---

## 6. Code Standards, Layout & Verification

- **Module Boundaries:** `juice/{model,dataloader,tasks,training,eval,utils}/` (models), `juice/dataloader/{vqa,trajectory}/` (readers/tasks), `juice/training/` (loops), `scripts/data/` (ETL), `deployment/` (cluster), `data/` (registries/YAML/ledgers only—no Python code). Do not copy HWM branding, duplicate trainers for single experiments, or mutate active frozen snapshots.
- **Zero Internal Boilerplate & No Custom Hashing:** Follow `.agent/instructions/engineering.md` (TDD → YAGNI → KISS → SOLID → DRY). Validate external inputs **once** at entry boundaries; **never** stack internal defensive checks (scattered `raise ValueError/TypeError`, redundant `isinstance`/`None`/shape guards, silent fallbacks) or invent custom content hashing/fingerprint checks unless mandated by an existing interface contract.
- **Tests & Cleanup:** Follow `.agent/instructions/testing.md`. Run `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -t .` (or `make test-data`). Stamp new/modified test docstrings with `Last modified: YYYY-MM-DD`, merge fragmented tests, and delete confirmed obsolete/redundant test files without removing critical regression coverage.