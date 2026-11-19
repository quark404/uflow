---
name: dataset-onboarding
description: Standard operating procedure, data contracts, and validation/publication checklist for onboarding, converting, registering, and verifying new or updated VQA, image-text, and robot trajectory datasets into LMDB and dataloader pipelines.
---

# Dataset Onboarding SOP

Apply this procedure to every new or modified dataset.
> **Scope Rule:** Store dataset-specific facts, stats, and progress inside `data/`. Keep this file strictly for reusable procedures.

## Phase 1: Registration & Preparation

1. **Metadata & Split Audit**
   - Record provenance, license, revision, English annotation coverage, source overlap, and strict `train/val/test` boundaries.
   - Track counts separately across four stages: **Inventory** → **Converted Rows** → **Accepted Examples** → **Actual Training Exposure**.
2. **Storage & Path Registration**
   - **Existing bucket datasets:** Read in place; do not duplicate.
   - **New datasets:** Download and convert under a new dataset-specific JFS directory (`/jfs-public/smartauto/users/yaoting.huang-labs/<dataset>/`), then register paths in `data/vqa/` or `data/trajectory/`.
3. **LMDB Conversion & Deduplication**
   - Convert all new image-text and trajectory inputs into **LMDB** preserving original images and complete text.
   - **Do NOT** apply the 128-token canvas or 12-token answer window during conversion or deduplication (these belong in the reader).
   - Deduplicate native supervision using an **independent index**; never mutate the source LMDB.
4. **Dataloader & Ledger Registration**
   - **VQA / Caption:** Declare `SOURCE` in `juice/dataloader/vqa/<dataset>/source.py` and add a concise guide in `data/vqa/pretrain/<dataset>/README.md`. Group variants belonging to one source family; use the central registry and progress snapshot as the authoritative paths and status.
   - **Trajectory:** Declare `SOURCE` in `juice/dataloader/trajectory/<category>/<dataset>.py` and update the matching ledger in `data/trajectory/adaptation/<pretrain|posttrain>/<dataset>/`.
   - Reuse shared readers, FK (Forward Kinematics), and task builders. **Do not** merge media libraries.

## Phase 2: Data Contracts & Guardrails

### A. VQA & Image-Text Contracts
- **Schema & Shards:** Use the project's standard `index/meta/labels/image` LMDB databases with `COMPLETED.json`. Preserve all QA pairs/captions per image. Physical shards represent **one logical source**—do not let shard count inflate sampling weight.
- **Modality Isolation:** Register `images_01` (single-image), `images_02` (all multi-image samples), and `video` separately. Never silently drop extra images, inject multi-image/video into single-image recipes, or treat captions as QA prompts.
- **Sampling & Manifests:**
  - Setting `train_dataset_samples=0` filters all candidates (it does *not* guarantee a 1-epoch full pass).
  - Existing tar manifests are allowed, but **cannot** be mixed with `train_datasets` in the same run.
- Build and persist an independent deduplication index per dataset using 32 CPU ranks and 16 I/O threads per rank; reuse compatible indexes and combine only the selected datasets.

### B. Trajectory Contracts
- **Joint Validation:** Check each new trajectory dataset's action and observed-state joints for nonfinite and anomalous values; use it for training only after reviewing the results and validating the resulting index.
- **Task Indexes:** Build and persist a separate task index for each trajectory dataset using 32 CPU ranks and 16 I/O threads per rank. **Manually rebuild** affected trajectory task indexes after any change to task-window or filtering logic (source changes are not detected automatically).
- **Action Provenance:** Document the verified meaning and provenance of actions in `data/trajectory/adaptation/`; mark unknown semantics as `TODO`.
- **Split Integrity:** Split `train/val` strictly by **complete episode** *before* constructing sliding windows.
- **Kinematics & Timing Alignment:** Verify camera, language, joint order, units, URDF/TCP, action-vs-observation timing, horizon, padding, and valid-dimension masks against the source contract.
  - **NEVER** assume `state[t] = action[t-1]`.
  - **NEVER** infer state from future actions or treat missing labels as targets.
- **Action/State Normalization:**
  - Verify `joint` / `EEF7` / `EEF8` and independent state representations.
  - **EEF XYZ stats** must be fixed per `(source, robot body, arm, axis)`, bound to the matching URDF and `train` split only—**never** fit on validation sets or per batch. Mark any unknown parameter as `TODO`.

## Phase 3: Validation & Publication

1. **Offline & Loader Verification**
   - Run offline unit tests (`make test-data`), then execute source-specific loader checks against the selected catalog, main camera, constructed tasks, and actual tokenizer.
   - **Trajectory checks:** Verify EEF TCP, quaternion order, unit norm, sign conventions, and inverse normalization.
   - **Completeness checks:** Audit all intended sources, failed packs, aliases, overlap, and fixed holdout sets *(sampled readability is **not** full-media acceptance)*.
2. **Bounded Training Smoke Test *(Requires Authorization)***
   - Run the real training entry point on a bounded sample. Verify accepted example counts, finite losses, fixed validation behavior, TensorBoard logs, checkpoint saving, and normalization contracts. Record test scope and limitations.
3. **Bucket Publication *(Requires Authorization)***
   - Publish **only** complete, accepted outputs to a **new owned bucket version** under `/horizon-bucket/`. Read back completion markers and hashes to verify integrity; retain JFS data and the upload receipt, then update the registry. **NEVER** overwrite existing bucket objects.
4. **Recipe Activation**
   - Explicitly declare the new sources and their sampling weights in the training recipe *(downloaded, converted, or registered does **not** automatically mean active in training)*.

### Reference Commands
```bash
# 1. Offline unit tests
make test-data

# 2. VQA loading & dataset checks
python -m scripts.data.vqa.check_loading --config data/vqa/configs/load.yaml
python -m scripts.data.vqa.check_dataset --datasets sat infovqa docmatix

# 3. Trajectory source checks
python -m scripts.data.trajectory.check_sources --config data/trajectory/sources/robotwin.yaml --sources robotwin2_0
