---
name: dataset-onboarding
description: Procedure, data contracts, publication checks, and large-scale recipe ledger rules for onboarding, converting, registering, and validating VQA, captioning, image-text, and robot trajectory datasets. Load for any data pipeline, normalization, publication, or recipe-version work.
---

# Dataset Onboarding & Recipe Ledger SOP

> **Scope:** Reusable procedure only. Dataset-specific facts, counts, and status live in `data/` (`data/README.md`, `data/vqa/`, `data/trajectory/`). Storage tiers and bucket publishing rules: `cluster.md` §2.

## 1. Before You Start

- Check `data/vqa/processing.json` for active migrations (`bucket_dataset_lmdb_v1`, `cambrian10m_image_count_v1`, `dataset_1k_training_v1.migration_status`). Legacy Cambrian-7M is deprecated.
- **Registry model:** `data/vqa/datasets.json` (v2) has **one entry per logical dataset**; modality (`images_01` / `images_02` / `video`) and splits are partitions, not separate datasets. Read via `load_catalog()`. Captioning stays under `vqa/` with its own supervision type.
- Check live conversions/downloads and completion markers before launching anything (`cluster.md` §1).

## 2. Registration & Conversion

1. **Metadata & split audit:** Record provenance, license, revision, English annotation coverage, source overlap, and strict `train/val/test` boundaries. Track counts at four stages: **inventory → converted rows → accepted examples → actual training exposure**.
2. **Storage:** Read existing bucket datasets in place (no duplication). Download/convert new datasets under `/jfs-public/smartauto/users/yaoting.huang-labs/<dataset>/`, then register in `data/vqa/` or `data/trajectory/`.
3. **LMDB conversion:** Convert all new image-text and trajectory inputs to LMDB, keeping original images and complete text. Do **not** apply the 128-token canvas or 12-token answer window here — those belong to the reader.
4. **Deduplication / indexes:** Build and persist an **independent** index per dataset (32 CPU ranks × 16 I/O threads per rank); never mutate the source LMDB. Reuse compatible indexes and combine only selected datasets.
5. **Dataloader registration:**
   - VQA / caption: `SOURCE` in `juice/dataloader/vqa/<dataset>/source.py`; group variants of one source family.
   - Trajectory: `SOURCE` in `juice/dataloader/trajectory/<category>/<dataset>.py`; ledger in `data/trajectory/adaptation/<pretrain|posttrain>/<dataset>/`.
   - Reuse shared readers, FK, and task builders; never merge media libraries.

## 3. Data Contracts

### A. VQA & Image-Text

- **Schema:** Standard `index/meta/labels/image` LMDB databases plus `COMPLETED.json`. Keep every QA pair / caption per image.
- **Shards:** Physical shards are **one logical source**; shard count must not inflate sampling weight.
- **Modality isolation:** `images_01` (single image), `images_02` (multi-image ≥2), and `video` are separate. Never silently drop extra images, inject multi-image/video into single-image recipes, or treat captions as QA prompts.
- **Sampling:** `train_dataset_samples=0` filters all candidates (it does **not** mean one full epoch). Never mix tar manifests with `train_datasets` in the same run.

### B. Trajectory

- **Per-source contract:** Every source declares its camera(s), language, horizon, action/state layout, and normalization in its source config and adaptation ledger; never copy another source's contract. Action padding (e.g., 16D or 32D) is set by the recipe.
- **Timing:** **Never** assume `state[t] = action[t-1]`, infer state from future actions, or treat missing labels as targets. Verify camera, language, joint order, units, URDF/TCP, action-vs-observation timing, horizon, padding, and valid-dimension masks against the source contract.
- **Joint validation:** Check action and observed-state joints for nonfinite / anomalous values before training.
- **Task indexes:** One persisted task index per dataset (32 CPU ranks × 16 I/O threads). Source changes are not auto-detected — **manually rebuild** affected indexes after any task-window or filter change.
- **Split integrity:** Split `train/val` by **complete episode** before building sliding windows.
- **Normalization:** Verify `joint` / `EEF7` / `EEF8` and independent state representations. EEF XYZ stats are fixed per `(source, robot body, arm, axis)`, bound to the matching URDF, and fitted on `train` only.
- **Provenance:** Document verified action semantics in `data/trajectory/adaptation/`; mark unknowns as `TODO`.

## 4. Validation & Publication

1. **Offline & loader checks:** Run `make test-data`, then source-specific checks against the selected catalog, main camera, constructed tasks, and real tokenizer (trajectory: EEF TCP, quaternion order, unit norm, sign conventions, inverse normalization). Sampled readability ≠ full-media acceptance.
2. **Bounded training smoke test** *(approval required)*: Real entry point, bounded sample; verify accepted counts, finite losses, fixed validation, TensorBoard, checkpoint save, and normalization (`training.md`).
3. **Bucket publication** *(approval required)*: Complete, accepted outputs only, to a **new owned version** (`cluster.md` §2). Read back completion markers and hashes; keep JFS data and upload receipt; update registry.
4. **Recipe activation:** Declare new sources and sampling weights explicitly in the training recipe. Downloaded / converted / registered ≠ active.

```bash
make test-data
python -m scripts.data.vqa.check_loading --config data/vqa/configs/load.yaml
python -m scripts.data.vqa.check_dataset --datasets sat infovqa docmatix
python -m scripts.data.trajectory.check_sources --config data/trajectory/sources/robotwin.yaml --sources robotwin2_0
```

## 5. Large-Scale Recipe Ledger (`data/readiness.md`)

- **Scope:** Record only approved large-scale training recipe revisions in `data/readiness.md` (exclude smoke tests, ablations, processing status, and run logs).
- **Versioning & source of truth:** Use recipe date `YYYY-MM-DD` (suffix `-a`, `-b` if multiple on one day). Derive sources strictly from the **frozen training recipe**, never from registration status.
- **Tables & counting:** Maintain separate tables for image-text and trajectory (name, size in `K`, modality/type, version dates, and version totals in `K`). Update in place: append new dates to reused datasets, add new rows for new datasets or size changes, and retain old dates on removed datasets. Count native annotation candidates (image-text) and catalog episodes (trajectory) **before** validation holdout; never present either as actual training exposure.