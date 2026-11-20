---
name: dataset-onboarding
description: Procedure and data contracts for onboarding, converting, registering, validating, and publishing VQA, captioning, image-text, and robot trajectory datasets into LMDB and the dataloader. Load for any dataset registration, conversion, loader, normalization, or publication work.
---

# Dataset Onboarding SOP

> **Scope:** reusable procedure only. Dataset-specific facts, counts, and progress live in `data/` (`data/README.md`, `data/vqa/`, `data/trajectory/`). Storage tiers and publishing rules: `runtime.md` §4–5.

## 1. Before You Start

- Read `data/vqa/processing.json` for active migrations (`bucket_dataset_lmdb_v1`, `cambrian10m_image_count_v1`, `dataset_1k_training_v1.migration_status`). Legacy Cambrian-7M is deprecated.
- **Registry model:** `data/vqa/datasets.json` (v2) has **one entry per logical dataset**; modality (`images_01` / `images_02` / `video`) and splits are partitions, not separate datasets. Read it via `load_catalog()`. Captioning stays under `vqa/` without changing its supervision type.
- Check for running conversions/downloads and completion markers before launching anything (`runtime.md` §2).

## 2. Registration & Conversion

1. **Metadata & split audit:** record provenance, license, revision, English annotation coverage, source overlap, and strict `train/val/test` boundaries. Track counts at four separate stages: **inventory → converted rows → accepted examples → actual training exposure**.
2. **Storage:** existing bucket datasets are read in place (no duplication). New datasets are downloaded/converted under `/jfs-public/smartauto/users/yaoting.huang-labs/<dataset>/`, then registered in `data/vqa/` or `data/trajectory/`.
3. **LMDB conversion:** convert all new image-text and trajectory inputs to LMDB, keeping original images and complete text. Do **not** apply the 128-token canvas or 12-token answer window here — those belong to the reader.
4. **Deduplication / indexes:** build and persist an **independent** index per dataset (32 CPU ranks × 16 I/O threads per rank); never mutate the source LMDB. Reuse compatible indexes and combine only selected datasets.
5. **Dataloader registration:**
   - VQA / caption: `SOURCE` in `juice/dataloader/vqa/<dataset>/source.py`; concise guide in `data/vqa/pretrain/<dataset>/README.md`. Group variants of one source family.
   - Trajectory: `SOURCE` in `juice/dataloader/trajectory/<category>/<dataset>.py`; ledger in `data/trajectory/adaptation/<pretrain|posttrain>/<dataset>/`.
   - Reuse shared readers, FK, and task builders. Never merge media libraries.

## 3. Data Contracts

### A. VQA & Image-Text

- **Schema:** standard `index/meta/labels/image` LMDB databases plus `COMPLETED.json`. Keep every QA pair / caption per image.
- **Shards:** physical shards are **one logical source**; shard count must not inflate sampling weight.
- **Modality isolation:** `images_01` (single image), `images_02` (all multi-image samples), `video` are separate. Never silently drop extra images, inject multi-image/video into single-image recipes, or treat captions as QA prompts.
- **Sampling:** `train_dataset_samples=0` filters all candidates (it does **not** mean one full epoch). Existing tar manifests may be used but never mixed with `train_datasets` in the same run.

### B. Trajectory

- **Per-source contract:** every trajectory source declares its camera(s), language, horizon, action/state layout, and normalization in its source config and adaptation ledger; never copy another source's contract. Action padding is determined by the recipe (for example 16D or 32D), not a universal dataset property.
- **Timing:** **never** assume `state[t] = action[t-1]`, infer state from future actions, or treat missing labels as targets. Verify camera, language, joint order, units, URDF/TCP, action-vs-observation timing, horizon, padding, and valid-dimension masks against the source contract.
- **Joint validation:** check action and observed-state joints for nonfinite / anomalous values; train only after reviewing results and validating the resulting index.
- **Task indexes:** one persisted task index per dataset (32 CPU ranks × 16 I/O threads). Source changes are not auto-detected — **manually rebuild** affected indexes after any task-window or filter change.
- **Split integrity:** split `train/val` by **complete episode** before building sliding windows.
- **Normalization:** verify `joint` / `EEF7` / `EEF8` and independent state representations. EEF XYZ stats are fixed per `(source, robot body, arm, axis)`, bound to the matching URDF, fitted on `train` only — never on validation or per batch.
- **Provenance:** document verified action semantics in `data/trajectory/adaptation/`; mark anything unknown as `TODO`.

## 4. Validation & Publication

1. **Offline & loader checks:** `make test-data`, then source-specific loader checks against the selected catalog, main camera, constructed tasks, and the real tokenizer.
   - Trajectory: EEF TCP, quaternion order, unit norm, sign conventions, inverse normalization.
   - Completeness: all intended sources, failed packs, aliases, overlap, fixed holdout. Sampled readability ≠ full-media acceptance.
2. **Bounded training smoke test** *(authorization required)*: real entry point, bounded sample; verify accepted counts, finite losses, fixed validation, TensorBoard, checkpoint save, normalization. Record scope and limits. Run settings: `training.md`.
3. **Bucket publication** *(authorization required)*: complete, accepted outputs only, to a **new owned version** (`runtime.md` §5). Read back completion markers and hashes; keep JFS data and the upload receipt; update the registry.
4. **Recipe activation:** declare new sources and sampling weights explicitly in the training recipe. Downloaded / converted / registered ≠ active.

```bash
make test-data
python -m scripts.data.vqa.check_loading --config data/vqa/configs/load.yaml
python -m scripts.data.vqa.check_dataset --datasets sat infovqa docmatix
python -m scripts.data.trajectory.check_sources --config data/trajectory/sources/robotwin.yaml --sources robotwin2_0
```
