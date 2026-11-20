---
name: training-data-versions
description: Maintain the dataset ledger for large-scale training recipe revisions in data/readiness.md. Load when a large-scale training recipe adds, removes, or resizes datasets.
---

# Large-Scale Training Dataset Versions

Recipe changes themselves require authorization (`runtime.md` §1); activation rules: `data.md` §4, run settings: `training.md`.

## 1. Scope & Versioning Rules

- **Target Ledger:** Record only large-scale training recipe revisions in `data/readiness.md` (exclude smoke tests, ablations, processing status, preparation history, and experiment logs).
- **Version Naming:** Use the recipe date (`YYYY-MM-DD`) as the version identifier; distinguish multiple versions on the same day with a suffix (e.g., `2026-11-17-a`).
- **Source of Truth:** Derive selected sources strictly from the **frozen training recipe**, not from dataset registration or readiness status.

## 2. Table Maintenance & Counting Rules

- **Separate Tables:** Maintain independent tables for **image-text** and **trajectory** datasets, recording dataset name, size in `K`, modality/type, and explicit version dates, along with each version's total image-text and trajectory counts in `K`.
- **Incremental Updates:** For every new version, update the existing tables in place:
  - Append the new version date to every reused dataset.
  - Add rows for newly introduced datasets.
  - Retain older version dates on removed datasets.
  - Create a separate row if an existing dataset's size changes, mapping each distinct size to its corresponding version dates.
- **Counting Standard:** Count image-text native annotation candidates and trajectory catalog episodes **before** validation holdout; never present either metric as actual training exposures.