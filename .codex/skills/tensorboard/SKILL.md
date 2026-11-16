---
name: tensorboard
description: Locate, inspect, and parse uflow PyTorch TensorBoard event files (or fallback JSONL logs), diagnose empty dashboards, handle resume/duplicate step artifacts, and launch local TensorBoard servers. Trigger when reading event files, debugging missing scalar tags, or inspecting training metrics.
metadata:
  upstream: https://github.com/Orchestra-Research/AI-Research-SKILLs/blob/0a9ded4c36de3cf3ce68860d9c5a5cac7f24c8c04865f0fc64e7e4872d7ee44/13-mlops/tensorboard/SKILL.md
  upstream-sha256: 717c4b05f88bbc888d54cc51fa390ae225d687b3b86fb616e36cc7fc26108020
  adapted-on: "2026-11-16"
---

# TensorBoard & Training Log Extraction

Low-level guide for locating, parsing, and troubleshooting PyTorch TensorBoard events.
> **Delegation:** Use `results-analysis` for plotting and writing reports, and `debug` for training failure diagnosis. **NEVER** install TensorFlow, replace PyTorch, or enable full histograms/graphs by default.

---

## 1. Locate Events & Diagnose Empty Dashboards

1. **Path Resolution Order:**
   - Frozen `tensorboard_dir` > `TENSORBOARD_DIR` (the writer appends `<run_name>` to both).
   - Local default (if neither is set): `<run_dir>/tensorboard/`.
   - Cluster default: `/job_tboard/<run_name>/` (always verify the actual platform mount).
2. **Empty Dashboard Troubleshooting:**
   - Only **global rank 0** writes events.
   - If the dashboard is empty, inspect the resolved directory, mount point, `.tfevents` files, tags, and rank-0 write progress. **Never** restart a job or claim success just because an empty directory exists.
3. **JSONL Fallback:**
   - If events or specific tags are missing, read that run's original `log.jsonl` and `validation.jsonl`. Never fabricate events or require a historical rerun.

---

## 2. Parsing & Data Integrity Rules

- **`EventAccumulator` Usage:** Load all scalar tags using unlimited `size_guidance` and call `Reload()`. Decode scalar tensor summaries properly; do not treat text, images, or histograms as scalars.
- **Resume & Step Hygiene:**
  - Read complete event directories respecting resume/purge semantics.
  - Detect duplicate, reversed, or missing step intervals. **Never** silently merge invalidated pre-resume records, double-count steps, or interpolate gaps.
- **Metric Semantics Trap:**
  - Record the exact source (`tfevents` vs. `jsonl`) for every series.
  - Note that `performance/sec_per_step` is a **cumulative training average**, whereas `last_step_seconds` measures a **single step**.

---

## 3. CLI Inspection & Local Server

```bash
# Quick tag & step range inspection
tensorboard --inspect --logdir "$RUN_EVENT_DIR"

# Launch local viewer (only when requested, after checking port availability)
tensorboard --logdir "$EVENT_PARENT" --host 127.0.0.1 --port 16006

```

* **Security & Isolation:** Bind to `127.0.0.1` only (do not expose publicly by default). Use separate run directories or `--logdir_spec` when comparing runs.
