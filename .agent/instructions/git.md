---
name: git-operations
description: Working-tree safety, authorization for history-changing operations, and repository cleanliness for uflow. Load for every change and before staging, committing, branching, pushing, or cleaning files.
---

# Git & Repository Hygiene

## 1. Before Editing

- Run `git status`, `git diff`, and check the active branch. Treat unknown local edits as someone else's work: preserve them.
- **Never** `reset`, `clean`, `stash`-drop, `checkout --` over, or otherwise overwrite unknown local changes.

## 2. History-Changing Operations

- **Never** commit, create branches, push, or rewrite history without explicit user authorization.
- Before an authorized commit/push: review the exact diff, run the required validations (`testing.md`), and stage only files belonging to the task.

## 3. What Never Enters Git

- Datasets, media, model weights/checkpoints, TensorBoard events, traces, temporary conversions, per-experiment logs.
- `.planning/` folders or any duplicate progress tracker.
- Credentials, tokens, download URLs, platform `*.local.json` / `aidi_job_submit.json` files.
- Generated outputs belong in `evaluation/.result/`, `docs/.report/`, or a new ignored run directory under `examples/.vision/`. The tracked `examples/.vision/abc130k/` reference snapshot is the sole exception; never write generated outputs there.

## 4. What Must Be Preserved

- The `outputs` JFS symlink and `juice.egg-info` (editable install metadata).
- Frozen snapshots under `~/uflow-operations/` and historical run outputs.
- Existing checkpoints, unless deletion is explicitly authorized.
