---
name: git-operations
description: Git workflow rules, repository cleanliness boundaries, and snapshot immutability for uflow. Trigger before staging, committing, branching, pushing, or cleaning workspace files.
---

# Git & Repository Hygiene Instructions

- **Working Tree Safety:** Inspect `git status` and `git diff` first; preserve unrelated local edits before making changes.
- **Explicit Authorization:** **NEVER** commit, create branches, push, or rewrite history without explicit user authorization. Review the exact diff and run required validations before a requested push.
- **Repository Cleanliness (Strict Ignore):** **NEVER** commit or store datasets, model weights/checkpoints, TensorBoard events, traces, temporary conversions, `.planning/` folders, or per-experiment logs inside the Git repository.
- **Immutability:** Keep frozen source snapshots (`~/uflow-operations/`) and historical run outputs untouched. Never delete existing checkpoints unless explicitly authorized.