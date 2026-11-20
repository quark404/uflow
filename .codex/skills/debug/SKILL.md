---
name: debug
description: Diagnose failing, slow, unstable, or abnormal uflow training and simulation runs using logs, process state, and checkpoint evidence. Trigger on OOM, hangs, NaN, unexpected metrics, or abnormal action execution.
---

# Training and Simulation Diagnosis

Use evidence before conclusions. This skill isolates root causes; use
[tensorboard](../tensorboard/SKILL.md) to read scalar curves and
[results-analysis](../results-analysis/SKILL.md) to compare runs. For cluster
log layouts and hardware defaults, consult `.agent/instructions/cluster.md`,
`.agent/instructions/training.md`, and `.agent/instructions/runtime.md`.

## 1. Establish the Facts (Read-Only Triage)

- **Context Anchor:** Pin down the exact run ID, checkpoint, frozen source snapshot, config, dataset versions, and observation timestamp. Strictly separate live processes from historical snapshots.
- **Logs Over Events:** Inspect raw rank-0/worker training and validation logs first; missing TensorBoard events alone do not prove a training crash.
- **System State:** Check process/container state, GPU memory/utilization, `/dev/shm` & disk usage, and checkpoint writes as relevant. Explicitly report inaccessible kernel logs (e.g., `dmesg`) as an access limitation rather than guessing.

## 2. Failure-Mode Triage Guide

- **OOM:** Distinguish CUDA allocator failures, host/cgroup RAM OOM, and competing processes on shared nodes. *(A smaller batch succeeding does not prove the OOM root cause).*
- **NaN / Divergence:** Trace backward across inputs/masks, loss terms, and gradient norms; verify normalization stats and action/state alignment.
- **Slowness / Hangs:** Decompose time across data wait, encoding, forward/backward, distributed communication, validation, and checkpointing. Note that cumulative `sec_per_step` masks current-step regressions, and overlapping async phases do not sum linearly.
- **Action / Policy Anomalies:** Compare raw ground-truth labels, normalized model predictions, inverse-normalized outputs, and actual executed commands end-to-end. *(One successful seed does not prove policy stability).*

## 3. Isolate, Report & Hand Off

- **Hypothesis Discipline:** State the observation, candidate explanations, and a discriminating check; retain plausible alternatives until ruled out, and label unverified hypotheses as **unconfirmed**.
- **Controlled Verification:** When reproduction or testing is authorized, change **one variable** against a matched control. Follow `.agent/instructions/engineering.md` and `.agent/instructions/testing.md` when writing fixes or regression tests.
- **Chinese Diagnosis Report:** Write a concise Chinese report under `docs/.report/<date>/<run-id>/` covering:
  1. 故障现象与证据 (Observations & Evidence)
  2. 已执行排查与排除项 (Checks Performed & Ruled-Out Causes)
  3. 根本原因分析与置信度 (Root Cause & Confidence)
  4. 残余风险与后续建议 (Residual Risks & Next Steps)
- **Authorization Boundary:** Read-only diagnosis does **not** authorize killing/restarting jobs, editing active snapshots, changing configs, submitting cluster jobs, or mutating `/horizon-bucket/`.