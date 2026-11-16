---
name: debug
description: Diagnose failing, slow, unstable or abnormal uflow training and simulation runs using logs, process state and checkpoint evidence. Use for OOM, hangs, NaN, unexpected metrics or action execution; use tensorboard for event extraction and results-analysis for comparisons.
metadata:
  upstream: https://github.com/fcakyon/phd-skills/blob/e4e97e0ef29cc81b3309cd7d8e80c091f1d09eef/plugin/skills/debug/SKILL.md
  upstream-sha256: 4577b9681f1cce5cd605f176f545d47c2a8c41bdbb12e192d76ebc34ed063722
  adapted-on: "2026-11-14"
---

# Training and Simulation Diagnosis

Use evidence before conclusions. This skill locates failures;
[tensorboard](../tensorboard/SKILL.md) reads curves and
[results-analysis](../results-analysis/SKILL.md) compares runs.

## Establish the Facts

- Identify the run, checkpoint, frozen source, configuration, dataset versions
  and observation time. Distinguish current processes from historical snapshots.
- If events are missing, use the original training and validation logs; missing
  TensorBoard events alone do not establish a training failure.
- Inspect process/container state, GPU usage, logs, checkpoint writes and
  storage as relevant. Report unavailable kernel logs as an access limitation.
- Distinguish CUDA allocation failures, CPU/cgroup OOM and competing processes.
  For NaN inspect inputs, loss and gradients. For slowness separate data wait,
  encoding, forward/backward, communication, validation and checkpointing.
  Cumulative `sec_per_step` is not the current step; overlapping phases do not
  necessarily add up.

## Isolate and Report

State observation, candidate explanations and a discriminating check; retain
plausible alternatives until ruled out. When testing is authorized, change one
variable with a matched control. For action problems compare original labels,
normalized predictions, inverse normalization and executed commands.

A smaller batch succeeding does not establish the OOM cause; one successful
seed does not establish policy stability. Label unsupported explanations as
unconfirmed. Write a concise Chinese report under `docs/.report/` with evidence,
checks performed, residual risks and next steps. Read-only diagnosis does not
authorize restarts, config changes, cluster submissions or bucket mutations.

## Test Maintenance

Follow `.agent/instructions/testing.md`: each new or changed test module records
`Last modified: YYYY-MM-DD` in its top-level docstring. This is not a last-run
timestamp. Review older tests against active callers and coverage; do not delete
valuable regression tests solely because their modification date is old.
