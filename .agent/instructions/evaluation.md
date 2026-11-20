---
name: evaluation-operations
description: Run, monitor, and report uflow VQA and RoboTwin simulation evaluations on H20/5090 without changing benchmark contracts. Load for any evaluation campaign, result reconciliation, or score reporting.
---

# Evaluation Operations

Benchmarks and protocols: `evaluation/README.md`. Job submission: `cluster.md` (authorization required, `runtime.md` §1).

## 1. Entry Points

- Use the matching benchmark under `evaluation/vqa/` or `evaluation/simulation/`.
- **RoboTwin (both 5090 and H20):** one shared campaign implementation:

  ```bash
  python -m deployment.5090.robotwin2_cluster_test --cluster <queue> --gpus <N> ...
  ```

  The `5090` directory name does not restrict the target. H20 historical scripts are not for new campaigns. Prerequisites, fixed seeds, and resume: `deployment/5090/robotwin2_cluster_test/README.md`.

## 2. Queue & Concurrency

Select the queue explicitly with `--cluster` (default is 5090 AIDC, not H20). `--gpus` is the concurrent GPU-job limit.

| Queue | Sim workers / GPU | Notes |
| :--- | ---: | :--- |
| H20 | 10 | — |
| 5090 | 4 | — |
| 5090 bcloud debug (`project-5090-robot-lab-debug-bcloud-bj`) | 4 | 4-hour wall time per single-GPU job. Do not cap episodes per worker; spread remaining episodes across GPU jobs. After timeout, reconcile interrupted episodes and resume the same campaign and seeds. |

## 3. Protocol Integrity

- Record checkpoint, training domain, task, scenario, fixed seed list, and language split.
- **Never** change normalization or success criteria to improve scores; do not screen new seeds unless asked.
- Keep execution/runtime errors separate from task failures; never report a success rate for an incomplete planned group.

## 4. Outputs & Reports

- New results and videos go under `evaluation/.result/`; preserve existing runs and active snapshots.
- Keep the local campaign controller running: it syncs results, schedules remaining work, and exports `summary.json`, `summary.md`, `tasks.csv` to `evaluation/.result/robotwin2/<run-name>/`.
- Regenerate a report without overwriting existing ones:

  ```bash
  python -m evaluation.simulation.core.report <summary.json> [--output <report.md>]
  ```
