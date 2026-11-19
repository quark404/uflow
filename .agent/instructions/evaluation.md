---
name: evaluation-operations
description: Run and report uflow simulation and VQA evaluations without changing benchmark contracts.
---

# Evaluation Operations

## 1. Entry Points & Cluster Allocation

- **Benchmark Selection:** Use the matching benchmark under `evaluation/` for simulation or VQA.
- **Shared RoboTwin Entry Point:** RoboTwin cluster evaluation uses **one shared campaign implementation** for both 5090 and H20:
  `python -m deployment.5090.robotwin2_cluster_test`
  *(Note: The `5090` directory name does not limit execution to 5090; do **not** switch to legacy scripts under `deployment/H20/robotwin2_cluster_test/` for new H20 campaigns).*
- **Queue & Worker Concurrency:** Select the target queue explicitly with `--cluster` (default is 5090 AIDC, not H20) and set `--gpus` to the concurrent GPU-job limit:
  - **H20:** 10 simulation workers per GPU.
  - **5090:** 4 simulation workers per GPU.
  - **5090 bcloud debug (`project-5090-robot-lab-debug-bcloud-bj`):** Each single-GPU job has a 4-hour wall-time limit. Do not cap the number of episodes per worker; distribute the remaining eligible episodes across the requested GPU jobs. After timeout, reconcile interrupted episodes and resume the same campaign and fixed seeds; do not count execution errors as task failures.
- **Launch & Submission:** Follow `deployment/5090/robotwin2_cluster_test/README.md` for prerequisites, fixed seeds, and resume behavior; follow `cluster.md` for job submission and monitoring.

## 2. Protocol & Result Reporting

- **Contract Integrity:** Record the checkpoint, training domain, task, scenario, fixed seed list, and language split. **Never** alter normalization or success criteria to improve scores, and do not screen new seeds unless explicitly requested.
- **Failure Separation:** Keep execution/runtime errors separate from completed task failures; never report a success rate for an incomplete planned group.
- **Output & Authorization:** Write new results and videos under `evaluation/.result/` while preserving existing runs and active snapshots. Do not submit or cancel cluster jobs without authorization.
- **Campaign Monitoring & Reports:** Keep the local campaign controller running to synchronize results and schedule remaining work. It automatically exports `summary.json`, `summary.md`, and `tasks.csv` under `evaluation/.result/robotwin2/<run-name>/`.
- **Manual Report Generation:** Convert an existing JSON without overwriting existing reports via:

```bash
python -m evaluation.simulation.analysis.robotwin_report <summary.json> [--output <report.md>]
```
