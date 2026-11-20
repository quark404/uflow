---
name: test-validation
description: Rules for designing, running, maintaining, and reporting unit tests, integration checks, and smoke checks across dataloader, model, checkpoint, training-loop, evaluation, and deployment changes. Load when creating, updating, running, or cleaning up tests.
---

# Test & Validation SOP

Human guide and directory map: `tests/README.md`. Workflow context: `engineering.md` §1.

## 1. Commands

Run from the repo root. Defaults are CPU-only, offline, no bucket, no cluster.

```bash
make test               # full suite: unittest discover -s tests -t .
make test-data          # tests/dataloader
make test-training      # tests/training
make test-evaluation    # tests/evaluation
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.training.test_training_validation -q
```

Every test subdirectory must keep its `__init__.py` so discovery does not skip it.

## 2. Design Rules

- Follow nearby patterns; write the smallest deterministic test that proves the changed behavior.
- **Mocks / tiny fakes** (`tests/helpers/`, `tests/fixtures/`) for assembly logic, error branches, config validation, control flow, and expensive dependencies.
- **Real datasets, checkpoints, simulators** only for explicit integration tasks when the environment is available.
- No broad `skip` decorators to hide missing integration coverage; `skip` ≠ pass.
- Tests obey the same no-defensive-boilerplate rule as library code (`engineering.md` §2).

## 3. Subsystem Checklist

| Change area | Minimum validation |
| :--- | :--- |
| Dataloader | Dataset discovery, mixture construction, modality metadata, at least one `collate` / sample path |
| Model | Instantiation or minimal forward pass with fake tensors |
| Checkpoint / normalization | Config/stat loading and at least one action unnormalization or prediction boundary |
| Training loop | The modified config branch, or a lightweight dry run (no large model, full data, or CUDA) |
| Evaluation / deployment | Pure-Python policy server/client boundary, decoupled from simulator/robot runtime |

## 4. Maintenance

- Each new or modified test module has a top-level docstring with `Last modified: YYYY-MM-DD` (actual local date). Update it when you change the file; never bulk-stamp untouched files.
- A modification date is not a last-run date. For unstamped files use `git log --follow` and run evidence; no evidence means usage is unknown.
- Merge fragmented tests for the same behavior into one module.
- Delete only tests for retired behavior or coverage verified elsewhere; keep critical regression coverage regardless of age. Never delete tests to hide failures.

## 5. Reporting

- **Executed:** exact commands and pass/fail results.
- **Skipped / blocked:** what could not run (GPU, data, checkpoint, service) and the risk tied to that unvalidated scope.
