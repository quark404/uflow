---
name: test-validation
description: Rules for designing, scoping, and reporting unit tests, integration tests, and smoke checks across dataloader, model, checkpoint, training-loop, and evaluation changes. Trigger when creating, updating, or running tests or validation scripts.
---

# Test & Validation SOP

## 1. Test Design Rules
- **Match & Minimize:** Follow nearby test patterns. Write or update the smallest deterministic test/smoke check that proves the changed behavior.
- **Mock vs. Real Fixtures:**
  - Use **mocks or tiny fakes** for assembly logic, error branches, config validation, control flow, and expensive dependencies.
  - Reserve **real datasets, checkpoints, and simulators** strictly for explicit integration tasks when the environment is available.
- **No Broad Skips:** Do not mask missing integration validation with broad `skip` decorators unless the dependency is genuinely optional for the repository baseline.

## Test Maintenance
- Give each new or modified test module a top-level docstring containing
  `Last modified: YYYY-MM-DD`, using the actual local date of the change.
  Update the date when changing that test; do not bulk-stamp untouched files.
- A modification date is not a last-run date. For older unstamped files use
  `git log --follow` and test-run evidence when available; absence of such
  evidence means usage is unknown.
- During cleanup review old, duplicate, or obsolete tests against their current
  callers and contracts. Remove only tests for retired behavior or redundant
  coverage verified elsewhere; retain critical regression coverage regardless
  of age. Do not delete tests merely to hide failures.

## 2. Subsystem Validation Checklist
Match your code changes to the required validation scope:
- **Dataloader:** Verify dataset discovery, mixture construction, modality metadata handling, and at least one `collate`/sample path.
- **Model Framework:** Verify model instantiation or a minimal forward pass with fake tensors (when dependencies permit).
- **Checkpoints & Normalization:** Verify config/stat loading and at least one action unnormalization or prediction boundary.
- **Training Loop:** Verify the modified config branch or run a lightweight dry run (without large models, full data, or CUDA).
- **Evaluation & Deployment:** Decouple policy server/client logic from simulator/robot runtimes; validate the pure Python boundary first.

## 3. Validation Reporting
- **Executed:** State exact commands run and pass/fail results.
- **Skipped / Blocked:** Explicitly list what could not run due to missing GPUs, data, checkpoints, or services, and tie remaining risks directly to that unvalidated scope.
