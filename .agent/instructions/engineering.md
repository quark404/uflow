---
name: engineering-design
description: Project engineering standards combining TDD/YAGNI/KISS/SOLID/DRY with uflow codebase layout, ML contract safety, and validation rules. Trigger when writing code, fixing bugs, refactoring, designing interfaces, or reviewing PRs.
---

# Engineering Design & Codebase Standards

## 1. Core Principles & Workflow
- **Priority Order:** **TDD → YAGNI → KISS → SOLID → DRY**. Prefer the simplest concrete change using existing patterns over premature abstractions or compatibility wrappers.
- **Read First:** Inspect relevant code (authoritative over docs), configs, callers, and tests before editing. Update affected docs when behavior changes.
- **TDD Loop:** Baseline existing tests → write a deterministic failing test for observable behavior (Red) → write minimal code to pass (Green) → refactor cleanly → run tests/lint/typechecks.
- **Validate Once at Boundaries:** Validate external inputs and configs **once** at the system entry point, then trust internal types and contracts. **Never** stack repetitive defensive checks (e.g., scattered `raise ValueError(...)`, redundant type/shape guards across internal layers), add silent fallbacks, drop invalid samples, weaken tests, or swallow errors.

## 2. ML & Contract Guardrails
- **Never Silently Alter Core Contracts:** Any change to training objectives, sampling, train/val isolation, action/state alignment, normalization, checkpoints, or serving interfaces requires explicit justification and focused validation.

## 3. Repository Layout Boundaries
- **`data/`**: Dataset registration, ledgers, and facts only (**no** Python code or media).
- **`juice/dataloader/` & `scripts/data/`**:
  - `vqa/`: Shared infrastructure for VQA and captioning while preserving distinct supervision.
  - `trajectory/`: Grouped by category (one source module per dataset) sharing LMDB/FK/task builders.
- **`docs/`**: User-facing guides and analysis reports (`docs/.report/`).
- **Outside Repo**: Keep datasets, checkpoints, traces, `.planning` files, and experiment artifacts out of Git.

## 4. Reporting
- Summarize changes and key design decisions concisely.
- Report exact validation commands/results and explicitly state any unverified behavior or risks—never claim unexecuted tests passed.