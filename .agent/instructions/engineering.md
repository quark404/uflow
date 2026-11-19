---
name: engineering-design
description: Project engineering standards combining TDD/YAGNI/KISS/SOLID/DRY with uflow codebase boundaries, ML contract safety, and reporting rules. Trigger when writing code, fixing bugs, refactoring, designing interfaces, or reviewing PRs.
---

# Engineering Design & Codebase Standards

## 1. Core Principles & Workflow

- **Priority Order:** **TDD → YAGNI → KISS → SOLID → DRY**. Prefer the simplest concrete change using existing patterns over premature abstractions or compatibility wrappers.
- **Read First:** Inspect relevant code (authoritative over docs), configs, callers, and tests before editing. Update affected docs when behavior changes.
- **TDD Loop:** Baseline existing tests → write a deterministic failing test for observable behavior (Red) → write minimal code to pass (Green) → refactor cleanly → run tests/lint/typechecks.
- **Validate Once at Boundaries (Zero Internal Boilerplate):**
  - Validate external inputs and configs **once** at the system entry point, then trust internal types and contracts.
  - **NEVER** write defensive boilerplate inside internal functions, modules, or training/dataloader loops—specifically **ban** scattered `raise ValueError(...)` / `TypeError(...)` / `RuntimeError(...)`, redundant `isinstance` / `None` / tensor shape guards, silent fallbacks, sample dropping, or error swallowing.
- **No Unrequested Hash or Fingerprint Checks:**
  - **NEVER** invent or add custom content hashing (`hashlib.sha256`, `md5`, checksums), manifest signatures, or schema/config fingerprint validation logic in code, configs, or loaders unless explicitly required by an existing interface contract.

## 2. ML & Contract Guardrails

- **Never Silently Alter Core Contracts:** Any change to training objectives, sampling weights, train/val isolation, action/state timing alignment, normalization stats, checkpoint formats, or serving interfaces requires explicit justification and focused validation.

## 3. Codebase Module Boundaries

- **Training and platform configs:** Store all training and hardware-platform configuration files under `deployment/H20/` or `deployment/5090/`; never recreate a repository-root `configs/`. Dataset and evaluation modules retain their own configuration directories.
- **`data/`:** Dataset registration ledgers, YAML configs, and static facts only (**no** Python code or media).
- **`juice/dataloader/` & `scripts/data/`:**
  - `vqa/`: Shared infrastructure for VQA and captioning while preserving distinct supervision.
  - `trajectory/`: Grouped by category (one source module per dataset) sharing LMDB/FK/task builders.
- **`docs/`:** User-facing guides (`docs/`) and Chinese analysis reports (`docs/.report/`).

## 4. Change Reporting

- Summarize changes and key design decisions concisely.
- Report exact validation commands/results and explicitly state any unverified behavior or risks—never claim unexecuted tests passed.
