---
name: engineering-design
description: Core engineering standards for uflow — TDD/YAGNI/KISS/SOLID/DRY, boundary-only validation, ML contract safety, module ownership, and change reporting. Load for every code, config, or doc change, bug fix, refactor, interface design, or review.
---

# Engineering Design & Codebase Standards

Companion core files: `runtime.md` (permissions, storage) and `git.md` (repo hygiene).

## 1. Workflow

1. **Read first:** Inspect the relevant code (authoritative over docs), configs, callers, and tests before editing.
2. **Baseline:** Run the nearest existing tests (`testing.md`).
3. **Red → Green → Refactor:** Write a deterministic failing test for the observable behavior, make the minimal change that passes, then clean up.
4. **Verify:** Re-run tests / lint / type checks; update affected docs when behavior changes.
5. **Report:** See §5.

Priority when principles conflict: **TDD → YAGNI → KISS → SOLID → DRY**. Prefer the simplest concrete change that follows existing patterns over new abstractions or compatibility wrappers.

## 2. Code Rules

- **Validate once, at boundaries.** Validate external inputs and configs at the entry point, then trust internal types and contracts.
- **No internal defensive boilerplate.** Inside modules, training loops, and dataloaders, do **not** add scattered `raise ValueError/TypeError/RuntimeError`, redundant `isinstance` / `None` / tensor-shape guards, silent fallbacks, sample dropping, or error swallowing.
- **No unrequested hashing.** Never add content hashing (`hashlib`, `md5`, checksums), manifest signatures, or schema/config fingerprint checks unless an existing interface contract requires them.
- **No duplication of infrastructure.** One training engine (`juice/training/`), shared readers / FK / task builders. Never copy a trainer for a single experiment.
- **No foreign branding.** Adapt HWM ideas, not its names, interfaces, or branding.

## 3. ML Contract Guardrails

Never silently change any of the following; each change needs explicit justification plus focused validation:

- Training objectives, loss weights, sampling weights (`training.md`).
- Train/val isolation, action/state timing alignment, normalization stats (`data.md`).
- Checkpoint format, serving interfaces (`deployment/model_server/`).

## 4. Module Boundaries

| Path | Owns | Must not contain |
| :--- | :--- | :--- |
| `juice/{model,dataloader,tasks,training,eval,utils}/` | Library code | Hardware/platform configs |
| `juice/dataloader/vqa/<dataset>/` | VQA + caption sources (shared infra, distinct supervision) | Trajectory logic |
| `juice/dataloader/trajectory/<category>/` | One source module per dataset; shared LMDB / FK / task builders | Media copies |
| `scripts/{data,train,inference,eval}/` | Reusable CLIs and ETL | Hardware resource configs |
| `deployment/{H20,5090,model_server}/` | Training & platform configs, images, submit entry points, serving | A repo-root `configs/` (never recreate) |
| `data/` | Registries, YAML configs, ledgers, static facts | Python code, media |
| `evaluation/{vqa,simulation}/` | Benchmarks (own configs); results → `evaluation/.result/` | Regression tests |
| `tests/<subsystem>/` | Unit / regression tests | Training scripts, benchmark outputs, data copies |
| `docs/` | User guides; Chinese analysis reports in `docs/.report/` | Agent SOPs, experiment logs |

Full directory map: `docs/layout.md`. Never drop temporary scripts at the repo root, in `data/`, or in `tests/` root.

## 5. Change Reporting

- Summarize what changed and the key design decisions, concisely.
- List exact validation commands and their results. State unverified behavior and residual risk explicitly — never claim unexecuted tests passed.
