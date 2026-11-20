---
name: engineering-design
description: Core engineering standards for uflow — TDD/YAGNI/KISS/SOLID/DRY, boundary-only validation, ML contract safety, module ownership, and change reporting. Load for every code, config, or doc change, bug fix, refactor, interface design, or review.
---

# Engineering Design & Codebase Standards

Companion core files: `runtime.md` (permissions, storage) and `git.md` (repo hygiene).

## 1. Workflow

1. **Read first:** Inspect relevant code (authoritative over docs), configs, callers, and tests.
2. **Baseline:** Run the nearest existing tests (`testing.md`); note pre-existing failures.
3. **Red → Green → Refactor:** Write a deterministic failing test for observable behavior (fixed seeds, no network, small fixtures), make the minimal change, then clean up.
4. **Verify:** Run checks scoped to the change; update affected docs when behavior changes.
5. **Report:** See §5.

Priority when principles conflict: **TDD → YAGNI → KISS → SOLID → DRY**. Prefer the simplest concrete change following existing patterns over hypothetical abstractions or compatibility wrappers.

Use the Makefile's `unittest` entry points: `make test-data`, `make test-training`, `make test-evaluation`, or `make test` for cross-cutting changes; set `PYTHON=/path/to/python` when needed. The project has no unified Ruff/Pyright/Mypy configuration; run existing configured checks, without introducing unrelated tooling.

## 2. Code Rules

- **Validate once at boundaries:** CLI/config loading, dataset registration or external-data ingestion, checkpoint load/save, and serving request parsing. Fail with an actionable explicit exception, not `assert` (removed by `python -O`). Scattered guards hide bugs, slow hot loops, and obscure contracts.
- **No internal defensive boilerplate:** In models, collate functions, and training/dataloader loops, do not add checks for conditions guaranteed upstream, redundant `isinstance` / `None` / shape guards, silent fallbacks, or error swallowing.
- **No silent data-error filtering at runtime:** Fix or filter malformed data offline in `scripts/data/`. Contract-defined sampling, mixing, and task masks remain valid.
- **No unrequested hashing:** Do not add content hashes, checksums, manifest signatures, or schema/config fingerprints unless an existing interface requires them; they introduce brittle failure modes and maintenance cost.
- **No duplicated infrastructure or foreign branding:** Use the shared training engine, readers, FK, and task builders; adapt HWM ideas, not its names or interfaces.

```python
# Bad: hides invalid samples in the hot path
def collate(batch):
    batch = [sample for sample in batch if sample is not None]
    return torch.stack([sample["obs"] for sample in batch])

# Good: upstream ingestion enforces the contract
def collate(batch):
    return torch.stack([sample["obs"] for sample in batch])
```

## 3. ML Contract Guardrails

Never silently change training objectives, loss or sampling weights, dataset mixing, train/val isolation, action/state timing alignment, normalization statistics, checkpoint format, or serving interfaces. If a change is not explicitly requested, ask the user before changing a contract.

Each contract change requires a written justification, focused deterministic regression tests, and an appropriate before/after check (such as fixed batches, loss comparison, or loading an old checkpoint). See `training.md` and `data.md` for domain-specific rules.

## 4. Module Boundaries

| Path | Owns | Must not contain |
| :--- | :--- | :--- |
| `juice/{model,dataloader,tasks,training,eval,utils}/` | Library and runtime code | Platform configs or offline preprocessing |
| `juice/dataloader/vqa/<dataset>/` | VQA + caption sources (distinct supervision) | Trajectory logic |
| `juice/dataloader/trajectory/<category>/` | One source module per dataset; shared LMDB / FK / task builders | Media copies |
| `scripts/{data,train,inference,eval}/` | Reusable CLIs and ETL; `scripts/data/` owns offline conversion, filtering, and statistics | Hardware resource configs |
| `deployment/{H20,5090,model_server}/` | Training & platform configs, images, submit entry points, serving | A repo-root `configs/` (never recreate) |
| `data/` | Registries, dataset YAML, ledgers, static facts | Python code, media |
| `evaluation/{vqa,simulation}/` | Benchmarks and their configs; results → `evaluation/.result/` | Regression tests |
| `tests/<subsystem>/` | Unit / regression tests; small fixtures in `tests/fixtures/`, shared helpers in `tests/helpers/` | Training scripts, benchmark outputs, data copies |
| `docs/` | User guides (mainly Chinese); analysis reports under `docs/.report/<date>/<run-name>/` | Agent SOPs, experiment logs |

For new datasets, register a source module and reuse existing `scripts/data/` pipelines when possible; see `data.md`. Tests follow subsystem ownership rather than mechanically mirroring source; stamp modified tests as specified by `testing.md`. Reports follow `.codex/skills/results-analysis/SKILL.md`. Full directory map: `docs/layout.md`. Never drop temporary scripts at the repo root, in `data/`, or in `tests/` root.

## 5. Change Reporting

- **Summary / design:** What changed, why, and key choices.
- **Contract impact:** None, or the changed contract, justification, and validation.
- **Validation:** Exact commands and results; never claim an unexecuted check passed.
- **Unverified / risks:** Checks not run and their residual risks.
