---
name: engineering-standards
description: Core engineering, Git hygiene, and test/validation standards for uflow — TDD/YAGNI/KISS/SOLID/DRY, boundary-only validation, ML contract safety, module ownership, repo hygiene, and test design. Load for every code, config, test, or doc change.
---

# Engineering, Git & Testing Standards

Companion core file: `cluster.md` (§1–2 for authorization, live-state checks, storage tiers, and environments).

## 1. Workflow & Principles

1. **Read first:** Inspect relevant code (authoritative over docs), configs, callers, and tests.
2. **Baseline:** Check `git status` / branch and run the nearest existing tests; note pre-existing failures.
3. **Red → Green → Refactor:** Write a deterministic failing test for observable behavior (fixed seeds, no network, tiny fixtures), make the minimal change, then clean up.
4. **Verify:** Run checks scoped to the change; update affected docs when behavior changes.
5. **Report:** See §6.

Priority when principles conflict: **TDD → YAGNI → KISS → SOLID → DRY**. Prefer the simplest concrete change following existing patterns over hypothetical abstractions or compatibility wrappers.

## 2. Code Rules & ML Contract Guardrails

- **Validate once at boundaries:** CLI/config loading, dataset registration or external ingestion, checkpoint load/save, and serving request parsing. Fail with an explicit actionable exception, not `assert` (stripped by `python -O`).
- **No internal defensive boilerplate:** In models, collate functions, and training/dataloader loops, do not add checks for upstream guarantees, redundant `isinstance`/`None`/shape guards, silent fallbacks, or error swallowing.
- **No silent runtime data filtering:** Fix or filter malformed data offline in `scripts/data/`. Contract-defined sampling, mixing, and task masks remain valid.
- **No unrequested hashing:** Do not add content hashes, checksums, manifest signatures, or schema fingerprints unless an existing interface requires them.
- **No duplicated infrastructure or foreign branding:** Reuse the shared training engine, readers, FK, and task builders; adapt HWM ideas without copying its names or interfaces.
- **ML contracts:** Never silently change training objectives, loss or sampling weights, dataset mixing, train/val isolation, action/state timing alignment, normalization stats, checkpoint format, or serving interfaces. Any contract change requires explicit user approval, written justification, deterministic regression tests, and a before/after check.

```python
# Bad: hides invalid samples in the hot path
def collate(batch):
    batch = [s for s in batch if s is not None]
    return torch.stack([s["obs"] for s in batch])

# Good: upstream ingestion enforces the contract
def collate(batch):
    return torch.stack([s["obs"] for s in batch])
```

## 3. Module Boundaries

| Path | Owns | Must not contain |
| :--- | :--- | :--- |
| `juice/{model,dataloader,tasks,training,eval,utils}/` | Library and runtime code | Platform configs or offline preprocessing |
| `juice/dataloader/vqa/<dataset>/` | VQA + caption sources (distinct supervision) | Trajectory logic |
| `juice/dataloader/trajectory/<category>/` | One source module per dataset; shared LMDB / FK / task builders | Media copies |
| `scripts/{data,train,inference,eval,launch}/` | Reusable CLIs, launch tooling, and offline ETL (`scripts/data/`) | Ad-hoc per-run dumps |
| `deployment/{H20,5090,model_server}/` | Platform configs, images, submit adapters, serving | A repo-root `configs/` (never recreate) |
| `data/` | Registries, dataset YAML, ledgers, static facts | Python code, media |
| `evaluation/{vqa,simulation}/` | Benchmarks and configs; outputs → `evaluation/.result/` | Regression tests |
| `tests/<subsystem>/` | Unit / regression tests; fixtures in `tests/fixtures/`, helpers in `tests/helpers/` | Training scripts, benchmark outputs, data copies |
| `docs/` | Human guides; analysis reports → `docs/.report/<date>/<run-name>/` | Agent SOPs, raw run logs |

Never drop temporary scripts at the repo root, in `data/`, or in `tests/` root. Full map: `docs/layout.md`.

## 4. Git & Repository Hygiene

- **Before editing:** Run `git status`, `git diff`, and check the active branch. Treat unknown local edits as someone else's work — preserve them. **Never** `reset`, `clean`, `stash`-drop, or `checkout --` over unknown changes.
- **History-changing ops:** Never commit, branch, push, or rewrite history without explicit user approval. Before an authorized commit/push, review the exact diff, run required validations, and stage only task files.
- **Never commit:** Datasets, media, checkpoints/weights, TensorBoard events, traces, temporary conversions, per-experiment logs, `.planning/`, credentials/tokens/download URLs, or platform `*.local.json` / `aidi_job_submit.json`.
- **Output isolation:** Write generated outputs to `evaluation/.result/`, `docs/.report/`, or a new ignored run dir under `examples/.vision/`. Never overwrite the tracked reference `examples/.vision/abc130k/`.
- **Must preserve:** The `outputs` JFS symlink, `juice.egg-info`, frozen snapshots under `~/uflow-operations/`, and existing checkpoints unless deletion is explicitly authorized.

## 5. Testing & Validation

Run from the repo root (CPU-only, offline, no bucket, no cluster; set `PYTHON=/path/to/python` when needed). Every test subdirectory must keep `__init__.py` for discovery.

```bash
make test               # full suite: unittest discover -s tests -t .
make test-data          # tests/dataloader
make test-training      # tests/training
make test-evaluation    # tests/evaluation
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.training.test_training_validation -q
```

- **Design:** Follow nearby patterns; write the smallest deterministic test proving the changed behavior. Use mocks/tiny fakes (`tests/helpers/`, `tests/fixtures/`) for assembly, error branches, config validation, and control flow. Reserve real datasets/checkpoints/simulators for explicit integration tasks. No broad `skip` decorators (`skip` ≠ pass); no defensive boilerplate.
- **Maintenance:** Stamp new or modified test modules with `Last modified: YYYY-MM-DD` in the top-level docstring (actual local date; never bulk-stamp untouched files). Merge fragmented tests for the same behavior; delete only tests for retired behavior or verified duplicate coverage — never to hide failures.

| Change area | Minimum validation |
| :--- | :--- |
| Dataloader | Dataset discovery, mixture construction, modality metadata, ≥1 `collate` / sample path |
| Model | Instantiation or minimal forward pass with fake tensors |
| Checkpoint / normalization | Config/stat loading and ≥1 action unnormalization or prediction boundary |
| Training loop | Modified config branch or lightweight dry run (no large model, full data, or CUDA) |
| Evaluation / deployment | Pure-Python policy server/client boundary decoupled from simulator/robot runtime |

## 6. Reporting & Doc Maintenance

- **Change report:** (1) Summary & key choices, (2) Contract impact (`None` or changed contract + validation), (3) Exact validation commands & pass/fail results, (4) Skipped/blocked checks & residual risks.
- **Instruction docs:** Keep `.agent/instructions/*.md` English, concise, imperative, with YAML front matter (`name`, `description`). No run logs or progress trackers; state each rule once in its owning file.