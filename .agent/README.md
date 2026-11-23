# Agent Guidance Index

`AGENTS.md` (repo root) is the always-loaded entry point: identity, redlines,
and routing. This directory holds the on-demand detail. Load **only** the
files your task needs; the user's latest prompt takes precedence.

## 1. Layout

```text
.agent/
├── README.md                     # this index: tiers, routing, ownership, maintenance
└── instructions/
    ├── engineering.md            # [core]     code principles, contracts, module boundaries, reporting
    ├── runtime.md                # [core]     authorization, live-state checks, storage tiers, environments
    ├── git.md                    # [core]     working-tree safety and repository hygiene
    ├── training.md               # [workflow] training-run invariants, batch math, validation, OOM triage
    ├── posttrain.md              # [workflow] raw-weight initialization and posttraining recipe
    ├── cluster.md                # [workflow] package → submit → verify cluster jobs
    ├── data.md                   # [workflow] dataset onboarding, data contracts, publication
    ├── training-data-versions.md # [workflow] large-scale recipe ledger (data/readiness.md)
    ├── testing.md                # [workflow] test design, maintenance, subsystem checklist
    ├── evaluation.md             # [workflow] VQA / simulation campaigns and result reporting
    └── trajectory-vision.md      # [workflow] VL2V / VA2V qualitative image generation
```

- **Core** files apply to every change. **Workflow** files apply to one task type.
- File paths are stable: other docs (`data/`, `deployment/`, `docs/`, `tests/`,
  `.codex/`) link to them. Do not rename or move them without updating those links.

## 2. Routing

| If the task involves… | Load |
| :--- | :--- |
| Any code, config, or doc change | `engineering.md` + `runtime.md` + `git.md` |
| Training configs, training loop, or starting any run (incl. smoke tests) | + `training.md` |
| Posttraining from a pretrained checkpoint | + `training.md` + `posttrain.md` |
| Packaging, submitting, or monitoring AIDI jobs | + `training.md` + `cluster.md` |
| Registering, converting, loading, normalizing, or publishing data | + `data.md` |
| Revising a large-scale training recipe | + `training-data-versions.md` |
| Writing, running, or cleaning up tests | + `testing.md` |
| VQA / simulation evaluation or reporting | + `evaluation.md` (+ `cluster.md` if submitting) |
| VL2V / VA2V image rollouts | + `trajectory-vision.md` |
| Failure diagnosis, metrics, loss-trend reports | `.codex/skills/{debug,tensorboard,results-analysis}/SKILL.md` |

Diagnostic skills write **Chinese** reports to the Git-ignored
`docs/.report/<date>/<run-id>/`.

## 3. Where Facts Live (Single Source of Truth)

| Kind of information | Owner | Not here |
| :--- | :--- | :--- |
| Reusable agent procedures and redlines | `.agent/instructions/` | dataset stats, progress, run logs |
| Model / training behavior for humans | `docs/` (`architecture.md`, `train.md`, `loss.md`, `loading.md`, `layout.md`) | agent procedures |
| Dataset registry, paths, counts, status | `data/` (`datasets.json`, `processing.json`, `readiness.md`, per-source READMEs) | procedures |
| Platform images, configs, submit entry points | `deployment/{H20,5090}/` | dataset facts |
| Benchmark protocols | `evaluation/README.md` | training docs |

Code is authoritative over docs. When they disagree, trust the code and fix the doc.

## 4. Maintaining These Files

- English, concise, imperative, uflow-specific. No experiment logs, dates of
  individual runs, or progress trackers (never create `.planning/`).
- Each instruction file starts with YAML front matter (`name`, `description`
  with trigger conditions), then numbered sections. Keep every file under ~80 lines.
- State each rule **once** in its owning file; other files link instead of
  restating. `AGENTS.md` keeps only one-line redline summaries.
- Update this index whenever a file is added, split, or its scope changes.
