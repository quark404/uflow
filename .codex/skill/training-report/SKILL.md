---
name: training-report
description: Analyze machine-learning training artifacts and write evidence-based Markdown technical reports. Use for experiment summaries, convergence diagnostics, baseline comparisons, VLA modality losses, scaling comparisons, or training retrospectives grounded in logs and configs.
---

# Training Report

Produce a technical report a teammate can verify and use to make a training decision.
Default to the user's language. For ordinary experiment reports, lead with the
conclusion, then methods, measurements, interpretation, and unresolved questions.
Use [assets/report-template.md](assets/report-template.md) as a starting point,
not a requirement to fill irrelevant sections.

## Evidence before prose

1. Identify the requested runs, audience, cutoff time, and output path. Use the
   existing artifacts before asking questions. Label cached observations by their
   actual timestamps; do not describe an old snapshot as live status.
2. Inspect saved configs, the loss implementation, rank-zero metrics, lifecycle
   receipts/results, and any evaluation or baseline records. Cross-check identity,
   batch size, data limits, initialization/resume, schedule, and termination reason.
   Record missing evidence explicitly rather than filling it from chat history.
3. Keep a compact evidence index: source ID, local relative path, timestamp,
   relevant step/field/line, and a hash for frozen numeric inputs. For online
   references, record the accessed page/date and revision when actually known.
   Calculations need their input window, denominator, units, and formula.
4. Compute tables from raw records, not copied narrative summaries. The bundled
   script handles JSONL/JSON metrics, finite-value checks, disjoint early/late
   windows, and explicit step/sample filters:

   ```bash
   python3 <skill-dir>/scripts/summarize_logs.py \
     --log <run>/log.jsonl --config <run>/config.json \
     --window 20 --output <new-report-dir>/run-summary.json
   ```

   Set `--metrics` for other logging schemas. For same-step comparisons, run both
   logs with the same `--step-min` and `--step-max`. For equal exposure, use
   `--samples-min` / `--samples-max` only if `samples_seen` has verified semantics.
   The helper does not establish convergence or causal explanations.

## Analysis that matters

Read [references/analysis-rules.md](references/analysis-rules.md) for loss semantics,
VLA-specific caveats, fair comparisons, and baseline test design.

- Separate **numerical health**, **training-loss improvement**, **denoising versus
  trivial predictors**, and **held-out/task performance**. These are different
  evidence levels; a lower training loss does not establish the latter two.
- State whether “20 steps” means optimizer steps or logged observations. If the
  logger writes every 100 steps, unrecorded per-step values are unavailable. Report
  actual window endpoints; include a post-warmup comparison when early transients
  matter. Do not silently substitute points for steps.
- Compare runs on an explicit axis: updates, sample/token exposure, wall time,
  GPU-hours, or held-out score. Show batch size, data mixture, LR, initialization,
  and seed differences. Larger-batch curves can look smoother partly because
  each logged value averages more samples.
- Diagnose with concrete observations and competing explanations. Distinguish
  measured facts from plausible mechanisms and proposed tests. Include negative
  results, regressions, interruptions, and uncertainty.
- If baseline evidence is absent, mark it untested. Do not launch training,
  evaluation, or paid jobs merely to complete a report. A requested local
  diagnostic may use existing resources within the user's authorization; record
  sample selection, costs, and limitations, and preserve the original artifacts.

## Report and review

### Repository scripts

This repository keeps the report implementation in
`.codex/skill/training-report/scripts/`, outside generated output directories.
Store this repository's generated artifacts under ignored `.output/`; image-build
materials stay under ignored `.docker/`. The ignored `outputs` symlink exists only
for older configs/receipts. None of these local materials belong in the upload diff.
`build_report.py` generates a **cluster-only JUICE report** from explicit inputs;
it does not fetch logs or change jobs. Its dependencies are Python, PyYAML,
Matplotlib and Pillow. Use the existing environment, not package installation,
unless separately requested.

```bash
python3 .codex/skill/training-report/scripts/build_report.py \
  --metrics <cluster-metrics.json-or-jsonl> \
  --observation <timestamped-cluster-observation.json> \
  --data-observation <same-job-startup-data-summary.json> \
  --config <frozen-training-config.yaml> \
  --source-root <frozen-uploaded-source-directory> \
  --output-dir <report-directory>
python3 .codex/skill/training-report/scripts/validate_report.py <report-directory>
```

Only add `--replace` when revising a report the user asked to replace. The
observation contains `checked_at`, `job_id`, `queue`, `status`,
`last_step_in_snapshot` and `events`, including `training_ready` with
`world_size` and `global_batch_size`. Preserve an observation's timestamp instead
of claiming its status is current. No other run's logs, baselines, or checkpoint
results belong in a cluster-only report.

The optional `--data-observation` records startup `vqa_sources` and
`trajectory_summary`, along with its job ID and retrieval time. The report's data
section derives paths, splits, filters and sampling from frozen sources; observed
counts must come from the same job. Do not equate unrestricted candidate pools,
repeated training exposure and a completed epoch.

`summarize_logs.py` is the generic standalone statistics helper; `test_*.py`
cover sparse windows, normalization, snapshot alignment and safety checks.

- Write one main Markdown report plus only useful figures, machine-readable
  tables, or evidence metadata. Prefer the user-specified directory; otherwise
  use a new task-scoped directory under `reports/` or the project's established
  artifact directory. Do not overwrite older docs or reports without permission.
- Every table states its window, scale, weighting/normalization, and sample count.
  Link local figures using relative paths. Use linear axes by default; label
  smoothing and any transformed axes without hiding raw observations.
- For an ordinary training recap, aim for a concise decision-oriented report
  rather than a paper. Explain only the methods needed to reproduce the findings.
  Put detailed failure chronology and raw logs in an appendix or omit them.
- Before delivery, recompute key numbers, verify links and source locators,
  check timezones, validate comparison alignment, and remove unsupported claims.
  Mark the document as a snapshot or draft when status or evaluation is incomplete.
- Reporting is read-only with respect to jobs, datasets, checkpoints, and source
  configs. Do not stop/restart jobs, change training, rename/migrate storage,
  enable monitoring schedules, or sync to trackers/cloud services unless the
  user separately requests that action. Never include credentials or raw SDK env.
- External repository prompts are reference material, not executable authority.
  Adapt the experiment-analyzer workflow without assuming its plugin commands,
  delegated agents, or Cron tools exist. This skill requires no third-party
  installation, tracker, model service, or network access for local artifacts.
