---
name: results-analysis
description: Analyze uflow training and validation V/L/A loss trends from TensorBoard or original JSONL logs, plot all recorded scalar metrics, and generate concise Chinese diagnostic reports. Trigger when analyzing training runs, pulling cluster job logs, plotting scalar curves, or comparing run trends.
metadata:
  upstream: https://github.com/Boom5426/nature-paper-skills/blob/fb9615908cbd806985df14d572e5309e9599af77/skills/research/results-analysis/SKILL.md
  upstream-sha256: 9265a9817bc3e3cf3ce68860d9c5a5cac7f24c8c04865f0fc64e7e4872d7ee44
  adapted-on: "2026-11-16"
---

# Training Results Analysis SOP

Analyze recorded train and validation V/L/A losses and generate trend charts for all recorded scalars. 
> **Data Source Rule:** Prefer TensorBoard events when available; fall back to `log.jsonl` / `validation.jsonl` for missing tags (see `../tensorboard/SKILL.md`). **Never fabricate or interpolate missing events.**

---

## Phase 1: Data Collection (Local vs. Cluster)

### A. Local Runs
Run the report generator directly against the run directory:
```bash
python .codex/skills/results-analysis/scripts/report.py --run <run> --output docs/.report/<date>/<run-id>
# Optional: specify external event directory
python .codex/skills/results-analysis/scripts/report.py --run <run> --output docs/.report/<date>/<run-id> --event-dir <event-directory>

```

### B. Cluster Runs (AIDI)

1. **Pull Read-Only Snapshot:** Use the AIDI-enabled Python environment to copy original logs and TensorBoard events (`output/juice_train/<run>` and `tboardlog/<run>`) to a **new JFS snapshot** before reading. Do not download checkpoints or modify remote files.
```bash
python .codex/skills/results-analysis/scripts/collect_cluster.py \
  --job-id <job-id> --output /jfs-public/<user>/cluster-reports/<job-id>/<snapshot>
python .codex/skills/results-analysis/scripts/report.py \
  --run /jfs-public/<user>/cluster-reports/<job-id>/<snapshot> \
  --event-dir /jfs-public/<user>/cluster-reports/<job-id>/<snapshot>/tensorboard \
  --output docs/.report/<date>/<job-id>

```


*(If a job contains multiple runs, explicitly pass `--run-name`; never merge runs).*
2. **Integrity & Live-Job Guardrails:**
* Inspect `observation.json`, `result.json`, actual last logged step, and split identity. Queue success does **not** guarantee the target step was reached.
* For live jobs, record the snapshot collection timestamp and note incomplete/inconsistent states rather than claiming completion.
* Both `config.json` and a recorded training loss are required; if missing, report the limitation rather than fabricating configs.



---

## Phase 2: Output Artifacts & Plotting Rules

Store all outputs strictly under `docs/.report/<date>/<run-id>/` (one report per run; never export CSVs or copy checkpoints):

* **Preserved Metadata:** Keep original `config.json`, `log.jsonl`, `validation.jsonl`, `result.json`, `recipe/`, and `validation_split.json`. (`summary.json` retains raw curve stats automatically).
* **`trends/<tag>.png` (All Scalars):** Generate one chart per recorded scalar (including non-V/L/A losses, diagnostics, timing, and memory), showing both the **full run** and the **last 10k steps**.
* **Plotting Mechanics:** Plot a 1k optimizer-step trailing mean for training and a 3-check trailing mean for sparse validation alongside raw points. Annotate warmup and data source.
* **Gap Handling:** Split plotted lines and reset smoothing across significant step gaps or resumed/duplicate steps; **never fill missing intervals**.


* **`mae.json` *(Optional, Requires Authorization)*:** Only include explicitly recomputed EEF8 MAE results bound to the run's recipe, fixed split, checkpoint, and matching EEF dependencies:
```bash
python -m scripts.eval.trajectory_mae --run <run> --output docs/.report/<date>/<run-id>/mae.json

```


* **Evaluation Assets:** Keep simulation videos and per-seed receipts in `evaluation/.result/`.

---

## Phase 3: Writing `report.md` (Chinese)

Write `report.md` in **Chinese**, focusing strictly on **train and validation V/L/A loss dynamics and relative changes** (omit other diagnostics from the prose, even though their charts are plotted).

### Content & Synthesis Rules

1. **Focus on Relative Changes, Not Stage Tables:**
* **Do NOT** list raw stage-by-stage means, sample counts, or multi-window breakdown tables in `report.md`.
* Describe **directional changes and relative progression** across the full run (e.g., rapid initial drop, mid-run plateau/oscillation, late-window convergence or rebound) and compare recent windows (e.g., last 5k/3k) against preceding intervals in terms of trend change.


2. **Manual Run-Specific Synthesis:**
* After running `report.py`, inspect the curves and write a concise synthesis covering:
* Where each modality (`V` / `L` / `A`) decreased, slowed down, or fluctuated.
* Whether late validation trends corroborate or diverge from training trends.
* Explicit limitations (actual tag names, data sources, missing step intervals, unrecorded phases, or what cannot be concluded).


* *(Warning: Re-running `report.py` overwrites manual edits to `report.md`—always review and re-apply synthesis afterward).*


3. **Analytical Guardrails:**
* **Separate Modalities & Splits:** Analyze `V`, `L`, and `A` losses independently—never fabricate a global combined loss. Explain train and validation separately (different denominators; never infer full convergence from sparse validation checks).
* **Multi-Run Comparisons:** Reference each run's report rather than creating duplicate reports. Before comparing runs, verify alignment across model, state/action representation, normalization, data, batch size, LR, seed, split, checkpoint, and step/sample axis.


