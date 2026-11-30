---
name: cluster-and-runtime
description: Authorization redlines, live-state checks, security, storage tiers, H20/5090 environments, code-freeze contract, and end-to-end AIDI cluster submission/monitoring SOP for uflow. Load §1–2 for every change and the full file before any cluster submission, resubmission, or monitoring.
---

# Runtime Policy & Cluster Submission SOP

Domain specifics: `training.md`, `evaluation.md`, `deployment/H20/README.md`, `deployment/5090/README.md`.

## 1. Authorization, Live-State & Security

- **Explicit approval required** before: submitting/restarting/cancelling cluster jobs (including smoke tests); editing Git-tracked files during execution/monitoring requests; touching other users' GPUs/processes or active jobs; publishing to `/horizon-bucket/`; modifying recipes; installing packages or changing shared envs; deleting checkpoints or unverified data.
- **Live-state pre-flight:** Anchor paths to the current checkout; never act on stale logs or memory. Verify live PIDs, GPU usage, and completion markers (`TRANSFER_COMPLETED.json`, `conversion_status.json`, `COMPLETED.json`) before acting. Never launch duplicate transfers, conversions, or jobs.
- **Fail fast:** Stop a test run as soon as an issue is confirmed; diagnose and report before editing code or relaunching.
- **Security & immutability:** Zero credentials, tokens, or download URLs in code, configs, docs, or logs. Never modify frozen snapshots of running jobs, rewrite historical outputs, or overwrite bucket objects. No ad-hoc hash/checksum scripts or `.sha256`/`.md5` sidecars (sole exception: read-back verification during approved bucket publication, `data.md`).

## 2. Storage Tiers, Bucket Publishing & Environments

| Location | Mode | Contents & rules |
| :--- | :--- | :--- |
| `/horizon-bucket/robot_lab{,2}/` | **Read-only** | Shared production data. Never overwrite, delete, rename, move, or write locks/caches here. Cluster inputs must be published bucket objects, not JFS-only paths. |
| `/horizon-bucket/` (own user dir) | Append-only, approved | New versioned paths only: `<dataset>/{images_01,images_02,video}/`. Keep single-image, multi-image (≥2), and video separate (no collages or first-frame slicing). Never `rsync --delete`; publish complete outputs then update registry. |
| `<user-labs>/catalog/<collection>/<version>/` | Versioned | Trajectory catalogs; published configs pin immutable bucket versions (never JFS or mutable `latest`). Never run `prepare.py` against live bucket configs. |
| `/jfs-public/smartauto/users/yaoting.huang-labs/` & personal JFS `uflow-{data,training}/` | Read/write | Raw/converted datasets, local training logs, and checkpoints. |
| `~/uflow-operations/` | Private | Per-run rendered configs/specs and frozen source snapshots (outside Git). Avoid redundant receipt/preflight clutter to conserve disk space. |
| `/job_data/juice_train/<run_name>/` & `/job_tboard/<run_name>` | Platform | Cluster run outputs and TensorBoard events. |
| `/tmp/yaoting.huang-labs/` | Node scratch | Keep all temporary scripts, logs, caches, and intermediates under this root (`TMPDIR` set here); never write directly under `/tmp/`. Clean up after validation without touching active-job paths. |

- **Environments:** Platform images and configs live in `deployment/H20/` and `deployment/5090/`.
  - **H20:** PyTorch 2.8.0+cu128, cuDNN 9.10.2 (`uflow-h20` env or H20 image) — **not** the legacy 2.7 `juice` env (`docs/install.md`).
  - **5090:** Use the image declared in `deployment/5090/`.

## 3. Code-Freeze Contract (Read-Only Repo on Submit)

- **Zero repo edits to submit:** Submitting, smoke-testing, resuming, or monitoring a job must **not** modify Git-tracked code, base configs, or submit templates (even temporarily with restore), and must **not** add per-experiment `submit.py` files into Git.
- **Parameterize externally:** Pass run-specific fields (`checkpoint`, `run_name`, `queue`, `gpus`, overrides) via canonical CLI flags or render per-run specs strictly inside `~/uflow-operations/<run_id>/`.
- **Missing knob / failure rule:** If a required knob is missing or a run fails due to code/config bugs, **stop and report** before switching to Dev Mode — never silently hotfix and relaunch.

## 4. Cluster Submission Workflow

1. **Lock the run:** Confirm queue, image, GPU topology, model/checkpoint, data sources, representation, task weights, `GPUs × micro × accum` (training) or shard/seed policy (eval), fixed validation split, output/TensorBoard paths, and a **unique run name**.
2. **Verify inputs:** Inputs must be published `/horizon-bucket/` paths (including task indexes and normalization stats) with job-user read/traverse (`+x`) permissions (`0700` local caches fail on cluster). Check `git status --short`; report dirty tracked files instead of silently bundling them.
3. **Freeze & package:** Copy exact source, config, image declaration, and required offline dependencies (e.g., FK wheels) into a new private dir under `~/uflow-operations/<run_id>/`. Keep compilation caches under short node-local `/tmp` paths (never JFS or bucket). Inspect AIDI upload layout (e.g., if `deployment/H20` uploads as top-level `H20`, create `deployment/` and `cp -r H20 deployment/H20`; `mv` fails on read-only snapshots).
4. **Mandatory AIDI submit guard:** All AIDI submissions must run inside `prepare_aidi_submit_env()` from `scripts/launch/aidi_common.py` (never call `aidisdk` unguarded). For CLI submitters, wrap with `python -m scripts.launch.aidi_common -- <cmd>`. The guard strips HTTP/HTTPS/ALL proxy vars and sets `TMPDIR`/`TMP`/`TEMP` to a private `/tmp` path shorter than 20 bytes (sole exemption from the `/tmp/yaoting.huang-labs/` rule).
5. **Submit idempotently:**
   - **Locked training:** From a clean checkout, run `python -B -m scripts.launch.train_recipe submit --recipe "$RECIPE_LOCK" --profile "$PROFILE"` (plus required offline wheels if not defaulted in profile). It validates lock, profile, global batch, and Git state without reading a training batch (`--dry-run` optional).
   - **Other workflows:** Run the canonical entry point's `--dry-run` first to verify queue, GPUs, inputs, and isolated output path.
   - **Ambiguous response:** Query AIDI by run name / `job_id` before retrying — **never** blindly resubmit. Report `job_id`, `git rev-parse HEAD`, and key settings after acceptance.

## 5. Verify Real Execution

Queue status (`RUNNING` / `SUCCESS`) is not proof of execution. Verify and report separately:

- Rank-0 logs and actual allocated CPUs/GPUs.
- Source-index reuse and fixed validation split loading (training), or SAPIEN renderer preflight, active policy servers, and shard outputs (evaluation).
- `tensorboard_ready` and event mapping under `/job_tboard/<run_name>` (training).
- Checkpoint creation and `/job_data` or `evaluation/.result/` persistence.