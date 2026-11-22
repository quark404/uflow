"""Submit independent Clean2500 action-conditioning ablations."""

import argparse
from datetime import datetime
import importlib
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import sys


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
base = importlib.import_module("deployment.H20.scripts.clean2500_sampling.submit")
EXPERIMENTS = {
    "film": ["state_film=true"],
    "vision": ["action_vision_gate=true"],
    "conv": ["action_temporal_conv=true"],
    "objective": ["use_task_embedding=true", "action_objective_injection=true"],
}
WEIGHTS = (0.6, 0.1, 0.1, 0.1, 0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--group", default=f"c2a_{datetime.now():%y%m%d_%H%M%S}")
    parser.add_argument("--experiments", nargs="+", choices=[*EXPERIMENTS, "freq"], default=list(EXPERIMENTS))
    parser.add_argument("--psd", type=Path, help="train-only frequency statistics required by freq")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.group.replace("_", "").isalnum() or len(args.group) > 24:
        parser.error("group must contain only letters, digits or underscores and be at most 24 characters")
    if not (base.INDEX / "robotwin2_clean_2500/tasks.sqlite").is_file() or not base.STATS.is_file():
        parser.error("Clean2500 bucket index or XYZ statistics are missing")
    experiments = dict(EXPERIMENTS)
    if "freq" in args.experiments:
        if args.psd is None:
            parser.error("freq requires --psd")
        psd = json.loads(args.psd.read_text())
        experiments["freq"] = ["action_frequency_scales=" + json.dumps(psd["scales"], separators=(",", ":"))]
    directory = args.directory.resolve()
    if args.dry_run:
        for label in args.experiments:
            print(json.dumps({"job": f"{args.group}_{label}", "queue": base.QUEUE,
                              "command": base.command(f"{args.group}_{label}", WEIGHTS) + experiments[label]}))
        return

    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    sdk = importlib.import_module("deployment.5090.submit.sdk")
    active = sdk.manager().list_jobs(cluster=base.CLUSTER, queue=base.QUEUE, history=False, limit=200)
    if any((job.job_name or "").startswith(args.group + "_") for job in active):
        raise RuntimeError("Matching active jobs exist; inspect receipts before retrying")
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    if "freq" in args.experiments:
        shutil.copy2(args.psd, directory / "freq_psd_train.json")
    source = base.snapshot(directory)
    print(json.dumps({"event": "snapshot_frozen", "source": str(source)}), flush=True)
    for label in args.experiments:
        slot = directory / label
        slot.mkdir(mode=0o700)
        name = f"{args.group}_{label}"
        spec = base.job_spec(name, WEIGHTS, slot, source)
        spec["python_executable"] = shlex.join(shlex.split(spec["python_executable"]) + experiments[label])
        plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(slot / "submit.local.json"))
        sdk.protect_launcher(slot / "upload/ssh_launcher.py")
        (slot / "submit_started.json").write_text(json.dumps({"run_name": name, "queue": base.QUEUE}) + "\n")
        job = plan.sdk_submit_config.command_impl()
        receipt = {"job_id": job.job_id, "job_name": job.job_name, "queue": base.QUEUE, "cluster": base.CLUSTER,
                   "override": experiments[label], "gpus": 2, "micro": 64, "accum": 2, "batch": 256,
                   "steps": 15000, "workers": 16, "prefetch": 32, "snapshot": str(source),
                   "output": f"/job_data/uflow/{name}", "tensorboard": f"/job_tboard/{name}"}
        (slot / "accepted_job.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(key, None)
    main()
