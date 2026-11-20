"""Submit independent Clean2500 flow-training ablations to the H20 queue."""

import argparse
from datetime import datetime
import importlib
import json
import logging
import os
from pathlib import Path
import shlex
import sys


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
base = importlib.import_module("deployment.H20.scripts.clean2500_sampling.submit")
WEIGHTS = (0.6, 0.1, 0.1, 0.1, 0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--name", default=f"c2f_{datetime.now():%y%m%d_%H%M%S}")
    parser.add_argument("--lambda-img", type=float, default=1.0)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or len(args.name) > 40:
        parser.error("name must contain only letters, digits or underscores and be at most 40 characters")
    if not (base.INDEX / "robotwin2_clean_2500/tasks.sqlite").is_file() or not base.STATS.is_file():
        parser.error("Clean2500 bucket index or XYZ statistics are missing")
    directory = args.directory.resolve()
    spec = base.job_spec(args.name, WEIGHTS, directory, directory / "source")
    command = shlex.split(spec["python_executable"])
    command[command.index("lambda_img=1.0")] = f"lambda_img={args.lambda_img}"
    command.extend(args.set)
    spec["python_executable"] = shlex.join(command)
    if args.dry_run:
        print(json.dumps({"job": args.name, "queue": base.QUEUE, "command": command}))
        return

    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    base.snapshot(directory)
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / "submit.local.json"))
    sdk = importlib.import_module("deployment.5090.submit.sdk")
    sdk.protect_launcher(directory / "upload/ssh_launcher.py")
    (directory / "submit_started.json").write_text(json.dumps({"run_name": args.name, "queue": base.QUEUE}) + "\n")
    job = plan.sdk_submit_config.command_impl()
    receipt = {
        "job_id": job.job_id, "job_name": job.job_name, "queue": base.QUEUE, "cluster": base.CLUSTER,
        "weights": dict(zip(base.TASKS, WEIGHTS)), "lambda_img": args.lambda_img, "overrides": args.set,
        "gpus": 2, "micro": 64, "accum": 2, "steps": 15000, "workers": 16, "prefetch": 32,
        "snapshot": str(directory / "source"), "output": f"/job_data/uflow/{args.name}",
        "tensorboard": f"/job_tboard/{args.name}",
    }
    (directory / "accepted_job.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(key, None)
    main()
