"""Submit the VQAv2-only posttraining recipe to the Beijing H20 queue."""

import argparse
from datetime import datetime
import importlib
import json
import logging
import os
from pathlib import Path
import shlex
import sys

from deployment.H20.scripts.clean2500_sampling import submit as base
from juice.dataloader.common.shard_catalog import collection_members
from juice.dataloader.vqa.catalog import load_catalog
from juice.training.config import TrainConfig


ROOT = Path(__file__).resolve().parents[4]
CONFIG = "deployment/H20/configs/vqav2_posttrain.yaml"


def job_spec(name, directory):
    source = directory / "source"
    spec = base.job_spec(name, base.WEIGHTS["ratio42211"], directory, source)
    spec.update(gpu_per_worker=8, cpu_per_worker=24)
    spec["python_executable"] = shlex.join([
        "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=8",
        "-m", "scripts.train.train", "--config", CONFIG, "--set", f"run_name={name}",
    ])
    spec["cmd"] = [
        command for command in spec["cmd"]
        if not command.startswith("test -r ") and "import apsw, scipy, pytorch_kinematics" not in command
    ]
    spec["to_upload"] = [
        str(source / path) for path in ("juice", "scripts", "deployment/H20", "data", "pyproject.toml")
    ]
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--name", default=f"vqa_post_{datetime.now():%y%m%d_%H%M%S}")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or len(args.name) > 40:
        parser.error("name must contain only letters, digits or underscores and be at most 40 characters")
    cfg = TrainConfig.from_yaml(ROOT / CONFIG, run_name=args.name)
    cfg.validate_training_monitoring()
    cfg.validate_batch_size(8)
    if not Path(cfg.posttrain_from).is_file():
        parser.error("pretrained bucket checkpoint is missing")
    collection_members(load_catalog(ROOT / cfg.dataset_info_path)[cfg.train_datasets[0]])
    directory = args.directory.resolve()
    spec = job_spec(args.name, directory)
    if args.dry_run:
        print(json.dumps({"job": args.name, "queue": base.QUEUE, "command": spec["python_executable"],
                          "gpus": 8, "batch": cfg.batch_size, "checkpoint": cfg.posttrain_from}))
        return

    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    sdk = importlib.import_module("deployment.5090.submit.sdk")
    active = sdk.manager().list_jobs(cluster=base.CLUSTER, queue=base.QUEUE, history=False, limit=200)
    if any((job.job_name or "").startswith(args.name + "_") for job in active):
        raise RuntimeError("Matching active job exists; inspect it before submitting")
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    base.snapshot(directory)
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / "submit.local.json"))
    sdk.protect_launcher(directory / "upload/ssh_launcher.py")
    (directory / "submit_started.json").write_text(json.dumps({"run_name": args.name, "queue": base.QUEUE}) + "\n")
    job = plan.sdk_submit_config.command_impl()
    receipt = {
        "job_id": job.job_id, "job_name": job.job_name, "queue": base.QUEUE, "cluster": base.CLUSTER,
        "gpus": 8, "micro": cfg.micro_batch_size, "accum": cfg.grad_accum_steps, "batch": cfg.batch_size,
        "steps": cfg.num_steps, "learning_rate": cfg.learning_rate, "lr_schedule": cfg.lr_schedule,
        "warmup_steps": cfg.warmup_steps, "source": cfg.train_datasets[0], "checkpoint": cfg.posttrain_from,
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
