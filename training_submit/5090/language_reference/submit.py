"""Submit the accepted frozen language reference to four debug-cluster GPUs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUEUE = "project-5090-robot-lab-debug-bcloud-bj"
CLUSTER = "bcloud-bj-zone1"
MODEL = ("/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/"
         "language_reference/JUICE-2B-SigLIP2-Base_ea2ac702")


def submit(args):
    sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT)]
    from run import implementation_digest
    from submit_job import manager, protect_launcher, write_json
    from v0_cluster_smoke import APSW_SHA256, APSW_WHEEL
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
    from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig

    evidence = json.loads(args.acceptance.read_text())
    acceptance_config = json.loads((args.acceptance.parent / "config.json").read_text())
    model_provenance = json.loads((Path(MODEL) / "provenance.json").read_text())
    if (args.directory.exists() or evidence["status"] != "PASS" or not evidence["weights_unchanged"]
            or evidence["micro_batch_size"] != 4 or evidence["grad_accum_steps"] != 8
            or evidence["implementation_sha256"] != implementation_digest()
            or evidence["implementation_sha256"] != acceptance_config["implementation_sha256"]
            or any(evidence["source_samples"].get(name, 0) <= 0
                   for name in acceptance_config["recipe"]["train_datasets"])
            or model_provenance["model_sha256"] != "982b777be84094a22f31e49193b0dab293c965448267141bc991dd0466d76787"
            or (Path(MODEL) / "model.safetensors").stat().st_size != 8408733256
            or args.apsw_wheel.name != APSW_WHEEL
            or hashlib.sha256(args.apsw_wheel.read_bytes()).hexdigest() != APSW_SHA256):
        raise ValueError("submission requires a new directory and unchanged, accepted micro4/accum8 code covering every source")
    api = manager()
    prefix = "juice_frozen_base_L_40k_"
    if any((job.job_name or "").startswith(prefix)
           for job in api.list_jobs(cluster=CLUSTER, queue=QUEUE, history=False, limit=200)):
        raise RuntimeError("an active frozen language reference already exists")
    run_name = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = args.directory.resolve()
    directory.mkdir(parents=True, mode=0o700)
    source = directory / "source"
    shutil.copytree(ROOT / "juice", source / "juice",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    target = source / "training_submit/5090"
    shutil.copytree(HERE, target / "language_reference",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (target / "configs").mkdir()
    shutil.copy2(ROOT / "training_submit/5090/configs/v0_bucket_dataset_info.json", target / "configs")
    shutil.copy2(ROOT / "training_submit/5090/cluster_storage.sh", target)
    (target / "runtime").mkdir()
    shutil.copy2(args.apsw_wheel, target / "runtime")
    shutil.copy2(args.acceptance, directory / "local_acceptance.json")
    spec = json.loads((ROOT / "training_submit/5090/submit_48gpu_40k.json").read_text())
    spec.update(job_name=run_name, workspace_folder=str(directory / "upload"),
                queue_name=QUEUE, num_workers=1, gpu_per_worker=4, cpu_per_worker=24,
                cpu_mem_ratio=8, wall_time=240, max_retries=0, execute=False,
                job_password=secrets.token_urlsafe(24), python_launcher="python3",
                python_executable=(
                    "-m torch.distributed.run --standalone --nproc_per_node=4 --max-restarts=0 "
                    "training_submit/5090/language_reference/run.py "
                    f"--model {MODEL} --output /job_data/juice_train/{run_name}/reference "
                    f"--tensorboard /job_tboard/{run_name} --samples 40000 --window-samples 5000"),
                to_upload=[str(source / "juice"), str(target)])
    spec["cmd"] = [
        "set -e",
        "unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY",
        'cd "${WORKING_PATH}"',
        'export PATH="/opt/juice-5090/bin:$PATH"',
        'export PYTHONPATH="${WORKING_PATH}:${PYTHONPATH:-}"',
        "mkdir -p training_submit && mv 5090 training_submit/",
        "source training_submit/5090/cluster_storage.sh",
        '/opt/juice-5090/bin/python -m pip install --no-index --no-deps --target "$HOME/runtime" '
        f"training_submit/5090/runtime/{APSW_WHEEL}",
        'export PYTHONPATH="$HOME/runtime:$PYTHONPATH"',
        "ulimit -Sn 65536",
    ]
    spec["env"].update(JUICE_CLUSTER_IO_CONFIRMED="1", JUICE_RUN_NAME=run_name,
                       OPENBLAS_NUM_THREADS="1", USER="juice", LOGNAME="juice",
                       TENSORBOARD_DIR="/job_tboard",
                       NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo")
    write_json(directory / "experiment.json", {
        "samples": 40000, "window_samples": 5000, "micro": 4, "accum": 8, "gpu": 4,
        "model": MODEL, "implementation_sha256": evidence["implementation_sha256"]})
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / "submit.local.json"))
    protect_launcher(directory / "upload/ssh_launcher.py")
    write_json(directory / "sdk_submit.local.json", json.loads(plan.sdk_submit_config.to_str(format="json")))
    with (directory / "submit_started.json").open("x") as stream:
        json.dump({"run_name": run_name}, stream)
    sdk = AIDISDKSubmitConfig.from_str((directory / "sdk_submit.local.json").read_text(), format="json")
    job = sdk.command_impl()
    receipt = {"job_id": job.job_id, "job_name": job.job_name, "queue": QUEUE, "cluster": CLUSTER,
               "samples": 40000, "window_samples": 5000, "micro": 4, "accum": 8, "gpu": 4,
               "output": f"/job_data/juice_train/{run_name}/reference",
               "tensorboard": f"/job_tboard/{run_name}", "weights_frozen": True,
               "implementation_sha256": evidence["implementation_sha256"]}
    write_json(directory / "accepted_job.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--apsw-wheel", type=Path, required=True)
    submit(parser.parse_args())
