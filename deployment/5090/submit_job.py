"""Submit four-GPU acceptance or verified 48-GPU full-data training."""

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path("/job_data/juice_train")
IMAGE_DIGEST = "sha256:5e3d86a2cd1e2c8c86ead17d7771ab8499209c8f4afb57478dc4a475e6d52fc9"
TENSORBOARD_IMAGE_DIGEST = IMAGE_DIGEST
QUEUE = "project-5090-robot-lab-bcloud-bj"
DEBUG_QUEUE = "project-5090-robot-lab-debug-bcloud-bj"
LANGFANG_QUEUE = "project-5090-robot-lab-acloud-langfang"
DEBUG_QUEUES = {DEBUG_QUEUE: "bcloud-bj-zone1", LANGFANG_QUEUE: "acloud-langfang"}
FULL_QUEUES = {QUEUE: "bcloud-bj-zone1", LANGFANG_QUEUE: "acloud-langfang"}
TENSORBOARD_QUEUES = DEBUG_QUEUES | FULL_QUEUES
TENSORBOARD_WALL_TIMES = {queue: 240 if queue == DEBUG_QUEUE else 1440 for queue in TENSORBOARD_QUEUES}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def manager():
    from aidisdk.infra.session import Session
    from robo_orchard_jobs.job_manager.aidi.manager import AIDIJobManager

    return AIDIJobManager(token=Session().token)


def forwarded_environment(pass_envs):
    import re
    import shlex

    reserved = {"UID", "EUID", "PPID", "BASHOPTS", "SHELLOPTS", "BASH_VERSINFO", "BASH_ARGC", "BASH_ARGV",
                "BASH_LINENO", "BASH_SOURCE", "FUNCNAME", "GROUPS", "PIPESTATUS", "DIRSTACK"}
    return " ".join(f"export {key}={shlex.quote(str(value))};" for key, value in pass_envs.items()
                    if key not in reserved and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key))


def protect_launcher(path):
    text = path.read_text()
    start = text.index("def get_env(pass_envs):")
    end = text.index("\n\ndef run(", start)
    replacement = inspect.getsource(forwarded_environment).replace("def forwarded_environment(", "def get_env(", 1)
    text = text[:start] + replacement + text[end:]
    start = text.index('        prog = (\n            "ssh -o StrictHostKeyChecking=no "')
    end = text.index("        thread = Thread(", start)
    text = text[:start] + ('        import shlex\n'
                          '        prog = "ssh -o StrictHostKeyChecking=no " + shlex.quote(node) + " " + shlex.quote(prog)\n') + text[end:]
    replacements = {
        'logger.info(f"launch on node {node}: {cmd}")': 'logger.info(f"launch on node {node}")',
        'f"subprocess({e.cmd}) failed({e.returncode})! {e.output}.\\n"': 'f"worker subprocess failed with exit code {e.returncode}"',
    }
    for original, safe in replacements.items():
        if text.count(original) != 1:
            raise RuntimeError("SDK launcher changed; review environment handling before submitting")
        text = text.replace(original, safe)
    compile(text, str(path), "exec")
    path.write_text(text)


def verified_cluster_acceptance(job_id, api=None):
    if not job_id:
        raise RuntimeError("Full training requires a successful four-GPU acceptance job")
    api = api or manager()
    job = api.get_job(job_id)
    if job.status != "Succeeded" or job.queue_name not in DEBUG_QUEUES or job.resource_summary.get("gpu") != 4:
        raise RuntimeError("Full training requires a Succeeded four-GPU acceptance job")
    logs = api.get_job_logs(job_id, cluster=DEBUG_QUEUES[job.queue_name], mode="filter",
                            expr="cluster_debug_result", cache="off")
    for line in (logs.content or "").splitlines():
        try:
            report = json.loads(line[line.index("{"):])
        except ValueError:
            continue
        if (isinstance(report, dict) and report.get("event") == "cluster_debug_result"
                and report.get("status") == "PASS" and report.get("steps") == 100
                and report.get("training_ranks") == 4 and report.get("checkpoint_readback") is True
                and (report.get("optimization_recipe"), report.get("micro_batch_size"),
                     report.get("grad_accum_steps"), report.get("learning_rate"),
                     report.get("warmup_steps")) == ("O05CL", 8, 8, 4e-4, 5000)
                and Path(report.get("output_directory", "")).parent == OUTPUT_ROOT):
            return {"job_id": job_id, "queue": job.queue_name, "status": job.status,
                    "checked_at": datetime.now(timezone.utc).isoformat(),
                    "result": {key: report[key] for key in ("status", "steps", "training_ranks",
                               "checkpoint_readback", "output_directory", "data_scope", "optimization_recipe",
                               "micro_batch_size", "grad_accum_steps", "learning_rate", "warmup_steps")
                               if key in report}}
    raise RuntimeError("Full training requires the cluster PASS marker and checkpoint readback")


def prepare(directory, evidence, regression, *, debug_4gpu=False, queue=DEBUG_QUEUE, small_data=False,
            full_48gpu=False, acceptance_job=None, tensorboard_4gpu=False):
    if sum((debug_4gpu, full_48gpu, tensorboard_4gpu)) != 1:
        raise RuntimeError("Training is blocked without exactly one explicit debug or full mode")
    queues = TENSORBOARD_QUEUES if tensorboard_4gpu else DEBUG_QUEUES if debug_4gpu else FULL_QUEUES
    if queue not in queues:
        raise ValueError("Training requires an explicitly allowed queue for the selected mode")
    if small_data and not debug_4gpu:
        raise ValueError("Small data is only allowed in four-GPU debug mode")
    acceptance = verified_cluster_acceptance(acceptance_job) if full_48gpu else None
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    check = json.loads(evidence.read_text())
    image_digest = TENSORBOARD_IMAGE_DIGEST if tensorboard_4gpu else IMAGE_DIGEST
    if (check.get("status") != "PASS" or check.get("bucket_read_only") is not True
            or check.get("jfs_mounted") is not False or not check.get("checkpoint_readback")
            or not check.get("image", "").endswith("@" + image_digest)
            or check.get("container_exit_code") != 0):
        raise RuntimeError("Require the verified Docker training run with read-only bucket inputs and local outputs")
    if tensorboard_4gpu and (check.get("verification_kind") != "cpu_training_tensorboard_validation_checkpoint"
                            or check.get("tensorboard_event_readback") is not True
                            or check.get("validation_readback") is not True
                            or check.get("cuda_training_tested") is not False):
        raise RuntimeError("Require explicit updated-image CPU integration evidence; GPU startup is checked on cluster")
    if not regression.read_text().rstrip().endswith("OK"):
        raise RuntimeError("Require passing regression results")
    directory.mkdir(parents=True, mode=0o700)
    prefix = ("juice_999m_4x5090_debug_" + ("small_" if small_data else "") if debug_4gpu
              else "juice_999m_48x5090_40k_" + queues[queue].replace("-", "_") + "_")
    if tensorboard_4gpu:
        prefix = "juice_999m_4x5090_tb20k_" + queue.removeprefix("project-5090-robot-lab-").replace("-", "_") + "_"
    run_name = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUTPUT_ROOT / run_name
    spec = json.loads((ROOT / "deployment/5090/configs/submit_48gpu_40k.json").read_text())
    spec.update(queue_name=queue, num_workers=6 if full_48gpu else 1,
                gpu_per_worker=8 if full_48gpu else 4,
                wall_time=TENSORBOARD_WALL_TIMES[queue] if tensorboard_4gpu else 120 if debug_4gpu else 10080)
    source = directory / "source"
    source.mkdir(mode=0o700)
    for relative in [*spec["to_upload"], "tests"]:
        original, target = ROOT / relative, source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if original.is_dir():
            shutil.copytree(original, target, ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.local.json", ".output", ".docker", ".git", ".result",
                "cambrian7m_mmu_valprobe1024.linehash"))
        else:
            shutil.copy2(original, target)
    spec.update(job_name=run_name, workspace_folder=str(directory / "upload"),
                job_password=secrets.token_urlsafe(24), execute=False,
                python_executable="deployment/5090/cluster_train.py "
                                  + ("--tensorboard-4gpu" if tensorboard_4gpu else
                                     "--debug-4gpu" if debug_4gpu else "--full-48gpu") + f" --run-name {run_name}"
                                  + (" --small-data" if small_data else ""),
                to_upload=[str(source / relative) for relative in spec["to_upload"]])
    spec["env"].update(JUICE_CLUSTER_IO_CONFIRMED="1", JUICE_RUN_NAME=run_name)
    if tensorboard_4gpu:
        spec["env"]["TENSORBOARD_DIR"] = "/job_tboard"
        spec["env"].update(NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo")
        spec["python_launcher"] = "python3"
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / "submit.local.json"))
    protect_launcher(directory / "upload/ssh_launcher.py")
    write_json(directory / "sdk_submit.local.json", json.loads(plan.sdk_submit_config.to_str(format="json")))
    shutil.copy2(evidence, directory / "docker_verification.json")
    shutil.copy2(regression, directory / "regression.log")
    if acceptance is not None:
        write_json(directory / "cluster_acceptance.json", acceptance)
    manifest = {"run_name": run_name, "run_directory": str(run_dir), "submission_directory": str(directory),
                "queue": queue, "cluster": queues[queue], "image": spec["docker_image"],
                "image_digest": image_digest, "input_bucket": spec["input_bucket"], "output_bucket": spec["output_bucket"],
                "output_storage": "job_data", "checkpoint_writer_rank": 0, "shared_output_required": False,
                "debug_4gpu": debug_4gpu, "full_48gpu": full_48gpu, "acceptance_job_id": acceptance_job,
                "num_workers": spec["num_workers"], "gpus_per_worker": spec["gpu_per_worker"],
                "data_scope": "bounded" if small_data else "full",
                "vqa_samples_per_source": [64] * 5 if small_data else [0] * 5,
                "trajectory_max_episodes": 10 if small_data else None,
                "training_ranks": 4 if debug_4gpu else 48, "preparation_ranks": 4 if debug_4gpu else 32,
                "preparation_io_threads": 16, "num_steps": 100 if debug_4gpu else 40000,
                "log_every": 10 if debug_4gpu else 100, "checkpoint_every": 50 if debug_4gpu else 500,
                "global_batch_size": 256 if debug_4gpu else 3072,
                "learning_rate": 4e-4, "warmup_steps": 5000, "schedule": "linear_warmup_then_constant",
                "files_sha256": {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sorted(directory.rglob("*")) if path.is_file()}}
    if tensorboard_4gpu:
        manifest.update(tensorboard_4gpu=True, training_ranks=4, preparation_ranks=32, num_steps=20000,
                        checkpoint_every=5000, global_batch_size=256, micro_batch_size=8, grad_accum_steps=8,
                        save_keep=4, ckpt_milestones=[5000, 10000, 15000, 20000],
                        validation_every=5000, validation_vqa_samples=1000, validation_trajectory_episodes=100,
                        validation_seed=4242, seed=4242, tensorboard=True,
                        tensorboard_directory=f"/job_tboard/{run_name}",
                        wall_time_minutes=TENSORBOARD_WALL_TIMES[queue])
    write_json(directory / "run_manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "files_sha256"}), flush=True)


def submit(directory):
    manifest = json.loads((directory / "run_manifest.json").read_text())
    debug = (manifest.get("debug_4gpu") is True and manifest.get("full_48gpu", False) is False
             and manifest.get("training_ranks") == 4 and manifest.get("num_workers") == 1
             and manifest.get("gpus_per_worker") == 4 and manifest.get("queue") in DEBUG_QUEUES
             and manifest.get("cluster") == DEBUG_QUEUES.get(manifest.get("queue")))
    full = (manifest.get("full_48gpu") is True and manifest.get("debug_4gpu") is False
            and manifest.get("queue") in FULL_QUEUES
            and manifest.get("cluster") == FULL_QUEUES.get(manifest.get("queue"))
            and all(manifest.get(key) == value for key, value in {
                "training_ranks": 48, "num_workers": 6, "gpus_per_worker": 8, "num_steps": 40000,
                "preparation_ranks": 32, "preparation_io_threads": 16, "log_every": 100,
                "checkpoint_every": 500, "global_batch_size": 3072, "learning_rate": 4e-4, "warmup_steps": 5000,
                "data_scope": "full",
                "vqa_samples_per_source": [0] * 5, "trajectory_max_episodes": None,
                "output_bucket": None, "output_storage": "job_data"}.items()))
    tensorboard = (manifest.get("tensorboard_4gpu") is True
                   and manifest.get("debug_4gpu") is False and manifest.get("full_48gpu") is False
                   and manifest.get("queue") in TENSORBOARD_QUEUES
                   and manifest.get("cluster") == TENSORBOARD_QUEUES.get(manifest.get("queue"))
                   and all(manifest.get(key) == value for key, value in {
                       "training_ranks": 4, "num_workers": 1, "gpus_per_worker": 4, "num_steps": 20000,
                       "preparation_ranks": 32, "preparation_io_threads": 16, "log_every": 100,
                       "checkpoint_every": 5000, "global_batch_size": 256, "micro_batch_size": 8,
                       "grad_accum_steps": 8, "learning_rate": 4e-4, "warmup_steps": 5000,
                       "save_keep": 4, "ckpt_milestones": [5000, 10000, 15000, 20000],
                       "validation_every": 5000, "validation_vqa_samples": 1000,
                       "validation_trajectory_episodes": 100, "validation_seed": 4242, "seed": 4242,
                       "tensorboard": True, "data_scope": "full", "vqa_samples_per_source": [0] * 5,
                       "trajectory_max_episodes": None, "output_bucket": None, "output_storage": "job_data",
                       "image_digest": TENSORBOARD_IMAGE_DIGEST,
                       "wall_time_minutes": TENSORBOARD_WALL_TIMES.get(manifest.get("queue")),
                       "tensorboard_directory": f"/job_tboard/{manifest.get('run_name')}"}.items()))
    if manifest.get("tensorboard_4gpu") and not tensorboard:
        raise RuntimeError("Submission blocked: invalid TensorBoard 4-GPU 20k recipe")
    if not debug and not full and not tensorboard:
        raise RuntimeError("Submission blocked: require an allowed four-GPU debug or full 6x8 40k recipe")

    api = manager()
    if full:
        verified_cluster_acceptance(manifest.get("acceptance_job_id"), api=api)
    jobs = api.list_jobs(cluster=manifest["cluster"], queue=manifest["queue"], history=False, limit=200)
    prefix = ("juice_999m_4x5090_tb20k" if tensorboard else
              "juice_999m_4x5090_debug" if debug else "juice_999m_48x5090_40k")
    duplicate = [job.job_id for job in jobs if (job.job_name or "").startswith(prefix)]
    if duplicate:
        raise RuntimeError(f"Existing matching active jobs: {duplicate}")
    from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig
    if tensorboard:
        subprocess.run(["docker", "pull", manifest["image"]], check=True, stdout=subprocess.DEVNULL)
        image = json.loads(subprocess.check_output(["docker", "image", "inspect", manifest["image"]]))[0]
        if not any(digest.endswith("@" + TENSORBOARD_IMAGE_DIGEST) for digest in image["RepoDigests"]):
            raise RuntimeError("Image tag changed after Docker verification")
    else:
        image = json.loads(subprocess.check_output(["docker", "manifest", "inspect", "--verbose", manifest["image"]]))
        if image["Descriptor"]["digest"] != IMAGE_DIGEST:
            raise RuntimeError("Image tag changed after Docker verification")
    for relative, expected in manifest["files_sha256"].items():
        if hashlib.sha256((directory / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen submission artifact changed: {relative}")
    with (directory / "submit_started.json").open("x") as stream:
        json.dump({"time": datetime.now(timezone.utc).isoformat(), "run_name": manifest["run_name"]}, stream)
    sdk = AIDISDKSubmitConfig.from_str((directory / "sdk_submit.local.json").read_text(), format="json")
    job = sdk.command_impl()
    accepted = {key: value for key, value in manifest.items() if key != "files_sha256"}
    accepted.update(job_id=job.job_id, job_name=job.job_name, accepted_at=datetime.now(timezone.utc).isoformat())
    write_json(directory / "accepted_job.json", accepted)
    print(json.dumps(accepted), flush=True)


def status(directory):
    accepted = json.loads((directory / "accepted_job.json").read_text())
    job = manager().get_job(accepted["job_id"])
    summary = {"checked_at": datetime.now(timezone.utc).isoformat(), "job_id": job.job_id,
               "status": job.status, "start_time": job.start_time, "finish_time": job.finish_time,
               "resource": job.resource_summary, "queue": job.queue_name, "run_directory": accepted["run_directory"]}
    write_json(directory / "monitor_summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "submit", "status"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--regression", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--debug-4gpu", action="store_true")
    mode.add_argument("--full-48gpu", action="store_true")
    mode.add_argument("--tensorboard-4gpu", action="store_true")
    parser.add_argument("--small-data", action="store_true")
    parser.add_argument("--acceptance-job")
    parser.add_argument("--queue", choices=tuple(DEBUG_QUEUES | FULL_QUEUES), default=DEBUG_QUEUE)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.evidence is None or args.regression is None:
            parser.error("prepare requires --evidence and --regression")
        prepare(args.directory.resolve(), args.evidence, args.regression,
                debug_4gpu=args.debug_4gpu, queue=args.queue, small_data=args.small_data,
                full_48gpu=args.full_48gpu, acceptance_job=args.acceptance_job,
                tensorboard_4gpu=args.tensorboard_4gpu)
    else:
        globals()[args.stage](args.directory.resolve())
