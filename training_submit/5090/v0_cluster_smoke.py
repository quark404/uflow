"""Submit or run the V0 full-data smoke test or 40k-step training."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

from submit_job import ROOT, TENSORBOARD_IMAGE_DIGEST, manager, protect_launcher, write_json


QUEUE = "project-5090-robot-lab-debug-bcloud-bj"
CLUSTER = "bcloud-bj-zone1"
CONFIG = "training_submit/5090/configs/v0_local_4gpu_smoke.yaml"
STEPS = 500
ABLATIONS = {
    "baseline": {},
    "w8": {"num_workers": 8},
    "p8": {"prefetch": 8},
    "w8p8": {"num_workers": 8, "prefetch": 8},
    "pin": {"mixed_pin_memory": True, "mixed_non_blocking": True},
    "copy": {"mixed_pin_memory": True, "mixed_non_blocking": True, "mixed_copy_stream": True},
    "ema": {"ema_cache_parameters": True},
    "metrics": {"mixed_defer_metrics": True},
    "tasks": {"mixed_prepare_tasks": True},
    "batched": {"trajectory_image_read_mode": "batched"},
    "vision": {"mixed_merge_vision": True},
    "combined": {"mixed_defer_metrics": True, "trajectory_image_read_mode": "batched"},
    "diagnostic": {"profile_steps": 200, "data_profile_every": 8,
                   "profile_image_io": True, "profile_tail": True},
}
OPTIMIZED = {
    **ABLATIONS["combined"],
    "micro_batch_size": 4,
    "grad_accum_steps": 4,
}
FULL_QUEUES = {
    4: ("project-5090-robot-lab-bcloud-bj", "bcloud-bj-zone1"),
    1: ("project-5090-robot-lab-acloud-langfang", "acloud-langfang"),
}
FULL_QUEUE_TARGETS = {
    queue: (nodes, cluster) for nodes, (queue, cluster) in FULL_QUEUES.items()
} | {"project-5090-horizon-labs-aidc": (1, "hcloud")}
APSW_WHEEL = "apsw-3.46.1.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
APSW_SHA256 = "110dae383750f75fc57d63ea14a759e4309886e1dd5243993db7eaa8f9d06d90"


def bucket_input(value, *, resolve=True):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"input must be an absolute bucket path: {path}")
    path = path.resolve(strict=True) if resolve else Path(os.path.normpath(path))
    if not any(path.is_relative_to(f"/horizon-bucket/{bucket}") for bucket in ("robot_lab", "robot_lab2")):
        raise ValueError(f"input must stay on an input bucket: {path}")
    return path


def verify_bucket_inputs(cfg):
    from juice.data.catalog import load_catalog
    from juice.data.shard_catalog import collection_members
    from juice.data.trajectory_cache_io import read_index_connection
    from juice.train.trajectory_data import load_training_sources

    catalog = load_catalog(cfg.dataset_info_path)
    shard_count = 0
    for name in cfg.train_datasets:
        spec = catalog[name]
        bucket_input(spec["root"])
        for directory, _, _, _, _ in collection_members(spec):
            bucket_input(directory, resolve=False)
            shard_count += 1
    pack_count = 0
    for source in load_training_sources(cfg.trajectory_config):
        catalog_path = bucket_input(source["catalog"])
        roots = {split: bucket_input(root) for split, root in source["splits"].items()}
        bucket_input(source["annotations"]["root"])
        with read_index_connection(catalog_path) as connection:
            for path, in connection.execute("SELECT path FROM packs WHERE split='train'"):
                if not bucket_input(path, resolve=False).is_relative_to(roots["train"]):
                    raise ValueError(f"catalog pack escapes the train split: {path}")
                pack_count += 1
    bucket_input(cfg.trajectory_task_cache_dir)
    for name in ("JUICE_T5_DIR", "JUICE_SIGLIP2_DIR"):
        bucket_input(os.environ[name])
    if cfg.init_from:
        bucket_input(cfg.init_from)
    print(json.dumps({"event": "v0_bucket_inputs", "status": "PASS",
                      "image_text_sources": cfg.train_datasets, "physical_shards": shard_count,
                      "trajectory_train_packs": pack_count}), flush=True)


def training_config(run_name, *, validation_2gpu=False, full_nodes=None, ablation=None, optimized=False):
    from juice.train.config import TrainConfig

    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("invalid run name")
    if full_nodes is not None and (full_nodes not in FULL_QUEUES or validation_2gpu):
        raise ValueError("full training requires either 1x8 or 4x8, without the smoke mode")
    if ablation is not None and (
            ablation not in ABLATIONS or validation_2gpu or full_nodes is not None):
        raise ValueError("ablations require a registered four-GPU 500-step debug recipe")
    if optimized and (validation_2gpu or ablation is not None):
        raise ValueError("optimized recipe cannot be combined with an ablation or two-GPU validation")
    world = 2 if validation_2gpu else 4
    overrides = dict(run_name=run_name, output_dir="/job_data/juice_train",
                     tensorboard_dir="/job_tboard", num_steps=STEPS,
                     validation_every=250, ckpt_every=250, save_checkpoints=True,
                     save_keep=8, ckpt_milestones=[250, 500])
    if validation_2gpu:
        overrides.update(batch_size=32, num_steps=200, validation_every=10, ckpt_every=100,
                         save_checkpoints=True, save_keep=8, ckpt_milestones=[100, 200])
    if full_nodes is not None:
        world = full_nodes * 8
        overrides.update(num_steps=40000,
                         validation_every=5000, ckpt_every=5000, save_keep=8,
                         ckpt_milestones=list(range(5000, 40001, 5000)))
    changes = dict(OPTIMIZED) if optimized else ABLATIONS[ablation] if ablation is not None else {}
    if optimized and full_nodes is not None:
        changes["grad_accum_steps"] = 8
    overrides.update(changes)
    if full_nodes is not None:
        overrides["batch_size"] = world * changes.get("micro_batch_size", 2) * changes.get("grad_accum_steps", 8)
    cfg = TrainConfig.from_yaml(CONFIG, **overrides)
    cfg.validate_batch_size(world)
    expected_steps = 40000 if full_nodes is not None else 200 if validation_2gpu else STEPS
    if (cfg.micro_batch_size, cfg.grad_accum_steps, cfg.num_steps, cfg.data_preparation_ranks,
            cfg.data_preparation_threads, cfg.num_workers, cfg.prefetch) != (
            changes.get("micro_batch_size", 2), changes.get("grad_accum_steps", 8),
            expected_steps, 32, 16, changes.get("num_workers", 4), changes.get("prefetch", 4)):
        raise ValueError("unexpected V0 training configuration")
    if (not cfg.mixed_streaming_image_text or not cfg.validation_every or not cfg.save_checkpoints
            or cfg.ckpt_milestones != overrides["ckpt_milestones"]):
        raise ValueError("unexpected V0 validation/checkpoint settings")
    return cfg, world, overrides


def training_command(overrides, world, *, full_nodes=None, node_rank=0, master_addr=None, master_port=1227):
    nodes = full_nodes or 1
    if not 0 <= node_rank < nodes or not 1 <= master_port <= 65535:
        raise ValueError("invalid distributed node rank or port")
    command = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={nodes}",
               f"--nproc_per_node={32 // nodes}", "--max-restarts=0"]
    if nodes == 1:
        command.append("--standalone")
    else:
        if not master_addr or master_addr in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("multi-node training requires a reachable master address")
        command.extend([f"--node-rank={node_rank}", f"--master-addr={master_addr}",
                        f"--master-port={master_port}"])
    return command + ["-m", "scripts.train.train", "--config", CONFIG,
                      "--training-world-size", str(world), "--set",
                      *(f"{key}={json.dumps(value)}" for key, value in overrides.items())]


def run(run_name, *, validation_2gpu=False, full_nodes=None, ablation=None,
        optimized=False, node_rank=0, master_addr=None, master_port=1227):
    from cluster_train import storage_preflight

    cfg, world, overrides = training_config(
        run_name, validation_2gpu=validation_2gpu, full_nodes=full_nodes, ablation=ablation,
        optimized=optimized)
    command = training_command(overrides, world, full_nodes=full_nodes, node_rank=node_rank,
                               master_addr=master_addr, master_port=master_port)
    storage_preflight(cfg)
    if full_nodes is not None and shutil.disk_usage(cfg.output_dir).free < 200 * 2**30:
        raise RuntimeError("Retaining all eight full checkpoints requires at least 200 GiB free in job_data")
    verify_bucket_inputs(cfg)
    run_dir = Path(cfg.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    monitor_name = f"gpu_node{node_rank}.csv" if full_nodes and full_nodes > 1 else "gpu.csv"
    with (run_dir / monitor_name).open("x") as gpu_stream:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw",
             "--format=csv", "-lms", "1000"], stdout=gpu_stream)
        try:
            subprocess.run(command, check=True)
        finally:
            monitor.terminate()
            monitor.wait()


def submit(directory, *, apsw_wheel, validation_2gpu=False, full_nodes=None, ablation=None,
           optimized=False, full_queue=None):
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
    from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig

    if directory.exists():
        raise FileExistsError("use a new submission directory")
    if apsw_wheel.name != APSW_WHEEL or not apsw_wheel.is_file():
        raise ValueError(f"provide the previously verified offline wheel: {APSW_WHEEL}")
    if hashlib.sha256(apsw_wheel.read_bytes()).hexdigest() != APSW_SHA256:
        raise ValueError("APSW wheel differs from the verified cluster dependency")
    training_config("submission-check", validation_2gpu=validation_2gpu, full_nodes=full_nodes,
                    ablation=ablation, optimized=optimized)
    queue, cluster = FULL_QUEUES[full_nodes] if full_nodes is not None else (QUEUE, CLUSTER)
    if full_queue is not None:
        if full_queue not in FULL_QUEUE_TARGETS or FULL_QUEUE_TARGETS[full_queue][0] != full_nodes:
            raise ValueError("full queue must match the requested full training node count")
        queue, cluster = full_queue, FULL_QUEUE_TARGETS[full_queue][1]
    image = "docker.hobot.cc/imagesys/juice:m-n_1.1"
    image_info = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))[0]
    if not any(digest.endswith("@" + TENSORBOARD_IMAGE_DIGEST) for digest in image_info["RepoDigests"]):
        raise RuntimeError("local image does not match the verified cluster image digest")
    prefix = "juice_v0_2gpu_validation_" if validation_2gpu else "juice_v0_4gpu_validation_"
    if full_nodes is not None:
        prefix = f"juice_v0_{full_nodes}x8_40k_"
    if ablation is not None:
        prefix = f"juice_v0_ablation_{ablation}_"
    if optimized:
        prefix = prefix.replace("juice_v0_", "juice_v0_optimized_", 1)
    run_name = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg, world, overrides = training_config(
        run_name, validation_2gpu=validation_2gpu, full_nodes=full_nodes, ablation=ablation,
        optimized=optimized)
    active = manager().list_jobs(cluster=cluster, queue=queue, history=False, limit=200)
    if any((job.job_name or "").startswith(prefix) for job in active):
        raise RuntimeError("an active V0 job of this test type already exists")
    directory.mkdir(parents=True, mode=0o700)
    source = directory / "source"
    spec = json.loads((ROOT / "training_submit/5090/submit_48gpu_40k.json").read_text())
    paths = spec["to_upload"]
    for relative in paths:
        original, target = ROOT / relative, source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if original.is_dir():
            shutil.copytree(original, target, ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.local.json", ".output", ".git",
                "cambrian7m_mmu_valprobe1024.linehash"))
        else:
            shutil.copy2(original, target)
    runtime = source / "training_submit/5090/runtime"
    runtime.mkdir()
    shutil.copy2(apsw_wheel, runtime / APSW_WHEEL)
    spec["cmd"].extend([
        f'/opt/juice-5090/bin/python -m pip install --no-index --no-deps --target "$HOME/runtime" '
        f'training_submit/5090/runtime/{APSW_WHEEL}',
        'export PYTHONPATH="$HOME/runtime:$PYTHONPATH"',
    ])
    executable = (f"training_submit/5090/v0_cluster_smoke.py run --run-name {run_name}"
                  + (" --validation-2gpu" if validation_2gpu else ""))
    if ablation is not None:
        executable += f" --ablation {ablation}"
    if optimized:
        executable += " --optimized"
    if full_nodes is not None:
        executable += f" --full-nodes {full_nodes}"
        if full_nodes > 1:
            spec["cmd"].extend(["unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE",
                                "export MACHINE_RANK MAIN_PROCESS_IP"])
            executable += ' --node-rank "$MACHINE_RANK" --master-addr "$MAIN_PROCESS_IP"'
    spec.update(job_name=run_name, workspace_folder=str(directory / "upload"),
                queue_name=queue, num_workers=full_nodes or 1,
                gpu_per_worker=8 if full_nodes is not None else 2 if validation_2gpu else 4,
                wall_time=10080 if full_nodes is not None else 240,
                max_retries=0, execute=False, job_password=secrets.token_urlsafe(24),
                python_launcher="python3", python_executable=executable,
                to_upload=[str(source / relative) for relative in paths])
    spec["env"].update(JUICE_CLUSTER_IO_CONFIRMED="1", JUICE_RUN_NAME=run_name,
                       OPENBLAS_NUM_THREADS="1", USER="juice", LOGNAME="juice",
                       TENSORBOARD_DIR="/job_tboard")
    if full_nodes is None or full_nodes == 1:
        spec["env"].update(NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo")
    write_json(directory / "training_config.json", cfg.to_dict())
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / "submit.local.json"))
    protect_launcher(directory / "upload/ssh_launcher.py")
    write_json(directory / "sdk_submit.local.json", json.loads(plan.sdk_submit_config.to_str(format="json")))
    with (directory / "submit_started.json").open("x") as stream:
        json.dump({"run_name": run_name}, stream)
    sdk = AIDISDKSubmitConfig.from_str((directory / "sdk_submit.local.json").read_text(), format="json")
    job = sdk.command_impl()
    receipt = {"job_id": job.job_id, "job_name": job.job_name, "queue": queue, "cluster": cluster,
               "run_directory": f"/job_data/juice_train/{run_name}",
               "steps": cfg.num_steps, "gpu": world, "nodes": full_nodes or 1,
               "micro_batch_size": cfg.micro_batch_size, "grad_accum_steps": cfg.grad_accum_steps,
               "global_batch_size": cfg.batch_size,
               "validation_every": cfg.validation_every, "save_checkpoints": cfg.save_checkpoints,
               "checkpoint_every": cfg.ckpt_every, "save_keep": cfg.save_keep,
               "checkpoint_milestones": cfg.ckpt_milestones,
               "ablation": ablation, "ablation_overrides": ABLATIONS[ablation] if ablation is not None else {},
               "optimized": optimized,
               "recipe_overrides": {key: getattr(cfg, key) for key in OPTIMIZED} if optimized else {},
               "num_workers": cfg.num_workers, "prefetch": cfg.prefetch,
               "apsw_wheel": APSW_WHEEL,
               "apsw_wheel_sha256": hashlib.sha256(apsw_wheel.read_bytes()).hexdigest(),
               "source": str(source), "tensorboard_directory": f"/job_tboard/{run_name}"}
    write_json(directory / "accepted_job.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "submit"))
    parser.add_argument("--run-name")
    parser.add_argument("--directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation-2gpu", action="store_true")
    mode.add_argument("--full-nodes", type=int, choices=tuple(FULL_QUEUES))
    mode.add_argument("--ablation", choices=tuple(ABLATIONS))
    parser.add_argument("--optimized", action="store_true",
                        help="use micro4, deferred metrics and batched reads; accum4 smoke / accum8 full training")
    parser.add_argument("--full-queue", choices=tuple(FULL_QUEUE_TARGETS),
                        help="select a full-training queue matching --full-nodes")
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr")
    parser.add_argument("--apsw-wheel", type=Path)
    args = parser.parse_args()
    if args.action == "run" and args.full_queue is not None:
        parser.error("--full-queue is only for submission")
    if args.action == "run":
        run(args.run_name, validation_2gpu=args.validation_2gpu, full_nodes=args.full_nodes,
            ablation=args.ablation, optimized=args.optimized,
            node_rank=args.node_rank, master_addr=args.master_addr)
    elif args.directory and args.apsw_wheel:
        submit(args.directory.resolve(), apsw_wheel=args.apsw_wheel,
               validation_2gpu=args.validation_2gpu, full_nodes=args.full_nodes,
               ablation=args.ablation, optimized=args.optimized, full_queue=args.full_queue)
    else:
        parser.error("submit requires --directory and --apsw-wheel")
