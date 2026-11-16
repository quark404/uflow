"""Submit or run V0 full-data smoke tests and configurable full training."""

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
BF16_QUEUE = "project-5090-horizon-labs-aidc"
CONFIG = "deployment/5090/configs/v0_local_4gpu_smoke.yaml"
STEPS = 500
ABLATIONS = {
    "baseline": {},
    "w8": {"num_workers": 8},
    "p8": {"prefetch": 8},
    "w8p8": {"num_workers": 8, "prefetch": 8},
    "pin": {"mixed_pin_memory": True, "mixed_non_blocking": True},
    "copy": {"mixed_pin_memory": True, "mixed_non_blocking": True, "mixed_copy_stream": True},
    "ema": {"ema_cache_parameters": True},
    "tasks": {"mixed_prepare_tasks": True},
    "batched": {"trajectory_image_read_mode": "batched"},
    "vision": {"mixed_merge_vision": True},
    "diagnostic": {"profile_steps": 200, "data_profile_every": 8,
                   "profile_image_io": True, "profile_tail": True},
}
OPTIMIZED = {
    "mixed_defer_metrics": False,
    "trajectory_image_read_mode": "batched",
    "micro_batch_size": 8,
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
    from juice.dataloader.vqa.catalog import load_catalog
    from juice.dataloader.common.shard_catalog import collection_members
    from juice.dataloader.common.trajectory_cache_io import read_index_connection
    from juice.dataloader.trajectory.loader import load_training_sources

    catalog = load_catalog(cfg.dataset_info_path)
    if cfg.image_text_dedup_index:
        from juice.dataloader.vqa.deduplication import DedupIndex

        with DedupIndex(bucket_input(cfg.image_text_dedup_index),
                        {name: catalog[name] for name in cfg.train_datasets}):
            pass
    shard_count = 0
    for name in cfg.train_datasets:
        spec = catalog[name]
        bucket_input(spec["root"])
        if spec["adapter"] not in ("lmdb_vqa", "lmdb_caption"):
            raise ValueError("All injected training datasets must use LMDB")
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


def training_config(run_name, *, validation_2gpu=False, full_nodes=None, ablation=None,
                    optimized=False, bf16_compress=None, global_batch_size=None, num_steps=None,
                    tensorboard_2gpu=False):
    from juice.training.config import TrainConfig

    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("invalid run name")
    if tensorboard_2gpu:
        if (validation_2gpu or full_nodes is not None or ablation is not None or optimized
                or bf16_compress is not None or global_batch_size is not None or num_steps is not None):
            raise ValueError("TensorBoard smoke uses its own two-GPU recipe")
        overrides = dict(
            run_name=run_name, output_dir="/job_data/juice_train", tensorboard_dir="/job_tboard",
            micro_batch_size=8, grad_accum_steps=2, batch_size=32,
            ddp_bf16_compress=True, num_steps=500, validation_every=250, ckpt_every=250,
            save_checkpoints=True, save_keep=8, ckpt_milestones=[250, 500])
        cfg = TrainConfig.from_yaml(CONFIG, **overrides)
        cfg.validate_batch_size(2)
        return cfg, 2, overrides
    if full_nodes is not None and (full_nodes not in FULL_QUEUES or validation_2gpu):
        raise ValueError("full training requires either 1x8 or 4x8, without the smoke mode")
    if ablation is not None and (
            ablation not in ABLATIONS or validation_2gpu or full_nodes is not None):
        raise ValueError("ablations require a registered four-GPU 500-step debug recipe")
    if optimized and (validation_2gpu or ablation is not None):
        raise ValueError("optimized recipe cannot be combined with an ablation or two-GPU validation")
    if bf16_compress is not None and (validation_2gpu or full_nodes is not None or ablation is not None or optimized):
        raise ValueError("BF16 comparison requires its own four-GPU recipe")
    if global_batch_size is not None or num_steps is not None:
        if (full_nodes is None
                or any(type(value) is not int or value <= 0
                       for value in (global_batch_size, num_steps) if value is not None)):
            raise ValueError("batch/step overrides require full training and positive integers")
    world = 2 if validation_2gpu else 4
    overrides = dict(run_name=run_name, output_dir="/job_data/juice_train",
                     tensorboard_dir="/job_tboard", num_steps=STEPS,
                     validation_every=250, ckpt_every=250, save_checkpoints=True,
                     save_keep=8, ckpt_milestones=[250, 500])
    if validation_2gpu:
        overrides.update(num_steps=200, validation_every=10, ckpt_every=100,
                         ckpt_milestones=[100, 200])
    if full_nodes is not None:
        world = full_nodes * 8
        steps = 40000 if num_steps is None else num_steps
        milestones = list(range(5000, steps + 1, 5000))
        overrides.update(num_steps=steps, validation_every=1000, ckpt_every=5000,
                         save_keep=max(8, len(milestones)), ckpt_milestones=milestones)
    changes = dict(OPTIMIZED) if optimized else ABLATIONS[ablation] if ablation is not None else {}
    if bf16_compress is not None:
        changes.update(micro_batch_size=8, grad_accum_steps=8, ddp_bf16_compress=bf16_compress)
    if optimized and full_nodes is not None:
        changes["grad_accum_steps"] = 8
    micro = changes.get("micro_batch_size", 8)
    if global_batch_size is not None:
        accumulation, remainder = divmod(global_batch_size, world * micro)
        if remainder:
            raise ValueError("global_batch_size must be divisible by GPUs x micro_batch_size")
        changes["grad_accum_steps"] = accumulation
    overrides.update(changes)
    overrides["batch_size"] = world * micro * changes.get("grad_accum_steps", 8)
    cfg = TrainConfig.from_yaml(CONFIG, **overrides)
    cfg.validate_batch_size(world)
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
        optimized=False, node_rank=0, master_addr=None, master_port=1227,
        bf16_comparison=False, bf16_compress=None, global_batch_size=None, num_steps=None,
        tensorboard_2gpu=False):
    os.umask(0o022)
    from cluster_train import storage_preflight, tensorboard_preflight

    cfg, world, overrides = training_config(
        run_name, validation_2gpu=validation_2gpu, full_nodes=full_nodes, ablation=ablation,
        optimized=optimized, bf16_compress=False if bf16_comparison else bf16_compress,
        global_batch_size=global_batch_size, num_steps=num_steps, tensorboard_2gpu=tensorboard_2gpu)
    if bf16_comparison:
        for label, enabled in (("fp32", False), ("bf16", True)):
            phase_name = f"{run_name}_{label}"
            print(json.dumps({"event": "bf16_comparison_stage", "run_name": phase_name,
                              "ddp_bf16_compress": enabled}), flush=True)
            run(phase_name, bf16_compress=enabled)
        print(json.dumps({"event": "bf16_comparison_finished", "run_name": run_name}), flush=True)
        return
    command = training_command(overrides, world, full_nodes=full_nodes, node_rank=node_rank,
                               master_addr=master_addr, master_port=master_port)
    storage_preflight(cfg)
    if node_rank == 0:
        tensorboard_preflight(cfg)
    required_gib = max(200, 25 * len(cfg.ckpt_milestones))
    if full_nodes is not None and shutil.disk_usage(cfg.output_dir).free < required_gib * 2**30:
        raise RuntimeError(f"Retaining full checkpoints requires at least {required_gib} GiB free in job_data")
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
           optimized=False, full_queue=None, bf16_comparison=False,
           global_batch_size=None, num_steps=None, tensorboard_2gpu=False, tensorboard_queue=None):
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
    from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig

    if directory.exists():
        raise FileExistsError("use a new submission directory")
    if apsw_wheel.name != APSW_WHEEL or not apsw_wheel.is_file():
        raise ValueError(f"provide the previously verified offline wheel: {APSW_WHEEL}")
    if hashlib.sha256(apsw_wheel.read_bytes()).hexdigest() != APSW_SHA256:
        raise ValueError("APSW wheel differs from the verified cluster dependency")
    cfg, world, overrides = training_config(
        "submission-check", validation_2gpu=validation_2gpu, full_nodes=full_nodes,
        ablation=ablation, optimized=optimized, bf16_compress=False if bf16_comparison else None,
        global_batch_size=global_batch_size, num_steps=num_steps, tensorboard_2gpu=tensorboard_2gpu)
    queue, cluster = FULL_QUEUES[full_nodes] if full_nodes is not None else (QUEUE, CLUSTER)
    if full_queue is not None:
        if full_queue not in FULL_QUEUE_TARGETS or FULL_QUEUE_TARGETS[full_queue][0] != full_nodes:
            raise ValueError("full queue must match the requested full training node count")
        queue, cluster = full_queue, FULL_QUEUE_TARGETS[full_queue][1]
    if bf16_comparison or tensorboard_2gpu:
        queue, cluster = BF16_QUEUE, "hcloud"
    if tensorboard_queue is not None:
        if not tensorboard_2gpu or tensorboard_queue not in (BF16_QUEUE, QUEUE):
            raise ValueError("tensorboard queue requires the two-GPU TensorBoard test and a supported queue")
        queue = tensorboard_queue
        cluster = CLUSTER if queue == QUEUE else "hcloud"
    image = "docker.hobot.cc/imagesys/juice:m-n_1.1"
    image_info = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))[0]
    if not any(digest.endswith("@" + TENSORBOARD_IMAGE_DIGEST) for digest in image_info["RepoDigests"]):
        raise RuntimeError("local image does not match the verified cluster image digest")
    prefix = "juice_v0_2gpu_validation_" if validation_2gpu else "juice_v0_4gpu_validation_"
    if full_nodes is not None:
        budget = f"{cfg.num_steps // 1000}k" if cfg.num_steps % 1000 == 0 else str(cfg.num_steps)
        prefix = f"juice_v0_{full_nodes}x8_{budget}_"
        if global_batch_size is not None:
            prefix += f"batch{cfg.batch_size}_"
    if ablation is not None:
        prefix = f"juice_v0_ablation_{ablation}_"
    if optimized:
        prefix = prefix.replace("juice_v0_", "juice_v0_optimized_", 1)
    if bf16_comparison:
        prefix = "juice_language_ddp_bf16_comparison_"
    if tensorboard_2gpu:
        prefix = "juice_tensorboard_2gpu_500_"
    run_name = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg.run_name = overrides["run_name"] = run_name
    active = manager().list_jobs(cluster=cluster, queue=queue, history=False, limit=200)
    if any((job.job_name or "").startswith(prefix) for job in active):
        raise RuntimeError("an active V0 job of this test type already exists")
    directory.mkdir(parents=True, mode=0o700)
    source = directory / "source"
    spec = json.loads((ROOT / "deployment/5090/submit_48gpu_40k.json").read_text())
    paths = list(spec["to_upload"])
    if bf16_comparison or tensorboard_2gpu:
        paths.remove("evaluation")
    for relative in paths:
        original, target = ROOT / relative, source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if original.is_dir():
            shutil.copytree(original, target, ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.local.json", ".output", ".result", ".git",
                "cambrian7m_mmu_valprobe1024.linehash"))
        else:
            shutil.copy2(original, target)
    runtime = source / "deployment/5090/runtime"
    runtime.mkdir()
    shutil.copy2(apsw_wheel, runtime / APSW_WHEEL)
    spec["cmd"].extend([
        f'/opt/juice-5090/bin/python -m pip install --no-index --no-deps --target "$HOME/runtime" '
        f'deployment/5090/runtime/{APSW_WHEEL}',
        'export PYTHONPATH="$HOME/runtime:$PYTHONPATH"',
    ])
    executable = (f"deployment/5090/v0_cluster_smoke.py run --run-name {run_name}"
                  + (" --validation-2gpu" if validation_2gpu else ""))
    if ablation is not None:
        executable += f" --ablation {ablation}"
    if optimized:
        executable += " --optimized"
    if bf16_comparison:
        executable += " --bf16-comparison"
    if tensorboard_2gpu:
        executable += " --tensorboard-2gpu"
    if full_nodes is not None:
        executable += f" --full-nodes {full_nodes}"
        if global_batch_size is not None:
            executable += f" --global-batch-size {global_batch_size}"
        if num_steps is not None:
            executable += f" --num-steps {num_steps}"
        if full_nodes > 1:
            spec["cmd"].extend(["unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE",
                                "export MACHINE_RANK MAIN_PROCESS_IP"])
            executable += ' --node-rank "$MACHINE_RANK" --master-addr "$MAIN_PROCESS_IP"'
    spec.update(job_name=run_name, workspace_folder=str(directory / "upload"),
                queue_name=queue, num_workers=full_nodes or 1,
                gpu_per_worker=8 if full_nodes is not None else 2 if validation_2gpu or tensorboard_2gpu else 4,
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
    if bf16_comparison:
        write_json(directory / "comparison_configs.json", {
            label: training_config(f"{run_name}_{label}", bf16_compress=enabled)[0].to_dict()
            for label, enabled in (("fp32", False), ("bf16", True))
        })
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
               "ddp_bf16_compress": cfg.ddp_bf16_compress,
               "trajectory_checkpoint_every": cfg.trajectory_checkpoint_every,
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
    if bf16_comparison:
        receipt.update(total_training_steps=STEPS * 2, comparison_order=["fp32", "bf16"],
                       comparison_runs={label: {
                           "run_directory": f"/job_data/juice_train/{run_name}_{label}",
                           "tensorboard_directory": f"/job_tboard/{run_name}_{label}",
                           "ddp_bf16_compress": enabled,
                       } for label, enabled in (("fp32", False), ("bf16", True))})
    write_json(directory / "accepted_job.json", receipt)
    for archive in (directory / "upload").glob("robo_orchard_to_upload.tar"):
        archive.unlink()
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
    mode.add_argument("--tensorboard-2gpu", action="store_true",
                      help="two GPUs, micro8/accum2, batch32, 500 steps, validation/save250")
    mode.add_argument("--full-nodes", type=int, choices=tuple(FULL_QUEUES))
    mode.add_argument("--ablation", choices=tuple(ABLATIONS))
    mode.add_argument("--bf16-comparison", action="store_true",
                      help="run FP32 then BF16 gradient communication, 500 steps each on four AIDC GPUs")
    parser.add_argument("--optimized", action="store_true",
                        help="use micro8 and batched reads only; accum4 smoke / accum8 full training")
    parser.add_argument("--full-queue", choices=tuple(FULL_QUEUE_TARGETS),
                        help="select a full-training queue matching --full-nodes")
    parser.add_argument("--tensorboard-queue", choices=(BF16_QUEUE, QUEUE),
                        help="TensorBoard test submission queue; default AIDC")
    parser.add_argument("--global-batch-size", type=int,
                        help="full training: derive accumulation from global batch / (GPUs x micro)")
    parser.add_argument("--num-steps", type=int, help="full training: optimizer-step budget, default 40000")
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr")
    parser.add_argument("--apsw-wheel", type=Path)
    args = parser.parse_args()
    if args.action == "run" and args.full_queue is not None:
        parser.error("--full-queue is only for submission")
    if args.tensorboard_queue is not None and (args.action != "submit" or not args.tensorboard_2gpu):
        parser.error("--tensorboard-queue requires submit --tensorboard-2gpu")
    if args.action == "run":
        run(args.run_name, validation_2gpu=args.validation_2gpu, full_nodes=args.full_nodes,
            ablation=args.ablation, optimized=args.optimized,
            node_rank=args.node_rank, master_addr=args.master_addr, bf16_comparison=args.bf16_comparison,
            global_batch_size=args.global_batch_size, num_steps=args.num_steps,
            tensorboard_2gpu=args.tensorboard_2gpu)
    elif args.directory and args.apsw_wheel:
        submit(args.directory.resolve(), apsw_wheel=args.apsw_wheel,
               validation_2gpu=args.validation_2gpu, full_nodes=args.full_nodes,
               ablation=args.ablation, optimized=args.optimized, full_queue=args.full_queue,
               bf16_comparison=args.bf16_comparison,
               global_batch_size=args.global_batch_size, num_steps=args.num_steps,
               tensorboard_2gpu=args.tensorboard_2gpu, tensorboard_queue=args.tensorboard_queue)
    else:
        parser.error("submit requires --directory and --apsw-wheel")
