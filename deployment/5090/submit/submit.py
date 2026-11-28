"""Submit or run V0 full-data smoke tests and configurable full training."""

import argparse
from datetime import datetime, timezone
import importlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import sys

from scripts.launch.aidi_common import prepare_aidi_submit_env
from scripts.launch.cluster_profiles import IMAGES, QUEUES, cluster_profile, gpu5090_targets

_sdk = importlib.import_module("deployment.5090.submit.sdk")
ROOT = _sdk.ROOT
TENSORBOARD_IMAGE_DIGEST = _sdk.TENSORBOARD_IMAGE_DIGEST
manager = _sdk.manager
protect_launcher = _sdk.protect_launcher
write_json = _sdk.write_json


QUEUE = QUEUES["debug5090"]["queue"]
CLUSTER = QUEUES["debug5090"]["cluster"]
BF16_QUEUE = QUEUES["aidc5090"]["queue"]
CONFIG = "deployment/5090/configs/v0_local_4gpu_smoke.yaml"
STEPS = 500
ABLATIONS = {
    "baseline": {},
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
    profile["nodes"]: (profile["queue"], profile["cluster"])
    for name in ("bj5090-4x8", "lf5090-1x8") if (profile := cluster_profile(name))
}
FULL_QUEUE_TARGETS = gpu5090_targets()
APSW_WHEEL = "apsw-3.46.1.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
LANGFANG_IMAGE_DIGEST = IMAGES["lf5090_digest"]


def full_queue_target(full_nodes, full_queue):
    if full_queue is None:
        return FULL_QUEUES[full_nodes] if full_nodes is not None else (QUEUE, CLUSTER)
    supported_nodes, cluster = FULL_QUEUE_TARGETS.get(full_queue, ((), None))
    if full_nodes not in supported_nodes:
        raise ValueError("full queue must match the requested full training node count")
    return full_queue, cluster


def snapshot_config_path(value):
    path = Path(value).resolve(strict=True)
    relative = path.relative_to(ROOT)
    relative.relative_to("deployment/5090")
    return str(relative)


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
    from juice.dataloader.common.trajectory_cache_io import read_index_connection, row_values
    from juice.dataloader.trajectory.common.publication import LOGICAL_EPISODE_SPLIT
    from juice.dataloader.trajectory.loader import load_training_sources

    catalog = load_catalog(cfg.dataset_info_path)
    shard_count = 0
    selected_members = {}
    for name in cfg.train_datasets:
        spec = catalog[name]
        bucket_input(spec["root"])
        if spec["adapter"] not in ("lmdb_vqa", "lmdb_caption"):
            raise ValueError("All injected training datasets must use LMDB")
        selected_members[name] = collection_members(spec)
        for directory, _, _, _ in selected_members[name]:
            bucket_input(directory, resolve=False)
            shard_count += 1
    if cfg.image_text_dedup_index:
        from juice.dataloader.vqa.deduplication import DedupIndex

        with DedupIndex(bucket_input(cfg.image_text_dedup_index)) as dedup:
            dedup.require_members(selected_members)
    pack_count = 0
    for source in load_training_sources(cfg.trajectory_config):
        catalog_path = bucket_input(source["catalog"])
        if source.get("split_policy") == LOGICAL_EPISODE_SPLIT:
            bucket_input(source["publication_root"])
            if "task_index" in source:
                bucket_input(source["task_index"])
            with read_index_connection(catalog_path) as connection:
                for row in connection.execute("SELECT DISTINCT pack FROM episodes WHERE split='train' AND status='ready'"):
                    path, = row_values(row, "pack")
                    bucket_input(path, resolve=False)
                    pack_count += 1
            continue
        roots = {split: bucket_input(root) for split, root in source["splits"].items()}
        bucket_input(source["annotations"]["root"])
        with read_index_connection(catalog_path) as connection:
            for row in connection.execute("SELECT path FROM packs WHERE split='train'"):
                path, = row_values(row, "path")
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


def training_command(overrides, world, *, full_nodes=None, node_rank=0, master_addr=None, master_port=1227,
                     exact_config=None, preparation_ranks=None):
    nodes = full_nodes or 1
    if not 0 <= node_rank < nodes or not 1 <= master_port <= 65535:
        raise ValueError("invalid distributed node rank or port")
    ranks = 32 if exact_config is None else preparation_ranks or world
    command = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={nodes}",
               f"--nproc_per_node={ranks // nodes}", "--max-restarts=0"]
    if nodes == 1:
        command.append("--standalone")
    else:
        if not master_addr or master_addr in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("multi-node training requires a reachable master address")
        command.extend([f"--node-rank={node_rank}", f"--master-addr={master_addr}",
                        f"--master-port={master_port}"])
    command += ["-m", "scripts.train.train", "--config", exact_config or CONFIG, "--training-world-size", str(world)]
    return command + (["--set", *(f"{key}={json.dumps(value)}" for key, value in overrides.items())]
                      if overrides else [])


def locked_training_config(config_path, profile_name, run_name):
    from scripts.launch.train_recipe import load_worker_recipe

    profile = cluster_profile(profile_name)
    if profile["backend"] != "5090":
        raise ValueError("the 5090 submitter requires a 5090 profile")
    bound_path, cfg, world, _ = load_worker_recipe(Path(os.environ["JUICE_RECIPE_LOCK"]), profile_name,
                                                   os.environ["JUICE_RECIPE_DIGEST"])
    if cfg.run_name != run_name or bucket_input(config_path) != bound_path:
        raise ValueError("locked recipe run name or output paths do not match the cluster profile")
    return cfg, world, profile


def locked_submission_spec(profile):
    runtime, storage = profile["runtime"], profile["storage"]
    python = runtime["python"]
    return {
        "docker_image": profile["image"], "input_bucket": storage["buckets"], "output_bucket": None,
        "project_id": runtime["project_id"], "cpu_per_worker": runtime["cpu_per_worker"],
        "cpu_mem_ratio": runtime["cpu_mem_ratio"], "to_upload": runtime["upload"],
        "env": {
            **{name: os.environ[name] for name in
               ("JUICE_RECIPE_LOCK", "JUICE_RECIPE_PROFILE", "JUICE_RECIPE_DIGEST", "JUICE_FROZEN_COMMIT")},
            "JUICE_T5_DIR": storage["t5"], "JUICE_SIGLIP2_DIR": storage["siglip2"],
            "JUICE_INPUT_BUCKETS": storage["buckets"], "JUICE_OUTPUT_ROOT": storage["output_dir"],
            "JUICE_NODE_CACHE_ROOT": storage["node_cache_root"],
            "JUICE_MIN_FREE_GPU_GIB": str(runtime["minimum_free_gpu_gib"]), "PYTHON_EXEC": python,
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TMPDIR": storage["node_cache_root"],
        },
        "cmd": [
            "set -e",
            'file_limit=$(ulimit -Hn); if [ "$file_limit" = unlimited ] || [ "$file_limit" -gt 65536 ]; then file_limit=65536; fi; ulimit -Sn "$file_limit"',
            'cd "${WORKING_PATH}"',
            f"export PATH={shlex.quote(str(Path(python).parent))}:\"$PATH\"",
            'export PYTHONPATH="${WORKING_PATH}:${PYTHONPATH:-}"',
            "mkdir -p deployment && mv 5090 deployment/",
            "source deployment/5090/submit/cluster_storage.sh",
        ],
    }


def run(run_name, *, validation_2gpu=False, full_nodes=None, ablation=None,
        optimized=False, node_rank=0, master_addr=None, master_port=1227,
        bf16_comparison=False, bf16_compress=None, global_batch_size=None, num_steps=None,
        tensorboard_2gpu=False, locked_profile=None):
    os.umask(0o022)
    cluster = importlib.import_module("deployment.5090.submit.launcher")

    if locked_profile:
        cfg, world, profile = locked_training_config(CONFIG, locked_profile, run_name)
        full_nodes, overrides = profile["nodes"], {}
    else:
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
                               master_addr=master_addr, master_port=master_port,
                               exact_config=CONFIG if locked_profile else None,
                               preparation_ranks=cfg.data_preparation_ranks if locked_profile else None)
    cluster.storage_preflight(cfg)
    if node_rank == 0:
        cluster.tensorboard_preflight(cfg)
    required_gib = max(200, 25 * len(cfg.ckpt_milestones))
    if full_nodes is not None and shutil.disk_usage(cfg.output_dir).free < required_gib * 2**30:
        raise RuntimeError(f"Retaining full checkpoints requires at least {required_gib} GiB free in job_data")
    if not locked_profile:
        verify_bucket_inputs(cfg)
    else:
        for path in (profile["storage"]["t5"], profile["storage"]["siglip2"], cfg.init_from, cfg.posttrain_from):
            if path:
                bucket_input(path)
        importlib.import_module("pytorch_kinematics")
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


@prepare_aidi_submit_env()
def submit(directory, *, apsw_wheel=None, fk_wheels=None, validation_2gpu=False, full_nodes=None, ablation=None,
           optimized=False, full_queue=None, bf16_comparison=False,
           global_batch_size=None, num_steps=None, tensorboard_2gpu=False, tensorboard_queue=None,
           run_name=None, locked_profile=None):
    if run_name is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("invalid run name; use letters, digits, hyphens or underscores")
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
    from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig

    if directory.exists():
        raise FileExistsError("use a new submission directory")
    if apsw_wheel is not None and (apsw_wheel.name != APSW_WHEEL or not apsw_wheel.is_file()):
        raise ValueError(f"provide the previously verified offline wheel: {APSW_WHEEL}")
    wheels = sorted(fk_wheels.glob("*.whl")) if fk_wheels is not None else []
    if fk_wheels is not None and not any(wheel.name.startswith("pytorch_kinematics-") for wheel in wheels):
        raise ValueError("--fk-wheels must contain the offline pytorch_kinematics wheel and its dependencies")
    if locked_profile:
        cfg, world, profile = locked_training_config(CONFIG, locked_profile, run_name)
        full_nodes, overrides = profile["nodes"], {}
        queue, cluster = profile["queue"], profile["cluster"]
    else:
        cfg, world, overrides = training_config(
            "submission-check", validation_2gpu=validation_2gpu, full_nodes=full_nodes,
            ablation=ablation, optimized=optimized, bf16_compress=False if bf16_comparison else None,
            global_batch_size=global_batch_size, num_steps=num_steps, tensorboard_2gpu=tensorboard_2gpu)
        queue, cluster = full_queue_target(full_nodes, full_queue)
    if bf16_comparison or tensorboard_2gpu:
        queue, cluster = BF16_QUEUE, "hcloud"
    if tensorboard_queue is not None:
        if not tensorboard_2gpu or tensorboard_queue not in (BF16_QUEUE, QUEUE):
            raise ValueError("tensorboard queue requires the two-GPU TensorBoard test and a supported queue")
        queue = tensorboard_queue
        cluster = CLUSTER if queue == QUEUE else "hcloud"
    image = profile["image"] if locked_profile else IMAGES["gpu5090"]
    image_info = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))[0]
    repo_digests = {digest.rsplit("@", 1)[-1] for digest in image_info["RepoDigests"]}
    if locked_profile:
        if image.rsplit("@", 1)[1] not in repo_digests:
            raise RuntimeError("local image does not match the locked profile digest")
        image_apsw = profile.get("image_apsw_version")
    else:
        langfang_image = (cluster == "acloud-langfang" and full_nodes == 4 and LANGFANG_IMAGE_DIGEST in repo_digests)
        if not langfang_image and TENSORBOARD_IMAGE_DIGEST not in repo_digests:
            raise RuntimeError("local image does not match the verified cluster image digest")
        image_apsw = "3.46.1.0" if langfang_image else None
    if image_apsw is None and apsw_wheel is None:
        raise ValueError(f"provide the previously verified offline wheel: {APSW_WHEEL}")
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
    if run_name is None:
        run_name = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        active_prefix = prefix
    else:
        active_prefix = f"{run_name}_"
    cfg.run_name = overrides["run_name"] = run_name
    active = manager().list_jobs(cluster=cluster, queue=queue, history=False, limit=200)
    if any(job.job_name == run_name or (job.job_name or "").startswith(active_prefix) for job in active):
        raise RuntimeError(f"an active V0 job already matches {active_prefix}")
    directory.mkdir(parents=True, mode=0o700)
    source = directory / "source"
    spec = (locked_submission_spec(profile) if locked_profile else
            json.loads((ROOT / "deployment/5090/configs/submit_48gpu_40k.json").read_text()))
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
    if apsw_wheel is not None:
        wheels.append(apsw_wheel)
    for wheel in wheels:
        shutil.copy2(wheel, runtime / wheel.name)
    python = profile["runtime"]["python"] if locked_profile else "/opt/juice-5090/bin/python"
    if wheels:
        spec["cmd"].extend([
            f'{python} -m pip install --no-index --no-deps --target "$HOME/runtime" '
            'deployment/5090/runtime/*.whl',
            'export PYTHONPATH="$HOME/runtime:$PYTHONPATH"',
        ])
    if fk_wheels is not None or locked_profile:
        spec["cmd"].append(f"{python} -c 'import pytorch_kinematics'")
    if image_apsw:
        if not locked_profile:
            spec["docker_image"] = f"{image.split(':', 1)[0]}@{LANGFANG_IMAGE_DIGEST}"
        spec["cmd"].append(
            f"""test "$({python} -c 'import apsw; print(apsw.apswversion())')" = {shlex.quote(image_apsw)}""")
    executable = (f"-m deployment.5090.submit.submit run --config {shlex.quote(CONFIG)} --run-name {run_name}"
                  + (" --validation-2gpu" if validation_2gpu else ""))
    if ablation is not None:
        executable += f" --ablation {ablation}"
    if optimized:
        executable += " --optimized"
    if bf16_comparison:
        executable += " --bf16-comparison"
    if tensorboard_2gpu:
        executable += " --tensorboard-2gpu"
    if locked_profile:
        executable += f" --locked-profile {shlex.quote(locked_profile)}"
    elif full_nodes is not None:
        executable += f" --full-nodes {full_nodes}"
        if global_batch_size is not None:
            executable += f" --global-batch-size {global_batch_size}"
        if num_steps is not None:
            executable += f" --num-steps {num_steps}"
    if full_nodes is not None and full_nodes > 1:
        spec["cmd"].extend(["unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE",
                            "export MACHINE_RANK MAIN_PROCESS_IP"])
        executable += ' --node-rank "$MACHINE_RANK" --master-addr "$MAIN_PROCESS_IP"'
    spec.update(job_name=run_name, workspace_folder=str(directory / "upload"),
                queue_name=queue, num_workers=full_nodes or 1,
                gpu_per_worker=(profile["gpus_per_node"] if locked_profile else
                                8 if full_nodes is not None else 2 if validation_2gpu or tensorboard_2gpu else 4),
                wall_time=(profile["runtime"]["wall_time"] if locked_profile else 10080 if full_nodes is not None else 240),
                max_retries=0, execute=False, job_password=secrets.token_urlsafe(24),
                python_launcher="python3", python_executable=executable,
                to_upload=[str(source / relative) for relative in paths])
    spec["env"].update(JUICE_CLUSTER_IO_CONFIRMED="1", JUICE_RUN_NAME=run_name,
                       OPENBLAS_NUM_THREADS="1", USER="juice", LOGNAME="juice",
                       TENSORBOARD_DIR="/job_tboard")
    if full_nodes is not None:
        spec["env"]["JUICE_NEW_RUN_MARKER"] = ".launch-" + secrets.token_hex(8)
    loopback = profile["nccl"] == "loopback" if locked_profile else full_nodes in (None, 1)
    if loopback:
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
               "apsw_wheel": APSW_WHEEL if apsw_wheel is not None else None,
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


ROBOTWIN_IMAGE = "docker.hobot.cc/imagesys/starvla-fastwam-h20:ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma-scipy1153-v1"
ROBOTWIN_QUEUE = "project-5090-robot-lab-bcloud-bj"
ROBOTWIN_DEBUG_QUEUE = "project-5090-robot-lab-debug-bcloud-bj"
ROBOTWIN_UPLOAD = ("juice", "data", "deployment/5090", "scripts", "pyproject.toml", "runtime")


def recipe_settings(train, run_name, nodes, task_cache):
    steps = 60000 if nodes == 4 else 500
    interval = 5000 if nodes == 4 else 250
    return {
        **train,
        "run_name": run_name, "output_dir": "/job_data/juice_train", "tensorboard_dir": "/job_tboard",
        "trajectory_config": "deployment/5090/recipe/tasks.yaml", "trajectory_task_cache_dir": task_cache,
        "micro_batch_size": 8, "grad_accum_steps": 16, "batch_size": 4096 if nodes == 4 else 512,
        "num_workers": 16, "prefetch": 32, "num_steps": steps,
        "validation_every": 1000 if nodes == 4 else 250, "ckpt_every": interval,
        "ckpt_milestones": list(range(interval, steps + 1, interval)),
        "save_keep": 12 if nodes == 4 else 2, "save_checkpoints": True, "tensorboard": True,
    }


def prepare_robotwin(directory, draft_root, runtime, state_cache):
    import yaml
    from juice.training.config import TrainConfig

    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    timestamp = datetime.now(timezone.utc).strftime("%m%d%H%M%S")
    for mode in ("none", "eef8"):
        draft = draft_root / f"robotwin2_{mode}_4x8_60k/recipe"
        original = yaml.safe_load((draft / "train.yaml").read_text())
        cache = original["trajectory_task_cache_dir"] if mode == "none" else state_cache
        for nodes, label in ((4, "32"), (1, "4")):
            name = f"rw{'n' if mode == 'none' else 's'}{label}_{timestamp}"
            job_dir = directory / name
            source = job_dir / "source"
            for path in ROBOTWIN_UPLOAD[:-1]:
                src, dst = ROOT / path, source / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.is_dir():
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".output", ".result"))
                else:
                    shutil.copy2(src, dst)
            shutil.copytree(runtime, source / "runtime", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            recipe = source / "deployment/5090/recipe"
            recipe.mkdir()
            shutil.copy2(draft / "episodes.yaml", recipe / "episodes.yaml")
            tasks = yaml.safe_load((draft / "tasks.yaml").read_text())
            tasks["episode_config"] = "episodes.yaml"
            (recipe / "tasks.yaml").write_text(yaml.safe_dump(tasks, sort_keys=False))
            train = recipe_settings(original, name, nodes, cache)
            (recipe / "train.yaml").write_text(yaml.safe_dump(train, sort_keys=False))
            cfg = TrainConfig.from_yaml(recipe / "train.yaml")
            cfg.validate_batch_size(32 if nodes == 4 else 4)
            cfg.validate_training_monitoring()
            (job_dir / "manifest.json").write_text(json.dumps({
                "run_name": name, "mode": mode, "nodes": nodes,
                "queue": ROBOTWIN_QUEUE if nodes == 4 else ROBOTWIN_DEBUG_QUEUE,
                "cache": cache, "source": str(source),
            }, indent=2) + "\n")
            print(json.dumps({"prepared": name, "nodes": nodes, "mode": mode, "batch": cfg.batch_size}), flush=True)


@prepare_aidi_submit_env()
def submit_robotwin(directory, mode):
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
    from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig

    api = manager()
    for job_dir in sorted(directory.iterdir()):
        manifest = json.loads((job_dir / "manifest.json").read_text())
        if manifest["mode"] != mode:
            continue
        if (job_dir / "submit_started.json").exists():
            raise RuntimeError(f"Submission already started; inspect its receipt: {job_dir}")
        source = Path(manifest["source"])
        nodes, name, queue = manifest["nodes"], manifest["run_name"], manifest["queue"]
        if any((job.job_name or "").startswith(name) for job in
               api.list_jobs(cluster="bcloud-bj-zone1", queue=queue, history=False, limit=200)):
            raise RuntimeError(f"An active job already has this run name: {name}")
        spec = json.loads((ROOT / "deployment/5090/configs/submit_48gpu_40k.json").read_text())
        spec["cmd"] = [
            "set -e", "unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY",
            "ulimit -Sn 65536", 'cd "${WORKING_PATH}"',
            'export PYTHONPATH="${WORKING_PATH}/runtime:${WORKING_PATH}:${PYTHONPATH:-}"',
            "mkdir -p deployment && mv 5090 deployment/",
            "source deployment/5090/submit/cluster_storage.sh",
        ]
        executable = f"deployment/5090/submit/launcher.py robotwin-cluster --nodes {nodes}"
        if nodes == 4:
            spec["cmd"].extend(["unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE",
                                "export MACHINE_RANK MAIN_PROCESS_IP"])
            executable += ' --node-rank "$MACHINE_RANK" --master-addr "$MAIN_PROCESS_IP"'
        spec.update(job_name=name, workspace_folder=str(job_dir / "upload"), docker_image=ROBOTWIN_IMAGE,
                    queue_name=queue, num_workers=nodes, gpu_per_worker=8 if nodes == 4 else 4,
                    wall_time=10080 if nodes == 4 else 240, max_retries=0, execute=False,
                    job_password=secrets.token_urlsafe(24), python_launcher="python3",
                    python_executable=executable, to_upload=[str(source / path) for path in ROBOTWIN_UPLOAD])
        spec["env"].update(JUICE_CLUSTER_IO_CONFIRMED="1", JUICE_RUN_NAME=name,
                           OPENBLAS_NUM_THREADS="1", USER="juice", LOGNAME="juice",
                           PYTHON_EXEC="/usr/bin/python", TENSORBOARD_DIR="/job_tboard")
        if nodes == 1:
            spec["env"].update(NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo")
        plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(job_dir / "submit.local.json"))
        protect_launcher(job_dir / "upload/ssh_launcher.py")
        write_json(job_dir / "sdk_submit.local.json", json.loads(plan.sdk_submit_config.to_str(format="json")))
        with (job_dir / "submit_started.json").open("x") as stream:
            json.dump({"run_name": name}, stream)
        sdk = AIDISDKSubmitConfig.from_str((job_dir / "sdk_submit.local.json").read_text(), format="json")
        job = sdk.command_impl()
        receipt = {"job_id": job.job_id, "job_name": job.job_name, "queue": queue,
                   "cluster": "bcloud-bj-zone1", "run_directory": f"/job_data/juice_train/{name}"}
        write_json(job_dir / "accepted_job.json", receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("run", "submit", "robotwin-prepare", "robotwin-submit"), default="submit")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--locked-profile")
    parser.add_argument("--run-name")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="inspect full-train queue, topology and config without submitting")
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
    parser.add_argument("--fk-wheels", type=Path, help="directory of offline FK dependency wheels")
    parser.add_argument("--draft-root", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--state-cache")
    parser.add_argument("--mode", choices=("none", "eef8"))
    args = parser.parse_args()
    if args.locked_profile and (args.action not in ("submit", "run") or not args.run_name
            or any((args.full_nodes, args.full_queue, args.optimized, args.validation_2gpu, args.ablation,
                    args.bf16_comparison, args.tensorboard_2gpu, args.tensorboard_queue,
                    args.global_batch_size, args.num_steps, args.dry_run))):
        parser.error("--locked-profile requires the exact recipe without legacy overrides")
    if args.action in ("run", "submit"):
        try:
            CONFIG = str(bucket_input(args.config)) if args.locked_profile else snapshot_config_path(args.config)
        except (ValueError, FileNotFoundError):
            parser.error("--config must be an existing path under deployment/5090")
    if args.action == "run" and args.full_queue is not None:
        parser.error("--full-queue is only for submission")
    if args.dry_run and args.action != "submit":
        parser.error("--dry-run is only for submission")
    if args.tensorboard_queue is not None and (args.action != "submit" or not args.tensorboard_2gpu):
        parser.error("--tensorboard-queue requires submit --tensorboard-2gpu")
    if args.action == "run":
        run(args.run_name, validation_2gpu=args.validation_2gpu, full_nodes=args.full_nodes,
            ablation=args.ablation, optimized=args.optimized,
            node_rank=args.node_rank, master_addr=args.master_addr, bf16_comparison=args.bf16_comparison,
            global_batch_size=args.global_batch_size, num_steps=args.num_steps,
            tensorboard_2gpu=args.tensorboard_2gpu, locked_profile=args.locked_profile)
    elif args.action == "robotwin-prepare":
        if not all((args.directory, args.draft_root, args.runtime, args.state_cache)):
            parser.error("robotwin-prepare requires --directory, --draft-root, --runtime and --state-cache")
        prepare_robotwin(args.directory.resolve(), args.draft_root.resolve(), args.runtime.resolve(), args.state_cache)
    elif args.action == "robotwin-submit":
        if not args.directory or not args.mode:
            parser.error("robotwin-submit requires --directory and --mode")
        submit_robotwin(args.directory.resolve(), args.mode)
    elif args.dry_run:
        if not args.full_nodes or not args.run_name:
            parser.error("--dry-run requires --full-nodes and --run-name")
        cfg, world, _ = training_config(args.run_name, full_nodes=args.full_nodes, optimized=args.optimized,
                                        global_batch_size=args.global_batch_size, num_steps=args.num_steps)
        queue, cluster = full_queue_target(args.full_nodes, args.full_queue)
        print(json.dumps({"queue": queue, "cluster": cluster, "nodes": args.full_nodes,
                          "gpus_per_node": world // args.full_nodes, "config": cfg.to_dict()}))
    elif args.directory:
        submit(args.directory.resolve(), apsw_wheel=args.apsw_wheel,
               fk_wheels=args.fk_wheels,
               validation_2gpu=args.validation_2gpu, full_nodes=args.full_nodes,
               ablation=args.ablation, optimized=args.optimized, full_queue=args.full_queue,
               bf16_comparison=args.bf16_comparison,
               global_batch_size=args.global_batch_size, num_steps=args.num_steps,
               tensorboard_2gpu=args.tensorboard_2gpu, tensorboard_queue=args.tensorboard_queue,
               run_name=args.run_name, locked_profile=args.locked_profile)
    else:
        parser.error("submit requires --directory")
