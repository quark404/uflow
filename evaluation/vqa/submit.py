"""Freeze and preflight VQA evaluations independently of training and simulation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from evaluation.outputs import writable_output_path
from evaluation.vqa.core import cluster, runner, sweep
from evaluation.vqa.core.manifest import PROBE_FIELDS, dataset_roots
from evaluation.vqa.core.registry import FULL_PROBE_COUNTS, get_benchmark
from evaluation.vqa.run import add_profile_arguments, load_entries

ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP = "evaluation/vqa/cluster_entry.py"
SOURCE = ("juice", "evaluation/__init__.py", "evaluation/outputs.py", "evaluation/vqa",
          f":(exclude){BOOTSTRAP}", ":(exclude)evaluation/vqa/submit.py", ":(exclude)evaluation/vqa/README.md")
QUEUES = {
    "h20": "project-h20-robot-lab-acloud-langfang",
    "h20-bj": "project-h20-robot-lab-tcloud-bj",
    "5090": "project-5090-robot-lab-acloud-langfang",
    "5090-bj": "project-5090-robot-lab-bcloud-bj",
}
IMAGES = {"h20": "docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1",
          "5090": "docker.hobot.cc/imagesys/starvla-robotwin:20260806"}
BUCKETS = (Path("/horizon-bucket/robot_lab"), Path("/horizon-bucket/robot_lab2"))
JFS = Path("/jfs-public")
JOB_DATA = Path("/job_data")
MEDIA_FIELDS = ("image_file", "mask_file")
AIDI_COMMAND = ('export NODE_RANK="${NODE_RANK:-${GROUP_RANK:-${MACHINE_RANK:-}}}"', "bash vqa_bundle/launch.sh")
LAUNCH = """#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
cd "${WORKING_PATH:-$(pwd)}"
export NODE_RANK="${NODE_RANK:-${GROUP_RANK:-${MACHINE_RANK:-}}}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec python3 vqa_bundle/cluster_entry.py vqa_bundle/manifest.json
"""


def resources(queue, nodes, gpus, image=None, wall_minutes=None):
    queue = QUEUES.get(queue.lower(), queue)
    if not re.fullmatch(r"project-[a-zA-Z0-9][a-zA-Z0-9-]*", queue):
        raise ValueError("use a known queue alias or a full project-* AIDI queue name")
    family = next((name for name in IMAGES if queue.startswith(f"project-{name}-")), None)
    image = image or IMAGES.get(family)
    if image is None or not re.fullmatch(
            r"[a-z0-9.-]+(?::[0-9]+)?/[a-z0-9_.-]+(?:/[a-z0-9_.-]+)*(?::[A-Za-z0-9_.-]+|@sha256:[a-f0-9]{64})",
            image):
        raise ValueError("use an explicit registry/image:tag or registry/image@sha256:digest")
    spec = cluster.topology(nodes, gpus)
    limit = 240 if "-debug-" in queue else 20160
    wall_minutes = limit if wall_minutes is None else wall_minutes
    if not 1 <= wall_minutes <= limit:
        raise ValueError(f"{queue}: wall time must be in [1, {limit}] minutes")
    return queue, image, spec, wall_minutes


def mount_for(path, allow_jfs):
    absolute, resolved = Path(path).absolute(), Path(path).resolve()
    mounts = (*BUCKETS, *([JFS] if allow_jfs else []))
    for mount in mounts:
        if absolute.is_relative_to(mount) and resolved.is_relative_to(mount):
            return str(mount)
    return None


def readable(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"VQA input file is missing: {path}")
    with path.open("rb") as stream:
        if not stream.read(1):
            raise ValueError(f"VQA input file is empty: {path}")


def mounted_input(path, allow_jfs):
    if mount_for(path, allow_jfs) is None:
        raise ValueError(f"input is not under a supported container mount: {path}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def snapshot(directory, *, preview_worktree):
    head = git("rev-parse", "HEAD").strip()
    dirty = git("status", "--porcelain", "--untracked-files=all", "--", *SOURCE)
    if dirty and not preview_worktree:
        raise ValueError("VQA source scope is dirty; commit it or use --preview-worktree for dry-run only")
    with subprocess.Popen(["git", "archive", head, "--", *SOURCE], cwd=ROOT, stdout=subprocess.PIPE) as archive:
        with tarfile.open(fileobj=archive.stdout, mode="r|") as files:
            files.extractall(directory, filter="data")
        if archive.wait():
            raise RuntimeError("git archive failed")
    if dirty:
        changes = git("diff", "--name-only", "-z", head, "--", *SOURCE)
        untracked = git("ls-files", "--others", "--exclude-standard", "-z", "--", *SOURCE)
        for name in set((changes + untracked).split("\0")) - {""}:
            origin, target = ROOT / name, directory / name
            if origin.is_symlink():
                raise ValueError(f"unexpected source symlink in VQA snapshot: {name}")
            if origin.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(origin, target)
            else:
                target.unlink(missing_ok=True)
    return {"git_head": head, "source_mode": "worktree_preview" if preview_worktree else "git_archive"}


def probe_field(profile, name):
    if get_benchmark(name).native_probe:
        return "new_probe_root"
    if profile.get("full_probe_root") and name in FULL_PROBE_COUNTS:
        return "full_probe_root"
    return "probe_root"


def stage_probe(profile, name, bundle, field, allow_jfs):
    directory, image_root = dataset_roots(profile, name)
    benchmark = get_benchmark(name)
    target_root = bundle / "assets" / field
    target = target_root / name
    if target.exists():
        return
    target.mkdir(parents=True)
    shards = benchmark.probe_files(directory)
    for filename in ("drops.json", "annotations.json", "BUILD_COMPLETED.json", "BUILD_FAILED.json"):
        source = directory / filename
        if source.is_file():
            shutil.copy2(source, target / filename)
    copied = {}
    for shard in shards:
        content = runner.read_json(shard)
        for item in content["items"]:
            for key in MEDIA_FIELDS:
                if key not in item:
                    continue
                path = Path(image_root) / item[key]
                if mount_for(path, allow_jfs):
                    item[key] = str(path)
                    continue
                origin = path.resolve()
                if not origin.is_relative_to(Path(image_root).resolve()):
                    raise ValueError(f"{name}: local media escapes its probe image root: {path}")
                if origin not in copied:
                    destination = target / "media" / f"{len(copied):06d}{origin.suffix}"
                    destination.parent.mkdir(exist_ok=True)
                    shutil.copy2(origin, destination)
                    copied[origin] = str(destination.relative_to(target_root))
                item[key] = copied[origin]
        runner.atomic_write(target / shard.name, content)


def portable_entries(entries, bundle, *, stage_local, allow_jfs):
    portable = {}
    for label, profile in entries.items():
        runner.check_inputs(profile)
        config = profile["config"]
        for field in ("checkpoint", "text_head", "t5_dir", "vision_dir"):
            mounted_input(config[field], allow_jfs)
        roots, staged = {}, {}
        for name in profile["benchmarks"]:
            directory, images = dataset_roots(profile, name)
            field = probe_field(profile, name)
            if mount_for(directory, allow_jfs) and mount_for(images, allow_jfs):
                roots[field] = profile[field]
                if field == "probe_root":
                    roots["image_root"] = images
                continue
            if not stage_local or field == "probe_root":
                raise ValueError(f"{name}: probe/media roots are not cluster-visible; mount them or use "
                                 "--stage-probes for a local native/full probe")
            stage_probe(profile, name, bundle, field, allow_jfs)
            roots[field] = f"assets/{field}"
            staged[name] = roots[field]
        portable[label] = {**profile, **{field: roots.get(field) for field in PROBE_FIELDS},
                           "profile": Path(profile["profile"]).name,
                           "portable_probe_roots": staged,
                           "config": {**config, "output_root": "", "source_root": ""}}
    return portable


def validate_assets(run, allow_jfs):
    from safetensors import safe_open

    identity = run["model_identity"]
    for path in identity["assets"]:
        mounted_input(path, allow_jfs)
        readable(path)
        if path.endswith(".safetensors"):
            with safe_open(path, framework="pt", device="cpu") as header:
                if not header.keys():
                    raise ValueError(f"empty safetensors index: {path}")
        elif path.endswith("/config.json") and not isinstance(runner.read_json(Path(path)), dict):
            raise ValueError(f"expected a model configuration object: {path}")


def verify_media(data, bundle, allow_jfs):
    paths = {Path(part["image_root"]) / item[key] for part in data.values() for item in part["items"]
             for key in MEDIA_FIELDS if key in item}

    def verify(path):
        if not path.resolve().is_relative_to(bundle) and not mount_for(path, allow_jfs):
            raise ValueError(f"probe media has no cluster mount or staged mapping: {path}")
        readable(path)

    with ThreadPoolExecutor(max_workers=16) as workers:
        list(workers.map(verify, sorted(paths)))


def inspect_mirror(root, mirror):
    mount = writable_output_path(mirror)
    if not mount.is_dir():
        raise FileNotFoundError(f"VQA output mirror is not a directory: {mount}")
    inspection = (mount / root.relative_to(JOB_DATA)).resolve()
    if not inspection.is_relative_to(mount):
        raise ValueError("VQA output escapes the inspected /job_data root")
    parent = next((path for path in inspection.parents if path.exists()), mount)
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(f"cannot create the VQA output beneath {parent}")
    return inspection


def check_output(root, entries, resume):
    if not root.exists():
        if resume:
            raise FileNotFoundError(f"no VQA sweep to resume: {root}")
        return
    if not resume:
        raise FileExistsError(f"VQA output already exists; choose a fresh run name or explicitly resume: {root}")
    if runner.read_json(root / "sweep.json") != sweep.sweep_definition(entries):
        raise ValueError("requested sweep does not match the previous output")


def preflight(entries, root, inspection, bundle, spec, chunk_size, resume, allow_jfs):
    if inspection is not None:
        check_output(inspection, entries, resume)
    reports, protocols = {}, {}
    for label, run, data in sweep.prepared_runs(entries, root, chunk_size):
        validate_assets(run, allow_jfs)
        verify_media(data, bundle.resolve(), allow_jfs)
        protocols[label] = sweep.protocol_contract(run)
        previous = sweep.sweep_path(inspection, label) if resume and inspection is not None else None
        if previous is not None and previous.exists():
            original = runner.read_json(previous / "run.json")
            runner.check_frozen_run(original, run)
            if (previous / "COMPLETED.json").is_file():
                sweep.validate_completed(previous, original, data)
            run = original
        chunks = runner.campaign_chunks(run, data)
        complete = runner.completed_chunks(previous, run, chunks, data) if previous is not None else {}
        pending = [chunk for chunk in chunks if chunk["id"] not in complete]
        allocation = [len(pending[rank::spec["world_size"]]) for rank in range(spec["world_size"])]
        reports[label] = {"questions": sum(len(part["items"]) for part in data.values()),
                          "benchmarks": {name: {"questions": len(part["items"]),
                                               "by_canvas": dict(Counter(canvas for _, canvas in
                                                                         run["canvas_layout"][name]))}
                                         for name, part in data.items()},
                          "chunks": len(chunks), "pending_chunks": len(pending), "chunks_per_rank": allocation,
                          "idle_ranks": [rank for rank, count in enumerate(allocation) if not count]}
    return reports, protocols


def freeze(args):
    queue, image, spec, minutes = resources(args.queue, args.nodes, args.gpus_per_node, args.image, args.wall_minutes)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name) or args.chunk_size < 1:
        raise ValueError("use a simple run name and a positive chunk size")
    entries = load_entries(args)
    if any(profile["config"]["device"] != "cuda" for profile in entries.values()):
        raise ValueError("cluster VQA requires device=cuda and uses all visible GPU ordinals")
    root = JOB_DATA / "uflow" / "vqa" / args.run_name
    inspection = inspect_mirror(root, args.job_data_mirror) if args.job_data_mirror else None
    directory = writable_output_path(args.directory or Path.home() / "uflow-operations" / args.run_name)
    if directory.is_relative_to(JFS):
        raise ValueError("operation artifacts must use a private directory, not shared JFS")
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = directory / "source"
    source.mkdir()
    revision = snapshot(source, preview_worktree=args.preview_worktree)
    bundle = source / "vqa_bundle"
    bundle.mkdir()
    shutil.copy2(ROOT / BOOTSTRAP, bundle / "cluster_entry.py")
    portable = portable_entries(entries, bundle, stage_local=args.stage_probes, allow_jfs=args.allow_jfs)
    reports, protocols = preflight(cluster.resolved_entries(portable, bundle), root, inspection, bundle,
                                   spec, args.chunk_size, args.resume, args.allow_jfs)
    mounts = {str(path): "read-only input" for path in BUCKETS}
    mounts[str(JOB_DATA)] = "writable job output (must be shared across nodes)"
    mounts[str(JFS)] = "externally provisioned read-only input" if args.allow_jfs else "not required"
    manifest = {"version": 2, **revision, "job_name": args.run_name, "queue": queue, "image": image,
                "topology": spec, "wall_minutes": minutes, "output_path": str(root), "mounts": mounts,
                "resume": args.resume, "chunk_size": args.chunk_size, "attempt_id": secrets.token_hex(16),
                "entries": portable, "protocols": protocols, "selection": args.suite or args.bench,
                "aidi_command": list(AIDI_COMMAND)}
    runner.atomic_write(bundle / "manifest.json", manifest)
    (bundle / "launch.sh").write_text(LAUNCH)
    subprocess.run(["bash", "-n", str(bundle / "launch.sh")], check=True)
    receipt = {key: manifest[key] for key in ("git_head", "source_mode", "job_name", "queue", "image",
                                               "topology", "wall_minutes", "output_path", "mounts", "selection")}
    receipt.update(status="dry_run_passed", submitted=False, output_inspection="local_mirror" if args.job_data_mirror
                   else "cluster_startup", reports=reports,
                   warnings=["the cluster launcher checks output storage before inference",
                             "queue quota and image availability are not queried in dry-run",
                             *(["resume allocation is an upper bound until the cluster inspects completed chunks"]
                               if args.resume and inspection is None else []),
                             *[f"{label}: idle ranks {report['idle_ranks']}" for label, report in reports.items()
                               if report["idle_ranks"]]])
    runner.atomic_write(directory / "accepted_job.json", receipt)
    return receipt


def execute(directory):
    directory = Path(directory).expanduser().resolve()
    source = directory / "source"
    receipt_path = directory / "accepted_job.json"
    receipt = runner.read_json(receipt_path)
    manifest = runner.read_json(source / "vqa_bundle" / "manifest.json")
    if (receipt["status"] != "dry_run_passed" or receipt["output_inspection"] != "cluster_startup"
            or manifest["version"] != 2 or not (source / "vqa_bundle" / "cluster_entry.py").is_file()
            or manifest["source_mode"] != "git_archive" or manifest["git_head"] != git("rev-parse", "HEAD").strip()
            or git("status", "--porcelain", "--untracked-files=all", "--", *SOURCE)):
        raise ValueError("execute requires a standard preflight from the current committed inference source")
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    spec = manifest["topology"]
    with (directory / "submit_started.json").open("x") as started:
        json.dump({"job_name": manifest["job_name"], "queue": manifest["queue"], "git_head": manifest["git_head"]},
                  started)
    proxies = {key: os.environ.pop(key) for key in ("http_proxy", "https_proxy", "all_proxy",
                                                    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY") if key in os.environ}
    try:
        with TemporaryDirectory(prefix="sdk-", dir=directory) as workspace:
            params = JobSubmitParamForAIDI(
                job_name=manifest["job_name"], queue_name=manifest["queue"], num_workers=spec["nodes"],
                gpu_per_worker=spec["gpus_per_node"], cpu_per_worker=min(24, 12 * spec["gpus_per_node"]),
                cpu_mem_ratio=8, wall_time=manifest["wall_minutes"], docker_image=manifest["image"],
                input_bucket="robot_lab,robot_lab2", output_bucket=None, workspace_folder=workspace,
                project_id="horizon-labs", job_password=secrets.token_urlsafe(24), max_retries=0, execute=False,
                cmd=manifest["aidi_command"], python_launcher="python3",
                to_upload=[str(source / name) for name in ("evaluation", "juice", "vqa_bundle")])
            prepared = params.prepare_workspace()
            importlib.import_module("deployment.5090.submit.sdk").protect_launcher(Path(workspace) / "ssh_launcher.py")
            job = AIDIJobSubmitter(params).build_sdk_submit_config(prepared.yaml_path).command_impl()
    except Exception as error:
        raise RuntimeError(f"AIDI {type(error).__name__}; check the run name before any retry") from None
    finally:
        os.environ.update(proxies)
    result = {**receipt, "status": "accepted", "submitted": True, "job_id": job.job_id, "job_name": job.job_name}
    runner.atomic_write(receipt_path, result)
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    add_profile_arguments(parser)
    parser.add_argument("--queue", default="h20")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--image")
    parser.add_argument("--wall-minutes", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--allow-jfs", action="store_true", help="require an independently provisioned JFS mount")
    parser.add_argument("--stage-probes", action="store_true", help="copy selected local native/full probes into payload")
    parser.add_argument("--preview-worktree", action="store_true", help="preview only; never eligible for execution")
    parser.add_argument("--job-data-mirror", type=Path, help="preview-only local substitute for the /job_data mount")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", type=Path, metavar="PREFLIGHT_DIR")
    args = parser.parse_args(argv)
    if args.execute:
        if len(argv) != 2:
            parser.error("--execute accepts only an existing preflight directory; no overrides")
        result = execute(args.execute)
    else:
        if not args.run_name:
            parser.error("--dry-run requires --run-name")
        result = freeze(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
