"""Evaluate fixed RoboTwin seeds independently and recover unfinished seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from evaluation.outputs import writable_output_path
from evaluation.simulation.scripts.robotwin2_suite import HWM_CLIENT, build_plan, parse_episodes


IMAGE = "docker.hobot.cc/imagesys/starvla-robotwin:20260806"
URDF = "/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/robotwin/aloha/arx5_description_isaac.pruned.urdf"


def recover_completed(history, job):
    completed = {}
    manifests = [*history.glob("worker_*/evaluation/manifest.json"),
                 *history.glob("worker_*/seed_*/manifest.json")]
    for path in manifests:
        manifest = json.loads(path.read_text())
        for previous in manifest["plan"]:
            if (previous["mode"], previous["task"]) != (job["mode"], job["task"]):
                continue
            offset = manifest["seed_offset"]
            if previous["seeds"] != job["seeds"][offset:offset + len(previous["seeds"])]:
                raise ValueError("history uses a different fixed seed plan")
            log = path.parent / previous["mode"] / previous["task"] / "client.log"
            if not log.exists():
                continue
            for row in parse_episodes(log.read_text(), previous, offset, allow_partial=True):
                index = offset + row["episode"]
                if index in completed:
                    raise ValueError("history contains multiple completed attempts for one seed")
                completed[index] = {**row, "seed_offset": index, "status": "complete",
                                    "history": str(log)}
    return completed


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def evaluate_worker(worker, indices, args, root, gpu_uuid):
    output = root / f"worker_{worker}"
    output.mkdir()
    port = args.base_port + worker
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu),
                   "PYTHONPATH": str(args.source_root), "PYTHONDONTWRITEBYTECODE": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    service = None
    rows = []
    try:
        with (output / "service.log").open("x") as log:
            service = subprocess.Popen(
                [sys.executable, "-u", "-B", "-m", "deployment.model_server.serve",
                 "--checkpoint", str(args.checkpoint), "--unnorm-key", "robotwin2_0",
                 "--weights", "model", "--device", "cuda", "--steps", str(args.steps),
                 "--seed", "0", "--host", "127.0.0.1", "--port", str(port)],
                cwd=args.source_root, env=environment, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if service.poll() is not None:
                    raise RuntimeError(f"policy service exited with code {service.returncode}")
                with socket.socket() as connection:
                    connection.settimeout(0.2)
                    if connection.connect_ex(("127.0.0.1", port)) == 0:
                        break
                time.sleep(1)
            else:
                raise RuntimeError("policy service readiness timed out")
            write_json(output / "status.json", {"status": "running", "service_pid": service.pid})
            for index in indices:
                label = f"seed_{index:03d}"
                container = f"uflow-recover-{root.name[-6:]}-{worker}"
                shell = (
                    'set -euo pipefail; SAPIEN_DIR="$(python3 -B -c \'import importlib.util,pathlib; '
                    'print(pathlib.Path(importlib.util.find_spec("sapien").origin).parent)\')"; '
                    'export VK_ICD_FILENAMES="$SAPIEN_DIR/vulkan_library/nvidia_icd.json"; '
                    'export __EGL_VENDOR_LIBRARY_FILENAMES="$SAPIEN_DIR/vulkan_library/10_nvidia.json"; '
                    'export XDG_RUNTIME_DIR="/tmp/uflow-robotwin-$(id -u)"; '
                    'mkdir -p "$XDG_RUNTIME_DIR"; chmod 700 "$XDG_RUNTIME_DIR"; '
                    'exec python3 -u -B -m evaluation.simulation.scripts.robotwin2_suite "$@"')
                command = [
                    "docker", "run", "--rm", "--name", container,
                    "--user", f"{os.getuid()}:{os.getgid()}", "--gpus", f"device={gpu_uuid}",
                    "--network", "host", "--shm-size=1g", "--cpus=6", "--memory=16g",
                    "--mount", f"type=bind,src={args.source_root},dst=/workspace,readonly",
                    "--mount", f"type=bind,src={root},dst=/result",
                    "--mount", f"type=bind,src={args.hwm_root},dst=/hwm,readonly",
                    "--mount", f"type=bind,src={URDF},dst=/tmp/training.urdf,readonly",
                    "--workdir", "/workspace", "--env", "PYTHONPATH=/workspace",
                    "--env", "HOME=/tmp", "--env", "OMP_NUM_THREADS=2",
                    "--env", "OPENBLAS_NUM_THREADS=2", "--env", "PYTHONDONTWRITEBYTECODE=1",
                    "--env", "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics",
                    "--env", "UFLOW_ROBOTWIN_EEF_URDF=/tmp/training.urdf",
                    "--env", "ROBOTWIN_CACHED_SEED_MAX_RETRIES=0",
                    "--env", "ROBOTWIN_EPISODE_MAX_RETRIES=0",
                    "--entrypoint", "/bin/bash", IMAGE, "-c", shell, "robotwin-client",
                    "--hwm-root", "/hwm", "--result-root", f"/result/worker_{worker}/{label}",
                    "--host", "127.0.0.1", "--port", str(port),
                    "--tasks", args.task, "--modes", args.mode, "--episodes", "1",
                    "--seed-offset", str(index), "--seed", "0", "--execute-horizon", "16",
                    "--instruction", args.instruction, "--save-video", "--trace-actions",
                    "--task-timeout", "3600"]
                if args.short_path_fallback:
                    command.append("--experimental-short-path-fallback")
                started = time.monotonic()
                with (output / f"{label}.log").open("x") as log:
                    process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                metrics = output / label / "metrics.json"
                complete = process.returncode == 0 and metrics.exists()
                row = {"seed_offset": index, "status": "complete" if complete else "execution_error",
                       "success": json.loads(metrics.read_text())["overall"]["successes"] == 1 if complete else False,
                       "exit_code": process.returncode, "seconds": time.monotonic() - started,
                       "output": str(output / label)}
                rows.append(row)
                with (output / "attempts.jsonl").open("a") as receipts:
                    receipts.write(json.dumps(row) + "\n")
                print(json.dumps({"worker": worker, **row}), flush=True)
        status = {"status": "complete", "attempted": len(rows)}
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        status = {"status": "failed", "attempted": len(rows), "error": str(error)}
    finally:
        if service is not None and service.poll() is None:
            service.terminate()
            try:
                service.wait(timeout=30)
            except subprocess.TimeoutExpired:
                service.kill()
                service.wait()
    write_json(output / "status.json", status)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--history-run", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--hwm-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--base-port", type=int, default=17660)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--task", default="adjust_bottle")
    parser.add_argument("--mode", default="demo_clean")
    parser.add_argument("--instruction", default="Use the right arm to grab the brown bottle head-up.")
    parser.add_argument("--short-path-fallback", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in ("checkpoint", "history_run", "source_root", "hwm_root"):
        setattr(args, name, getattr(args, name).resolve())
    if args.parallel <= 0 or args.steps <= 0 or not 0 < args.base_port < args.base_port + args.parallel <= 65536:
        parser.error("use positive parallel/steps and valid distinct ports")
    history = json.loads((args.history_run / "manifest.json").read_text())
    if Path(history["checkpoint"]).resolve() != args.checkpoint:
        parser.error("recovery must use the original checkpoint")
    cache = json.loads((args.hwm_root / HWM_CLIENT / "valid_seed_cache.json").read_text())
    job = build_plan(cache, [args.task], [args.mode], args.episodes, 0)[0]
    completed = recover_completed(args.history_run, job)
    pending = sorted(set(range(args.episodes)) - completed.keys())
    manifest = {**{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                "seeds": job["seeds"], "completed_seed_offsets": sorted(completed),
                "pending_seed_offsets": pending, "failure_policy": "independent episode; no retry or replacement"}
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    root = writable_output_path(args.result_root)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "manifest.json", manifest)
    (root / "launcher.pid").write_text(str(os.getpid()) + "\n")
    gpu_uuid = subprocess.check_output(
        ["nvidia-smi", f"--id={args.gpu}", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    print(f"Preserving {len(completed)} completed seeds; testing {len(pending)} on GPU{args.gpu}", flush=True)
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = [executor.submit(evaluate_worker, worker, pending[worker::args.parallel], args, root, gpu_uuid)
                   for worker in range(min(args.parallel, len(pending)))]
        rows = [row for future in futures for row in future.result()]
    merged = {**completed, **{row["seed_offset"]: row for row in rows}}
    all_attempted = len(merged) == args.episodes
    successes = sum(row["success"] for row in merged.values())
    write_json(root / "summary.json", {
        "planned": args.episodes, "historical_complete": len(completed), "new_attempts": len(rows),
        "successes": successes, "execution_errors": sum(row["status"] == "execution_error" for row in rows),
        "all_attempted": all_attempted, "operational_success_rate": successes / args.episodes if all_attempted else None,
        "short_path_fallback": args.short_path_fallback})


if __name__ == "__main__":
    main()
