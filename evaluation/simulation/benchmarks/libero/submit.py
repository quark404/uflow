"""Build and submit a single-node LIBERO campaign through the shared AIDI runner."""

import argparse
import json
from pathlib import Path
import subprocess

from evaluation.simulation.benchmarks.libero.campaign import IMAGES
from evaluation.simulation.runners.submit import DEFAULT_QUEUE, ROOT, submit_campaign


def submission_spec(args):
    if not args.run_name or args.run_name in (".", "..") or "/" in args.run_name:
        raise ValueError("run name must be a single path component")
    if not args.checkpoint.startswith("/horizon-bucket/"):
        raise ValueError("cluster checkpoint must be a published bucket path")
    devices = args.egl_devices.split(",")
    if len(devices) != 8 or len(set(devices)) != 8 or not all(d.isdecimal() for d in devices):
        raise ValueError("--egl-devices must provide eight distinct verified EGL device IDs")
    if not args.directory.expanduser().resolve().is_relative_to(Path.home() / "uflow-operations"):
        raise ValueError("submission snapshot must be under ~/uflow-operations")
    if args.clients_per_gpu < 1:
        raise ValueError("clients-per-gpu must be positive")
    if "debug" in args.queue.lower():
        raise ValueError("full LIBERO campaign cannot use a debug queue")
    home = "/opt/LIBERO-plus" if args.benchmark == "libero-plus" else "/opt/LIBERO"
    config = home + ("/.libero_plus_config" if args.benchmark == "libero-plus" else "/libero")
    command = ["libero-campaign", "--benchmark", args.benchmark, "--suite", "all",
               "--checkpoint", args.checkpoint, "--unnorm-key", args.unnorm_key,
               "--action-contract", getattr(args, "action_contract", "auto"),
               "--result-root", f"/job_data/uflow/{args.run_name}",
               "--clients-per-gpu", str(args.clients_per_gpu), "--egl-devices", args.egl_devices,
               "--server-python", args.server_python,
               "--client-python", args.client_python]
    return {"job_name": args.run_name, "queue_name": args.queue, "num_workers": 1,
            "gpu_per_worker": 8, "cpu_per_worker": 24, "cpu_mem_ratio": 8, "wall_time": 20160,
            "docker_image": args.image or IMAGES[args.benchmark], "command": command,
            "output_path": f"/job_data/uflow/{args.run_name}",
            "environment": {"LIBERO_HOME": home, "LIBERO_CONFIG_PATH": config, "PYTHONPATH": home,
                            "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                            "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
                            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
                            "UFLOW_SIMULATION_PYTHON": args.client_python}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=tuple(IMAGES), default="libero")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--unnorm-key", required=True)
    parser.add_argument("--action-contract", choices=("auto", "delta_7d", "eef8_abs_qcont"), default="auto",
                        help="require the selected server metadata contract (never overrides metadata)")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--queue", default=DEFAULT_QUEUE)
    parser.add_argument("--image")
    parser.add_argument("--clients-per-gpu", type=int, default=1)
    parser.add_argument("--egl-devices", required=True, help="verified EGL indices for GPUs 0..7")
    parser.add_argument("--server-python", required=True)
    parser.add_argument("--client-python", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = submission_spec(args)
        if args.dry_run:
            result = submit_campaign(args, plan=plan)
        else:
            if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
                raise ValueError("submission requires a clean checkout before freezing the source")
            from scripts.launch.aidi_common import prepare_aidi_submit_env
            with prepare_aidi_submit_env():
                result = submit_campaign(args, plan=plan)
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
