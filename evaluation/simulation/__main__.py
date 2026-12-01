"""Run simulation evaluations or submit a fixed-seed RoboTwin 2.0 campaign."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import uuid

from evaluation.simulation.runners.manifest import (
    DEFAULT_SEEDS, DEFAULT_MODES, SMOKE_PRESETS, build_manifest, load_seed_cache,
)
from evaluation.simulation.benchmarks.robotwin2 import ROBOTWIN_IMAGE
from evaluation.simulation.benchmarks.robotwin2.run import ROBOTWIN_TASKS


def _arguments(parser):
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed-policy", choices=("strict", "hwm_fallback"), default="strict")
    parser.add_argument("--clients-per-gpu", type=int, default=4)
    parser.add_argument("--max-batch-size", type=int, default=4,
                        help="maximum server microbatch size; 1 disables batching")
    parser.add_argument("--batch-wait-ms", type=float, default=15,
                        help="maximum time in milliseconds to fill a server microbatch")
    parser.add_argument("--nodes", "--num-workers", type=int, default=1)
    parser.add_argument("--gpus-per-node", "--gpu-per-worker", type=int)
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"), default="model")
    parser.add_argument("--unnorm-key")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--execute-horizon", type=int, default=16)
    parser.add_argument("--runtime", default="/opt/RoboTwin")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--cached-seed-max-retries", type=int, default=3)
    parser.add_argument("--episode-shard-size", type=int, default=10)
    parser.add_argument("--preset", choices=("local-smoke", "cluster-smoke", "cluster-full"),
                        help="fixed task and seed subset for smoke, or full evaluation")


def _visible_gpus(value):
    if value != "auto":
        return [gpu.strip() for gpu in value.split(",")]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return [gpu.strip() for gpu in visible.split(",") if gpu.strip()]
    import torch

    return [str(index) for index in range(torch.cuda.device_count())]


def _cache_settings(args, seed_cache, manifest):
    reserved = {key: [item["seed"] if isinstance(item, dict) else item for item in entries]
                for key, entries in seed_cache["tasks"].items()}
    for episode in manifest["episodes"]:
        key = f'{episode["mode"]}/{episode["task"]}'
        if episode["seed"] not in reserved[key]:
            reserved[key].append(episode["seed"])
    settings = {"runtime": args.runtime, "cached_seed_max_retries": args.cached_seed_max_retries,
                "reserved": reserved}
    if args.output_file is not None:
        settings["output_file"] = str(args.output_file)
    return settings


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("libero-campaign", "libero-submit"):
        if argv[0] == "libero-campaign":
            from evaluation.simulation.benchmarks.libero.campaign import main as entry
        else:
            from evaluation.simulation.benchmarks.libero.submit import main as entry
        return entry(argv[1:])
    if argv and argv[0] == "libero":
        from evaluation.simulation.benchmarks.libero.run import main as libero_main

        return libero_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("libero", help="evaluate LIBERO or LIBERO-plus against a policy server")
    commands.add_parser("libero-campaign", help="run a sharded LIBERO campaign")
    commands.add_parser("libero-submit", help="submit a single-node LIBERO campaign")
    run = commands.add_parser(
        "run", help="run a single-node fixed-seed campaign",
        description=("10,000 episodes at 2–5 episodes/minute/GPU require approximately 33–83 GPU-hours. "
                     "One checkpoint, one port and four simulator clients per GPU by default; actual GPU memory "
                     "depends on the checkpoint and simulator. Multi-node execution is not supported."),
    )
    _arguments(run)
    run.add_argument("--prepared-seed-cache", type=Path, default=DEFAULT_SEEDS)
    run.add_argument("--online-expert-check", action="store_true",
                     help="recheck even if a frozen instruction is present")
    run.add_argument("--no-defer-observations", action="store_true",
                     help="capture every action observation for controlled comparisons")
    run.add_argument("--gpus", default="auto", help="visible GPU IDs, comma-separated, or auto")
    run.add_argument("--tasks", nargs="+", default=ROBOTWIN_TASKS, choices=ROBOTWIN_TASKS, metavar="TASK")
    run.add_argument("--modes", nargs="+", default=DEFAULT_MODES,
                     choices=("clean", "randomized", "demo_clean", "demo_randomized"))
    overrides = run.add_mutually_exclusive_group()
    overrides.add_argument("--seeds", help="debug seeds, comma-separated")
    overrides.add_argument("--seed-range", help="debug seeds, START:END (END exclusive)")
    overrides.add_argument("--seed-file", type=Path, help="JSON array of debug seeds")
    run.add_argument("--result-root", type=Path)
    run.add_argument("--resume", action="store_true", help="resume the frozen campaign in --result-root")
    run.add_argument("--server-python", default=sys.executable)
    run.add_argument("--client-python", default=sys.executable)
    run.add_argument("--skip-render-check", action="store_true", help="skip renderer probe after separate verification")
    run.add_argument("--dry-run", action="store_true", help="validate and count without launching processes")
    submit = commands.add_parser("submit", help="submit one single-node multi-GPU AIDI job")
    _arguments(submit)
    submit.add_argument("--queue", help="explicit queue; defaults to AIDC, or the debug queue with --debug")
    submit.add_argument("--debug", action="store_true",
                        help="limit to 240 minutes; default to the debug queue unless --queue is set")
    submit.add_argument("--image", default=ROBOTWIN_IMAGE)
    submit.add_argument("--run-name", required=True)
    submit.add_argument("--directory", type=Path, required=True)
    submit.add_argument("--tasks", nargs="+", choices=ROBOTWIN_TASKS)
    submit.add_argument("--modes", nargs="+", choices=("clean", "randomized", "demo_clean", "demo_randomized"))
    submit.add_argument("--seeds", help="explicit seeds for a bounded smoke run")
    submit.add_argument("--prepared-seed-cache", type=Path,
                        help="required for full campaigns; snapshot an expert-verified seed and instruction cache")
    submit.add_argument("--online-expert-check", action="store_true")
    submit.add_argument("--no-defer-observations", action="store_true")
    submit.add_argument("--dry-run", action="store_true", help="print submission specification, do not submit")
    cache = commands.add_parser("build-cache", help="expert-screen seeds and freeze instructions once")
    cache.add_argument("--seed-cache", type=Path, default=DEFAULT_SEEDS)
    cache.add_argument("--result-root", type=Path, required=True)
    cache.add_argument("--gpus", default="auto")
    cache.add_argument("--clients-per-gpu", type=int, default=4)
    cache.add_argument("--tasks", nargs="+", default=ROBOTWIN_TASKS, choices=ROBOTWIN_TASKS)
    cache.add_argument("--modes", nargs="+", default=DEFAULT_MODES,
                       choices=("clean", "randomized", "demo_clean", "demo_randomized"))
    cache.add_argument("--seeds", help="comma-separated seeds for a small diagnostic build")
    cache.add_argument("--seed-policy", choices=("strict", "hwm_fallback"), default="strict")
    cache.add_argument("--cached-seed-max-retries", type=int, default=3)
    cache.add_argument("--episode-shard-size", type=int, default=10)
    cache.add_argument("--runtime", default="/opt/RoboTwin")
    cache.add_argument("--client-python", default=sys.executable)
    cache.add_argument("--skip-render-check", action="store_true")
    cache.add_argument("--resume", action="store_true")
    cache.add_argument("--resume-fallback-failed", action="store_true",
                       help="patch only incomplete strict entries using HWM fallback")
    cache.add_argument("--resume-inspection-root", type=Path,
                       help="local receipt copy to inspect when using --submit --dry-run")
    cache.add_argument("--output-file", type=Path, help="publish completed cache to this existing directory")
    cache.add_argument("--submit", action="store_true", help="submit one single-node cache build")
    cache.add_argument("--run-name")
    cache.add_argument("--directory", type=Path, help="new private submission snapshot directory")
    cache.add_argument("--queue", default="project-5090-robot-lab-bcloud-bj")
    cache.add_argument("--debug", action="store_true", help="use the 240-minute debug queue")
    cache.add_argument("--gpus-per-node", type=int, default=8)
    cache.add_argument("--image", default=ROBOTWIN_IMAGE)
    cache.add_argument("--dry-run", action="store_true")
    report = commands.add_parser("report", help="render a campaign summary as Markdown")
    report.add_argument("summary", type=Path)
    report.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "report":
        from evaluation.simulation.core.report import write_report

        write_report(args.summary, args.output or args.summary.with_suffix(".md"))
        return
    if args.command == "build-cache":
        try:
            if (args.clients_per_gpu <= 0 or args.episode_shard_size <= 0
                    or args.cached_seed_max_retries < 0):
                parser.error("client count and shard size must be positive; retries must be nonnegative")
            seed_cache = load_seed_cache(args.seed_cache)
            seeds = [int(value) for value in args.seeds.split(",")] if args.seeds else None
            manifest = build_manifest(seed_cache, tasks=args.tasks, modes=args.modes, seeds=seeds,
                                      shard_size=args.episode_shard_size, seed_policy=args.seed_policy)
            settings = _cache_settings(args, seed_cache, manifest)
            if args.resume_fallback_failed and not args.resume:
                parser.error("--resume-fallback-failed requires --resume")
            if args.resume_fallback_failed and args.seed_policy != "strict":
                parser.error("--resume-fallback-failed requires the original strict seed policy")
            if args.submit:
                if not args.run_name or args.directory is None or args.output_file is None:
                    parser.error("--submit requires --run-name, --directory and --output-file")
                if args.gpus_per_node <= 0:
                    parser.error("--gpus-per-node must be positive")
                from evaluation.simulation.runners.submit import submit_cache

                print(json.dumps(submit_cache(args), ensure_ascii=False))
                return
            if args.dry_run:
                result = {"episodes": len(manifest["episodes"]), "shards": len(manifest["shards"]),
                          "clients_per_gpu": args.clients_per_gpu, "simulation_started": False}
                if args.resume_fallback_failed:
                    from evaluation.simulation.runners.cache import inspect_resume
                    result.update(inspect_resume(args.result_root, manifest, settings))
                print(json.dumps(result))
                return
            gpus = _visible_gpus(args.gpus)
            if not gpus or len(set(gpus)) != len(gpus) or any(not gpu for gpu in gpus):
                parser.error("--gpus must identify distinct visible GPUs")
            from evaluation.simulation.runners.cache import build_cache
            from evaluation.simulation.runners.renderer import preflight_renderer

            result = build_cache(args.result_root, manifest, settings, gpus, clients_per_gpu=args.clients_per_gpu,
                                 resume=args.resume, client_python=args.client_python,
                                 preflight=None if args.skip_render_check else preflight_renderer,
                                 output_file=args.output_file, resume_fallback_failed=args.resume_fallback_failed)
            print(json.dumps(result, ensure_ascii=False))
            if result["failed"]:
                raise SystemExit(1)
            return
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
    if args.nodes != 1:
        parser.error("multi-node receipt collection is not yet supported; use --nodes 1")
    if (args.clients_per_gpu <= 0 or args.steps <= 0 or args.execute_horizon <= 0
            or args.max_batch_size <= 0 or args.batch_wait_ms < 0
            or args.cached_seed_max_retries < 0 or args.episode_shard_size <= 0
            or (args.gpus_per_node is not None and args.gpus_per_node <= 0)):
        parser.error("GPU/client counts and inference steps must be positive; retries must be nonnegative")
    if args.command == "submit":
        from evaluation.simulation.runners.submit import submit_campaign

        try:
            print(json.dumps(submit_campaign(args), ensure_ascii=False))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    try:
        seeds = None
        if args.seeds is not None:
            seeds = [int(value) for value in args.seeds.split(",")]
        elif args.seed_range is not None:
            start, end = args.seed_range.split(":")
            seeds = list(range(int(start), int(end)))
        elif args.seed_file is not None:
            seeds = json.loads(args.seed_file.read_text(encoding="utf-8"))
        seed_limit = None
        if args.preset:
            if seeds is not None or list(args.tasks) != list(ROBOTWIN_TASKS) or list(args.modes) != list(DEFAULT_MODES):
                parser.error("presets cannot be combined with explicit tasks, modes or seeds")
        if args.preset in SMOKE_PRESETS:
            count, seed_limit = SMOKE_PRESETS[args.preset]
            args.tasks = ROBOTWIN_TASKS[:count]
        manifest = None if args.resume and not args.dry_run else build_manifest(
            load_seed_cache(args.prepared_seed_cache), tasks=args.tasks, modes=args.modes,
            seeds=seeds, shard_size=args.episode_shard_size, seed_policy=args.seed_policy,
            seed_limit=seed_limit)
        if args.dry_run:
            gpus = "auto" if args.gpus == "auto" else args.gpus.split(",")
            print(json.dumps({"checkpoint": args.checkpoint, "seed_policy": manifest["seed_policy"],
                              "episodes": len(manifest["episodes"]), "shards": len(manifest["shards"]),
                              "episode_shard_size": manifest["shard_size"], "gpus": gpus,
                              "clients_per_gpu": args.clients_per_gpu, "nodes": args.nodes,
                              "max_batch_size": args.max_batch_size, "batch_wait_ms": args.batch_wait_ms,
                              "gpus_per_node": args.gpus_per_node, "example_episode": manifest["episodes"][0],
                              "simulation_started": False}, ensure_ascii=False))
            return
        if args.resume and args.result_root is None:
            parser.error("--resume requires --result-root")
        if args.resume and seeds is not None:
            parser.error("--resume reuses its frozen seeds; do not provide seed overrides")
        if args.resume:
            frozen = json.loads((args.result_root / "manifest.json").read_text())
            if frozen["seed_policy"] != args.seed_policy:
                parser.error("--seed-policy differs from the frozen campaign")
        gpus = _visible_gpus(args.gpus)
        if not gpus or len(set(gpus)) != len(gpus) or any(not gpu for gpu in gpus):
            parser.error("--gpus must identify distinct visible GPUs")
        if args.gpus_per_node is not None and len(gpus) != args.gpus_per_node:
            parser.error("visible GPU count does not match --gpus-per-node")
        root = args.result_root or (Path("evaluation/.result/robotwin2") /
                                    (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]))
        settings = {"checkpoint": args.checkpoint, "weights": args.weights, "unnorm_key": args.unnorm_key,
                    "steps": args.steps, "execute_horizon": args.execute_horizon, "runtime": args.runtime,
                    "save_video": args.save_video, "cached_seed_max_retries": args.cached_seed_max_retries,
                    "max_batch_size": args.max_batch_size, "batch_wait_ms": args.batch_wait_ms}
        if args.online_expert_check:
            settings["online_expert_check"] = True
        if args.no_defer_observations:
            settings["defer_observations"] = False
        from evaluation.simulation.runners.campaign import run_campaign
        from evaluation.simulation.runners.renderer import preflight_renderer

        result = run_campaign(root, manifest, settings, gpus, clients_per_gpu=args.clients_per_gpu,
                              resume=args.resume, cached_seed_max_retries=args.cached_seed_max_retries,
                              server_python=args.server_python, client_python=args.client_python,
                              preflight=None if args.skip_render_check else preflight_renderer)
        print(json.dumps({"result_root": str(root), **result}, ensure_ascii=False))
        if result["status"] != "complete":
            raise SystemExit(1)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
