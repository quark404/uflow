"""LIBERO task-sharded campaign using the shared controller and receipt ledger."""

import argparse
import json
from pathlib import Path
import sys

from evaluation.simulation.benchmarks.libero.run import (
    MAX_STEPS, PLUS_MAX_STEPS, build_plan, load_runtime,
)
from evaluation.simulation.runners.campaign import _write, run_campaign
from evaluation.simulation.runners.summary import _counts


IMAGES = {"libero": "docker.hobot.cc/imagesys/starvla-libero:v2.1",
          "libero-plus": "docker.hobot.cc/imagesys/starvla-libero-plus:v2.0"}


def manifest_for(plan):
    """One task per shard keeps fixed init-state order and task-local env RNG."""
    shards, episodes, shard_id = [], [], -1
    previous = None
    for item in plan:
        key = (item["mode"], item["task"])
        if key != previous:
            shard_id += 1
            shards.append({"id": shard_id, "mode": item["mode"], "task": item["task"],
                           "count": 0, "fallback_seed_start": 0})
            previous = key
        shards[-1]["count"] += 1
        episodes.append({**item, "seed": item["episode"], "shard_id": shard_id})
    if not episodes or len({(e["mode"], e["task"], e["seed"]) for e in episodes}) != len(episodes):
        raise ValueError("empty or duplicate LIBERO episode plan")
    return {"seed_policy": "strict", "episodes": episodes, "shards": shards}


def summarize(rows, manifest):
    lookup = {(item["mode"], item["task"], item["seed"]): item for item in manifest["episodes"]}
    if len(rows) != len(lookup) or {(r["mode"], r["task"], r["seed"]) for r in rows} != set(lookup):
        raise ValueError("ledger does not match LIBERO manifest")
    enriched = [{**lookup[(r["mode"], r["task"], r["seed"])], **r} for r in rows]
    def groups(items, key):
        grouped = {}
        for row in items:
            value = row.get(key)
            grouped.setdefault(str(value if value is not None else "unclassified"), []).append(row)
        return {value: _counts(grouped[value]) for value in sorted(grouped)}
    result = {**_counts(enriched), "benchmark": enriched[0]["benchmark"],
              "suites": groups(enriched, "mode"), "tasks": groups(enriched, "task")}
    result["success_rate"] = result["success_over_completed"] if result["status"] == "complete" else None
    result["full_task_coverage_of_four_suites"] = manifest.get("full_task_coverage_of_four_suites", False)
    result["default_episode_protocol"] = manifest.get("default_episode_protocol", False)
    if result["benchmark"] == "libero-plus":
        result["perturbations"] = groups(enriched, "perturbation")
        result["difficulties"] = groups(enriched, "difficulty_level")
        result["suite_perturbations"] = {name: groups([r for r in enriched if r["mode"] == name], "perturbation")
                                         for name in result["suites"]}
    return result


def write_reports(root, report):
    for name, summary in report["suites"].items():
        path = root / "suites" / name
        path.mkdir(parents=True, exist_ok=True)
        _write(path / "summary.json", {"benchmark": report["benchmark"], "suite": name, **summary,
               "perturbations": report.get("suite_perturbations", {}).get(name, {})})
        for category, counts in report.get("suite_perturbations", {}).get(name, {}).items():
            category_path = path / "perturbations" / category.lower().replace(" ", "-")
            category_path.mkdir(parents=True, exist_ok=True)
            _write(category_path / "summary.json", {"suite": name, "perturbation": category, **counts})
    for category, counts in report.get("perturbations", {}).items():
        path = root / "perturbations" / category.lower().replace(" ", "-")
        path.mkdir(parents=True, exist_ok=True)
        _write(path / "summary.json", {"benchmark": report["benchmark"], "perturbation": category, **counts})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=tuple(IMAGES), default="libero")
    parser.add_argument("--suite", choices=(*MAX_STEPS, "all"), default="all")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--unnorm-key", required=True)
    parser.add_argument("--action-contract", choices=("auto", "delta_7d", "eef8_abs_qcont"), default="auto",
                        help="require the selected server metadata contract (never overrides metadata)")
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--egl-devices", required=True, help="EGL device IDs corresponding to --gpus (verify device ordering)")
    parser.add_argument("--clients-per-gpu", type=int, default=1)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wait-steps", type=int)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"), default="model")
    parser.add_argument("--execute-horizon", type=int, default=16)
    parser.add_argument("--server-python", default=sys.executable)
    parser.add_argument("--client-python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    budgets = PLUS_MAX_STEPS if args.benchmark == "libero-plus" else MAX_STEPS
    names = list(PLUS_MAX_STEPS) if args.suite == "all" else [args.suite]
    episodes = args.episodes if args.episodes is not None else (1 if args.benchmark == "libero-plus" else 50)
    wait = args.wait_steps if args.wait_steps is not None else (30 if args.benchmark == "libero-plus" else 10)
    gpus = args.gpus.split(",")
    egl = args.egl_devices.split(",")
    if (any(n not in budgets for n in names) or not 1 <= episodes <= 10000 or wait < 0 or not 0 <= args.seed < 9_000_000_000
            or min(args.clients_per_gpu, args.steps, args.execute_horizon) < 1
            or len(gpus) != len(set(gpus)) or not all(gpus) or len(egl) != len(gpus)
            or len(egl) != len(set(egl)) or not all(x.isdecimal() for x in egl)):
        parser.error("invalid suite, GPU/EGL mapping, episode count, or inference settings")
    try:
        suites, classification, _ = load_runtime(names, args.benchmark)
        manifest = manifest_for(build_plan(suites, args.benchmark, episodes, classification))
        manifest["full_task_coverage_of_four_suites"] = args.suite == "all"
        manifest["default_episode_protocol"] = (episodes == (1 if args.benchmark == "libero-plus" else 50)
                                                and wait == (30 if args.benchmark == "libero-plus" else 10))
        settings = {"checkpoint": args.checkpoint, "weights": args.weights, "steps": args.steps,
                    "unnorm_key": args.unnorm_key, "action_contract": args.action_contract,
                    "execute_horizon": args.execute_horizon,
                    "benchmark": args.benchmark, "seed": args.seed, "wait_steps": wait,
                    "max_steps": {name: budgets[name] for name in names}, "max_batch_size": 4,
                    "batch_wait_ms": 15, "gpus": gpus, "egl_devices": egl,
                    "server_python": args.server_python, "client_python": args.client_python}
        if args.dry_run:
            print(json.dumps({"episodes": len(manifest["episodes"]), "shards": len(manifest["shards"]),
                              "gpus": gpus, "simulation_started": False}))
            return
        sim_env = {gpu: {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "MUJOCO_EGL_DEVICE_ID": device}
                   for gpu, device in zip(gpus, egl)}
        report = run_campaign(args.result_root, manifest, settings, gpus, clients_per_gpu=args.clients_per_gpu,
                              server_python=args.server_python, client_python=args.client_python,
                              client_module="evaluation.simulation.benchmarks.libero.worker",
                              worker_module="evaluation.simulation.benchmarks.libero.worker",
                              worker_python=args.client_python, preflight=None,
                              summary_fn=summarize, report_writer=write_reports, simulator_env=sim_env)
        print(json.dumps({"result_root": args.result_root, "status": report["status"],
                          "success": report["success"], "completed": report["completed"],
                          "total": report["total"], "success_over_completed": report["success_over_completed"]},
                         ensure_ascii=False))
        if report["status"] != "complete":
            raise SystemExit(1)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
