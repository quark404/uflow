"""Evaluate LIBERO or the installed LIBERO-plus replacement against a policy server."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from evaluation.outputs import writable_output_path
from evaluation.simulation.core.metrics import summarize_episodes
from .adapter import ModelClient


MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
             "libero_10": 520, "libero_90": 400}
PLUS_MAX_STEPS = {"libero_spatial": 600, "libero_object": 600, "libero_goal": 600, "libero_10": 700}
CATEGORIES = ("Objects Layout", "Camera Viewpoints", "Robot Initial States", "Language Instructions",
              "Light Conditions", "Background Textures", "Sensor Noise")
STANDARD_COUNTS = {name: 90 if name == "libero_90" else 10 for name in MAX_STEPS}
PLUS_COUNTS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}


def build_plan(suites, benchmark, episodes, classification=None, *, category=None, task_ids=None):
    if benchmark not in ("libero", "libero-plus") or type(episodes) is not int or not 1 <= episodes <= 10000:
        raise ValueError("select a benchmark and a positive episode count")
    if category is not None and (benchmark != "libero-plus" or category not in CATEGORIES):
        raise ValueError("perturbation category requires LIBERO-plus")
    plan = []
    for name, suite in suites.items():
        if name not in (PLUS_MAX_STEPS if benchmark == "libero-plus" else MAX_STEPS):
            raise ValueError(f"unsupported suite {name} for {benchmark}")
        entries = classification.get(name) if benchmark == "libero-plus" and classification is not None else None
        if benchmark == "libero-plus":
            if not isinstance(entries, list) or len(entries) != suite.n_tasks:
                raise ValueError(f"{name}: LIBERO-plus classification does not match installed suite")
            for i, entry in enumerate(entries):
                if (entry.get("id") != i + 1 or entry.get("name") != suite.get_task(i).name
                        or entry.get("category") not in CATEGORIES
                        or entry.get("difficulty_level") not in (None, 1, 2, 3, 4, 5)):
                    raise ValueError(f"{name}: LIBERO-plus classification mismatch at task {i}")
        for task_id in range(suite.n_tasks):
            entry = entries[task_id] if entries is not None else None
            if task_ids is not None and task_id not in task_ids:
                continue
            if category is not None and entry["category"] != category:
                continue
            task = suite.get_task(task_id)
            for episode in range(episodes):
                row = {"benchmark": benchmark, "mode": name, "task": f"{name}/{task_id}",
                       "task_id": task_id, "task_name": task.name, "instruction": task.language,
                       "episode": episode}
                if entry is not None:
                    row.update(perturbation=entry["category"], difficulty_level=entry["difficulty_level"])
                plan.append(row)
    if not plan:
        raise ValueError("task/category selection is empty")
    return plan


def run_episode(env, model, initial_state, instruction, max_steps, wait_steps, episode_seed):
    model.reset(episode_seed=episode_seed)
    env.reset()
    observation = env.set_init_state(initial_state)
    model.validate_env(env, observation)
    for _ in range(wait_steps):
        observation, _, _, _ = env.step([0.0] * 6 + [-1.0])
    for step in range(1, max_steps + 1):
        observation, _, done, _ = env.step(model.step(observation, instruction).tolist())
        if done:
            return True, step
    return False, max_steps


def run_plan(plan, suites, model, make_env, output, *, seed, wait_steps, max_steps):
    np.random.seed(seed)
    rows = []
    index = 0
    while index < len(plan):
        first = plan[index]
        suite = suites[first["mode"]]
        task = suite.get_task(first["task_id"])
        initial_states = suite.get_task_init_states(first["task_id"])
        end = index
        while end < len(plan) and plan[end]["task"] == first["task"]:
            end += 1
        if any(item["episode"] >= len(initial_states) for item in plan[index:end]):
            raise ValueError(f'{first["task"]}: insufficient fixed initial states')
        env = make_env(task)
        try:
            env.seed(seed)
            for item in plan[index:end]:
                start = time.monotonic()
                suite_index = list(MAX_STEPS).index(item["mode"])
                episode_seed = seed * 1_000_000_000 + suite_index * 100_000_000 + item["task_id"] * 10_000 + item["episode"]
                success, steps = run_episode(env, model, initial_states[item["episode"]], item["instruction"],
                                             max_steps[item["mode"]], wait_steps, episode_seed)
                row = {**item, "category": "simulation", "seed": seed, "success": bool(success),
                       "steps": steps, "elapsed_seconds": time.monotonic() - start}
                rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
        finally:
            env.close()
        index = end
    return rows


def summarize_plan(rows, plan):
    identity = lambda row: (row["benchmark"], row["mode"], row["task"], row["episode"])
    if len(rows) != len(plan) or {identity(row) for row in rows} != {identity(item) for item in plan}:
        raise ValueError("episode receipts do not match the planned evaluation")
    result = summarize_episodes(rows, expected_episodes=len(plan))
    if rows[0]["benchmark"] == "libero-plus":
        def grouped_counts(episodes, key):
            groups = {}
            for row in episodes:
                value = row[key] if row[key] is not None else "unclassified"
                groups.setdefault(str(value), []).append(row)
            summaries = {}
            for value, items in sorted(groups.items()):
                summary = summarize_episodes(items, expected_episodes=len(items))
                summaries[value] = {field: summary[field] for field in
                                    ("episodes", "completed", "successes", "success_rate", "errors")}
            return summaries

        result["perturbations"] = grouped_counts(rows, "perturbation")
        result["difficulties"] = grouped_counts(rows, "difficulty_level")
        result["suite_perturbations"] = {
            suite: grouped_counts([row for row in rows if row["mode"] == suite], "perturbation")
            for suite in result["modes"]
        }
    return result


def load_runtime(names, variant):
    """Load exactly one installed LIBERO variant and its immutable suite metadata."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suites = {name: benchmark.get_benchmark_dict()[name]() for name in names}
    counts = PLUS_COUNTS if variant == "libero-plus" else STANDARD_COUNTS
    for name, suite in suites.items():
        if suite.n_tasks != counts[name]:
            raise ValueError(f"{name} has {suite.n_tasks} tasks, expected {counts[name]}; check installed LIBERO variant")
    classification = None
    if variant == "libero-plus":
        path = Path(benchmark.__file__).with_name("task_classification.json")
        if not path.is_file():
            raise ValueError("installed LIBERO-plus task_classification.json is missing")
        classification = json.loads(path.read_text(encoding="utf-8"))

    def make_env(task):
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        return OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)

    return suites, classification, make_env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("libero", "libero-plus"), default="libero")
    parser.add_argument("--suite", choices=(*MAX_STEPS, "all"), default="libero_goal")
    parser.add_argument("--unnorm-key", required=True)
    parser.add_argument("--action-contract", choices=("auto", "delta_7d", "eef8_abs_qcont"), default="auto",
                        help="require the selected server metadata contract (never overrides metadata)")
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5694)
    parser.add_argument("--episodes", type=int, help="default: 50 for LIBERO, 1 for LIBERO-plus")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wait-steps", type=int, help="default: 10 for LIBERO, 30 for LIBERO-plus")
    parser.add_argument("--execute-horizon", type=int)
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--task-ids", type=int, nargs="+", help="zero-based diagnostic subset")
    args = parser.parse_args(argv)
    episodes = args.episodes if args.episodes is not None else (1 if args.benchmark == "libero-plus" else 50)
    wait_steps = args.wait_steps if args.wait_steps is not None else (30 if args.benchmark == "libero-plus" else 10)
    if not 1 <= episodes <= 10000 or wait_steps < 0 or not 0 <= args.seed < 9_000_000_000 or (args.task_ids and min(args.task_ids) < 0):
        parser.error("episodes must be positive; wait steps, seed and task IDs must be nonnegative")
    if args.category and args.benchmark != "libero-plus":
        parser.error("--category requires --benchmark libero-plus")
    budgets = PLUS_MAX_STEPS if args.benchmark == "libero-plus" else MAX_STEPS
    names = list(PLUS_MAX_STEPS) if args.suite == "all" else [args.suite]
    if any(name not in budgets for name in names):
        parser.error("LIBERO-plus supports only spatial, object, goal and 10")
    try:
        suites, classification, make_env = load_runtime(names, args.benchmark)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.task_ids and any(task_id >= suite.n_tasks for suite in suites.values() for task_id in args.task_ids):
        parser.error("task ID exceeds suite size")
    try:
        plan = build_plan(suites, args.benchmark, episodes, classification, category=args.category,
                          task_ids=set(args.task_ids) if args.task_ids else None)
        root = writable_output_path(args.result_root)
        model = ModelClient(args.host, args.port, unnorm_key=args.unnorm_key, execute_horizon=args.execute_horizon,
                            action_contract=args.action_contract)
        try:
            root.mkdir(parents=True, exist_ok=False)
            manifest = {"settings": {**vars(args), "episodes": episodes, "wait_steps": wait_steps,
                                     "max_steps": {name: budgets[name] for name in names}},
                        "policy_metadata": model.client.metadata,
                        "full_task_coverage_of_selected_suites": (args.category is None and args.task_ids is None),
                        "episodes": plan}
            with (root / "manifest.json").open("x", encoding="utf-8") as out:
                json.dump(manifest, out, ensure_ascii=False, indent=2, allow_nan=False)
            with (root / "episodes.jsonl").open("x", encoding="utf-8") as out:
                rows = run_plan(plan, suites, model, make_env, out, seed=args.seed,
                                wait_steps=wait_steps, max_steps=budgets)
            report = summarize_plan(rows, plan)
            with (root / "summary.json").open("x", encoding="utf-8") as out:
                json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        finally:
            model.close()
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
