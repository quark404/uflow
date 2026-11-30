"""Build a frozen, interleaved RoboTwin episode manifest."""

import json
from pathlib import Path

from evaluation.simulation.benchmarks.robotwin2.run import ROBOTWIN_TASKS


DEFAULT_SEEDS = Path(__file__).resolve().parents[1] / "benchmarks/robotwin2/robotwin2_100seeds.json"
DEFAULT_MODES = ("demo_clean", "demo_randomized")
SMOKE_PRESETS = {"local-smoke": (2, 2), "cluster-smoke": (4, 10)}
MODE_NAMES = {"clean": "demo_clean", "randomized": "demo_randomized",
              "demo_clean": "demo_clean", "demo_randomized": "demo_randomized"}


def load_seed_cache(path=DEFAULT_SEEDS):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen RoboTwin 100-seed cache: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_manifest(cache, *, tasks=ROBOTWIN_TASKS, modes=DEFAULT_MODES,
                   seeds=None, shard_size=10, seed_policy="strict", base_seed=0, seed_limit=None):
    tasks = list(tasks)
    try:
        modes = [MODE_NAMES[mode] for mode in modes]
    except KeyError as error:
        raise ValueError(f"Unknown RoboTwin mode: {error.args[0]}") from error
    if (not tasks or not modes or len(set(tasks)) != len(tasks) or len(set(modes)) != len(modes)
            or shard_size <= 0 or type(base_seed) is not int or base_seed < 0
            or seed_policy not in ("strict", "hwm_fallback")):
        raise ValueError("Invalid task, mode, shard size or seed policy")
    if seeds is not None:
        seeds = list(seeds)
        if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Seed override must contain distinct nonnegative integers")

    groups, problems = {}, []
    for mode in modes:
        for task in tasks:
            key = f"{mode}/{task}"
            entries = cache.get("tasks", {}).get(key)
            if not isinstance(entries, list):
                problems.append(f"{key}: missing seed list")
                continue
            if len(entries) != 100 and not (seeds is not None and cache.get("partial")):
                problems.append(f"{key}: expected 100 seeds, found {len(entries)}")
            valid, seen = [], set()
            for index, item in enumerate(entries):
                seed = item.get("seed") if isinstance(item, dict) else item
                if type(seed) is not int or seed < 0 or seed in seen:
                    problems.append(f"{key}[{index}]: invalid or duplicate seed {seed!r}")
                    continue
                if isinstance(item, dict) and (not isinstance(item.get("instruction"), str)
                                               or not item["instruction"].strip()):
                    problems.append(f"{key}[{index}]: missing frozen instruction")
                    continue
                seen.add(seed)
                valid.append({"seed": seed, "cache_index": index,
                              **({"instruction": item["instruction"]} if isinstance(item, dict) else {}),
                              **({"cache_planned_seed": item["planned_seed"]}
                                 if isinstance(item, dict) and "planned_seed" in item else {})})
            if seeds is not None:
                by_seed = {entry["seed"]: entry for entry in valid}
                valid = [by_seed.get(seed, {"seed": seed, "cache_index": -1}) for seed in seeds]
            elif seed_limit is not None:
                valid = valid[:seed_limit]
            groups[(mode, task)] = valid
    if problems:
        raise ValueError("Invalid RoboTwin seed cache:\n" + "\n".join(problems))

    episodes, shards = [], []
    max_count = max(len(entries) for entries in groups.values())
    for start in range(0, max_count, shard_size):
        for mode in modes:
            for task in tasks:
                entries = groups[(mode, task)][start:start + shard_size]
                if not entries:
                    continue
                shard_id = len(shards)
                shards.append({"id": shard_id, "mode": mode, "task": task,
                               "shard_index": start // shard_size, "offset": start,
                               "count": len(entries), "cache_indices": [entry["cache_index"] for entry in entries],
                               "fallback_seed_start": 100000 * (1 + base_seed) + shard_id * 1000000})
                episodes.extend({"mode": mode, "task": task, "seed": entry["seed"],
                                 "instruction_type": "unseen",
                                 "instruction_protocol": "hwm_runtime_numpy_choice",
                                 "instruction_rng": "episode_identity_python_numpy_v1",
                                 "instruction_candidate_limit": 100,
                                 "model_seed": entry["seed"],
                                 "protocol": seed_policy, "shard_id": shard_id,
                                 "shard_episode_index": position, "cache_index": entry["cache_index"],
                                 **({"instruction": entry["instruction"]} if "instruction" in entry else {}),
                                 **({"cache_planned_seed": entry["cache_planned_seed"]}
                                    if "cache_planned_seed" in entry else {})}
                                for position, entry in enumerate(entries))
    cache_seeds = {key: [item["seed"] if isinstance(item, dict) else item for item in entries]
                   for key, entries in cache.get("tasks", {}).items()}
    standard = (seeds is None and seed_limit is None and seed_policy == "strict"
                and set(tasks) == set(ROBOTWIN_TASKS) and set(modes) == set(DEFAULT_MODES)
                and cache_seeds == load_seed_cache().get("tasks"))
    return {"version": 1, "seed_policy": seed_policy, "shard_size": shard_size,
            "standard_protocol": standard,
            "shards": shards, "episodes": episodes}
