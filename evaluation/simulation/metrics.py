"""Strict episode-level success metrics; never merge these with VQA accuracy."""

import math
from collections import defaultdict


def summarize_episodes(rows, *, expected_episodes):
    if type(expected_episodes) is not int or expected_episodes <= 0 or len(rows) != expected_episodes:
        raise ValueError("missing or extra planned simulation episodes")
    grouped, identities, benchmarks = defaultdict(list), set(), set()
    for row in rows:
        identity = (row["benchmark"], row["task"], row["episode"])
        if (row.get("category") != "simulation" or identity in identities or type(row["success"]) is not bool
                or type(row["seed"]) is not int or type(row["episode"]) is not int or row["episode"] < 0
                or type(row["steps"]) is not int or row["steps"] < 0
                or not math.isfinite(row["elapsed_seconds"]) or row["elapsed_seconds"] < 0
                or (row.get("error") and row["success"])):
            raise ValueError("invalid, duplicate or non-simulation episode")
        identities.add(identity)
        benchmarks.add(row["benchmark"])
        grouped[row["task"]].append(row)
    if len(benchmarks) != 1:
        raise ValueError("summarize one benchmark at a time")

    def summarize(items):
        return {"episodes": len(items), "successes": sum(row["success"] for row in items),
                "success_rate": sum(row["success"] for row in items) / len(items),
                "errors": sum(bool(row.get("error")) for row in items),
                "mean_steps": sum(row["steps"] for row in items) / len(items),
                "mean_elapsed_seconds": sum(row["elapsed_seconds"] for row in items) / len(items)}

    tasks = {task: summarize(items) for task, items in sorted(grouped.items())}
    return {"category": "simulation", "benchmark": next(iter(benchmarks)), **summarize(rows),
            "task_macro_success_rate": sum(task["success_rate"] for task in tasks.values()) / len(tasks),
            "tasks": tasks}
