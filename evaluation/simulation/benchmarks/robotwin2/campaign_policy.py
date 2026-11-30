"""Runtime bridge for a campaign shard."""

import json
import os
import sys
import time
from pathlib import Path

import eval_policy as upstream

from evaluation.simulation.benchmarks.robotwin2.environment import local_embodiment
from evaluation.simulation.benchmarks.robotwin2.expert import fix_clutter_bounds
from evaluation.simulation.benchmarks.robotwin2.shard import evaluate_shard
from evaluation.simulation.runners.shard_queue import ShardQueue


def evaluate(task_name, task_env, args, model, st_seed, *, test_num=100,
             video_size=None, instruction_type=None):
    payload = json.loads(os.environ["UFLOW_ROBOTWIN_SHARD"])
    episodes = payload["episodes"]
    if (not episodes
            or any(row["task"] != task_name or row["mode"] != args["task_config"]
                   or row["instruction_type"] != instruction_type for row in episodes)):
        raise ValueError("shard does not match the simulator protocol")
    local_embodiment(args, Path(os.environ["ROBOTWIN_EVAL_RESULT_ROOT"]))
    from envs._base_task import Base_Task

    fix_clutter_bounds(Base_Task)
    queue = ShardQueue(payload["queue_root"], [])
    started = float(os.environ.get("UFLOW_CLIENT_PROCESS_START", time.monotonic()))
    worker_startup = max(0.0, time.monotonic() - started)
    try:
        successes = evaluate_shard(task_env, args, model, upstream, episodes, queue,
                                   worker=payload["worker"], count=payload["count"],
                                   video_size=video_size, seed_policy=payload["seed_policy"],
                                   all_episodes=payload["all_episodes"], used_seeds=payload["used_seeds"],
                                   fallback_seed_start=payload["fallback_seed_start"],
                                   cached_seed_max_retries=payload["cached_seed_max_retries"],
                                   worker_startup=worker_startup,
                                   online_expert_check=payload.get("settings", {}).get("online_expert_check", False),
                                   defer_observations=payload.get("settings", {}).get("defer_observations", True))
    finally:
        model.close()
    return episodes[-1]["seed"] + 1, successes


def main():
    upstream.eval_policy = evaluate
    upstream.main(upstream.parse_args_and_config())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
