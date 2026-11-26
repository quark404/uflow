"""Execute a shard and persist each result independently."""

from evaluation.simulation.benchmarks.robotwin2.episode import run_episode


def evaluate_shard(task, args, model, upstream, episodes, queue, *, worker, count, video_size=None,
                   seed_policy="strict", all_episodes=None, used_seeds=(), fallback_seed_start=None,
                   cached_seed_max_retries=3, worker_startup=0.0, online_expert_check=False,
                   defer_observations=True):
    task.suc = task.test_num = 0
    cached = [row["seed"] for row in (all_episodes or episodes)]
    used = set(used_seeds)
    failures = queue.fallback_failures(episodes[0]["shard_id"]) if seed_policy == "hwm_fallback" else {}
    fallback = fallback_seed_start
    for episode in episodes:
        attempt_timings = {}
        while True:
            if seed_policy == "strict":
                actual_seed = episode["seed"]
            else:
                actual_seed = next((seed for seed in cached
                                    if seed not in used
                                    and failures.get(str(seed), 0) <= cached_seed_max_retries), None)
                if actual_seed is None:
                    while fallback in used or fallback in cached or str(fallback) in failures:
                        fallback += 1
                    actual_seed = fallback
                    fallback += 1
            actual_episode = {**episode, "seed": actual_seed, "model_seed": actual_seed}
            if actual_seed != episode["seed"]:
                actual_episode.pop("instruction", None)
            try:
                result = run_episode(task, args, model, upstream, actual_episode,
                                     episode_index=episode["shard_episode_index"], count=count,
                                     video_size=video_size,
                                     online_expert_check=online_expert_check or seed_policy == "hwm_fallback",
                                     defer_observations=defer_observations)
            except (Exception, SystemExit) as error:
                result = {"status": "execution_error", "error_phase": "episode", "instruction": None,
                          "error": f"{type(error).__name__}: {error}"}
            for name, value in result.get("timings", {}).items():
                previous = attempt_timings.get(name, 0.0)
                attempt_timings[name] = (
                    previous + value if previous is not None and value is not None else None)
            if (seed_policy == "hwm_fallback" and result["status"] == "env_error"
                    and result.get("error_phase") == "expert"):
                key = str(actual_seed)
                failures[key] = failures.get(key, 0) + 1
                queue.record_fallback_failure(episode["shard_id"], failures)
                continue
            if attempt_timings:
                attempt_timings["t_worker_startup"] += worker_startup
                result["timings"] = attempt_timings
                worker_startup = 0.0
            result.update(seed=episode["seed"], planned_seed=episode["seed"],
                          actual_seed=actual_seed, model_seed=actual_episode["model_seed"])
            queue.write_receipt(worker, episode["shard_id"], {**episode, **result})
            if result["status"] in ("success", "policy_fail", "execution_error"):
                used.add(actual_seed)
            break
        if result["status"] in ("success", "policy_fail"):
            task.test_num += 1
            task.suc += result["status"] == "success"
        if seed_policy == "hwm_fallback" and result["status"] == "env_error":
            break
    return task.suc
