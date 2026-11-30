"""Screen a claimed shard and freeze its deterministic instructions."""

import json
import os
import sys
import time
from pathlib import Path

import eval_policy as upstream

from evaluation.simulation.benchmarks.robotwin2.environment import local_embodiment
from evaluation.simulation.benchmarks.robotwin2.episode import episode_instruction
from evaluation.simulation.benchmarks.robotwin2.expert import fix_clutter_bounds
from evaluation.simulation.runners.shard_queue import ShardQueue


class InstructionGenerationError(RuntimeError):
    pass


def screen_episode(task, args, episode, episode_index):
    start = time.perf_counter()
    active = False
    try:
        active = True
        task.setup_demo(now_ep_num=episode_index, seed=episode["seed"], is_test=True, **args)
        info = task.play_once()
        if not task.plan_success or not task.check_success():
            raise RuntimeError(f"expert_check failed: plan_success={task.plan_success}")
        try:
            instruction = episode_instruction(upstream, episode, info["info"])
        except Exception as error:
            raise InstructionGenerationError(f"instruction generation failed for {episode['task']}") from error
    finally:
        if active:
            task.close_env(clear_cache=True)
    return {"status": "success", "instruction": instruction, "seconds": time.perf_counter() - start}


def screen_shard(task, args, episodes, queue, payload):
    args["eval_mode"] = True
    args["render_freq"] = 0
    used = set(payload["used_seeds"])
    reserved = set(payload["settings"]["reserved"][f'{episodes[0]["mode"]}/{episodes[0]["task"]}'])
    fallback = payload["fallback_seed_start"]
    fallback_end = fallback + 1000000
    for episode in episodes:
        planned = episode["seed"]
        candidate = planned
        failures = []
        while True:
            current = {**episode, "seed": candidate}
            try:
                result = screen_episode(task, args, current, episode["shard_episode_index"])
            except InstructionGenerationError:
                raise
            except (Exception, SystemExit) as error:
                failures.append({"seed": candidate, "error": f"{type(error).__name__}: {error}"})
                print(json.dumps({"screen_failure": failures[-1]}, ensure_ascii=False), flush=True)
                if sum(item["seed"] == candidate for item in failures) <= payload["cached_seed_max_retries"]:
                    continue
                if payload["seed_policy"] != "hwm_fallback":
                    result = {"status": "env_error", "error": failures[-1]["error"]}
                    break
                while fallback in reserved or fallback in used:
                    fallback += 1
                if fallback >= fallback_end:
                    raise RuntimeError("exhausted isolated fallback seed range")
                candidate = fallback
                fallback += 1
                continue
            used.add(candidate)
            break
        receipt_episode = {key: value for key, value in episode.items() if key != "model_seed"}
        queue.write_receipt(payload["worker"], episode["shard_id"],
                            {**receipt_episode, **result, "planned_seed": planned, "actual_seed": candidate,
                             "failures": failures})


def evaluate(task_name, task_env, args, model, st_seed, *, test_num=100,
             video_size=None, instruction_type=None):
    payload = json.loads(os.environ["UFLOW_ROBOTWIN_SHARD"])
    local_embodiment(args, Path(os.environ["ROBOTWIN_EVAL_RESULT_ROOT"]))
    from envs._base_task import Base_Task

    fix_clutter_bounds(Base_Task)
    screen_shard(task_env, args, payload["episodes"], ShardQueue(payload["queue_root"], []), payload)
    return 0, 0


def main():
    original = upstream.eval_function_decorator
    upstream.eval_function_decorator = lambda policy, name: (
        (lambda args: None) if policy == "uflow" and name == "get_model" else original(policy, name))
    upstream.eval_policy = evaluate
    upstream.main(upstream.parse_args_and_config())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
