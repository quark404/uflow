"""Run the HWM cached-seed driver with local RoboTwin asset paths."""

import contextlib
import importlib.util
import os
import random
import sys
from pathlib import Path

import eval_policy as upstream

from evaluation.simulation.scripts.robotwin2_smoke_driver import local_embodiment


class FixedSeedOutput:
    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        written = self.stream.write(text)
        if any(marker in text for marker in ("[SEED_FALLBACK]", "[CACHED_SEED_SKIP]", "[EPISODE_SKIP]")):
            self.stream.flush()
            raise SystemExit("fixed RoboTwin seed was skipped; benchmark aborted without a score")
        return written

    def flush(self):
        self.stream.flush()


def deterministic_descriptions(generate, seed):
    def wrapped(*args, **kwargs):
        state = random.getstate()
        try:
            random.seed(seed)
            return generate(*args, **kwargs)
        finally:
            random.setstate(state)

    return wrapped


def main():
    driver = Path(os.environ["UFLOW_ROBOTWIN_CACHED_DRIVER"])
    spec = importlib.util.spec_from_file_location("uflow_hwm_cached_driver", driver)
    cached = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cached)
    instruction_seed = os.environ.get("UFLOW_ROBOTWIN_INSTRUCTION_SEED")
    if instruction_seed is not None:
        upstream.generate_episode_descriptions = deterministic_descriptions(
            upstream.generate_episode_descriptions, int(instruction_seed))

    def evaluate(task_name, task_env, args, model, st_seed, **kwargs):
        if Path(args["left_robot_file"]).resolve() != Path(args["right_robot_file"]).resolve():
            raise ValueError("local RoboTwin asset adapter requires one shared dual-arm embodiment")
        local_embodiment(args, Path(os.environ["ROBOTWIN_EVAL_RESULT_ROOT"]))
        fixed_instruction = os.environ.get("UFLOW_ROBOTWIN_INSTRUCTION")
        if fixed_instruction is not None:
            original_set_instruction = task_env.set_instruction

            def set_instruction(instruction):
                print(f"[POLICY_ORIGINAL_INSTRUCTION] {instruction}", flush=True)
                return original_set_instruction(instruction=fixed_instruction)

            task_env.set_instruction = set_instruction
        with contextlib.redirect_stdout(FixedSeedOutput(sys.stdout)):
            return cached.eval_policy(task_name, task_env, args, model, st_seed, **kwargs)

    upstream.eval_policy = evaluate
    upstream.main(upstream.parse_args_and_config())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
