"""CPU-only RoboTwin and websocket client fixture. Last modified: 2026-11-22."""

import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from deployment.model_server.protocol import PolicyConnection
from evaluation.simulation.benchmarks.robotwin2.shard import evaluate_shard
from evaluation.simulation.runners.shard_queue import ShardQueue


class Task:
    def __init__(self, root, mode):
        self.root, self.mode = root, mode
        self.expert = True
        self.eval_video_path = None
        self.render_freq = 0
        self.plan_success = True
        self.step_lim = 1
        self.cameras = SimpleNamespace()

    def setup_demo(self, *, now_ep_num, seed, is_test, **args):
        self.seed = seed
        if self.expert:
            descriptor = os.open(self.root / "attempts", os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
            os.write(descriptor, f"{seed}\n".encode())
            os.close(descriptor)
            if self.mode == "strict" and seed == 2:
                marker = self.root / "seed2"
                try:
                    marker.mkdir()
                except FileExistsError:
                    pass
                else:
                    raise RuntimeError("mock environment initialization")
            if self.mode == "hwm_fallback" and seed == 12:
                raise RuntimeError("mock expert rejected seed")
            if self.mode == "strict" and seed >= 3:
                while not (self.root / "release").exists():
                    time.sleep(0.05)
        self.take_action_cnt = 0
        self.eval_success = False

    def play_once(self):
        self.expert = False
        return {"info": {}}

    def check_success(self):
        return True

    def close_env(self, **kwargs):
        if self.expert:
            return
        if self.take_action_cnt:
            self.expert = True

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_obs(self):
        return {}


class Model:
    def __init__(self, port):
        self.connection = PolicyConnection("127.0.0.1", port)
        self.client = self.connection

    def start_episode(self, seed):
        self.seed = seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.payload).read_text())
    root = Path(os.environ["UFLOW_MOCK_ROOT"])
    task = Task(root, payload["seed_policy"])
    model = Model(args.port)

    def evaluate(env, current_model, _observation):
        result = current_model.connection.predict_action(
            {"examples": [{}], "episode_seed": current_model.seed, "replan_idx": 0})
        if not result["ok"]:
            raise RuntimeError("mock policy failed")
        descriptor = os.open(root / "inference_seeds", os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        os.write(descriptor, f"{result['data']['seed']}\n".encode())
        os.close(descriptor)
        env.take_action_cnt = 1
        env.eval_success = env.seed != 1

    upstream = SimpleNamespace(np=np, generate_episode_descriptions=lambda *_: [{"unseen": ["mock instruction"]}],
                               eval_function_decorator=lambda _name, function:
                               evaluate if function == "eval" else lambda _model: None)
    try:
        evaluate_shard(task, {"render_freq": 0, "policy_name": "uflow"}, model, upstream,
                       payload["episodes"], ShardQueue(payload["queue_root"], []),
                       worker=payload["worker"], count=payload["count"],
                       seed_policy=payload["seed_policy"], all_episodes=payload["all_episodes"],
                       used_seeds=payload["used_seeds"], fallback_seed_start=payload["fallback_seed_start"],
                       cached_seed_max_retries=payload["cached_seed_max_retries"])
    finally:
        model.connection.close()


if __name__ == "__main__":
    main()
