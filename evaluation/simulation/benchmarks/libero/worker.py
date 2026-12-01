"""Persistent LIBERO simulator worker: one model connection and task-local shards."""

import argparse
import json
from pathlib import Path

from evaluation.simulation.benchmarks.libero.adapter import ModelClient
from evaluation.simulation.benchmarks.libero.run import load_runtime, run_plan
from evaluation.simulation.runners.shard_queue import ShardQueue


class Receipts:
    def __init__(self, queue, worker, shard):
        self.queue, self.worker, self.shard = queue, worker, shard
        self.completed = set()

    def write(self, text):
        row = json.loads(text)
        episode = row["episode"]
        self.queue.write_receipt(self.worker, self.shard, {
            "mode": row["mode"], "task": row["task"], "seed": episode,
            "status": "success" if row["success"] else "policy_fail",
            "instruction": row["instruction"],
            "timings": {"elapsed_seconds": row["elapsed_seconds"], "steps": row["steps"]}})
        self.completed.add(episode)

    def flush(self):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--client-module", required=True)
    parser.add_argument("--client-python", required=True)
    args = parser.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    settings = plan["settings"]
    suites, _, make_env = load_runtime(list(settings["max_steps"]), settings["benchmark"])
    queue = ShardQueue(plan["root"], [item["id"] for item in plan["work"]])
    shards = {item["id"]: item for item in plan["work"]}
    model = ModelClient("127.0.0.1", args.port, unnorm_key=settings["unnorm_key"],
                        execute_horizon=settings["execute_horizon"],
                        action_contract=settings.get("action_contract", "auto"))
    try:
        while (shard_id := queue.claim(args.worker)) is not None:
            shard = shards[shard_id]
            output = Receipts(queue, args.worker, shard_id)
            try:
                run_plan(shard["episodes"], suites, model, make_env, output, seed=settings["seed"],
                         wait_steps=settings["wait_steps"], max_steps=settings["max_steps"])
            except Exception as error:
                for item in shard["episodes"]:
                    if item["episode"] not in output.completed:
                        queue.write_receipt(args.worker, shard_id, {
                            "mode": item["mode"], "task": item["task"], "seed": item["episode"],
                            "status": "execution_error", "error": f"{type(error).__name__}: {error}"})
                raise
    finally:
        model.close()


if __name__ == "__main__":
    main()
