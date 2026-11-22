"""Consume independently claimed shards for one GPU policy server."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from evaluation.simulation.runners.shard_queue import ShardQueue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--client-module", required=True)
    parser.add_argument("--client-python", required=True)
    arguments = parser.parse_args()
    plan = json.loads(Path(arguments.plan).read_text())
    queue = ShardQueue(plan["root"], [item["id"] for item in plan["work"]])
    shards = {item["id"]: item for item in plan["work"]}
    worker_root = Path(plan["root"]) / "workers" / arguments.worker
    worker_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="uflow-sim-") as scratch:
        environment = {**os.environ, "XDG_RUNTIME_DIR": scratch,
                       "XDG_CACHE_HOME": str(Path(scratch) / "cache"),
                       "WARP_CACHE_PATH": str(Path(scratch) / "warp"),
                       "TORCH_EXTENSIONS_DIR": str(Path(scratch) / "torch")}
        while (shard_id := queue.claim(arguments.worker)) is not None:
            shard = shards[shard_id]
            run_id = uuid.uuid4().hex
            payload = {
                "worker": arguments.worker, "queue_root": plan["root"], "shard": shard["shard"],
                "episodes": shard["episodes"], "all_episodes": shard["all_episodes"],
                "used_seeds": shard["used_seeds"], "seed_policy": plan["seed_policy"],
                "fallback_seed_start": shard["shard"]["fallback_seed_start"],
                "cached_seed_max_retries": plan["cached_seed_max_retries"],
                "count": shard["shard"]["count"], "settings": plan["settings"],
                "native_output": str(worker_root / f"native-{run_id}"),
            }
            payload_path = worker_root / f"payload-{run_id}.json"
            payload_path.write_text(json.dumps(payload), encoding="utf-8")
            command = [arguments.client_python, "-u", "-m", arguments.client_module,
                       "--payload", str(payload_path), "--port", str(arguments.port)]
            with (worker_root / f"shard-{shard_id:06d}-{run_id}.log").open("w") as log:
                client_environment = {**environment, "UFLOW_CLIENT_PROCESS_START": str(time.monotonic())}
                result = subprocess.run(command, env=client_environment, stdout=log, stderr=subprocess.STDOUT,
                                        pass_fds=(int(os.environ["UFLOW_CONTROLLER_LOCK_FD"]),))
            if result.returncode:
                raise RuntimeError(f"shard {shard_id} exited {result.returncode}; see {log.name}")


if __name__ == "__main__":
    main()
