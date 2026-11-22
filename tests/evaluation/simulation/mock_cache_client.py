"""Mock expert worker for cache recovery tests. Last modified: 2026-11-22."""

import argparse
import json
import os
from pathlib import Path

from evaluation.simulation.runners.shard_queue import ShardQueue


parser = argparse.ArgumentParser()
parser.add_argument("--payload", required=True)
parser.add_argument("--port", required=True)
args = parser.parse_args()
payload = json.loads(Path(args.payload).read_text())
queue = ShardQueue(payload["queue_root"], [])
for episode in payload["episodes"]:
    fail = os.environ.get("MOCK_CACHE_FAIL_SEED") == str(episode["seed"])
    result = {"status": "env_error" if fail else "success",
              "instruction": None if fail else f'instruction {episode["seed"]}',
              "actual_seed": episode["seed"]}
    queue.write_receipt(payload["worker"], episode["shard_id"], {**episode, **result})
