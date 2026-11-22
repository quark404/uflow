"""Launch one expert-only cache shard without loading a policy server."""

import argparse
import json
import os
from pathlib import Path

from evaluation.simulation.benchmarks.robotwin2.driver import run_driver
from evaluation.simulation.runners.renderer import bind_simulator_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.payload).read_text())
    shard = payload["shard"]
    os.environ["UFLOW_ROBOTWIN_SHARD"] = json.dumps(payload)
    os.environ["ROBOTWIN_TEST_NUM"] = str(shard["count"])
    os.environ["ROBOTWIN_DISABLE_EVAL_VIDEO"] = "1"
    os.environ["ROBOTWIN_SKIP_SAPIEN_TEST"] = "1"
    directory = Path(__file__).resolve().parents[1] / "benchmarks/robotwin2"
    options = ["--config", str(directory / "config.yaml"), "--policy_ckpt_path", "expert-only",
               "--overrides", "--task_name", shard["task"], "--task_config", shard["mode"],
               "--ckpt_setting", "uflow", "--seed", "0", "--policy_name", "uflow",
               "--instruction_type", "unseen"]
    bind_simulator_device()
    run_driver(payload["settings"]["runtime"], directory / "cache_policy.py",
               options, payload["native_output"])


if __name__ == "__main__":
    main()
