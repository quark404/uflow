"""Launch one RoboTwin shard in the simulator interpreter."""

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
    settings = payload["settings"]
    shard = payload["shard"]
    os.environ["UFLOW_ROBOTWIN_SHARD"] = json.dumps(payload)
    os.environ["ROBOTWIN_TEST_NUM"] = str(shard["count"])
    os.environ["ROBOTWIN_DISABLE_EVAL_VIDEO"] = "0" if settings["save_video"] else "1"
    os.environ["ROBOTWIN_SKIP_SAPIEN_TEST"] = "1"
    directory = Path(__file__).resolve().parents[1] / "benchmarks/robotwin2"
    options = [
        "--config", str(directory / "config.yaml"), "--policy_ckpt_path", "served-remotely",
        "--overrides", "--task_name", shard["task"], "--task_config", shard["mode"],
        "--ckpt_setting", "uflow", "--seed", "0", "--policy_name", "uflow",
        "--host", "127.0.0.1", "--port", str(args.port), "--instruction_type", "unseen",
        "--execute_horizon", str(settings["execute_horizon"]),
    ]
    if settings["unnorm_key"]:
        options += ["--unnorm_key", settings["unnorm_key"]]
    bind_simulator_device()
    run_driver(settings["runtime"], directory / "campaign_policy.py", options, payload["native_output"])


if __name__ == "__main__":
    main()
