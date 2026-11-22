"""Subprocess harness for the production campaign controller. Last modified: 2026-11-22."""

import argparse
import os
import sys
from pathlib import Path
from unittest import mock

from evaluation.simulation.__main__ import main as simulation_main
from evaluation.simulation.runners.campaign import run_campaign


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--mode", choices=("strict", "hwm_fallback"), default="strict")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.environ["UFLOW_MOCK_ROOT"] = str(Path(args.root).parent)
    seeds = [0, 1, 2, 3, 4, 5, 6, 7] if args.mode == "strict" else [12, 13]
    command = ["run", "--checkpoint", "mock.pt", "--runtime", "/mock",
               "--result-root", args.root, "--gpus", "mock0,mock1", "--clients-per-gpu", "2",
               "--seed-policy", args.mode, "--skip-render-check"]
    if args.resume:
        command.append("--resume")
    else:
        command += ["--tasks", "adjust_bottle", "--modes", "clean",
                    "--seeds", ",".join(map(str, seeds)),
                    "--episode-shard-size", "1" if args.mode == "strict" else "2"]

    def run_with_mock_processes(*positional, **options):
        return run_campaign(*positional, **options, server_module="tests.evaluation.simulation.mock_server",
                            client_module="tests.evaluation.simulation.mock_client", startup_timeout=45)

    with mock.patch("evaluation.simulation.runners.campaign.run_campaign", side_effect=run_with_mock_processes):
        simulation_main(command)


if __name__ == "__main__":
    main()
