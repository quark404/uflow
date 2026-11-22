"""CPU-only policy server fixture. Last modified: 2026-11-22."""

import argparse
import asyncio
import os
from pathlib import Path
import subprocess
import sys

import torch

from evaluation.simulation.server.server_policy import serve_policy


class Policy:
    device = torch.device("cpu")
    metadata = {"mock": True}

    def predict_action(self, examples, *, generator, **kwargs):
        return {"value": torch.rand(1, generator=generator).item(), "seed": generator.initial_seed()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--weights")
    parser.add_argument("--steps")
    parser.add_argument("--device")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--unnorm-key")
    args = parser.parse_args()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    path = Path(os.environ["UFLOW_MOCK_ROOT"]) / "pids"
    descriptor = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
    os.write(descriptor, f"{os.getpid()}\n{child.pid}\n".encode())
    os.close(descriptor)
    asyncio.run(serve_policy(Policy(), args.host, args.port))


if __name__ == "__main__":
    main()
