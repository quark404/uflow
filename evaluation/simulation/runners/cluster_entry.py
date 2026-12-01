"""Launch the frozen single-node evaluation inside an AIDI job."""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.environ.get("WORKING_PATH", str(Path(__file__).resolve().parents[3])))

if __name__ == "__main__" and os.environ.get("UFLOW_SIMULATION_PYTHON"):
    python = os.environ.pop("UFLOW_SIMULATION_PYTHON")
    os.execvp(python, [python, "-m", "evaluation.simulation", *json.loads(os.environ["UFLOW_SIMULATION_ARGS"])])

from evaluation.simulation.__main__ import main
from evaluation.outputs import writable_output_path


if __name__ == "__main__":
    source = os.environ.get("UFLOW_CACHE_RESUME_SOURCE")
    if source:
        destination = writable_output_path(os.environ["UFLOW_CACHE_RESUME_DESTINATION"])
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".cache-stage-", dir=destination.parent) as scratch:
                staged = Path(scratch) / "workspace"
                shutil.copytree(source, staged)
                staged.rename(destination)
    main(json.loads(os.environ["UFLOW_SIMULATION_ARGS"]))
