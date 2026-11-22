"""Launch the frozen single-node evaluation inside an AIDI job."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("WORKING_PATH", str(Path(__file__).resolve().parents[3])))

from evaluation.simulation.__main__ import main


if __name__ == "__main__":
    main(json.loads(os.environ["UFLOW_SIMULATION_ARGS"]))
