"""Offline submission modules shared by 5090 regression tests."""

import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


def load_5090(name):
    directory = ROOT / "training_submit/5090"
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(directory), *sys.path]):
        spec.loader.exec_module(module)
    return module


CLUSTER = load_5090("cluster_train")
SUBMIT = load_5090("submit_job")
