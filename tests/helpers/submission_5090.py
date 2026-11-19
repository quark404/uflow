"""Offline submission modules shared by 5090 regression tests. Last modified: 2026-11-19."""

import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


def load_5090(name):
    directory = ROOT / "deployment/5090"
    spec = importlib.util.spec_from_file_location(name.replace("/", "_"), directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(directory), *sys.path]):
        spec.loader.exec_module(module)
    return module


CLUSTER = load_5090("submit/launcher")
SUBMIT = load_5090("submit/sdk")
