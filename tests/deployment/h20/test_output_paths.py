"""H20 experiment output layout. Last modified: 2026-11-19."""

from datetime import datetime
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class OutputPathsTest(unittest.TestCase):
    def test_default_experiment_output_uses_date_directory(self):
        helper = Path(__file__).resolve().parents[3] / "deployment/H20/optimization/run_paths.sh"
        with tempfile.TemporaryDirectory() as directory:
            output = subprocess.check_output(
                ["bash", "-c", 'source "$1"; h20_experiment_output run', "_", str(helper)],
                env={**os.environ, "UFLOW_EXPERIMENT_ROOT": directory}, text=True).strip()
            path = Path(output)
            self.assertEqual(path.parent.parent, Path(directory))
            datetime.strptime(path.parent.name, "%Y-%m-%d")
            self.assertTrue(path.name.startswith("run_"))
            self.assertFalse(path.exists())
