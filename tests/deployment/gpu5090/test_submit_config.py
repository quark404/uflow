"""5090 submission config paths stay usable in the snapshot. Last modified: 2026-11-19."""

import importlib
from pathlib import Path
import unittest


submit = importlib.import_module("deployment.5090.submit.submit")


class SubmitConfigTest(unittest.TestCase):
    def test_absolute_and_relative_config_use_snapshot_relative_path(self):
        relative = Path("deployment/5090/configs/v0_local_4gpu_smoke.yaml")
        self.assertEqual(submit.snapshot_config_path(relative), str(relative))
        self.assertEqual(submit.snapshot_config_path(submit.ROOT / relative), str(relative))

    def test_config_outside_uploaded_platform_tree_is_rejected(self):
        with self.assertRaises(ValueError):
            submit.snapshot_config_path(submit.ROOT / "pyproject.toml")


if __name__ == "__main__":
    unittest.main()
