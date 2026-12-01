"""Local test and launch cache defaults. Last modified: 2026-12-01."""

import json
import importlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


class LocalCacheTests(unittest.TestCase):
    def test_make_and_local_launcher_use_shared_caches_and_inherit_hf(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake = root / "python"
            fake.write_text("#!/usr/bin/env python3\nimport json, os\n"
                            "print(json.dumps({k: os.environ.get(k) for k in "
                            "('TMPDIR', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'HF_HOME')}))\n")
            fake.chmod(0o755)
            config = root / "train.yaml"
            config.write_text("{}")
            env = {k: v for k, v in os.environ.items()
                   if k not in ("TMPDIR", "TMP", "TEMP", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
            env.update(HOME=str(root), HF_HOME=str(root / "custom-hf"), PYTHON=str(fake),
                       CONFIG=str(config), GPUS="0")
            expected = {"TORCHINDUCTOR_CACHE_DIR": str(root / "uflow-scratch/cache/inductor"),
                        "TRITON_CACHE_DIR": str(root / "uflow-scratch/cache/triton"),
                        "HF_HOME": str(root / "custom-hf")}
            for command in (["make", "test-fast"], ["bash", "scripts/launch/train_local.sh", "--dry-run"]):
                result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=True)
                lines = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
                self.assertEqual(len(lines), 1, result.stdout)
                for key, value in expected.items():
                    self.assertEqual(lines[0][key], value)
                    if key != "HF_HOME":
                        self.assertTrue(Path(value).is_dir())
                self.assertEqual(lines[0]["TMPDIR"], str(root / "uflow-scratch/t"))

    def test_h20_local_lane_uses_shared_caches_without_changing_home(self):
        module = importlib.import_module("deployment.H20.scripts.clean2500_lambda.run")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            output.mkdir()
            env = {k: v for k, v in os.environ.items()
                   if k not in ("TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
            env.update(HOME=str(root), HF_HOME=str(root / "hf"))
            with (patch.dict(os.environ, env, clear=True),
                  patch.object(module, "LANES", {"test": ("0", ("08",))}),
                  patch.object(module, "gpu_check"),
                  patch.object(module.subprocess, "run") as run):
                module.lane("test", output, root / "operation")
            child = run.call_args.kwargs["env"]
            self.assertEqual(child["HOME"], str(root))
            self.assertEqual(child["HF_HOME"], str(root / "hf"))
            self.assertEqual(child["TMPDIR"], str(root / "uflow-scratch/t"))
            self.assertEqual(child["TORCHINDUCTOR_CACHE_DIR"], str(root / "uflow-scratch/cache/inductor"))
            self.assertEqual(child["TRITON_CACHE_DIR"], str(root / "uflow-scratch/cache/triton"))
            self.assertEqual(json.loads((output / "lane_test.json").read_text())["lane"], "test")


if __name__ == "__main__":
    unittest.main()
