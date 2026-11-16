"""Deterministic tests for the H20 RoboTwin diagnostic. Last modified: 2026-11-16."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


spec = importlib.util.spec_from_file_location("robotwin2_cluster_probe", Path(__file__).with_name("probe.py"))
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ProbeTest(unittest.TestCase):
    def test_check_files_distinguishes_missing_from_readable(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "checkpoint.pt"
            path.write_bytes(b"abc")
            results = probe.check_files({"checkpoint": path, "missing": Path(root) / "missing"})
            self.assertEqual(results["checkpoint"], {"readable": True, "size": 3})
            self.assertEqual(results["missing"], {"readable": False, "size": None})

    def test_requirements_do_not_equate_partial_checks_with_ready(self):
        checks = {"gpus": {"count": 2, "cuda_ok": True},
                  "render": {"ok": True},
                  "files": {name: {"readable": True} for name in probe.REQUIRED_FILES},
                  "imports": {name: True for name in probe.REQUIRED_IMPORTS},
                  "job_data_writable": True}
        self.assertEqual(probe.blockers(checks), [])
        checks["files"]["checkpoint"]["readable"] = False
        checks["render"]["ok"] = False
        self.assertEqual(probe.blockers(checks), ["missing:checkpoint", "render"])

class StageTest(unittest.TestCase):
    def test_copy_verifies_bytes_and_never_overwrites(self):
        stage_spec = importlib.util.spec_from_file_location('robotwin_stage', Path(__file__).with_name('stage_checkpoint.py'))
        stage = importlib.util.module_from_spec(stage_spec)
        stage_spec.loader.exec_module(stage)
        with TemporaryDirectory() as root:
            source, target = Path(root) / 'source', Path(root) / 'target'
            source.write_bytes(b'checkpoint test data')
            record = stage.copy_and_verify(source, target)
            self.assertEqual(record['bytes'], len(source.read_bytes()))
            self.assertEqual(record['source_sha256'], record['target_sha256'])
            self.assertEqual(source.read_bytes(), target.read_bytes())
            with self.assertRaises(FileExistsError):
                stage.copy_and_verify(source, target)
            self.assertEqual(source.read_bytes(), target.read_bytes())

class SmokeTest(unittest.TestCase):
    def test_historical_smoke_command_is_fixed_to_one_seed(self):
        smoke_spec = importlib.util.spec_from_file_location('robotwin_smoke', Path(__file__).with_name('run_smoke.py'))
        smoke = importlib.util.module_from_spec(smoke_spec)
        smoke_spec.loader.exec_module(smoke)
        command = smoke.client_command('/hwm', '/results', 17660)
        self.assertIn('adjust_bottle', command)
        self.assertIn('demo_clean', command)
        self.assertEqual(command[command.index('--episodes') + 1], '1')
        self.assertEqual(command[command.index('--seed-offset') + 1], '0')
        self.assertIn('--experimental-short-path-fallback', command)
        self.assertEqual(command[command.index('--instruction') + 1],
                         'Use the right arm to grab the brown bottle head-up.')


if __name__ == "__main__":
    unittest.main()
