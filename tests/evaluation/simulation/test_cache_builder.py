"""Expert cache publication and recovery. Last modified: 2026-11-23."""

import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from evaluation.simulation.runners.cache import build_cache, inspect_resume
from evaluation.simulation.runners.manifest import build_manifest, load_seed_cache


class CacheBuilderTest(unittest.TestCase):
    def test_strict_successes_are_reused_and_only_failures_get_fallback(self):
        manifest = build_manifest(load_seed_cache(), tasks=["adjust_bottle"], modes=["clean"],
                                  seeds=[100001, 100002], shard_size=1)
        settings = {"runtime": "mock", "cached_seed_max_retries": 0, "reserved": {}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "cache"
            options = {"clients_per_gpu": 2, "preflight": None,
                       "client_module": "tests.evaluation.simulation.mock_cache_client"}
            with mock.patch.dict(os.environ, {"MOCK_CACHE_FAIL_SEED": "100002"}):
                result = build_cache(root, manifest, settings, ["0"], **options)
                self.assertEqual((result["completed"], result["failed"]), (1, 1))
                result = build_cache(root, manifest, settings, ["0"], resume=True,
                                     resume_fallback_failed=True, **options)
            self.assertEqual((result["completed"], result["failed"]), (2, 0))
            receipts = [json.loads(path.read_text()) for path in (root / "receipts").glob("*/*.json")]
            self.assertEqual(sum(row["seed"] == 100001 for row in receipts), 1)
            cache = json.loads((root / "frozen.json").read_text())
            self.assertEqual((cache["seed_policy"], cache["strict_count"], cache["fallback_count"],
                              cache["replaced_count"]), ("strict_with_fallback_patch", 1, 1, 1))
            strict, fallback = cache["tasks"]["demo_clean/adjust_bottle"]
            self.assertEqual((strict["planned_seed"], strict["actual_seed"], strict["policy"]),
                             (100001, 100001, "strict"))
            self.assertEqual((fallback["planned_seed"], fallback["actual_seed"], fallback["policy"]),
                             (100002, 1100000, "hwm_fallback"))
            self.assertEqual(inspect_resume(root, manifest),
                             {"strict_success": 1, "fallback_success": 1, "fallback_pending": 0})
            with self.assertRaisesRegex(ValueError, "resume-fallback-failed"):
                build_cache(root, manifest, settings, ["0"], resume=True, **options)

    def test_submit_fallback_dry_run_inspects_receipts_without_sdk(self):
        manifest = build_manifest(load_seed_cache(), tasks=["adjust_bottle"], modes=["clean"],
                                  seeds=[100001, 100002], shard_size=1)
        from evaluation.simulation.__main__ import _cache_settings
        args = SimpleNamespace(runtime="/opt/RoboTwin", cached_seed_max_retries=3, output_file=None)
        settings = _cache_settings(args, load_seed_cache(), manifest)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "original-copy"
            options = {"clients_per_gpu": 1, "preflight": None,
                       "client_module": "tests.evaluation.simulation.mock_cache_client"}
            with mock.patch.dict(os.environ, {"MOCK_CACHE_FAIL_SEED": "100002"}):
                build_cache(root, manifest, settings, ["0"], **options)
            command = [sys.executable, "-m", "evaluation.simulation", "build-cache", "--submit",
                       "--dry-run", "--resume", "--resume-fallback-failed", "--resume-inspection-root", str(root),
                       "--tasks", "adjust_bottle", "--modes", "clean", "--seeds", "100001,100002",
                       "--episode-shard-size", "1", "--debug", "--queue", "project-5090-horizon-labs-aidc",
                       "--gpus-per-node", "4", "--run-name", "patch", "--directory", str(Path(directory) / "snapshot"),
                       "--result-root", "/job_data/uflow/new-patch", "--output-file", "/job_data/uflow/new.json"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(plan["resume_inspection"], {"strict_success": 1, "fallback_pending": 1})
            self.assertEqual((plan["gpu_per_worker"], plan["wall_time"], plan["submitted"]), (4, 240, False))
            self.assertIn("--resume-fallback-failed", plan["command"])
            self.assertFalse((Path(directory) / "snapshot").exists())

    def test_external_cache_publication_is_immutable_and_requires_existing_parent(self):
        manifest = build_manifest(load_seed_cache(), tasks=["adjust_bottle"], modes=["clean"],
                                  seeds=[100001], shard_size=1)
        settings = {"runtime": "mock", "cached_seed_max_retries": 0, "reserved": {}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "cache"
            output = Path(directory) / "published.json"
            options = {"clients_per_gpu": 1, "preflight": None,
                       "client_module": "tests.evaluation.simulation.mock_cache_client"}
            result = build_cache(root, manifest, settings, ["0"], output_file=output, **options)
            self.assertEqual(result["cache"], str(output))
            self.assertEqual(json.loads(output.read_text()), json.loads((root / "frozen.json").read_text()))
            output.write_text("{}")
            with self.assertRaises(FileExistsError):
                build_cache(root, manifest, settings, ["0"], resume=True, output_file=output, **options)
            with self.assertRaises(FileNotFoundError):
                build_cache(Path(directory) / "other", manifest, settings, ["0"],
                            output_file=Path(directory) / "missing/cache.json", **options)

    def test_worker_receipts_resume_and_immutable_publication(self):
        manifest = build_manifest(load_seed_cache(), tasks=["adjust_bottle"], modes=["clean"],
                                  seeds=[100001, 100002], shard_size=1)
        settings = {"runtime": "mock", "cached_seed_max_retries": 0, "reserved": {}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "cache"
            options = {"clients_per_gpu": 2, "preflight": None,
                       "client_module": "tests.evaluation.simulation.mock_cache_client"}
            with mock.patch.dict(os.environ, {"MOCK_CACHE_FAIL_SEED": "100002"}):
                result = build_cache(root, manifest, settings, ["0"], **options)
            self.assertEqual((result["completed"], result["failed"]), (1, 1))
            self.assertFalse((root / "frozen.json").exists())
            result = build_cache(root, manifest, settings, ["0"], resume=True, **options)
            self.assertEqual((result["completed"], result["failed"]), (2, 0))
            cache = json.loads((root / "frozen.json").read_text())
            self.assertEqual([row["instruction"] for row in cache["tasks"]["demo_clean/adjust_bottle"]],
                             ["instruction 100001", "instruction 100002"])
            selected = build_manifest(cache, tasks=["adjust_bottle"], modes=["clean"], seeds=[100001])
            self.assertEqual(selected["episodes"][0]["instruction"], "instruction 100001")
            self.assertEqual(selected["episodes"][0]["cache_planned_seed"], 100001)
            receipts = list((root / "receipts").glob("*/*.json"))
            self.assertEqual(sum(json.loads(path.read_text())["seed"] == 100001 for path in receipts), 1)
            self.assertEqual(build_cache(root, manifest, settings, ["0"], resume=True, **options)["failed"], 0)
            (root / "frozen.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                build_cache(root, manifest, settings, ["0"], resume=True, **options)

    def test_fallback_freezes_instruction_for_actual_seed(self):
        upstream = SimpleNamespace()
        expert = SimpleNamespace(fix_clutter_bounds=lambda *_: None)
        with mock.patch.dict(sys.modules, {"eval_policy": upstream,
                                          "evaluation.simulation.benchmarks.robotwin2.expert": expert}):
            module = importlib.import_module("evaluation.simulation.benchmarks.robotwin2.cache_policy")
            episode = {"mode": "demo_clean", "task": "adjust_bottle", "seed": 12,
                       "shard_id": 0, "shard_episode_index": 0}
            payload = {"used_seeds": [], "settings": {"reserved": {"demo_clean/adjust_bottle": [12]}},
                       "fallback_seed_start": 100000, "cached_seed_max_retries": 0,
                       "seed_policy": "hwm_fallback", "worker": "worker"}
            queue = mock.Mock()
            with mock.patch.object(module, "screen_episode", side_effect=[
                    RuntimeError("expert failed"), {"status": "success", "instruction": "fallback instruction"}]):
                module.screen_shard(mock.Mock(), {}, [episode], queue, payload)
            receipt = queue.write_receipt.call_args.args[2]
            self.assertEqual((receipt["planned_seed"], receipt["actual_seed"]), (12, 100000))
            self.assertEqual(receipt["instruction"], "fallback instruction")
            sys.modules.pop(module.__name__, None)

    def test_strict_failure_retries_without_replacing_seed(self):
        upstream = SimpleNamespace()
        expert = SimpleNamespace(fix_clutter_bounds=lambda *_: None)
        with mock.patch.dict(sys.modules, {"eval_policy": upstream,
                                          "evaluation.simulation.benchmarks.robotwin2.expert": expert}):
            module = importlib.import_module("evaluation.simulation.benchmarks.robotwin2.cache_policy")
            episode = {"mode": "demo_clean", "task": "adjust_bottle", "seed": 12,
                       "shard_id": 0, "shard_episode_index": 0, "model_seed": 12}
            payload = {"used_seeds": [], "settings": {"reserved": {"demo_clean/adjust_bottle": [12]}},
                       "fallback_seed_start": 100000, "cached_seed_max_retries": 1,
                       "seed_policy": "strict", "worker": "worker"}
            queue = mock.Mock()
            with mock.patch.object(module, "screen_episode", side_effect=RuntimeError("expert failed")) as screen:
                module.screen_shard(mock.Mock(), {}, [episode], queue, payload)
            self.assertEqual(screen.call_count, 2)
            self.assertEqual([call.args[2]["seed"] for call in screen.call_args_list], [12, 12])
            receipt = queue.write_receipt.call_args.args[2]
            self.assertEqual((receipt["status"], receipt["actual_seed"]), ("env_error", 12))
            self.assertNotIn("model_seed", receipt)
            sys.modules.pop(module.__name__, None)


if __name__ == "__main__":
    unittest.main()
