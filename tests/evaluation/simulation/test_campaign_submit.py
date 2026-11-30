"""Single-job campaign submission planning. Last modified: 2026-11-26."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock


class CampaignSubmitTest(unittest.TestCase):
    def command(self, *arguments):
        return subprocess.run(
            [sys.executable, "-m", "evaluation.simulation", "submit",
             "--checkpoint", "/horizon-bucket/robot_lab/example.pt",
             "--run-name", "example", "--directory", "/tmp/unused", "--dry-run", *arguments],
            capture_output=True, text=True)

    def prepared_cache(self, directory):
        from evaluation.simulation.runners.manifest import load_seed_cache

        path = Path(directory) / "prepared.json"
        cache = load_seed_cache()
        cache["tasks"] = {name: [{"seed": seed, "instruction": "Test instruction."} for seed in seeds]
                          for name, seeds in cache["tasks"].items()}
        path.write_text(json.dumps(cache))
        return path

    def test_one_eight_gpu_job_uses_long_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = self.prepared_cache(directory)
            result = self.command("--gpus-per-node", "8", "--preset", "cluster-full",
                                  "--prepared-seed-cache", str(cache))
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual((plan["num_workers"], plan["gpu_per_worker"], plan["wall_time"]), (1, 8, 20160))
        self.assertEqual((plan["cpu_per_worker"], plan["cpu_mem_ratio"]), (24, 8))
        self.assertEqual(plan["command"].count("run"), 1)
        self.assertEqual(plan["command"][plan["command"].index("--clients-per-gpu") + 1], "4")
        self.assertEqual(plan["prepared_seed_cache"], {"source": str(cache.resolve()), "episodes": 10000})
        self.assertFalse(plan["submitted"])

    def test_submit_rejects_missing_cache_for_explicit_and_implicit_full_campaigns(self):
        for arguments in ((), ("--preset", "cluster-full")):
            with self.subTest(arguments=arguments):
                result = self.command(*arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("requires --prepared-seed-cache", result.stderr)

    def test_submit_rejects_raw_hwm_seed_list_as_prepared_cache(self):
        from evaluation.simulation.runners.manifest import DEFAULT_SEEDS

        result = self.command("--preset", "cluster-full", "--prepared-seed-cache", str(DEFAULT_SEEDS))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("frozen instructions", result.stderr)

    def test_submit_rejects_missing_prepared_cache_file(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.command("--preset", "cluster-full", "--prepared-seed-cache",
                                  str(Path(directory) / "missing.json"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing.json", result.stderr)

    def test_debug_is_bounded_and_uses_240_minutes(self):
        bad = self.command("--debug")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("requires explicit --tasks and --seeds", bad.stderr)
        result = self.command("--debug", "--tasks", "adjust_bottle", "--seeds", "0,1")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["wall_time"], 240)
        self.assertIn("debug", plan["queue_name"])

    def test_submit_passes_shard_size_to_campaign(self):
        result = self.command("--debug", "--tasks", "adjust_bottle", "--seeds", "0,1",
                              "--episode-shard-size", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        command = json.loads(result.stdout)["command"]
        self.assertEqual(command[command.index("--episode-shard-size") + 1], "1")

    def test_submit_dry_run_uses_snapshot_path_for_prepared_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = self.prepared_cache(directory)
            result = self.command("--debug", "--preset", "cluster-smoke",
                                  "--prepared-seed-cache", str(cache))
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        command = plan["command"]
        self.assertEqual(command[command.index("--prepared-seed-cache") + 1],
                         "evaluation/simulation/benchmarks/robotwin2/prepared-cache.json")
        self.assertIn("cluster-smoke", command)
        self.assertEqual(plan["prepared_seed_cache"]["episodes"], 80)

    def test_explicit_queue_is_not_silently_overridden_by_debug(self):
        result = self.command("--debug", "--queue", "project-5090-horizon-labs-aidc",
                              "--tasks", "adjust_bottle", "--seeds", "0,1")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["queue_name"], "project-5090-horizon-labs-aidc")
        self.assertEqual(plan["wall_time"], 240)

    def test_multinode_rejected_without_submitting(self):
        result = self.command("--nodes", "2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("multi-node receipt collection is not yet supported", result.stderr)

    def test_cache_cluster_plan_uses_one_long_job_and_persistent_paths(self):
        result = subprocess.run(
            [sys.executable, "-m", "evaluation.simulation", "build-cache", "--submit",
             "--queue", "project-5090-robot-lab-bcloud-bj", "--gpus-per-node", "8",
             "--run-name", "cache", "--directory", "/tmp/cache-submission",
             "--result-root", "/jfs-public/user/cache-work", "--output-file",
             "/jfs-public/user/cache.json", "--dry-run"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual((plan["num_workers"], plan["gpu_per_worker"], plan["wall_time"]), (1, 8, 20160))
        self.assertEqual(plan["queue_name"], "project-5090-robot-lab-bcloud-bj")
        command = plan["command"]
        self.assertEqual(command[0], "build-cache")
        self.assertEqual(command[command.index("--clients-per-gpu") + 1], "4")
        self.assertEqual(command[command.index("--seed-policy") + 1], "strict")
        self.assertEqual(command[command.index("--result-root") + 1], "/jfs-public/user/cache-work")
        self.assertEqual(command[command.index("--output-file") + 1], "/jfs-public/user/cache.json")
        self.assertFalse(plan["submitted"])

    def test_submission_packages_one_job_with_mock_sdk(self):
        from evaluation.simulation.runners.submit import submit_campaign

        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "snapshot"
            prepared = self.prepared_cache(directory)
            args = SimpleNamespace(
                checkpoint="/horizon-bucket/robot_lab/example.pt", run_name="mock", directory=snapshot,
                queue="long", debug=False, image="mock-image", gpus_per_node=8, clients_per_gpu=4,
                seed_policy="strict", weights="model", steps=20, execute_horizon=16,
                runtime="/opt/RoboTwin", cached_seed_max_retries=3, episode_shard_size=10, unnorm_key=None,
                save_video=False, tasks=None, modes=None, seeds=None, dry_run=False,
                prepared_seed_cache=prepared)
            parameters = []
            job_config = ModuleType("robo_orchard_jobs.job_submit.aidi.job_config")
            job_submitter = ModuleType("robo_orchard_jobs.job_submit.aidi.submitter")
            job_config.JobSubmitParamForAIDI = lambda **kwargs: parameters.append(kwargs) or kwargs

            def submit():
                self.assertNotIn("http_proxy", os.environ)
                self.assertTrue((snapshot / "submit_started.json").is_file())
                return SimpleNamespace(job_id="mock-id", job_name="mock")

            class Submitter:
                def __init__(self, spec):
                    self.spec = spec

                def prepare_submission(self, path):
                    return SimpleNamespace(sdk_submit_config=SimpleNamespace(command_impl=submit))

            job_submitter.AIDIJobSubmitter = Submitter
            sdk = SimpleNamespace(protect_launcher=mock.Mock())
            modules = {"robo_orchard_jobs.job_submit.aidi.job_config": job_config,
                       "robo_orchard_jobs.job_submit.aidi.submitter": job_submitter}
            with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, {"http_proxy": "mock"}), \
                    mock.patch("evaluation.simulation.runners.submit.importlib.import_module", return_value=sdk):
                result = submit_campaign(args)
                self.assertEqual(os.environ["http_proxy"], "mock")
            spec = parameters[0]
            self.assertEqual((spec["num_workers"], spec["gpu_per_worker"], spec["wall_time"]), (1, 8, 20160))
            self.assertEqual((spec["cpu_per_worker"], spec["cpu_mem_ratio"]), (24, 8))
            self.assertTrue((snapshot / "source/evaluation/simulation/runners/cluster_entry.py").is_file())
            copied = snapshot / "source/evaluation/simulation/benchmarks/robotwin2/prepared-cache.json"
            self.assertEqual(copied.read_text(), prepared.read_text())
            self.assertEqual(len(spec["to_upload"]), 3)
            self.assertTrue(spec["env"]["UFLOW_ROBOTWIN_EEF_URDF"].startswith("/horizon-bucket/"))
            self.assertEqual(result["job_id"], "mock-id")
            self.assertTrue((snapshot / "accepted_job.json").is_file())


if __name__ == "__main__":
    unittest.main()
