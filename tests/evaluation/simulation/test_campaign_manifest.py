"""Frozen RoboTwin campaign plans and receipts. Last modified: 2026-11-23."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.simulation.runners.ledger import Ledger
from evaluation.simulation.runners.manifest import build_manifest, load_seed_cache
from evaluation.simulation.runners.shard_queue import ShardQueue
from evaluation.simulation.runners.summary import summarize
from evaluation.simulation.benchmarks.robotwin2.run import ROBOTWIN_TASKS


def cache(tasks, modes, count):
    return {
        "tasks": {
            f"{mode}/{task}": list(range(100000, 100000 + count))
            for mode in modes
            for task in tasks
        }
    }


class CampaignManifestTest(unittest.TestCase):
    def test_receipt_metrics_are_persisted_and_aggregated(self):
        manifest = build_manifest(cache(["one"], ["demo_clean"], 100),
                                  tasks=["one"], modes=["clean"], seeds=[100000])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.sqlite"
            queue = ShardQueue(directory, [])
            receipt = queue.write_receipt("worker", 0, {
                "mode": "demo_clean", "task": "one", "seed": 100000,
                "status": "policy_fail", "instruction": "pick",
                "timings": {"t_server_forward": 1.5, "t_server_queue_wait": .2, "t_rpc_infer": 2.0},
                "inference_metrics": {"rpc_count": 2, "get_obs_count": 3,
                                      "server_batch_size_sum": 6, "server_batch_size_max": 4,
                                      "server_batch_size_mean": 3},
            })
            with Ledger(path, manifest) as ledger:
                ledger.apply_receipt(receipt)
            with Ledger(path, manifest) as ledger:
                report = summarize(ledger.rows(), manifest)
            metrics = report["inference_metrics"]
            self.assertEqual((metrics["rpc_count"], metrics["get_obs_count"]), (2, 3))
            self.assertEqual((metrics["server_batch_size_mean"], metrics["server_batch_size_max"]), (3, 4))
            self.assertEqual((metrics["t_server_forward"], metrics["t_server_queue_wait"]), (1.5, .2))
            self.assertEqual(report["groups"]["demo_clean/one"]["inference_metrics"], metrics)

    def test_interleaved_shards_and_complete_frozen_episodes(self):
        tasks = [f"task_{index}" for index in range(50)]
        modes = ["demo_clean", "demo_randomized"]
        manifest = build_manifest(cache(tasks, modes, 100), tasks=tasks, modes=modes)
        self.assertEqual(len(manifest["episodes"]), 10000)
        self.assertEqual(len(manifest["shards"]), 1000)
        self.assertEqual([shard["shard_index"] for shard in manifest["shards"][:101]],
                         [0] * 100 + [1])
        self.assertEqual({row["shard_id"] for row in manifest["episodes"]}, set(range(1000)))
        self.assertTrue(all(row["instruction_type"] == "unseen"
                            and row["instruction_protocol"] == "hwm_runtime_numpy_choice"
                            and row["instruction_candidate_limit"] == 100
                            and row["protocol"] == "strict"
                            and row["model_seed"] == row["seed"] for row in manifest["episodes"]))
        self.assertEqual(len({(row["mode"], row["task"], row["seed"])
                              for row in manifest["episodes"]}), 10000)
        self.assertEqual(manifest["shards"][100]["fallback_seed_start"], 100100000)

    def test_validation_lists_missing_and_invalid_groups(self):
        source = cache(["one", "two"], ["demo_clean"], 100)
        del source["tasks"]["demo_clean/one"]
        source["tasks"]["demo_clean/two"][5] = source["tasks"]["demo_clean/two"][4]
        with self.assertRaises(ValueError) as caught:
            build_manifest(source, tasks=["one", "two"], modes=["demo_clean"])
        self.assertIn("demo_clean/one", str(caught.exception))
        self.assertIn("demo_clean/two", str(caught.exception))
        self.assertIn("duplicate seed", str(caught.exception))

    def test_overrides_support_uncached_debug_seeds(self):
        source = cache(["one"], ["demo_clean"], 100)
        manifest = build_manifest(source, tasks=["one"], modes=["demo_clean"],
                                  seeds=[100002, 100999], shard_size=1)
        self.assertEqual([row["seed"] for row in manifest["episodes"]], [100002, 100999])
        self.assertEqual([row["cache_index"] for row in manifest["episodes"]], [2, -1])

    def test_cli_allows_debug_task_mode_and_seed(self):
        result = subprocess.run(
            [sys.executable, "-m", "evaluation.simulation", "run", "--checkpoint", "unused.pt",
             "--tasks", "adjust_bottle", "--modes", "clean", "--seeds", "0,1", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        report = json.loads(result.stdout)
        self.assertEqual((report["episodes"], report["shards"]), (2, 1))

    def test_presets_expand_to_bounded_and_full_plans(self):
        command = [sys.executable, "-m", "evaluation.simulation", "run",
                   "--checkpoint", "unused.pt", "--dry-run", "--preset"]
        for preset, count in (("local-smoke", 8), ("cluster-smoke", 80), ("cluster-full", 10000)):
            with self.subTest(preset=preset):
                result = subprocess.run(command + [preset], check=True, capture_output=True, text=True)
                self.assertEqual(json.loads(result.stdout)["episodes"], count)

    def test_cli_reports_worker_topology_and_rejects_multinode(self):
        command = [sys.executable, "-m", "evaluation.simulation", "run",
                   "--checkpoint", "unused.pt", "--dry-run"]
        report = json.loads(subprocess.run(command + ["--gpus", "0,1", "--clients-per-gpu", "3"],
                                           check=True, capture_output=True, text=True).stdout)
        self.assertEqual(report["gpus"], ["0", "1"])
        self.assertEqual(report["clients_per_gpu"], 3)
        rejected = subprocess.run(command + ["--nodes", "2"], capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("multi-node", rejected.stderr)

    def test_dry_run_uses_complete_cache_without_seed_arguments(self):
        source = cache(ROBOTWIN_TASKS, ["demo_clean", "demo_randomized"], 100)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_text(json.dumps(source))
            result = subprocess.run(
                [sys.executable, "-m", "evaluation.simulation", "run", "--checkpoint", "unused.pt",
                 "--prepared-seed-cache", str(path), "--dry-run"],
                check=True, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
        report = json.loads(result.stdout)
        self.assertEqual((report["episodes"], report["shards"]), (10000, 1000))
        self.assertFalse(report["simulation_started"])
        self.assertEqual(report["example_episode"]["instruction_type"], "unseen")
        self.assertEqual(report["example_episode"]["instruction_rng"],
                         "episode_identity_python_numpy_v1")

    def test_default_hwm_cache_and_mode_aliases(self):
        manifest = build_manifest(load_seed_cache())
        self.assertEqual((len(manifest["episodes"]), len(manifest["shards"])), (10000, 1000))
        self.assertEqual(build_manifest(load_seed_cache(), tasks=["adjust_bottle"],
                                        modes=["clean"])["episodes"][0]["mode"], "demo_clean")
        self.assertEqual({row["instruction_type"] for row in manifest["episodes"]}, {"unseen"})

    def test_resume_and_summary_do_not_retry_policy_failures(self):
        manifest = build_manifest(cache(["one"], ["demo_clean"], 100),
                                  tasks=["one"], modes=["demo_clean"], seeds=[100000, 100001, 100002])
        with tempfile.TemporaryDirectory() as directory:
            with Ledger(Path(directory) / "ledger.sqlite", manifest) as ledger:
                queue = ShardQueue(directory, [0])
                for seed, status in ((100000, "policy_fail"), (100001, "env_error")):
                    receipt = queue.write_receipt("worker", 0, {
                        "mode": "demo_clean", "task": "one", "seed": seed,
                        "status": status, "instruction": "pick it up",
                    })
                    ledger.apply_receipt(receipt)
                with ledger.db:
                    ledger.db.execute("UPDATE episodes SET status='running' WHERE seed=100002")
                ledger.recover_interrupted()
                self.assertEqual([row["seed"] for row in ledger.rows() if row["status"] == "pending"], [100002])
                partial = summarize(ledger.rows())
                self.assertEqual(ledger.rows()[0]["instruction"], "pick it up")
                self.assertEqual((partial["success"], partial["completed"], partial["total"]), (0, 1, 3))
                self.assertEqual(partial["env_error"], 1)
                self.assertIsNone(partial["official_success_rate"])
                self.assertEqual(partial["groups"]["demo_clean/one"]["completed"], 1)
                ledger.retry_errors()
                self.assertEqual({row["seed"] for row in ledger.rows() if row["status"] == "pending"},
                                 {100001, 100002})
                for seed in (100001, 100002):
                    receipt = queue.write_receipt("worker", 0, {
                        "mode": "demo_clean", "task": "one", "seed": seed,
                        "status": "success", "instruction": "pick it up",
                    })
                    ledger.apply_receipt(receipt)
                final = summarize(ledger.rows())
                self.assertEqual(final["completed"], 3)
                self.assertIsNone(final["official_success_rate"])

    def test_only_complete_full_campaign_has_formal_rate(self):
        manifest = build_manifest(load_seed_cache())
        rows = [dict(row, status="policy_fail") for row in manifest["episodes"]]
        rows[0]["status"] = "success"
        self.assertEqual(summarize(rows, manifest)["official_success_rate"], 1 / 10000)
        self.assertIsNone(summarize(rows)["official_success_rate"])
        debug = build_manifest(cache(ROBOTWIN_TASKS, ["demo_clean", "demo_randomized"], 100))
        self.assertIsNone(summarize(rows, debug)["official_success_rate"])
        rows[1]["status"] = "env_error"
        self.assertIsNone(summarize(rows, manifest)["official_success_rate"])

    def test_reopening_ledger_preserves_outcomes_and_rejects_other_manifest(self):
        source = cache(["one"], ["demo_clean"], 100)
        manifest = build_manifest(source, tasks=["one"], modes=["demo_clean"], seeds=[100000, 100001])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.sqlite"
            with Ledger(path, manifest) as ledger:
                queue = ShardQueue(directory, [0])
                receipt = queue.write_receipt("worker", 0, {
                    "mode": "demo_clean", "task": "one", "seed": 100000,
                    "status": "policy_fail", "instruction": "pick it up",
                })
                ledger.apply_receipt(receipt)
                with ledger.db:
                    ledger.db.execute("UPDATE episodes SET status='running' WHERE seed=100001")
            with Ledger(path, manifest) as ledger:
                ledger.recover_interrupted()
                self.assertEqual([row["seed"] for row in ledger.rows() if row["status"] == "pending"], [100001])
            manifest["episodes"][0]["instruction_type"] = "changed"
            with self.assertRaisesRegex(ValueError, "different frozen manifest"):
                with Ledger(path, manifest):
                    pass


if __name__ == "__main__":
    unittest.main()
