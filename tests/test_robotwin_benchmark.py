"""Small CPU-only checks for benchmark planning and HWM episode receipts."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from evaluation.simulation.scripts.robotwin2_suite import HERE, build_plan, parse_episodes, run_benchmark, summarize


class BenchmarkCheck(unittest.TestCase):
    def setUp(self):
        self.cache = {"tasks": {"demo_clean/pick": [100001, 100002],
                                "demo_randomized/pick": [100003, 100004]}}
        self.plan = build_plan(self.cache, ["all"], ["demo_clean", "demo_randomized"], 2, 0)
        self.text = (
            "[EPISODE_START] episode=1/2 seed=100001 source=cached cache_index=0 attempt=1/6\n"
            "step: 1 / 100\nstep: 7 / 100\n"
            "[EPISODE_DONE] episode=1/2 seed=100001 source=cached cache_index=0 attempt=1/6 success=1\n"
            "[EPISODE_START] episode=2/2 seed=100002 source=cached cache_index=1 attempt=1/6\n"
            "step: 100 / 100\n"
            "[EPISODE_DONE] episode=2/2 seed=100002 source=cached cache_index=1 attempt=1/6 success=0\n"
        )

    def test_fixed_plan_and_receipts(self):
        rows = parse_episodes(self.text, self.plan[0], 0)
        self.assertEqual([row["seed"] for row in rows], [100001, 100002])
        self.assertEqual([row["steps"] for row in rows], [7, 100])
        report = summarize(rows, [self.plan[0]])
        self.assertEqual(report["modes"]["demo_clean"]["task_macro_success_rate"], 0.5)
        self.assertEqual(report["overall"]["episodes"], 2)

    def test_invalid_plans(self):
        for tasks, count, offset in ((["missing"], 1, 0), (["pick", "pick"], 1, 0),
                                     (["all"], 3, 0), (["all"], 1, -1), (["all"], 0, 0)):
            with self.assertRaises(ValueError):
                build_plan(self.cache, tasks, ["demo_clean"], count, offset)

    def test_partial_duplicate_and_substituted_results_are_rejected(self):
        for text in (self.text.split("[EPISODE_DONE] episode=2")[0],
                     self.text + self.text,
                     self.text.replace("source=cached", "source=fallback"),
                     self.text.replace("seed=100001", "seed=999"),
                     self.text + "[CACHED_SEED_SKIP] seed=100003",
                     self.text.replace("step: 100 / 100\n", ""),
                     self.text.replace("cache_index=1", "cache_index=8")):
            with self.assertRaises(ValueError):
                parse_episodes(text, self.plan[0], 0)

    def test_modes_remain_separate(self):
        clean = parse_episodes(self.text, self.plan[0], 0)
        randomized = [dict(row, mode="demo_randomized", seed=100003 + index, success=False)
                      for index, row in enumerate(clean)]
        report = summarize(clean + randomized, self.plan)
        self.assertEqual(report["modes"]["demo_clean"]["success_rate"], 0.5)
        self.assertEqual(report["modes"]["demo_randomized"]["success_rate"], 0.0)

    def test_offset_is_preserved(self):
        plan = build_plan(self.cache, ["pick"], ["demo_clean"], 1, 1)
        self.assertEqual(plan[0]["seeds"], [100002])

    def test_smoke_script_dry_run_needs_no_simulator_or_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            common = root / "examples/simBenchmarks/Robotwin/eval_horizon/common"
            common.mkdir(parents=True)
            (common / "valid_seed_cache.json").write_text(json.dumps({
                "tasks": {"demo_clean/adjust_bottle": [100001]}}))
            result = root / "result"
            completed = subprocess.run(
                ["bash", str(HERE / "robotwin2.sh"), "--smoke", "--dry-run",
                 "--unnorm-key", "abc130k", "--smoke-abc"],
                env={**os.environ, "HWM_ROOT": str(root), "RESULT_ROOT": str(result)},
                check=True, capture_output=True, text=True)
            plan = json.loads(completed.stdout)
            self.assertEqual((plan["planned_actions"], plan["seed"]), (1, 100001))
            self.assertTrue(plan["cross_source"])
            self.assertFalse(plan["simulation_started"])
            self.assertFalse(result.exists())

    def test_all_does_not_silently_drop_a_task_missing_in_one_mode(self):
        self.cache["tasks"]["demo_clean/extra"] = [100005, 100006]
        with self.assertRaises(ValueError):
            build_plan(self.cache, ["all"], ["demo_clean", "demo_randomized"], 2, 0)

    def run_fixture(self, root, subprocess_result):
        runtime = root / "runtime"
        for name in ("script/eval_policy.py", "assets/objects/objaverse/list.json",
                     "task_config/demo_clean.yml"):
            path = runtime / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        seed_cache, driver = root / "seeds.json", root / "driver.py"
        seed_cache.write_text(json.dumps(self.cache))
        driver.write_text("")
        args = argparse.Namespace(runtime=str(runtime), result_root=str(root / "result"),
                                  modes=["demo_clean"], host="127.0.0.1", port=5694,
                                  execute_horizon=16, episodes=2, seed=0, seed_offset=0,
                                  skip_render_check=True, save_video=False, task_timeout=20)
        client = SimpleNamespace(client=SimpleNamespace(metadata={"proprio_enabled": False}),
                                 close=mock.Mock())
        fake_module = SimpleNamespace(ModelClient=mock.Mock(return_value=client))
        with mock.patch.dict(sys.modules, {"evaluation.simulation.benchmark.robotwin2": fake_module}), \
                mock.patch("evaluation.simulation.scripts.robotwin2_suite.subprocess.run", side_effect=subprocess_result):
            run_benchmark(args, self.plan[:1], seed_cache, driver)

    def test_batch_outputs_and_no_runtime_mutation(self):
        def finish(command, **kwargs):
            self.assertIn("served-remotely", command)
            self.assertEqual(kwargs["env"]["ROBOTWIN_EXPERT_CHECK"], "1")
            self.assertEqual(kwargs["env"]["ROBOTWIN_SEED_CACHE_KEY"], "demo_clean/pick")
            kwargs["stdout"].write(self.text)

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("builtins.print"):
            root = Path(directory)
            self.run_fixture(root, finish)
            self.assertEqual((root / "runtime/script/eval_policy.py").read_text(), "{}")
            status = json.loads((root / "result/status.json").read_text())
            self.assertEqual(status, {"status": "complete", "episodes": 2})
            report = json.loads((root / "result/metrics.json").read_text())
            self.assertEqual(report["overall"]["success_rate"], 0.5)

    def test_timeout_keeps_failure_status_not_a_score(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("builtins.print"):
            root = Path(directory)
            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_fixture(root, subprocess.TimeoutExpired("fake-client", 20))
            self.assertEqual(json.loads((root / "result/status.json").read_text())["status"], "failed")
            self.assertFalse((root / "result/metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
