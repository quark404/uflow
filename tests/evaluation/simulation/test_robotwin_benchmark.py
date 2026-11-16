"""Benchmark planning and episode receipts. Last modified: 2026-11-16."""

import argparse
import importlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from evaluation.simulation.benchmark.robotwin2 import summarize_physics, trace_physics
from evaluation.simulation.benchmark.robotwin_collision import SelfCollisionGuard
from evaluation.simulation.scripts.robotwin2_suite import HERE, build_plan, parse_episodes, run_benchmark, summarize
from evaluation.simulation.scripts.robotwin2_parallel import recover_completed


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

    def test_physics_trace_is_scoped_and_restores_scene_step(self):
        joint = SimpleNamespace(get_drive_target=lambda: np.array([0.3]),
                                get_drive_velocity_target=lambda: np.array([0.1]))
        entity = SimpleNamespace(get_active_joints=lambda: [joint], get_qpos=lambda: [0.2],
                                 get_qvel=lambda: [0.4])
        robot = SimpleNamespace(left_entity=entity, right_entity=entity,
                                left_arm_joints=[joint], right_arm_joints=[joint])
        contact = SimpleNamespace(bodies=[SimpleNamespace(get_name=lambda: "link"),
                                          SimpleNamespace(get_name=lambda: "table")],
                                  points=[SimpleNamespace(impulse=np.array([0.0, 0.3, 0.4]))])
        scene = SimpleNamespace(step=mock.Mock(), get_contacts=lambda: [contact])
        original = scene.step
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "physics.jsonl"
            with mock.patch.dict(os.environ, {"UFLOW_ROBOTWIN_PHYSICS_TRACE": json.dumps([str(path), 2, 3])}):
                with trace_physics(SimpleNamespace(robot=robot, scene=scene), 1):
                    scene.step()
                self.assertFalse(path.exists())
                with self.assertRaisesRegex(RuntimeError, "test"):
                    with trace_physics(SimpleNamespace(robot=robot, scene=scene), 2):
                        scene.step()
                        raise RuntimeError("test")
            self.assertIs(scene.step, original)
            row = json.loads(path.read_text())
            self.assertEqual((row["step"], row["substep"]), (2, 0))
            self.assertEqual(row["before"]["left"]["qpos"], [0.2])
            self.assertAlmostEqual(row["contacts"][0]["impulse"], 0.5)

    def test_self_collision_guard_checks_path_and_preserves_other_arm(self):
        names = [f"{arm}_joint{index}" for arm in ("fl", "fr") for index in range(1, 7)]
        joints = [SimpleNamespace(get_name=lambda name=name: name) for name in names]
        entity = SimpleNamespace(get_active_joints=lambda: joints, get_qpos=lambda: np.zeros(12))
        pair = SimpleNamespace(link_name1="fl_link2", link_name2="fl_link5")
        planner = SimpleNamespace(user_joint_names=names,
                                  check_for_self_collision=lambda q: [pair] if 0.2 < q[0] < 0.7 else [])
        robot = SimpleNamespace(left_entity=entity, right_entity=entity,
                                left_mplib_planner=SimpleNamespace(planner=planner))
        guard = SelfCollisionGuard(robot, spacing=0.03)
        current = np.zeros(14)
        action = np.zeros(14)
        action[[0, 6, 7, 13]] = [0.8, 1, 0.1, 1]
        result, diagnostics = guard.filter(current, action)
        self.assertEqual(diagnostics["fractions"], [0.25, 1.0])
        self.assertEqual(diagnostics["new_collision_pairs"][0], [("fl_link2", "fl_link5")])
        np.testing.assert_allclose(result[[0, 6, 7, 13]], [0.2, 0, 0.1, 1])

    def test_physics_summary_restores_scene_and_records_substeps_on_error(self):
        joint = object()
        entity = SimpleNamespace(get_active_joints=lambda: [joint], get_qvel=lambda: [-2.5])
        robot = SimpleNamespace(left_entity=entity, right_entity=entity,
                                left_arm_joints=[joint], right_arm_joints=[joint])
        contact = SimpleNamespace(bodies=[SimpleNamespace(get_name=lambda: "link"),
                                          SimpleNamespace(get_name=lambda: "table")],
                                  points=[SimpleNamespace(impulse=np.array([0.0, 0.3, 0.4]))])
        scene = SimpleNamespace(step=mock.Mock(), get_contacts=lambda: [contact])
        original = scene.step
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.jsonl"
            with mock.patch.dict(os.environ, {"UFLOW_ROBOTWIN_PHYSICS_SUMMARY_PATH": str(path)}):
                with self.assertRaisesRegex(RuntimeError, "test"):
                    with summarize_physics(SimpleNamespace(robot=robot, scene=scene), 7):
                        scene.step()
                        scene.step()
                        raise RuntimeError("test")
            self.assertIs(scene.step, original)
            row = json.loads(path.read_text())
            self.assertEqual((row["step"], row["substeps"]), (7, 2))
            self.assertEqual(row["max_joint_speed"], {"left": 2.5, "right": 2.5})
            self.assertAlmostEqual(row["max_contact_impulse"], 0.5)
            self.assertEqual(row["max_contact_bodies"], ["link", "table"])

    def test_replans_are_recorded_per_episode(self):
        text = self.text.replace("step: 7 / 100\n", "step: 7 / 100\n[POLICY_REPLAN] step=7\n"
                                 "[TOPP_NEAR_ZERO_SKIPPED] arm=left max_delta=0.000013\n"
                                 "[TOPP_SHORT_PATH_FALLBACK] arm=right max_delta=0.0012\n")
        rows = parse_episodes(text, self.plan[0], 0)
        self.assertEqual([row["replans"] for row in rows], [1, 0])
        self.assertEqual([row["topp_near_zero_skips"] for row in rows], [1, 0])
        self.assertEqual([row["topp_short_path_fallbacks"] for row in rows], [1, 0])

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

    def test_recovery_preserves_completed_seeds_before_an_episode_error(self):
        text = self.text.split("[EPISODE_DONE] episode=2")[0]
        text += "[EPISODE_SKIP] episode=2/2 seed=100002 retries_exhausted=0\n"
        recovered = parse_episodes(text, self.plan[0], 0, allow_partial=True)
        self.assertEqual([row["seed"] for row in recovered], [100001])
        with self.assertRaises(ValueError):
            parse_episodes(text, self.plan[0], 0)
        for invalid in (text.replace("seed=100001", "seed=999"),
                        text + "[SEED_FALLBACK] seed=999",
                        text + "[CACHED_SEED_SKIP] seed=100002"):
            with self.assertRaises(ValueError):
                parse_episodes(invalid, self.plan[0], 0, allow_partial=True)

    def test_recovery_plan_does_not_repeat_completed_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "worker_0/evaluation"
            log = output / "demo_clean/pick/client.log"
            log.parent.mkdir(parents=True)
            (output / "manifest.json").write_text(json.dumps({
                "plan": self.plan[:1], "seed_offset": 0}))
            log.write_text(self.text.split("[EPISODE_DONE] episode=2")[0]
                           + "[EPISODE_SKIP] episode=2/2 seed=100002\n")
            recovered = recover_completed(root, self.plan[0])
            self.assertEqual(set(recovered), {0})
            self.assertEqual(sorted(set(range(2)) - recovered.keys()), [1])
            self.assertTrue(recovered[0]["success"])

    def test_driver_stops_when_fixed_seed_is_skipped(self):
        with mock.patch.dict(sys.modules, {"eval_policy": mock.Mock()}):
            driver = importlib.import_module("evaluation.simulation.scripts.robotwin2_cached_driver")
        for marker in ("[SEED_FALLBACK]", "[CACHED_SEED_SKIP]", "[EPISODE_SKIP]"):
            output = io.StringIO()
            guard = driver.FixedSeedOutput(output)
            guard.write("ordinary progress\n")
            with self.assertRaises(SystemExit):
                guard.write(marker + " seed=100001")
            self.assertIn(marker, output.getvalue())

    def test_instruction_generation_seed_preserves_global_random_state(self):
        with mock.patch.dict(sys.modules, {"eval_policy": mock.Mock()}):
            driver = importlib.import_module("evaluation.simulation.scripts.robotwin2_cached_driver")
        seeded = driver.deterministic_descriptions(lambda: [random.random() for _ in range(3)], 42)
        state = random.getstate()
        self.assertEqual(seeded(), seeded())
        self.assertEqual(random.getstate(), state)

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
                                  max_joint_step=None, trace_actions=False, trace_physics=None, physics_summary=False,
                                  experimental_self_collision_guard=False, experimental_short_path_fallback=False,
                                  experimental_chunk_blend_steps=0, experimental_state_source="actual",
                                  instruction=None, instruction_seed=None,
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
