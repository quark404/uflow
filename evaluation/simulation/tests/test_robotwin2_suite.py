"""RoboTwin benchmark scope and protocol. Last modified: 2026-11-18."""

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from evaluation.simulation.scripts.robotwin2_suite import (
    ROBOTWIN_TASKS,
    build_plan,
    describe_protocol,
    run_benchmark,
    validate_task_selection,
    verify_prepared_environment,
)


class RoboTwinProtocolTest(unittest.TestCase):
    def test_native_driver_defaults_to_the_policy_normalization_key(self):
        import yaml
        path = Path(__file__).resolve().parents[1] / "configs/robotwin2.yaml"
        self.assertIsNone(yaml.safe_load(path.read_text())["unnorm_key"])

    def test_clean2500_client_accepts_exact_eef8_contract_with_and_without_state(self):
        from evaluation.simulation.benchmark.robotwin2 import ModelClient
        fields = [f"arm_{arm}_{field}" for arm in (0, 1)
                  for field in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")]
        contract = {"fields": fields, "scale": [1] * 16,
                    "semantics": "hwm_joint_target:eef8:lerobot_action_from_previous_observation",
                    "state_normalization": {"fields": fields,
                        "semantics": "source_observation_state_at_t_physical_provenance_unknown"}}
        key = "robotwin2_clean_2500"
        metadata = {"available_unnorm_keys": [key], "default_unnorm_key": key,
                    "action_chunk_size": 16, "action_contracts": {key: contract}}
        with mock.patch.dict("os.environ", {"UFLOW_ROBOTWIN_EEF_URDF": "/pinned.urdf"}), \
                mock.patch("evaluation.simulation.benchmark.robotwin_eef7.RobotwinEEF7"):
            for enabled in (False, True):
                metadata["proprio_enabled"] = enabled
                client = ModelClient(connection=SimpleNamespace(metadata=metadata))
                self.assertEqual(client.unnorm_key, key)
                self.assertTrue(client.eef8)
            contract["state_normalization"]["semantics"] = "unrelated_state"
            with self.assertRaisesRegex(ValueError, "state"):
                ModelClient(connection=SimpleNamespace(metadata=metadata))

    def test_clean2500_state_uses_original_normalization(self):
        import numpy as np
        import torch
        from tests.evaluation.simulation.test_simulation_eval import make_policy
        from deployment.model_server.policy import CheckpointPolicy
        original = make_policy()
        original.model.cfg.state_dim = 3
        contract = dict(original.normalizations["test"])
        state = {**contract, "scale": [2., 4., 5.], "shift": [1., 2., 3.],
                 "semantics": "source_observation_state_at_t_physical_provenance_unknown"}
        contract["state_normalization"] = state
        policy = CheckpointPolicy(original.model, original.config, {"robotwin2_clean_2500": contract},
                                  original.image_encoder, original.text_encoder, steps=2)
        example = {"image": [np.zeros((224, 224, 3), np.uint8)],
                   "lang": "pick cup", "state": np.array([3., 6., 8.])}
        with mock.patch("deployment.model_server.policy.sample_vla",
                        return_value={"A": torch.zeros(1, 5, 3)}) as sampler:
            policy.predict_action([example])
        torch.testing.assert_close(sampler.call_args.args[1]["state"], torch.ones(1, 3))
        self.assertEqual(policy.normalizations["robotwin2_clean_2500"]["state_normalization"], state)

    def test_prepared_cache_checks_simulator_environment_not_screening_source(self):
        import os
        from unittest.mock import patch
        cache = {'metadata': {'image_id': 'pinned', 'runtime_hashes': {'envs/task.py': 'runtime'}}}
        with patch.dict(os.environ, {'ROBOTWIN_CLIENT_IMAGE_ID': 'pinned'}), \
                patch('evaluation.simulation.robotwin2.prepare.fingerprint',
                      return_value={'envs/task.py': 'runtime'}) as fingerprint:
            verify_prepared_environment(cache, Path('/runtime'), ['task'], ['demo_clean'])
            fingerprint.return_value = {'envs/task.py': 'different'}
            with self.assertRaisesRegex(ValueError, 'simulator files'):
                verify_prepared_environment(cache, Path('/runtime'), ['task'], ['demo_clean'])

    def test_list_tasks_needs_no_runtime_or_seed_cache(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "evaluation.simulation.scripts.robotwin2_suite", "--list-tasks"],
            check=True, capture_output=True, text=True,
        )
        listing = json.loads(result.stdout)
        self.assertEqual(listing["task_count"], 50)
        self.assertEqual(listing["tasks"], list(ROBOTWIN_TASKS))
        self.assertIn("adjust_bottle", listing["tasks"])
        self.assertIn("turn_switch", listing["tasks"])

    def test_all_requires_exact_canonical_tasks_in_each_mode(self):
        cache = {"tasks": {
            f"{mode}/{task}": [i for i in range(100)]
            for mode in ("demo_clean", "demo_randomized") for task in ROBOTWIN_TASKS
        }}
        plan = build_plan(cache, ["all"], ["demo_clean", "demo_randomized"], 100, 0)
        validate_task_selection(plan, ["all"], ["demo_clean", "demo_randomized"])
        self.assertEqual(len(plan), 100)
        self.assertEqual(sum(len(job["seeds"]) for job in plan), 10000)
        for mode in ("demo_clean", "demo_randomized"):
            del cache["tasks"][f"{mode}/turn_switch"]
        missing = build_plan(cache, ["all"], ["demo_clean", "demo_randomized"], 100, 0)
        with self.assertRaisesRegex(ValueError, "turn_switch"):
            validate_task_selection(missing, ["all"], ["demo_clean", "demo_randomized"])

    def test_explicit_subset_and_unknown_task(self):
        plan = [{"mode": "demo_clean", "task": "adjust_bottle", "seeds": [1]}]
        validate_task_selection(plan, ["adjust_bottle"], ["demo_clean"])
        with self.assertRaisesRegex(ValueError, "unknown"):
            validate_task_selection([{"mode": "demo_clean", "task": "fake", "seeds": [1]}],
                                    ["fake"], ["demo_clean"])

    def test_prepared_cache_plan_uses_screened_seeds_and_instructions(self):
        from evaluation.simulation.scripts.robotwin2_suite import prepared_to_fixed
        cache = {'format': 'uflow_robotwin2_prepared_seeds_v1',
                 'metadata': {'tasks': ['adjust_bottle'], 'modes': ['demo_clean'], 'target': 2},
                 'tasks': {'demo_clean/adjust_bottle': [
                     {'seed': 100001, 'instruction': 'one'}, {'seed': 100003, 'instruction': 'two'}]}}
        fixed = prepared_to_fixed(cache)
        plan = build_plan(fixed, ['adjust_bottle'], ['demo_clean'], 1, 1)
        self.assertEqual(plan[0]['seeds'], [100003])

    def test_training_domain_is_not_inferred_from_evaluation(self):
        plan = [{"mode": mode, "task": task, "seeds": list(range(100))}
                for mode in ("demo_clean", "demo_randomized") for task in ROBOTWIN_TASKS]
        clean = describe_protocol(plan, "clean", 0)
        self.assertEqual(clean["modes"]["demo_clean"]["train_to_eval"], "clean2clean")
        self.assertEqual(clean["modes"]["demo_randomized"]["train_to_eval"], "clean2random")
        self.assertTrue(clean["modes"]["demo_clean"]["full_50x100_coverage"])
        self.assertEqual(describe_protocol(plan, "randomized", 0)["modes"]["demo_randomized"]["train_to_eval"],
                         "random2random")
        self.assertIsNone(describe_protocol(plan, "mixed", 0)["modes"]["demo_clean"]["train_to_eval"])
        self.assertIsNone(describe_protocol(plan, "unknown", 0)["modes"]["demo_randomized"]["train_to_eval"])
        self.assertFalse(describe_protocol(plan[:1], "clean", 0)["modes"]["demo_clean"]["full_50x100_coverage"])
        self.assertFalse(describe_protocol(plan, "clean", 1)["modes"]["demo_clean"]["full_50x100_coverage"])

    def test_instruction_split_follows_scene_by_default_and_can_be_overridden(self):
        plan = [{"mode": mode, "task": "adjust_bottle", "seeds": [1]}
                for mode in ("demo_clean", "demo_randomized")]
        defaults = describe_protocol(plan, "unknown", 0)
        self.assertEqual(defaults["modes"]["demo_clean"]["instruction_type"], "seen")
        self.assertEqual(defaults["modes"]["demo_randomized"]["instruction_type"], "unseen")
        explicit = describe_protocol(plan, "unknown", 0, instruction_type="unseen",
                                     fixed_instruction=True)
        self.assertEqual(explicit["modes"]["demo_clean"]["instruction_type"], "unseen")
        self.assertTrue(explicit["fixed_instruction"])

    def test_driver_receives_scene_instruction_split(self):
        plan = [{"mode": mode, "task": "adjust_bottle", "seeds": [100001]}
                for mode in ("demo_clean", "demo_randomized")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "runtime"
            for name in ("script/eval_policy.py", "assets/objects/objaverse/list.json",
                         "task_config/demo_clean.yml", "task_config/demo_randomized.yml"):
                path = runtime / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            seed_cache, driver = root / "seeds.json", root / "driver.py"
            seed_cache.write_text("{}")
            driver.write_text("")
            args = argparse.Namespace(
                runtime=str(runtime), result_root=str(root / "result"), modes=["demo_clean", "demo_randomized"],
                host="localhost", port=5694, execute_horizon=16, episodes=1, seed=0, seed_offset=0,
                max_joint_step=None, trace_actions=False, trace_physics=None, physics_summary=False,
                experimental_self_collision_guard=False, experimental_short_path_fallback=False,
                experimental_chunk_blend_steps=0, experimental_state_source="actual",
                instruction=None, instruction_seed=None, instruction_type="auto", train_domain="clean",
                skip_render_check=True, save_video=False, task_timeout=20,
            )
            commands = []

            def finish(command, **kwargs):
                commands.append(command)
                self.assertEqual(kwargs["env"]["UFLOW_ROBOTWIN_SKIP_WRIST_RGB"], "0")
                kwargs["stdout"].write(
                    "[EPISODE_START] episode=1/1 seed=100001 source=cached cache_index=0 attempt=1/1\n"
                    "step: 1 / 100\n"
                    "[EPISODE_DONE] episode=1/1 seed=100001 source=cached cache_index=0 attempt=1/1 success=1\n")

            client = SimpleNamespace(client=SimpleNamespace(metadata={}), close=mock.Mock())
            fake = SimpleNamespace(ModelClient=mock.Mock(return_value=client))
            with mock.patch.dict(sys.modules, {"evaluation.simulation.benchmark.robotwin2": fake}), \
                    mock.patch("evaluation.simulation.scripts.robotwin2_suite.subprocess.run", side_effect=finish), \
                    mock.patch("builtins.print"):
                run_benchmark(args, plan, seed_cache, driver)
            self.assertEqual([cmd[cmd.index("--instruction_type") + 1] for cmd in commands], ["seen", "unseen"])
            metrics = json.loads((root / "result/metrics.json").read_text())
            manifest = json.loads((root / "result/manifest.json").read_text())
            self.assertFalse(manifest["skip_wrist_rgb"])
            self.assertEqual(metrics["protocol"]["modes"]["demo_clean"]["train_to_eval"], "clean2clean")
            self.assertEqual(metrics["protocol"]["modes"]["demo_randomized"]["train_to_eval"], "clean2random")

    def test_prepared_driver_does_not_inherit_experimental_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "runtime"
            for name in ("script/eval_policy.py", "assets/objects/objaverse/list.json",
                         "task_config/demo_clean.yml"):
                path = runtime / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            seed_cache, driver = root / "seeds.json", root / "driver.py"
            seed_cache.write_text(json.dumps({"metadata": {"source_hashes": {"screening.py": "hash"}},
                                             "tasks": {"demo_clean/adjust_bottle": [
                {"seed": 100001, "instruction": "frozen"}]}}))
            driver.write_text("")
            args = argparse.Namespace(
                runtime=str(runtime), result_root=str(root / "result"), modes=["demo_clean"],
                prepared_seeds=str(seed_cache), host="localhost", port=5694, execute_horizon=16,
                episodes=1, seed=0, seed_offset=0, max_joint_step=None, trace_actions=False,
                trace_physics=None, physics_summary=False, experimental_self_collision_guard=False,
                experimental_short_path_fallback=False, experimental_chunk_blend_steps=0,
                experimental_state_source="actual", instruction=None, instruction_seed=None,
                instruction_type="auto", train_domain="unknown", skip_render_check=True,
                save_video=False, task_timeout=20,
            )
            plan = [{"mode": "demo_clean", "task": "adjust_bottle", "seeds": [100001]}]
            skip_wrist_values = []
            def finish(command, **kwargs):
                environment = kwargs["env"]
                self.assertEqual(environment["ROBOTWIN_EXPERT_CHECK"], "0")
                skip_wrist_values.append(environment["UFLOW_ROBOTWIN_SKIP_WRIST_RGB"])
                self.assertNotIn("UFLOW_ROBOTWIN_SHORT_PATH_FALLBACK", environment)
                self.assertNotIn("UFLOW_ROBOTWIN_INSTRUCTION", environment)
                self.assertEqual(json.loads(environment["UFLOW_ROBOTWIN_PREPARED_EPISODES"])[0]["instruction"],
                                 "frozen")
                kwargs["stdout"].write(
                    "[EPISODE_START] episode=1/1 seed=100001 source=cached cache_index=0 attempt=1/1\n"
                    "step: 1 / 100\n"
                    "[EPISODE_DONE] episode=1/1 seed=100001 source=cached cache_index=0 attempt=1/1 success=1\n")
            client = SimpleNamespace(client=SimpleNamespace(metadata={}), close=mock.Mock())
            fake = SimpleNamespace(ModelClient=mock.Mock(return_value=client))
            with mock.patch.dict(sys.modules, {"evaluation.simulation.benchmark.robotwin2": fake}), \
                    mock.patch.dict("os.environ", {"UFLOW_ROBOTWIN_SHORT_PATH_FALLBACK": "1",
                                                  "UFLOW_ROBOTWIN_INSTRUCTION": "wrong"}), \
                    mock.patch("evaluation.simulation.scripts.robotwin2_suite.verify_prepared_environment"), \
                    mock.patch("evaluation.simulation.scripts.robotwin2_suite.subprocess.run", side_effect=finish), \
                    mock.patch("builtins.print"):
                run_benchmark(args, plan, seed_cache, driver)
                args.keep_wrist_images = True
                args.result_root = str(root / "control")
                run_benchmark(args, plan, seed_cache, driver)
            manifest = json.loads((root / "result/manifest.json").read_text())
            self.assertTrue(manifest["skip_wrist_rgb"])
            control = json.loads((root / "control/manifest.json").read_text())
            self.assertFalse(control["skip_wrist_rgb"])
            self.assertEqual(skip_wrist_values, ["1", "0"])

    def test_wrist_capture_can_be_restored_for_control_runs(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "evaluation.simulation.scripts.robotwin2_suite", "--help"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn("--keep-wrist-images", result.stdout)


if __name__ == "__main__":
    unittest.main()
