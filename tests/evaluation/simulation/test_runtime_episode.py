"""RoboTwin runtime episode protocol. Last modified: 2026-12-01."""

import importlib.util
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

from evaluation.simulation.benchmarks.robotwin2.episode import episode_instruction, run_episode
from evaluation.simulation.benchmarks.robotwin2.environment import configure_camera_capture
from evaluation.simulation.benchmarks.robotwin2.shard import evaluate_shard
from evaluation.simulation.runners.ledger import Ledger
from evaluation.simulation.runners.manifest import build_manifest
from evaluation.simulation.runners.shard_queue import ShardQueue
from evaluation.simulation.runners.summary import summarize


class RuntimeEpisodeTest(unittest.TestCase):
    def test_campaign_closes_policy_connection_after_shard(self):
        source = Path(__file__).resolve().parents[3] / "evaluation/simulation/benchmarks/robotwin2/campaign_policy.py"
        spec = importlib.util.spec_from_file_location("test_campaign_policy", source)
        module = importlib.util.module_from_spec(spec)
        upstream = mock.Mock()
        envs = mock.Mock()
        base_task = SimpleNamespace(Base_Task=object)
        episode = {"task": "adjust_bottle", "mode": "demo_clean", "instruction_type": "unseen", "seed": 12}
        payload = {"episodes": [episode], "queue_root": "/tmp/mock", "worker": "worker", "count": 1,
                   "seed_policy": "strict", "all_episodes": [episode], "used_seeds": [],
                   "fallback_seed_start": 100000, "cached_seed_max_retries": 3}
        modules = {"eval_policy": upstream, "envs": envs, "envs._base_task": base_task,
                   "evaluation.simulation.benchmarks.robotwin2.expert": SimpleNamespace(fix_clutter_bounds=mock.Mock())}
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.dict(os.environ, {"UFLOW_ROBOTWIN_SHARD": json.dumps(payload),
                                             "ROBOTWIN_EVAL_RESULT_ROOT": "/tmp/mock"}):
            spec.loader.exec_module(module)
            model = mock.Mock()
            with mock.patch.object(module, "local_embodiment"), mock.patch.object(module, "fix_clutter_bounds"), \
                    mock.patch.object(module, "evaluate_shard", return_value=1):
                result = module.evaluate("adjust_bottle", mock.Mock(), {"task_config": "demo_clean"},
                                         model, 0, instruction_type="unseen")
            self.assertEqual(result, (13, 1))
            model.close.assert_called_once_with()
            model.reset_mock()
            with mock.patch.object(module, "local_embodiment"), mock.patch.object(module, "fix_clutter_bounds"), \
                    mock.patch.object(module, "evaluate_shard", side_effect=RuntimeError("shard failed")):
                with self.assertRaisesRegex(RuntimeError, "shard failed"):
                    module.evaluate("adjust_bottle", mock.Mock(), {"task_config": "demo_clean"},
                                    model, 0, instruction_type="unseen")
            model.close.assert_called_once_with()

    def make_runtime(self):
        task = mock.Mock()
        task.plan_success = True
        task.check_success.return_value = True
        task.play_once.return_value = {"info": {"object": "bottle"}}
        task.take_action_cnt = 0
        task.step_lim = 1
        task.eval_success = False
        task.eval_video_path = None
        model = mock.Mock()
        model.client.metadata = {}
        evaluator = mock.Mock(side_effect=lambda env, *_: setattr(env, "eval_success", True))
        upstream = SimpleNamespace(
            np=np,
            generate_episode_descriptions=mock.Mock(return_value=[{"unseen": ["turn the bottle"]}]),
            eval_function_decorator=lambda _name, function: evaluator if function == "eval" else mock.Mock(),
        )
        args = {"render_freq": 1, "policy_name": "uflow", "task_name": "adjust_bottle"}
        episode = {"mode": "demo_clean", "task": "adjust_bottle", "seed": 12,
                   "model_seed": 12, "instruction_type": "unseen", "instruction_candidate_limit": 100,
                   "shard_id": 0}
        return task, model, upstream, args, episode

    def test_runs_expert_then_policy_and_returns_actual_instruction(self):
        task, model, upstream, args, episode = self.make_runtime()
        receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10)
        self.assertEqual(receipt["status"], "success")
        self.assertEqual(receipt["instruction"], "turn the bottle")
        self.assertEqual(task.setup_demo.call_count, 2)
        self.assertEqual(task.close_env.call_count, 2)
        model.start_episode.assert_called_once_with(12)
        upstream.generate_episode_descriptions.assert_called_once_with(
            "adjust_bottle", [{"object": "bottle"}], 100)
        self.assertEqual(set(receipt["timings"]), {
            "t_worker_startup", "t_env_setup", "t_expert_check", "t_env_step_render",
            "t_rpc_infer", "t_server_forward", "t_server_queue_wait", "t_episode_total"})
        self.assertTrue(all(value >= 0 for value in receipt["timings"].values()))
        self.assertEqual(receipt["inference_metrics"]["get_obs_count"], task.get_obs.call_count)
        self.assertEqual(receipt["inference_metrics"]["rpc_count"], 0)

    def test_frozen_instruction_skips_expert_and_initializes_success_state(self):
        task, model, upstream, args, episode = self.make_runtime()
        episode["instruction"] = "frozen instruction"
        with mock.patch("evaluation.simulation.benchmarks.robotwin2.episode.initialize_success_state") as initialize:
            receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10)
        self.assertEqual(receipt["status"], "success")
        self.assertEqual(receipt["instruction"], "frozen instruction")
        self.assertEqual(task.setup_demo.call_count, 1)
        task.play_once.assert_not_called()
        upstream.generate_episode_descriptions.assert_not_called()
        initialize.assert_called_once_with("adjust_bottle", task)

    def test_online_expert_check_still_uses_frozen_instruction(self):
        task, model, upstream, args, episode = self.make_runtime()
        episode["instruction"] = "frozen instruction"
        receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10,
                              online_expert_check=True)
        self.assertEqual(receipt["instruction"], "frozen instruction")
        self.assertEqual(task.setup_demo.call_count, 2)
        task.play_once.assert_called_once()

    def test_deferred_observation_respects_video_and_random_lighting(self):
        for video, lighting, expected in ((None, False, 1), ("video", False, 2), (None, True, 2)):
            with self.subTest(video=video, lighting=lighting):
                task, model, upstream, args, episode = self.make_runtime()
                episode["instruction"] = "frozen"
                task.eval_video_path = video
                task.render_freq = 0
                task.crazy_random_light = lighting
                model.client.metadata = {"camera_roles": ["main"], "image_count": 1}
                task.cameras.static_camera_list = []
                task.cameras.static_camera_name = []
                task.get_obs.return_value = {"frame": 1}

                def evaluate(env, _, observation):
                    if env.take_action_cnt == 0:
                        if callable(observation):
                            self.assertIs(observation(), observation())
                    env.take_action_cnt += 1

                upstream.eval_function_decorator = lambda _, name: evaluate if name == "eval" else mock.Mock()
                with mock.patch("evaluation.simulation.benchmarks.robotwin2.episode.initialize_success_state"), \
                        mock.patch("evaluation.simulation.benchmarks.robotwin2.episode.subprocess.Popen"):
                    task.step_lim = 2
                    run_episode(task, args, model, upstream, episode, episode_index=0, count=10,
                                video_size="4x4")
                self.assertEqual(task.get_obs.call_count, expected)

    def test_only_explicit_main_camera_profile_skips_wrist_capture(self):
        camera = SimpleNamespace(collect_wrist_camera=True, static_camera_list=["head", "front"],
                                 static_camera_name=["head_camera", "front_camera"])
        camera.update_picture = mock.Mock(side_effect=lambda: (camera.collect_wrist_camera,
                                                                list(camera.static_camera_name)))
        camera.get_rgba = mock.Mock(side_effect=lambda: (camera.collect_wrist_camera,
                                                          list(camera.static_camera_name)))
        configure_camera_capture(camera, {"camera_roles": ["main"], "image_count": 1}, {})
        self.assertEqual(camera.update_picture(), (False, ["head_camera"]))
        self.assertEqual(camera.get_rgba(), (False, ["head_camera"]))
        self.assertTrue(camera.collect_wrist_camera)
        self.assertEqual(camera.static_camera_name, ["head_camera", "front_camera"])
        for metadata, data_type in (({}, {}), ({"camera_roles": ["main", "wrist"], "image_count": 2}, {}),
                                    ({"camera_roles": ["main"], "image_count": 1}, {"depth": True})):
            other = SimpleNamespace(collect_wrist_camera=True)
            other.update_picture = mock.Mock(side_effect=lambda: other.collect_wrist_camera)
            other.get_rgba = mock.Mock(side_effect=lambda: other.collect_wrist_camera)
            configure_camera_capture(other, metadata, data_type)
            self.assertTrue(other.update_picture())
            self.assertTrue(other.get_rgba())

    def test_instruction_is_episode_scoped_and_restores_global_rng(self):
        task, model, upstream, args, episode = self.make_runtime()

        def generate(_task, _info, count):
            return [{"unseen": [f"{random.randrange(100000)}-{np.random.randint(100000)}"
                                for _ in range(count)]}]

        upstream.generate_episode_descriptions = generate
        random.seed(17)
        np.random.seed(23)
        python_state, numpy_state = random.getstate(), np.random.get_state()
        expected = episode_instruction(upstream, episode, {"object": "bottle"})
        self.assertEqual(python_state, random.getstate())
        self.assertEqual(numpy_state[0], np.random.get_state()[0])
        np.testing.assert_array_equal(numpy_state[1], np.random.get_state()[1])
        self.assertEqual(numpy_state[2:], np.random.get_state()[2:])
        for seed in range(10):
            random.seed(seed)
            np.random.seed(seed)
            episode_instruction(upstream, {**episode, "seed": seed}, {"object": "bottle"})
            self.assertEqual(expected, episode_instruction(upstream, episode, {"object": "bottle"}))
        self.assertNotEqual(expected, episode_instruction(
            upstream, {**episode, "mode": "demo_randomized"}, {"object": "bottle"}))

    def test_instruction_is_equal_in_distinct_processes(self):
        program = """
import random
import numpy as np
from types import SimpleNamespace
from evaluation.simulation.benchmarks.robotwin2.episode import episode_instruction
def generate(task, info, count):
    return [{"unseen": [f"{random.randrange(100000)}-{np.random.randint(100000)}"
                        for _ in range(count)]}]
upstream = SimpleNamespace(np=np, generate_episode_descriptions=generate)
episode = {"mode": "demo_clean", "task": "adjust_bottle", "seed": 12, "instruction_type": "unseen",
           "instruction_candidate_limit": 100}
random.seed(int(__import__("os").environ["PYTHONHASHSEED"]))
np.random.seed(int(__import__("os").environ["PYTHONHASHSEED"]))
print(episode_instruction(upstream, episode, {}))
"""
        outputs = [
            subprocess.check_output([sys.executable, "-c", program], text=True,
                                    env={**os.environ, "PYTHONHASHSEED": str(seed)})
            for seed in (1, 123)
        ]
        self.assertEqual(*outputs)

    def test_instruction_generator_error_restores_rng(self):
        _, _, upstream, _, episode = self.make_runtime()
        upstream.generate_episode_descriptions.side_effect = RuntimeError("generator error")
        python_state, numpy_state = random.getstate(), np.random.get_state()
        with self.assertRaisesRegex(RuntimeError, "generator error"):
            episode_instruction(upstream, episode, {})
        self.assertEqual(python_state, random.getstate())
        np.testing.assert_array_equal(numpy_state[1], np.random.get_state()[1])
        self.assertEqual(numpy_state[2:], np.random.get_state()[2:])

    def test_instruction_is_persisted_in_receipt_and_ledger(self):
        task, model, upstream, args, _ = self.make_runtime()
        manifest = build_manifest({"tasks": {"demo_clean/adjust_bottle": list(range(100))}},
                                  tasks=["adjust_bottle"], modes=["clean"], seeds=[12])
        with tempfile.TemporaryDirectory() as directory:
            queue = ShardQueue(directory, [0])
            evaluate_shard(task, args, model, upstream, manifest["episodes"], queue,
                           worker="client", count=1)
            receipt = next(Path(directory).glob("receipts/*/*.json"))
            with Ledger(Path(directory) / "ledger.sqlite", manifest) as ledger:
                ledger.apply_receipt(receipt)
                self.assertEqual(ledger.rows()[0]["instruction"], "turn the bottle")
                self.assertEqual(ledger.rows()[0]["status"], "success")

    def test_frozen_cache_preserves_instructions_for_selected_seeds(self):
        entries = [{"seed": seed, "instruction": f"instruction {seed}"} for seed in range(100)]
        manifest = build_manifest({"tasks": {"demo_clean/adjust_bottle": entries}},
                                  tasks=["adjust_bottle"], modes=["clean"], seeds=[12])
        self.assertEqual(manifest["episodes"][0]["instruction"], "instruction 12")

    def test_expert_or_setup_errors_are_not_policy_failures(self):
        task, model, upstream, args, episode = self.make_runtime()
        task.setup_demo.side_effect = RuntimeError("unstable")
        receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10)
        self.assertEqual(receipt["status"], "env_error")
        self.assertIn("unstable", receipt["error"])
        model.start_episode.assert_not_called()

    def test_expert_failure_records_which_check_failed(self):
        for plan_success, expected in ((False, "plan_success=False"), (True, "check_success=False")):
            with self.subTest(plan_success=plan_success):
                task, model, upstream, args, episode = self.make_runtime()
                task.plan_success = plan_success
                task.check_success.return_value = False
                receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10)
                self.assertEqual(receipt["status"], "env_error")
                self.assertEqual(receipt["error_phase"], "expert")
                self.assertIn(expected, receipt["error"])
                self.assertEqual(task.check_success.call_count, int(plan_success))
                model.start_episode.assert_not_called()

    def test_policy_failure_is_completed_and_inference_error_is_separate(self):
        task, model, upstream, args, episode = self.make_runtime()

        def finish_unsuccessful(env, *_):
            env.take_action_cnt = 1

        upstream.eval_function_decorator = lambda _name, function: (
            finish_unsuccessful if function == "eval" else lambda _model: None)
        receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10)
        self.assertEqual(receipt["status"], "policy_fail")
        task.take_action_cnt = 0
        upstream.eval_function_decorator = lambda _name, function: (
            mock.Mock(side_effect=RuntimeError("server down")) if function == "eval" else lambda _model: None)
        receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10)
        self.assertEqual(receipt["status"], "execution_error")
        self.assertEqual(receipt["instruction"], "turn the bottle")

    def test_simulator_system_exit_is_an_execution_error(self):
        task, model, upstream, args, episode = self.make_runtime()
        upstream.eval_function_decorator = lambda _name, function: (
            mock.Mock(side_effect=SystemExit("planner failed")) if function == "eval" else lambda _model: None)
        receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10)
        self.assertEqual(receipt["status"], "execution_error")
        self.assertIn("planner failed", receipt["error"])

    def test_shard_continues_after_execution_error_and_persists_both_episodes(self):
        for seed_policy in ("strict", "hwm_fallback"):
            with self.subTest(seed_policy=seed_policy), tempfile.TemporaryDirectory() as directory:
                task, model, upstream, args, _ = self.make_runtime()
                evaluator = mock.Mock(side_effect=[ValueError("IK failed"), None])

                def evaluate(env, *inputs):
                    evaluator(env, *inputs)
                    env.eval_success = True

                upstream.eval_function_decorator = lambda _name, function: (
                    evaluate if function == "eval" else mock.Mock())
                manifest = build_manifest({"tasks": {"demo_clean/adjust_bottle": list(range(100))}},
                                          tasks=["adjust_bottle"], modes=["clean"], seeds=[12, 13],
                                          seed_policy=seed_policy)
                episodes = manifest["episodes"]
                queue = ShardQueue(directory, [0])
                self.assertEqual(evaluate_shard(
                    task, args, model, upstream, episodes, queue, worker="client", count=2,
                    seed_policy=seed_policy, fallback_seed_start=100000), 1)
                self.assertEqual(model.start_episode.call_args_list, [mock.call(12), mock.call(13)])
                self.assertEqual(task.test_num, 1)
                with Ledger(Path(directory) / "ledger.sqlite", manifest) as ledger:
                    for receipt in queue.receipts.glob("*/*.json"):
                        ledger.apply_receipt(receipt)
                    rows = ledger.rows()
                self.assertEqual([row["status"] for row in rows], ["execution_error", "success"])
                self.assertEqual(rows[0]["error"], "ValueError: IK failed")
                report = summarize(rows, manifest)
                self.assertEqual((report["completed"], report["execution_error"], report["status"]),
                                 (1, 1, "incomplete"))

    def test_shard_isolates_exceptions_escaping_run_episode(self):
        task, model, upstream, args, episode = self.make_runtime()
        episodes = [{**episode, "seed": seed, "model_seed": seed, "shard_episode_index": seed}
                    for seed in range(2)]
        queue = mock.Mock()
        results = [RuntimeError("episode setup failed"), {"status": "success", "instruction": "turn"}]
        with mock.patch("evaluation.simulation.benchmarks.robotwin2.shard.run_episode",
                        side_effect=results) as run:
            evaluate_shard(task, args, model, upstream, episodes, queue,
                           worker="gpu0-client0", count=10)
        self.assertEqual(run.call_count, 2)
        first, second = [call.args[2] for call in queue.write_receipt.call_args_list]
        self.assertEqual((first["seed"], first["status"], first["error"]),
                         (0, "execution_error", "RuntimeError: episode setup failed"))
        self.assertEqual((second["seed"], second["status"]), (1, "success"))
        self.assertEqual(task.test_num, 1)

    def test_fallback_does_not_reassign_a_seed_after_policy_setup_error(self):
        task, model, upstream, args, episode = self.make_runtime()
        episodes = [{**episode, "seed": seed, "model_seed": seed, "shard_episode_index": index}
                    for index, seed in enumerate((12, 13))]
        queue = mock.Mock()
        queue.fallback_failures.return_value = {}
        with mock.patch("evaluation.simulation.benchmarks.robotwin2.shard.run_episode",
                        return_value={"status": "env_error", "error_phase": "policy_setup"}) as run:
            evaluate_shard(task, args, model, upstream, episodes, queue, worker="client", count=2,
                           seed_policy="hwm_fallback", all_episodes=episodes, fallback_seed_start=100000)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(queue.write_receipt.call_count, 1)
        self.assertEqual(queue.write_receipt.call_args.args[2]["actual_seed"], 12)

    def test_fallback_receipt_records_seed_used_by_inference(self):
        task, model, upstream, args, episode = self.make_runtime()
        episode["shard_episode_index"] = 0
        task.check_success.side_effect = [False, True]
        with tempfile.TemporaryDirectory() as directory:
            queue = ShardQueue(directory, [0])
            evaluate_shard(task, args, model, upstream, [episode], queue, worker="client", count=1,
                           seed_policy="hwm_fallback", fallback_seed_start=100000,
                           cached_seed_max_retries=0)
            receipt = json.loads(next(Path(directory).glob("receipts/*/*.json")).read_text())
        self.assertEqual(receipt["planned_seed"], 12)
        self.assertEqual(receipt["actual_seed"], 100000)
        self.assertEqual(receipt["model_seed"], receipt["actual_seed"])
        model.start_episode.assert_called_once_with(receipt["model_seed"])

    def test_fallback_never_uses_planned_seed_frozen_instruction_for_replacement(self):
        task, model, upstream, args, episode = self.make_runtime()
        episode.update(instruction="planned instruction", shard_episode_index=0)
        task.check_success.side_effect = [False, True]
        with tempfile.TemporaryDirectory() as directory:
            queue = ShardQueue(directory, [0])
            evaluate_shard(task, args, model, upstream, [episode], queue, worker="client", count=1,
                           seed_policy="hwm_fallback", fallback_seed_start=100000,
                           cached_seed_max_retries=0)
            receipt = json.loads(next(Path(directory).glob("receipts/*/*.json")).read_text())
        self.assertEqual(receipt["actual_seed"], 100000)
        self.assertEqual(receipt["instruction"], "turn the bottle")
        model.start_episode.assert_called_once_with(100000)

    def test_cleanup_error_is_recorded_without_hiding_original_error(self):
        task, model, upstream, args, episode = self.make_runtime()
        task.setup_demo.side_effect = RuntimeError("setup")
        task.close_env.side_effect = RuntimeError("cleanup")
        receipt = run_episode(task, args, model, upstream, episode, episode_index=0, count=10)
        self.assertEqual(receipt["status"], "env_error")
        self.assertIn("setup", receipt["error"])
        self.assertIn("cleanup", receipt["cleanup_error"])


if __name__ == "__main__":
    unittest.main()
