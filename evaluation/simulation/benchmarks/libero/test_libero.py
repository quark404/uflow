"""Offline LIBERO protocol and adapter tests. Last modified: 2026-12-01."""

import io
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from evaluation.simulation.benchmarks.libero.adapter import ModelClient
from evaluation.simulation.benchmarks.libero import run
from evaluation.simulation.benchmarks.libero.run import build_plan, run_plan, summarize_plan


class Connection:
    def __init__(self):
        self.metadata = {"available_unnorm_keys": ["libero_goal"], "action_chunk_size": 2,
                         "action_contracts": {"libero_goal": {"fields": ["control_x", "control_y", "control_z",
                             "control_rx", "control_ry", "control_rz", "gripper"],
                             "semantics": "native_libero_delta_eef_control_from_previous_observation",
                             "scale": [1] * 7}}, "image_count": 1, "proprio_enabled": False}
        self.requests = []

    def predict_action(self, request):
        self.requests.append(request)
        # Simulate the server's denormalization: physical = normalized * scale + shift.
        normalized = np.array([[[.4, 0, 0, 0, 0, 0, .6], [-.6, 0, 0, 0, 0, 0, -.8]]])
        return {"ok": True, "data": {"actions": normalized * [.5, 1, 1, 1, 1, 1, .5]
                                               + [0, 0, 0, 0, 0, 0, .5]}}

    def close(self):
        pass


class EEFConnection(Connection):
    def __init__(self, actions=None):
        super().__init__()
        self.metadata["action_contracts"]["libero_goal"] = {
            "fields": [f"arm_0_{x}" for x in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")],
            "semantics": "libero_eef8_abs_qcont_world_observed_eef_unit_aperture_v1",
            "scale": [1] * 8}
        self.actions = actions if actions is not None else [
            [0, 0, 0, 1, 0, 0, 0, 1], [.025, 0, 0, 1, 0, 0, 0, 0]]

    def predict_action(self, request):
        self.requests.append(request)
        return {"ok": True, "data": {"actions": np.array([self.actions])}}


class Suite:
    def __init__(self):
        self.tasks = [SimpleNamespace(name=name, language=name, problem_folder="libero_goal", bddl_file=name)
                      for name in ("a", "b")]
        self.n_tasks = len(self.tasks)

    def get_task(self, i):
        return self.tasks[i]

    def get_task_init_states(self, i):
        return [i]


class Env:
    def __init__(self, task):
        self.task = task
        self.actions = []
        controller = SimpleNamespace(
            name="OSC_POSE", use_delta=True, impedance_mode="fixed", control_dim=6,
            input_min=np.full(6, -1), input_max=np.ones(6),
            output_min=-np.array([.05] * 3 + [.5] * 3), output_max=np.array([.05] * 3 + [.5] * 3),
            position_limits=None, orientation_limits=None, eef_name="grip_site")
        controller.sim = SimpleNamespace(
            model=SimpleNamespace(site_name2id=lambda name: 0),
            data=SimpleNamespace(site_xpos=np.zeros((1, 3)),
                                 site_xmat=np.array([[0, 1, 0, -1, 0, 0, 0, 0, 1]])))
        panda = type("PandaGripper", (), {})()
        panda.important_sites = {"grip_site": "grip_site"}
        self.env = SimpleNamespace(robots=[SimpleNamespace(name="Panda", controller=controller, gripper=panda)])

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        pass

    def set_init_state(self, state):
        return {"agentview_image": np.zeros((2, 2, 3), dtype=np.uint8),
                "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0, 0, 0, 1])}

    def step(self, action):
        self.actions.append(action)
        return self.set_init_state(0), 0, self.task.name == "a", {}

    def close(self):
        pass


class LiberoTests(unittest.TestCase):
    def test_eef8_world_delta_and_quaternion_sign(self):
        import math
        half = .1 / 2
        target = [.025, -.01, 0, math.cos(half), 0, 0, math.sin(half), 1]
        conn = EEFConnection([[0, 0, 0, 1, 0, 0, 0, .5], target])
        model = ModelClient(unnorm_key="libero_goal", connection=conn)
        env = Env(SimpleNamespace(name="a"))
        observation = env.set_init_state(0)
        model.validate_env(env, observation)
        np.testing.assert_allclose(model.step(observation, "a"), [0, 0, 0, 0, 0, 0, 1], atol=1e-8)
        np.testing.assert_allclose(model.step(observation, "a"), [.5, -.2, 0, 0, 0, .2, -1], atol=1e-8)
        conn.actions[1][3:7] = [-x for x in conn.actions[1][3:7]]
        model.reset()
        model.validate_env(env, observation)
        model.step(observation, "a")
        np.testing.assert_allclose(model.step(observation, "a"), [.5, -.2, 0, 0, 0, .2, -1], atol=1e-8)

    def test_eef8_uses_realtime_feedback_and_world_rotation(self):
        import math
        # Current 90 degrees about x; target applies +0.2 rad in world z.
        h = math.sqrt(.5)
        s, c = math.sin(.1), math.cos(.1)
        conn = EEFConnection([[.2, 0, 0, c*h, c*h, s*h, s*h, 0],
                              [.03, 0, 0, c*h, c*h, s*h, s*h, 1]])
        env = Env(SimpleNamespace(name="a"))
        obs = env.set_init_state(0)
        model = ModelClient(unnorm_key="libero_goal", connection=conn)
        model.validate_env(env, obs)
        obs["robot0_eef_quat"] = np.array([h, 0, 0, h])
        np.testing.assert_allclose(model.step(obs, "a"), [1, 0, 0, 0, 0, .4, 1], atol=1e-8)
        obs["robot0_eef_pos"] = np.array([.02, 0, 0])
        np.testing.assert_allclose(model.step(obs, "a"), [.2, 0, 0, 0, 0, .4, -1], atol=1e-8)

    def test_eef8_requires_verified_controller_and_valid_pose(self):
        conn = EEFConnection()
        with self.assertRaisesRegex(ValueError, "delta"):
            ModelClient(unnorm_key="libero_goal", connection=conn, action_contract="delta_7d")
        model = ModelClient(unnorm_key="libero_goal", connection=conn)
        env = Env(SimpleNamespace(name="a"))
        obs = env.set_init_state(0)
        with self.assertRaisesRegex(ValueError, "controller"):
            model.step(obs, "a")
        env.env.robots[0].controller.output_max[0] = .1
        with self.assertRaisesRegex(ValueError, "controller"):
            model.validate_env(env, obs)
        env.env.robots[0].controller.output_max[0] = .05
        env.env.robots[0].controller.sim.data.site_xmat[0] = np.eye(3).reshape(-1)
        with self.assertRaisesRegex(ValueError, "frame"):
            model.validate_env(env, obs)
        env.env.robots[0].controller.sim.data.site_xmat[0] = [0, 1, 0, -1, 0, 0, 0, 0, 1]
        model.validate_env(env, obs)
        conn.actions[0][3:7] = [0, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "quaternion"):
            model.step(obs, "a")

    def test_adapter_flips_both_axes_and_sends_physical_chunk(self):
        conn = Connection()
        model = ModelClient(unnorm_key="libero_goal", connection=conn)
        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        first = model.step({"agentview_image": image}, "hello")
        second = model.step({"agentview_image": image}, "hello")
        np.testing.assert_array_equal(conn.requests[0]["examples"][0]["image"][0], image[::-1, ::-1])
        np.testing.assert_allclose(first, [.2, 0, 0, 0, 0, 0, -1])
        np.testing.assert_allclose(second, [-.3, 0, 0, 0, 0, 0, 1])
        self.assertEqual(len(conn.requests), 1)
        self.assertEqual((conn.requests[0]["episode_seed"], conn.requests[0]["replan_idx"]), (0, 0))

    def test_ambiguous_and_qcont_contracts_rejected(self):
        conn = Connection()
        conn.metadata["action_contracts"]["libero_goal"]["semantics"] = "native_libero_eef_control_from_previous_observation"
        with self.assertRaisesRegex(ValueError, "delta"):
            ModelClient(unnorm_key="libero_goal", connection=conn)
        conn.metadata["action_contracts"]["libero_goal"]["fields"] = ["qcont"] * 8
        with self.assertRaisesRegex(ValueError, "delta"):
            ModelClient(unnorm_key="libero_goal", connection=conn)

    def test_plus_classification_and_suite_validation(self):
        classification = {"libero_goal": [{"id": 1, "name": "a", "category": "Sensor Noise", "difficulty_level": 2},
                                            {"id": 2, "name": "b", "category": "Objects Layout", "difficulty_level": None}]}
        plan = build_plan({"libero_goal": Suite()}, "libero-plus", 1, classification)
        self.assertEqual(plan[1]["difficulty_level"], None)
        self.assertEqual(plan[0]["perturbation"], "Sensor Noise")
        classification["libero_goal"][0]["name"] = "wrong"
        with self.assertRaisesRegex(ValueError, "classification"):
            build_plan({"libero_goal": Suite()}, "libero-plus", 1, classification)

    def test_suite_and_diagnostic_dispatch(self):
        suites = {"libero_goal": Suite(), "libero_90": Suite()}
        plan = build_plan(suites, "libero", 2, task_ids={1})
        self.assertEqual([(p["mode"], p["task_id"], p["episode"]) for p in plan],
                         [("libero_goal", 1, 0), ("libero_goal", 1, 1),
                          ("libero_90", 1, 0), ("libero_90", 1, 1)])
        with self.assertRaisesRegex(ValueError, "unsupported suite"):
            build_plan({"libero_90": Suite()}, "libero-plus", 1, {})

    def test_execute_horizon_and_reset(self):
        conn = Connection()
        model = ModelClient(unnorm_key="libero_goal", connection=conn, execute_horizon=1)
        observation = {"agentview_image": np.zeros((2, 2, 3), dtype=np.uint8)}
        model.step(observation, "a")
        model.step(observation, "a")
        model.step(observation, "b")
        self.assertEqual(len(conn.requests), 3)
        self.assertEqual([r["replan_idx"] for r in conn.requests], [0, 1, 0])
        with self.assertRaisesRegex(ValueError, "execute_horizon"):
            ModelClient(unnorm_key="libero_goal", connection=conn, execute_horizon=3)

    def test_mock_rollout_receipts_and_summary(self):
        classification = {"libero_goal": [{"id": 1, "name": "a", "category": "Sensor Noise", "difficulty_level": 2},
                                            {"id": 2, "name": "b", "category": "Objects Layout", "difficulty_level": None}]}
        suites = {"libero_goal": Suite()}
        plan = build_plan(suites, "libero-plus", 1, classification)
        model = ModelClient(unnorm_key="libero_goal", connection=Connection())
        stream = io.StringIO()
        rows = run_plan(plan, suites, model, lambda task: Env(task), stream, seed=7, wait_steps=1,
                        max_steps={"libero_goal": 2})
        report = summarize_plan(rows, plan)
        self.assertEqual([x["success"] for x in rows], [True, False])
        self.assertEqual(len(stream.getvalue().splitlines()), 2)
        self.assertEqual(report["success_rate"], .5)
        self.assertEqual(report["perturbations"]["Sensor Noise"]["success_rate"], 1)
        self.assertEqual(report["difficulties"]["unclassified"]["success_rate"], 0)
        self.assertEqual(report["suite_perturbations"]["libero_goal"]["Objects Layout"]["episodes"], 1)
        self.assertEqual(report["modes"]["libero_goal"]["completed"], 2)
        self.assertEqual(json.loads(stream.getvalue().splitlines()[0])["task_name"], "a")
        with self.assertRaises(ValueError):
            summarize_plan(rows[:1], plan)

    def test_cli_writes_manifest_receipts_and_report(self):
        files = {}

        class Output(io.StringIO):
            def __exit__(self, *exc):
                files[self.name] = self.getvalue()
                self.close()

        class Root:
            def mkdir(self, **kwargs):
                pass

            def __truediv__(self, name):
                return SimpleNamespace(open=lambda *args, **kwargs: self.output(name))

            def output(self, name):
                stream = Output()
                stream.name = name
                return stream

        suite = Suite()
        benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_goal": lambda: suite})
        package = SimpleNamespace(benchmark=benchmark, get_libero_path=lambda key: "/bddl")
        envs = SimpleNamespace(OffScreenRenderEnv=lambda **kwargs: Env(suite.tasks[0]))
        model = ModelClient(unnorm_key="libero_goal", connection=Connection())
        with (patch.dict(sys.modules, {"libero": SimpleNamespace(libero=package), "libero.libero": package,
                                      "libero.libero.envs": envs}),
              patch.object(run, "STANDARD_COUNTS", {"libero_goal": 2}),
              patch.object(run, "writable_output_path", return_value=Root()),
              patch.object(run, "ModelClient", return_value=model) as client):
            run.main(["--suite", "libero_goal", "--episodes", "1", "--wait-steps", "0",
                      "--unnorm-key", "libero_goal", "--result-root", "unused",
                      "--action-contract", "delta_7d"])
        self.assertEqual(client.call_args.kwargs["action_contract"], "delta_7d")
        self.assertEqual(len(json.loads(files["manifest.json"])["episodes"]), 2)
        self.assertEqual(len(files["episodes.jsonl"].splitlines()), 2)
        self.assertEqual(json.loads(files["summary.json"])["completed"], 2)

        benchmark.__file__ = "/installed/libero/benchmark/__init__.py"
        classification = {"libero_goal": [
            {"id": 1, "name": "a", "category": "Sensor Noise", "difficulty_level": 2},
            {"id": 2, "name": "b", "category": "Objects Layout", "difficulty_level": None}]}
        model = ModelClient(unnorm_key="libero_goal", connection=Connection())
        with (patch.dict(sys.modules, {"libero": SimpleNamespace(libero=package), "libero.libero": package,
                                      "libero.libero.envs": envs}),
              patch.object(run, "PLUS_COUNTS", {"libero_goal": 2}),
              patch.object(run.Path, "is_file", return_value=True),
              patch.object(run.Path, "read_text", return_value=json.dumps(classification)),
              patch.object(run, "writable_output_path", return_value=Root()),
              patch.object(run, "ModelClient", return_value=model)):
            run.main(["--benchmark", "libero-plus", "--suite", "libero_goal", "--wait-steps", "0",
                      "--category", "Sensor Noise", "--unnorm-key", "libero_goal", "--result-root", "unused"])
        self.assertEqual(json.loads(files["manifest.json"])["settings"]["episodes"], 1)
        self.assertFalse(json.loads(files["manifest.json"])["full_task_coverage_of_selected_suites"])
        self.assertEqual(json.loads(files["summary.json"])["perturbations"]["Sensor Noise"]["completed"], 1)

class CampaignTests(unittest.TestCase):
    def test_eight_mock_workers_receipts_and_partial_summary(self):
        import tempfile
        from pathlib import Path
        from evaluation.simulation.benchmarks.libero import campaign, worker
        from evaluation.simulation.runners.campaign import _reconcile, _work
        from evaluation.simulation.runners.ledger import Ledger
        from evaluation.simulation.runners.shard_queue import ShardQueue

        with tempfile.TemporaryDirectory() as queue_dir:
            queues = [ShardQueue(queue_dir, range(8)) for _ in range(8)]
            self.assertEqual([queue.claim(str(i)) for i, queue in enumerate(queues)], list(range(8)))
            self.assertIsNone(queues[0].claim("0"))
            queues[0].recover_claims()
            self.assertEqual(queues[0].claim("0"), 0)

        suites = {name: Suite() for name in ("libero_spatial", "libero_object", "libero_goal", "libero_10")}
        classification = {name: [{"id": i + 1, "name": task.name,
                                  "category": ("Sensor Noise" if i == 0 else "Objects Layout"),
                                  "difficulty_level": 1} for i, task in enumerate(suite.tasks)]
                          for name, suite in suites.items()}
        manifest = campaign.manifest_for(build_plan(suites, "libero-plus", 1, classification))
        self.assertEqual(len(manifest["shards"]), 8)
        class MockQueue(ShardQueue):
            def claim(self, name):
                index = int(name)
                if hasattr(self, "claimed"):
                    return None
                self.claimed = True
                return index

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with Ledger(root / "ledger.sqlite", manifest) as ledger:
                plan = {"root": str(root), "work": _work(manifest, ledger.rows()), "settings": {
                    "benchmark": "libero-plus", "max_steps": {name: 1 for name in suites},
                    "seed": 7, "wait_steps": 0, "unnorm_key": "libero_goal", "execute_horizon": 1,
                    "action_contract": "eef8_abs_qcont"}}
                path = root / "plan.json"
                path.write_text(json.dumps(plan))
                partial = campaign.summarize(ledger.rows(), manifest)
                self.assertEqual((partial["status"], partial["completed"], partial["success_over_completed"]),
                                 ("incomplete", 0, None))
                conn = EEFConnection()
                model = ModelClient(unnorm_key="libero_goal", connection=conn, execute_horizon=1,
                                    action_contract="eef8_abs_qcont")
                with (patch.object(worker, "ShardQueue", MockQueue),
                      patch.object(worker, "load_runtime", return_value=(suites, classification, Env)),
                      patch.object(worker, "ModelClient", return_value=model) as client):
                    for i in range(8):
                        worker.main(["--plan", str(path), "--worker", str(i), "--port", str(1000+i),
                                     "--client-module", "unused", "--client-python", "unused"])
                _reconcile(ShardQueue(root, []), ledger)
                self.assertEqual(len(conn.requests), 8)
                self.assertEqual(client.call_args.kwargs["action_contract"], "eef8_abs_qcont")
                report = campaign.summarize(ledger.rows(), manifest)
                self.assertEqual((report["completed"], report["success"], report["status"]), (8, 4, "complete"))
                self.assertEqual(report["perturbations"]["Sensor Noise"]["success_over_completed"], 1)
                self.assertEqual(report["suite_perturbations"]["libero_goal"]["Objects Layout"]["success"], 0)
                campaign.write_reports(root, report)
                self.assertEqual(json.loads((root / "suites/libero_goal/summary.json").read_text())["total"], 2)
                self.assertEqual(json.loads((root / "perturbations/sensor-noise/summary.json").read_text())["total"], 4)
                error_rows = ledger.rows()
                error_rows[0]["status"] = "execution_error"
                incomplete = campaign.summarize(error_rows, manifest)
                self.assertEqual((incomplete["status"], incomplete["completed"], incomplete["execution_error"]),
                                 ("incomplete", 7, 1))
                self.assertIsNone(incomplete["success_rate"])

    def test_submission_plan_uses_eight_gpus_and_variant_environment(self):
        from evaluation.simulation.benchmarks.libero.submit import submission_spec
        args = SimpleNamespace(run_name="offline-test", checkpoint="/horizon-bucket/checkpoint",
                               benchmark="libero-plus", unnorm_key="libero_goal", clients_per_gpu=1,
                               queue="test", image=None, egl_devices="0,1,2,3,4,5,6,7",
                               directory=Path.home() / "uflow-operations/test",
                               server_python="server-python", client_python="client-python",
                               action_contract="eef8_abs_qcont")
        plan = submission_spec(args)
        self.assertEqual(plan["gpu_per_worker"], 8)
        self.assertEqual(plan["command"][0:3], ["libero-campaign", "--benchmark", "libero-plus"])
        self.assertIn("eef8_abs_qcont", plan["command"])
        self.assertEqual(plan["environment"]["LIBERO_CONFIG_PATH"], "/opt/LIBERO-plus/.libero_plus_config")
        self.assertTrue(plan["docker_image"].endswith("starvla-libero-plus:v2.0"))


if __name__ == "__main__":
    unittest.main()
