"""RoboTwin EEF7-to-qpos conversion. Last modified: 2026-11-24."""

import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from evaluation.simulation.benchmarks.robotwin2.kinematics import RobotwinEEF7, SIMULATOR_URDF, _transform, _vector
from evaluation.simulation.benchmarks.robotwin2.adapter import (
    ModelClient, eval as evaluate, short_path_trajectory, trace_planner_errors,
)
from evaluation.simulation.analysis.analyze_robotwin_actions import summarize


@unittest.skipUnless(os.environ.get("UFLOW_ROBOTWIN_EEF_URDF"), "set UFLOW_ROBOTWIN_EEF_URDF")
class RobotwinEEF7IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = RobotwinEEF7(os.environ["UFLOW_ROBOTWIN_EEF_URDF"])

    def target(self, joints):
        output = np.empty(14)
        for arm in (0, 1):
            offset = arm * 7
            pose = self.solver.forward(arm, joints[offset:offset + 6])
            output[offset:offset + 3] = pose[:3, 3]
            output[offset + 3:offset + 6] = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
            output[offset + 6] = joints[offset + 6]
        return output

    def test_partial_transition_recovers_historical_ik_failure_with_same_limits(self):
        # place_can_basket/demo_clean seed 100010, step 456, mix-none checkpoint.
        current = np.array([0.0106381662, 0.0110662756, 0.0721726939, -0.0876069590,
                            0.0096450103, -0.0398874134, 1.0, -0.6632608771,
                            1.9667098522, 2.9051871300, -0.9161781669,
                            1.1730229855, 1.2892946005, 0.0])
        target = np.array([0.4906801581, 0.2994500995, 0.9357998371, -1.2232685989,
                           1.2043031942, -1.1900791408, 0.998046875, 0.5728623271,
                           -0.2575198114, 1.0460885763, -1.4722783190,
                           1.0733383874, -1.0163469686, 1.0])
        result, diagnostics, fraction = self.solver.solve_transition(target, current)
        self.assertEqual(fraction, 1 / 32)
        self.assertTrue(all(d["position_error_m"] <= 0.01 and d["rotation_error_rad"] <= 0.1
                            and d["max_joint_delta_rad"] <= 0.5 for d in diagnostics))
        np.testing.assert_array_equal(result[[6, 13]], current[[6, 13]])

    def test_fk_ik_round_trip_with_different_start(self):
        start = np.zeros(14)
        start[[6, 13]] = 0.5
        goal = np.array([0.1, 0.1, -0.1, 0.05, 0.1, -0.1, 0.3,
                         -0.1, -0.1, 0.1, -0.05, -0.1, 0.1, 0.8])
        target = self.target(goal)
        result, diagnostics = self.solver.solve(target, start)
        np.testing.assert_allclose(self.target(result), target, atol=1e-4)
        self.assertEqual(len(diagnostics), 2)
        self.assertTrue(all(item["max_joint_delta_rad"] <= 0.5 for item in diagnostics))

    def test_eef8_client_sends_observed_state(self):
        current = np.zeros(14)
        current[[6, 13]] = 0.5
        target = self.solver.eef8_from_joints(current)
        fields = [f"arm_{arm}_{field}" for arm in (0, 1)
                  for field in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")]
        contract = {"fields": fields, "scale": [1] * 16,
                    "semantics": "hwm_joint_target:eef8:absolute_observed_joint_target",
                    "state_normalization": {"fields": fields,
                                            "semantics": "actual_observed_state_at_t_not_master_or_command"}}
        connection = SimpleNamespace(
            metadata={"action_chunk_size": 1, "available_unnorm_keys": ["robotwin2_0"],
                      "default_unnorm_key": "robotwin2_0", "action_contracts": {"robotwin2_0": contract},
                      "proprio_enabled": True},
            predict_action=mock.Mock(return_value={"ok": True, "data": {"actions": target[None, None]}}))
        with mock.patch.object(RobotwinEEF7, "verify_simulator"):
            client = ModelClient(connection=connection)
        actual = client.step({"lang": "pick cup"}, 0, current_qpos=current)
        np.testing.assert_allclose(actual, current, atol=1e-6)
        np.testing.assert_allclose(connection.predict_action.call_args.args[0]["examples"][0]["state"], target)

    def test_reject_unreachable_actions(self):
        start = np.zeros(14)
        start[[6, 13]] = 0.5
        target = self.target(start)
        target[0] = 100
        with self.assertRaisesRegex(ValueError, "IK failed"):
            self.solver.solve(target, start)

    def test_recorded_failure_meets_both_tolerances_within_joint_step(self):
        start = np.array([-0.54926270, -0.19897275, 0.01477206, -0.19990501, -0.54919612, -0.00428770, 1.0,
                          0.50073999, 1.35810757, 0.83570564, -0.36632383, -0.07401282, -0.20594005, 0.98046875])
        target = np.array([0.47265625, 0.2578125, 0.95703125, -1.14128172, 1.17196131, -1.36217499, 1.0,
                           0.546875, -0.06494141, 0.87109375, -2.63844705, 0.26231071, -0.30833015, 0.99609375])
        result, diagnostics = self.solver.solve(target, start)
        self.assertTrue(all(item["position_error_m"] <= 0.01 for item in diagnostics))
        self.assertTrue(all(item["rotation_error_rad"] <= 0.1 for item in diagnostics))
        self.assertLessEqual(np.max(np.abs(result[[*range(6), *range(7, 13)]]
                                          - start[[*range(6), *range(7, 13)]])), 0.5)

    def test_large_target_uses_bounded_intermediates(self):
        current = np.array([-0.59047383, -0.20009026, 0.07832351, -0.46954209, -0.65824533, 0.03120697, 1.0,
                            0.49949238, 1.32445562, 0.71793526, -0.27472147, -0.11191702, -0.02100191, 0.98046875])
        target = np.array([0.4765625, 0.275390625, 0.95703125, -1.15968955, 1.16582549, -1.33763123, 1.0,
                           0.55859375, -0.080078125, 0.8671875, -2.57708788, 0.34974763, -0.31906801, 0.9921875])
        with self.assertRaisesRegex(ValueError, "IK failed"):
            self.solver.solve(target, current)
        fractions = []
        for _ in range(9):
            output, diagnostics, fraction = self.solver.solve_transition(target, current)
            fractions.append(fraction)
            self.assertTrue(all(item["position_error_m"] <= 0.01 and item["rotation_error_rad"] <= 0.1
                                and item["max_joint_delta_rad"] <= 0.5 for item in diagnostics))
            if fraction < 1:
                np.testing.assert_array_equal(output[[6, 13]], current[[6, 13]])
            current = output
            if fraction == 1:
                break
        self.assertLess(fractions[0], 1)
        self.assertEqual(fractions[-1], 1)

    def test_training_and_simulator_joint_chains_agree(self):
        RobotwinEEF7.verify_simulator()
        root = ET.parse(SIMULATOR_URDF).getroot()
        joints = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
        rng = np.random.default_rng(42)
        for arm, prefix in enumerate(("fl", "fr")):
            chain = []
            child = f"{prefix}_link6"
            while child in joints:
                joint = joints[child]
                origin = joint.find("origin")
                chain.append((joint.get("type"),
                              _transform(Rotation.from_euler("xyz", _vector(origin, "rpy", "0 0 0")).as_matrix(),
                                         _vector(origin, "xyz", "0 0 0")),
                              _vector(joint.find("axis"), "xyz", "1 0 0")))
                child = joint.find("parent").get("link")
            chain.reverse()

            def forward(values):
                matrix, index = np.eye(4), 0
                for kind, origin, axis in chain:
                    matrix = matrix @ origin
                    if kind == "revolute":
                        matrix = matrix @ _transform(Rotation.from_rotvec(axis * values[index]).as_matrix(),
                                                     np.zeros(3))
                        index += 1
                return matrix

            base = chain[0][1] @ np.linalg.inv(self.solver.chains[arm][0][2])
            end = np.linalg.inv(base @ self.solver.forward(arm, np.zeros(6))) @ forward(np.zeros(6))
            for _ in range(10):
                values = rng.uniform(-0.5, 0.5, 6)
                np.testing.assert_allclose(base @ self.solver.forward(arm, values) @ end,
                                           forward(values), atol=1e-8)

    def test_client_converts_physical_eef7_to_qpos(self):
        start = np.zeros(14)
        start[[6, 13]] = 0.5
        goal = start.copy()
        goal[[0, 1, 7, 8]] = [0.1, 0.1, -0.1, -0.1]
        goal[[6, 13]] = [1.035, -0.02]
        fields = [f"arm_{arm}_{field}" for arm in (0, 1)
                  for field in ("x", "y", "z", "rotvec_x", "rotvec_y", "rotvec_z", "gripper")]
        contract = {"fields": fields, "scale": [1] * 14,
                    "semantics": "hwm_joint_target:eef7:absolute_observed_joint_target"}
        connection = SimpleNamespace(
            metadata={"action_chunk_size": 1, "available_unnorm_keys": ["robotwin2_0"],
                      "default_unnorm_key": "robotwin2_0", "action_contracts": {"robotwin2_0": contract}},
            predict_action=mock.Mock(return_value={"ok": True, "data": {"actions": self.target(goal)[None, None]}}))
        client = ModelClient(connection=connection)
        joints = lambda prefix: [SimpleNamespace(get_name=lambda name=f"{prefix}_joint{index}": name)
                                 for index in range(1, 7)]
        robot = SimpleNamespace(left_arm_joints=joints("fl"), right_arm_joints=joints("fr"),
                                get_left_arm_real_jointState=lambda: start[:7].tolist(),
                                get_right_arm_real_jointState=lambda: start[7:].tolist(),
                                left_mplib_planner=SimpleNamespace(TOPP=mock.Mock()),
                                right_mplib_planner=SimpleNamespace(TOPP=mock.Mock()))
        env = SimpleNamespace(robot=robot, get_instruction=lambda: "pick cup",
                              take_action_cnt=0, take_action=mock.Mock())
        evaluate(env, client, {"observation": {"head_camera": {"rgb": np.zeros((4, 4, 3), dtype=np.uint8)}}})
        actual = env.take_action.call_args.args[0]
        expected = self.target(goal)
        expected[[6, 13]] = [1, 0]
        np.testing.assert_allclose(self.target(actual), expected, atol=1e-4)
        np.testing.assert_allclose(client.last_ik["predicted_grippers"], [1.035, -0.02])
        self.assertEqual(env.take_action.call_args.kwargs["action_type"], "qpos")


class RobotwinEEF7Test(unittest.TestCase):
    def transition_client(self, solver, *, connection=None, max_joint_step=None):
        if connection is None:
            connection = SimpleNamespace(metadata={"action_chunk_size": 1})
        fields = [f"arm_{arm}_{field}" for arm in (0, 1)
                  for field in ("x", "y", "z", "rotvec_x", "rotvec_y", "rotvec_z", "gripper")]
        connection.metadata.update(
            available_unnorm_keys=["robotwin2_0"], default_unnorm_key="robotwin2_0",
            action_contracts={"robotwin2_0": {
                "fields": fields, "scale": [1] * 14,
                "semantics": "hwm_joint_target:eef7:absolute_observed_joint_target"}},
        )
        with mock.patch.dict(os.environ, {"UFLOW_ROBOTWIN_EEF_URDF": "synthetic.urdf",
                                          "UFLOW_ROBOTWIN_CHUNK_BLEND_STEPS": "0"}), \
                mock.patch("evaluation.simulation.benchmarks.robotwin2.kinematics.RobotwinEEF7", return_value=solver):
            client = ModelClient(connection=connection, max_joint_step=max_joint_step)
        client.reset("pick cup")
        return client

    def test_eef8_quaternion_round_trip_and_sign(self):
        solver = RobotwinEEF7.__new__(RobotwinEEF7)
        rotations = [[0.1, -0.2, 0.3], [0.2, 0.0, -0.1]]
        positions = [[0.2, 0.4, 0.6], [0.1, 0.3, 0.5]]
        solver.forward = mock.Mock(side_effect=lambda arm, joints: _transform(
            Rotation.from_rotvec(rotations[arm]).as_matrix(), positions[arm]))
        joints = np.zeros(14)
        joints[[6, 13]] = [0.3, 0.8]
        expected = np.array([*positions[0], *rotations[0], 0.3, *positions[1], *rotations[1], 0.8])
        eef8 = solver.eef8_from_joints(joints)
        self.assertGreaterEqual(eef8[3], 0)
        self.assertGreaterEqual(eef8[11], 0)
        np.testing.assert_allclose(solver.pose_from_joints(joints), expected, atol=1e-8)
        np.testing.assert_allclose(solver.eef8_to_eef7(eef8), expected, atol=1e-8)
        eef8[3:7] *= -2
        np.testing.assert_allclose(solver.eef8_to_eef7(eef8), expected, atol=1e-8)
        eef8[3:7] = 0
        with self.assertRaisesRegex(ValueError, "near-zero"):
            solver.eef8_to_eef7(eef8)

    def test_blending_uses_short_rotation_arc(self):
        start = np.zeros(14)
        start[[6, 13]] = [0.2, 0.4]
        target = start.copy()
        start[3:6] = [0, 0, np.pi - 0.1]
        target[3:6] = [0, 0, -np.pi + 0.1]
        target[0] += 0.1
        target[6] = 1.0
        middle = RobotwinEEF7.blend_pose(start, target, 0.5)
        self.assertAlmostEqual(middle[0], start[0] + 0.05)
        self.assertAlmostEqual(middle[6], 0.6)
        self.assertAlmostEqual(
            (Rotation.from_rotvec(start[3:6]).inv() * Rotation.from_rotvec(middle[3:6])).magnitude(), 0.1)
        np.testing.assert_allclose(RobotwinEEF7.blend_pose(start, target, 1.0), target, atol=1e-8)

    def test_reject_invalid_actions_before_fk(self):
        solver = RobotwinEEF7.__new__(RobotwinEEF7)
        current = np.zeros(14)
        target = np.zeros(14)
        target[6] = 2
        with self.assertRaisesRegex(ValueError, "grippers outside"):
            solver.solve(target, current)
        target[0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite dual-arm"):
            solver.solve(target, current)

    def test_clips_borderline_joints_and_keeps_delta_relative_to_simulator(self):
        solver = RobotwinEEF7.__new__(RobotwinEEF7)
        solver.limits = [np.tile([-1.0, 1.0], (6, 1))] * 2
        solver.forward = mock.Mock(return_value=np.eye(4))
        current = np.zeros(14)
        current[[0, 1, 7, 8]] = [1.0, 1.02, -1.05, -1.0]
        original = current.copy()
        module = "evaluation.simulation.benchmarks.robotwin2.kinematics"
        with self.assertLogs(module, level="WARNING") as logs, \
                mock.patch(f"{module}.least_squares",
                           side_effect=lambda _residual, start, **_: SimpleNamespace(x=start, success=True)) as solve:
            output, diagnostics = solver.solve(np.zeros(14), current)
        np.testing.assert_array_equal(current, original)
        np.testing.assert_allclose(output[[0, 1, 7, 8]], [0.999999, 0.999999, -0.999999, -0.999999])
        self.assertIn("indices=[0, 1]", logs.output[0])
        self.assertIn("original=[1.0, 1.02]", logs.output[0])
        self.assertIn("clipped=[0.999999, 0.999999]", logs.output[0])
        self.assertIn("indices=[7, 8]", logs.output[1])
        self.assertAlmostEqual(solve.call_args_list[0].kwargs["bounds"][0][1], 0.52)
        self.assertAlmostEqual(solve.call_args_list[1].kwargs["bounds"][1][0], -0.55)
        self.assertAlmostEqual(diagnostics[1]["max_joint_delta_rad"], 0.050001)

    def test_rejects_large_joint_limit_violations_and_nonfinite_observations(self):
        solver = RobotwinEEF7.__new__(RobotwinEEF7)
        solver.limits = [np.tile([-1.0, 1.0], (6, 1))] * 2
        solver.forward = mock.Mock()
        for value, error in ((1.051, "training URDF limits"), (-1.051, "training URDF limits"),
                             (np.nan, "finite dual-arm"), (np.inf, "finite dual-arm")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, error):
                current = np.zeros(14)
                current[0] = value
                solver.solve(np.zeros(14), current)
        solver.forward.assert_not_called()

    def test_reject_unverified_simulator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unknown.urdf"
            path.write_text("<robot name='unverified'/>")
            with self.assertRaisesRegex(ValueError, "unverified RoboTwin simulator URDF"):
                RobotwinEEF7.verify_simulator(path)

    def test_client_records_failed_ik_without_executing(self):
        target = np.zeros(14)
        target[7] = 100
        solver = SimpleNamespace(solve_transition=mock.Mock(side_effect=ValueError("IK failed")))
        client = self.transition_client(solver)
        client.chunk = target[None]
        qpos = np.zeros(14)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ik_failures.jsonl"
            with mock.patch.dict(os.environ, {"UFLOW_ROBOTWIN_IK_FAILURE_PATH": str(path)}):
                with self.assertRaisesRegex(ValueError, "IK failed"):
                    client.step({"lang": "pick cup"}, 0, current_qpos=qpos)
            trace = json.loads(path.read_text())
        self.assertEqual(trace["step"], 0)
        self.assertEqual(trace["chunk_offset"], 0)
        np.testing.assert_array_equal(trace["current_qpos"], qpos)
        np.testing.assert_array_equal(trace["predicted_eef7"], target)
        self.assertEqual(client.executed_actions, 0)

    def test_intermediate_keeps_chunk_frame_until_target_reached(self):
        target = np.zeros(14)
        solver = SimpleNamespace(solve_transition=mock.Mock(
            side_effect=[(np.zeros(14), [], 0.5), (np.zeros(14), [], 1.0)]))
        client = self.transition_client(solver)
        self.assertFalse(client.eef8)
        self.assertFalse(client.proprio_enabled)
        client.chunk = target[None]
        client.step({"lang": "pick cup"}, 0, current_qpos=np.zeros(14))
        self.assertEqual((client.offset, client.transition_steps), (0, 1))
        self.assertEqual(client.last_ik["target_fraction"], 0.5)
        client.step({"lang": "pick cup"}, 1, current_qpos=np.zeros(14))
        self.assertEqual((client.offset, client.transition_steps), (1, 0))

    def test_optional_joint_step_limit_holds_frame_and_gripper(self):
        goal = np.zeros(14)
        goal[[0, 1, 7, 6, 13]] = [0.4, -0.2, 0.1, 1, 1]
        solver = SimpleNamespace(solve_transition=mock.Mock(return_value=(goal.copy(), [], 1.0)))
        client = self.transition_client(solver, max_joint_step=0.1)
        client.chunk = np.zeros((1, 14))
        current = np.zeros(14)
        current[[6, 13]] = [0.2, 0.3]
        result = client.step({"lang": "pick cup"}, 0, current_qpos=current)
        np.testing.assert_allclose(result[[0, 1, 7]], [0.1, -0.05, 0.025])
        np.testing.assert_allclose(result[[6, 13]], [0.2, 0.3])
        self.assertEqual((client.offset, client.transition_steps), (0, 1))
        self.assertAlmostEqual(client.last_action_trace["joint_fraction"], 0.25)
        self.assertFalse(client.last_action_trace["new_chunk"])

    def test_action_trace_summary_distinguishes_boundaries(self):
        row = {"predicted_eef7": [0.0] * 14, "current_qpos": [0.0] * 14,
               "ik_qpos": [0.0] * 14, "commanded_qpos": [0.0] * 14,
               "observed_after_qpos": [0.0] * 14, "target_fraction": 1.0,
               "joint_fraction": 1.0, "new_chunk": True, "chunk_offset": 0}
        second = dict(row, predicted_eef7=[0.1] + [0.0] * 13, new_chunk=False, chunk_offset=1)
        third = dict(row, predicted_eef7=[0.3] + [0.0] * 13)
        result = summarize([row, second, third])
        self.assertAlmostEqual(result["predicted_eef_position_change_m"]["within"]["median"], 0.1)
        self.assertAlmostEqual(result["predicted_eef_position_change_m"]["boundary"]["median"], 0.2)
        self.assertEqual(result["joint_limited_steps"], 0)

    def test_stalled_frame_replans_before_executing_a_new_action(self):
        target = np.zeros(14)
        connection = SimpleNamespace(
            metadata={"action_chunk_size": 1},
            predict_action=mock.Mock(return_value={"ok": True, "data": {"actions": target[None, None]}}))
        solver = SimpleNamespace(solve_transition=mock.Mock(
            side_effect=[(np.zeros(14), [], 0.5), (np.ones(14), [], 1.0)]))
        client = self.transition_client(solver, connection=connection)
        client.chunk = target[None]
        client.transition_steps = 8
        with mock.patch("builtins.print") as output:
            action = client.step({"lang": "pick cup"}, 12, current_qpos=np.zeros(14))
        np.testing.assert_array_equal(action, np.ones(14))
        self.assertEqual((client.offset, client.transition_steps, client.executed_actions), (1, 0, 1))
        connection.predict_action.assert_called_once()
        self.assertIn("[POLICY_REPLAN]", output.call_args.args[0])

    def test_intermediate_trace_serializes_float32_observations(self):
        solver = SimpleNamespace(solve_transition=mock.Mock(return_value=(np.zeros(14), [], 0.5)))
        client = self.transition_client(solver)
        client.chunk = np.zeros((1, 14))
        joints = lambda prefix: [SimpleNamespace(get_name=lambda name=f"{prefix}_joint{index}": name)
                                 for index in range(1, 7)]
        robot = SimpleNamespace(left_arm_joints=joints("fl"), right_arm_joints=joints("fr"),
                                get_left_arm_real_jointState=lambda: list(np.zeros(7, dtype=np.float32)),
                                get_right_arm_real_jointState=lambda: list(np.zeros(7, dtype=np.float32)),
                                get_left_arm_jointState=lambda: list(np.zeros(7, dtype=np.float32)),
                                get_right_arm_jointState=lambda: list(np.zeros(7, dtype=np.float32)),
                                left_mplib_planner=SimpleNamespace(TOPP=mock.Mock()),
                                right_mplib_planner=SimpleNamespace(TOPP=mock.Mock()))
        env = SimpleNamespace(robot=robot, get_instruction=lambda: "pick cup",
                              take_action_cnt=0, take_action=mock.Mock())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            actions = Path(directory) / "actions.jsonl"
            with mock.patch.dict(os.environ, {"UFLOW_ROBOTWIN_IK_TRANSITION_PATH": str(path),
                                              "UFLOW_ROBOTWIN_ACTION_TRACE_PATH": str(actions)}):
                evaluate(env, client, {"observation": {"head_camera": {"rgb": np.zeros((4, 4, 3))}}})
            trace = json.loads(path.read_text())
            action_trace = json.loads(actions.read_text())
        self.assertEqual(trace["fraction"], 0.5)
        self.assertEqual(len(trace["observed_after_qpos"]), 14)
        self.assertEqual(len(action_trace["planner_start_qpos"]), 14)

    def test_nonzero_topp_error_aborts_instead_of_silent_arm_skip(self):
        planner = SimpleNamespace(TOPP=mock.Mock(side_effect=RuntimeError("planner failed")))
        robot = SimpleNamespace(left_mplib_planner=planner,
                                right_mplib_planner=SimpleNamespace(TOPP=mock.Mock()))
        trace_planner_errors(robot)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "topp.jsonl"
            with mock.patch.dict(os.environ, {"UFLOW_ROBOTWIN_TOPP_FAILURE_PATH": str(path)}), \
                    mock.patch("sys.stderr"), self.assertRaisesRegex(SystemExit, "TOPP failed"):
                planner.TOPP(np.array([[0.0], [0.2]]))
            self.assertEqual(json.loads(path.read_text())["path"], [[0.0], [0.2]])
        with mock.patch("sys.stderr"), mock.patch("builtins.print") as output, \
                self.assertRaisesRegex(RuntimeError, "planner failed"):
            planner.TOPP(np.array([[0.0], [0.0000005]]))
        self.assertIn("[TOPP_NEAR_ZERO_SKIPPED]", output.call_args.args[0])
        with mock.patch("sys.stderr"), self.assertRaisesRegex(SystemExit, "TOPP failed"):
            planner.TOPP(np.array([[0.0], [0.000013]]))
        with mock.patch("sys.stderr"), mock.patch("builtins.print"), \
                self.assertRaisesRegex(RuntimeError, "planner failed"):
            planner.TOPP(np.array([[0.0], [0.0]]))

    def test_short_path_fallback_uses_planner_limits_and_executes_endpoint(self):
        path = np.array([[0.0, 0.0], [0.0012, -0.003]])
        times, position, velocity, acceleration, duration = short_path_trajectory(
            path, 0.004, [0.02, 0.04], [0.2, 0.3])
        np.testing.assert_allclose(position[[0, -1]], path)
        np.testing.assert_allclose(velocity[[0, -1]], 0)
        self.assertLessEqual(np.diff(times).max(), 0.004)
        self.assertLessEqual(np.max(np.abs(velocity) / [0.02, 0.04]), 0.5 + 1e-10)
        self.assertLessEqual(np.max(np.abs(acceleration) / [0.2, 0.3]), 0.5 + 1e-10)
        self.assertEqual(times[-1], duration)
        planner = SimpleNamespace(
            TOPP=mock.Mock(side_effect=RuntimeError("Fail to parameterize path")),
            planner=SimpleNamespace(joint_vel_limits=np.array([0.02, 0.04]),
                                    joint_acc_limits=np.array([0.2, 0.3])))
        robot = SimpleNamespace(left_mplib_planner=planner,
                                right_mplib_planner=SimpleNamespace(TOPP=mock.Mock()))
        trace_planner_errors(robot)
        with mock.patch.dict(os.environ, {"UFLOW_ROBOTWIN_SHORT_PATH_FALLBACK": "1"}), \
                mock.patch("sys.stderr"), mock.patch("builtins.print"):
            result = planner.TOPP(path, 0.004)
            np.testing.assert_allclose(result[1][-1], path[-1])
            with self.assertRaisesRegex(RuntimeError, "Fail to parameterize path"):
                planner.TOPP(np.array([[0., 0.], [0.006, 0.]]), 0.004)


if __name__ == "__main__":
    unittest.main()
