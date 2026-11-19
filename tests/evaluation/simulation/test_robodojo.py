"""RoboDojo/XPolicyLab policy boundary. Last modified: 2026-11-19."""

import unittest
import numpy as np

from evaluation.simulation.benchmarks.robodojo.adapter import Model


FIELDS = [f"{arm}_{field}" for arm in ("left", "right")
          for field in [*(f"joint_{i}" for i in range(1, 7)), "gripper"]]


class Connection:
    def __init__(self):
        self.metadata = {"available_unnorm_keys": ["robodojo_v21"],
                         "action_contracts": {"robodojo_v21": {"fields": FIELDS,
                             "semantics": "hwm_joint_target:joint:lerobot_action_from_previous_observation",
                             "scale": [1] * 14}},
                         "image_count": 1, "proprio_enabled": False, "action_chunk_size": 2}
        self.requests = []

    def predict_action(self, request):
        self.requests.append(request)
        n = len(request["examples"])
        return {"ok": True, "data": {"actions": np.tile(np.arange(28).reshape(1, 2, 14), (n, 1, 1))}}


class RoboDojoPolicyTest(unittest.TestCase):
    def test_batch_head_instruction_and_native_joint_order(self):
        connection = Connection()
        model = Model({"unnorm_key": "robodojo_v21"}, connection=connection)
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        model.update_obs_batch([{"env_idx": i, "instruction": "pick", "vision": {"cam_head": {"color": image}}}
                                for i in (0, 2)])
        result = model.get_action_batch([0, 2])
        self.assertEqual(len(connection.requests), 1)
        self.assertEqual(connection.requests[0]["examples"][0]["lang"], "pick")
        np.testing.assert_array_equal(connection.requests[0]["examples"][0]["image"][0], image)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 2)
        np.testing.assert_array_equal(result[0][0]["left_arm_joint_state"], np.arange(6))
        np.testing.assert_array_equal(result[0][0]["left_ee_joint_state"], [6])
        np.testing.assert_array_equal(result[0][0]["right_arm_joint_state"], np.arange(7, 13))
        np.testing.assert_array_equal(result[0][0]["right_ee_joint_state"], [13])
        model.reset()
        model.update_obs({"instruction": "place", "vision": {"head_camera": {"color": image}}})
        self.assertEqual(len(model.get_action()), 2)
        self.assertEqual(len(connection.requests), 2)

    def test_rejects_unverified_state_and_other_robot(self):
        connection = Connection()
        connection.metadata["proprio_enabled"] = True
        with self.assertRaises(ValueError):
            Model({"unnorm_key": "robodojo_v21"}, connection=connection)
        connection.metadata["proprio_enabled"] = False
        connection.metadata["action_contracts"]["robodojo_v21"]["fields"] = list(reversed(FIELDS))
        with self.assertRaises(ValueError):
            Model({"unnorm_key": "robodojo_v21"}, connection=connection)

    def test_execute_horizon_defaults_only_when_unspecified(self):
        connection = Connection()
        self.assertEqual(Model({"unnorm_key": "robodojo_v21", "execute_horizon": None},
                               connection=connection).execute_horizon, 2)
        with self.assertRaises(ValueError):
            Model({"unnorm_key": "robodojo_v21", "execute_horizon": 0}, connection=connection)
