"""EEF8 training-window sign regressions. Last modified: 2026-11-27."""

import unittest

import numpy as np

from juice.dataloader.trajectory.common.conversion import tcp_fields
from juice.dataloader.trajectory.common.schema import EpisodeWindow
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from tests.helpers.trajectories import toy_episode


class EEF8QuaternionWindowTests(unittest.TestCase):
    def test_single_and_dual_arm_windows_unwrap_from_observed_state(self):
        before_crossing = np.array([0.25, np.sqrt(1 - 0.25 ** 2), 0, 0], dtype=np.float32)
        after_crossing = before_crossing * [1, -1, 1, 1]
        for arms in (1, 2):
            for condition_on_state in (False, True):
                with self.subTest(arms=arms, condition_on_state=condition_on_state):
                    episode = toy_episode(length=5, width=8 * arms)
                    episode.action_fields = tcp_fields(arms, "eef8")
                    episode.action_targets[:, 3:7] = [
                        before_crossing, after_crossing, before_crossing, after_crossing, before_crossing]
                    episode.action_valid[2, :8] = False
                    if arms == 2:
                        episode.action_targets[:, 11:15] = [
                            after_crossing, after_crossing, before_crossing, after_crossing, before_crossing]
                    state = episode.action_targets.copy()
                    episode.action_targets[0, 3:7] = after_crossing
                    if arms == 2:
                        episode.action_targets[0, 11:15] = before_crossing
                    episode.observations.update({"robot/state": state, "robot/state_valid": np.ones_like(state, dtype=bool)})
                    source = {"adapter": "trajectory_test_toy",
                              "representations": {"action": "eef8", "state": "eef8"}}
                    if condition_on_state:
                        source["state_normalization"] = {"mode": "hwm_affine"}
                    dataset = TrajectoryTaskDataset([episode], {"toy": source},
                                                    [TaskRule("action_policy", horizon=5, tail="pad")], ["top"], 8)
                    self.addCleanup(dataset.close)
                    original = episode.action_targets.copy()
                    raw = EpisodeWindow.from_episode(episode, (1, 2, 3, 4, -1))
                    item = dataset[0]
                    output = item["target"]["action"].numpy()
                    self.assertEqual(item["action_steps"], (1, 2, 3, 4, -1))
                    self.assertEqual("state" in item["condition"], condition_on_state)
                    if condition_on_state:
                        np.testing.assert_array_equal(item["condition"]["state"].numpy(), state[0])
                    np.testing.assert_array_equal(item["target"]["action_mask"].numpy(), raw.action_valid)
                    np.testing.assert_array_equal(output[~raw.action_valid], raw.action_targets[~raw.action_valid])
                    np.testing.assert_array_equal(episode.action_targets, original)
                    for offset in range(0, arms * 8, 8):
                        quat = slice(offset + 3, offset + 7)
                        valid = raw.action_valid[:, offset:offset + 8].all(axis=1)
                        sequence = np.vstack([state[0, quat], output[valid, quat]])
                        self.assertTrue((np.einsum("ij,ij->i", sequence[:-1], sequence[1:]) >= 0).all())
                        np.testing.assert_allclose(
                            np.abs(np.einsum("ij,ij->i", output[valid, quat], raw.action_targets[valid, quat])),
                            1, atol=1e-7)
                        for column in (offset, offset + 1, offset + 2, offset + 7):
                            np.testing.assert_array_equal(output[:, column], raw.action_targets[:, column])

    def test_eight_joint_channels_are_not_treated_as_quaternions(self):
        episode = toy_episode(width=8)
        episode.action_targets[1, 3:7] = [-1, -2, -3, -4]
        source = {"adapter": "trajectory_test_toy", "representations": {"action": "joint", "state": "joint"}}
        dataset = TrajectoryTaskDataset([episode], {"toy": source}, [TaskRule("action_policy", horizon=2)], ["top"], 8)
        self.addCleanup(dataset.close)
        np.testing.assert_array_equal(dataset[0]["target"]["action"].numpy(), episode.action_targets[1:3])
