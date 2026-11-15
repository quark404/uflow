import unittest

import numpy as np
import torch

from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.representation import representation_normalization
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.training.config import TrainConfig
from juice.training.validation import split_trajectory_holdout
from tests.helpers.trajectories import toy_episode


class RobotwinXYZMinMaxTests(unittest.TestCase):
    def test_xyz_minmax_and_quaternion_gripper_are_independent(self):
        stats = {"minimum": [[-1, -2, -3], [0, 1, 2]], "maximum": [[1, 2, 3], [2, 5, 8]]}
        config = representation_normalization("robotwin2_0", "eef8", "absolute_observed_joint_target", xyz_stats=stats)
        raw = torch.tensor([[-1., 0, 3, 0.7, 0.1, 0.2, 0.3, 0,
                             2, 3, 2, 0.8, -0.1, 0.2, -0.3, 1]])
        result = normalize_action(raw, torch.ones_like(raw, dtype=torch.bool), config)
        expected = torch.tensor([[-1., 0, 1, 0.7, 0.1, 0.2, 0.3, -1,
                                  1, 0, -1, 0.8, -0.1, 0.2, -0.3, 1]])
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(denormalize_action(result, config), raw)
        self.assertEqual(config["provenance"]["xyz"], "train_catalog_minmax_to_minus1_1")
        state = representation_normalization("robotwin2_0", "eef8", "", observed=True, xyz_stats=stats)
        self.assertEqual(state["scale"], config["scale"])
        self.assertEqual(state["shift"], config["shift"])
        self.assertEqual(state["semantics"], "actual_observed_state_at_t_not_master_or_command")
        with self.assertRaisesRegex(ValueError, "nondegenerate"):
            representation_normalization("robotwin2_0", "eef8", "absolute_observed_joint_target",
                                         xyz_stats={"minimum": np.zeros((2, 3)), "maximum": np.zeros((2, 3))})

    def test_fitted_holdout_must_match(self):
        episodes = [toy_episode(identity=f"episode-{index}") for index in range(4)]
        cfg = TrainConfig(run_name="test", validation_trajectory_episodes=1, validation_seed=4242)
        source = {"adapter": "trajectory_test_toy"}
        first = TrajectoryTaskDataset(episodes, {"toy": source}, [TaskRule("action_policy", horizon=2)],
                                      ["top"], image_size=8)
        held = split_trajectory_holdout(first, cfg)
        identities = held.identities
        held.close()
        first.close()
        source = {"adapter": "trajectory_test_toy", "representations": {
            "xyz_stats": {"validation_seed": 4242, "validation_episodes": identities}}}
        for matching in (True, False):
            dataset = TrajectoryTaskDataset(episodes, {"toy": source}, [TaskRule("action_policy", horizon=2)],
                                            ["top"], image_size=8)
            try:
                if matching:
                    validation = split_trajectory_holdout(dataset, cfg)
                    validation.close()
                else:
                    with self.assertRaisesRegex(ValueError, "exact held-out"):
                        split_trajectory_holdout(dataset, TrainConfig(
                            run_name="test", validation_trajectory_episodes=1, validation_seed=4243))
            finally:
                dataset.close()

    def test_bounded_manifest_preserves_fitted_validation_by_identity(self):
        episodes = [toy_episode(identity=f"episode-{index}") for index in range(4)]
        identities = [{"episode_number": 999, "source": "toy", "episode_id": "episode-0"}]
        source = {"adapter": "trajectory_test_toy", "episode_manifest": "/tmp/subset.json",
                  "representations": {"xyz_stats": {
                      "validation_seed": 4242, "validation_episodes": identities}}}
        cfg = TrainConfig(run_name="test", validation_trajectory_episodes=1, validation_seed=4242)
        dataset = TrajectoryTaskDataset(episodes, {"toy": source},
                                        [TaskRule("action_policy", horizon=2)], ["top"], image_size=8)
        self.addCleanup(dataset.close)
        held = split_trajectory_holdout(dataset, cfg)
        self.addCleanup(held.close)
        self.assertEqual(held.identities, [{"episode_number": 0, "source": "toy", "episode_id": "episode-0"}])
        self.assertNotIn(0, {block[0] for block in dataset.blocks})

    def test_full_catalog_uses_fitted_holdout_instead_of_resampling(self):
        episodes = [toy_episode(identity=f"episode-{index}") for index in range(4)]
        identity = {"episode_number": 0, "source": "toy", "episode_id": "episode-0"}
        source = {"adapter": "trajectory_test_toy", "representations": {
            "xyz_stats": {"validation_seed": 4242, "validation_episodes": [identity]}}}
        cfg = TrainConfig(run_name="test", validation_trajectory_episodes=1, validation_seed=4242)
        dataset = TrajectoryTaskDataset(episodes, {"toy": source},
                                        [TaskRule("action_policy", horizon=2)], ["top"], image_size=8)
        self.addCleanup(dataset.close)
        held = split_trajectory_holdout(dataset, cfg)
        self.addCleanup(held.close)
        self.assertEqual(held.identities, [identity])
        self.assertNotIn(0, {block[0] for block in dataset.blocks})

    def test_full_catalog_rejects_mismatched_fitted_identity(self):
        episodes = [toy_episode(identity=f"episode-{index}") for index in range(4)]
        source = {"adapter": "trajectory_test_toy", "representations": {
            "xyz_stats": {"validation_seed": 4242, "validation_episodes": [
                {"episode_number": 0, "source": "toy", "episode_id": "different"}]}}}
        cfg = TrainConfig(run_name="test", validation_trajectory_episodes=1, validation_seed=4242)
        dataset = TrajectoryTaskDataset(episodes, {"toy": source},
                                        [TaskRule("action_policy", horizon=2)], ["top"], image_size=8)
        self.addCleanup(dataset.close)
        with self.assertRaisesRegex(ValueError, "exact held-out"):
            split_trajectory_holdout(dataset, cfg)

    def test_bounded_manifest_rejects_missing_fitted_validation(self):
        episodes = [toy_episode(identity=f"episode-{index}") for index in range(4)]
        source = {"adapter": "trajectory_test_toy", "episode_manifest": "/tmp/subset.json",
                  "representations": {"xyz_stats": {
                      "validation_seed": 4242, "validation_episodes": [
                          {"episode_number": 999, "source": "toy", "episode_id": "absent"}]}}}
        cfg = TrainConfig(run_name="test", validation_trajectory_episodes=1, validation_seed=4242)
        dataset = TrajectoryTaskDataset(episodes, {"toy": source},
                                        [TaskRule("action_policy", horizon=2)], ["top"], image_size=8)
        self.addCleanup(dataset.close)
        with self.assertRaisesRegex(ValueError, "exact held-out"):
            split_trajectory_holdout(dataset, cfg)


if __name__ == "__main__":
    unittest.main()
