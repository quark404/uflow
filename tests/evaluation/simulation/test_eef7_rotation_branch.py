"""EEF7 rotation branch tests. Last modified: 2026-11-19."""

import importlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.rotvec import unwrap_eef7_window
from juice.training.checkpoint import check_trajectory_resume
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import validate_training_sources
from tests.helpers.trajectories import toy_episode


def quaternion(vector):
    angle = np.linalg.norm(vector)
    return np.concatenate(([np.cos(angle / 2)], vector * 0.5 * np.sinc(angle / (2 * np.pi))))


class RotationBranchTests(unittest.TestCase):
    def test_continuity_preserves_rotation_and_other_fields(self):
        rng = np.random.default_rng(42)
        actions = rng.normal(size=(5, 14)).astype(np.float32)
        actions[:, 3:6] = [[3.13, 0, 0], [-3.13, 0, 0], [-3.11, 0, 0], [-3.0, 0, 0], [-2.9, 0, 0]]
        actions[:, 10:13] = -actions[:, 3:6]
        original = actions.copy()
        result = unwrap_eef7_window(actions, np.ones_like(actions, dtype=bool))
        np.testing.assert_array_equal(actions, original)
        np.testing.assert_array_equal(result[:, [0, 1, 2, 6, 7, 8, 9, 13]],
                                      actions[:, [0, 1, 2, 6, 7, 8, 9, 13]])
        for offset in (3, 10):
            self.assertLess(np.linalg.norm(result[1, offset:offset + 3] - result[0, offset:offset + 3]), 0.03)
            for old, new in zip(actions[:, offset:offset + 3], result[:, offset:offset + 3]):
                self.assertAlmostEqual(abs(np.dot(quaternion(old), quaternion(new))), 1, places=6)

    def test_invalid_frame_resets_branch_and_arms_are_independent(self):
        actions = np.zeros((3, 14), dtype=np.float32)
        actions[:, 3] = [3.13, -3.13, -3.13]
        actions[:, 10] = [3.13, -3.13, -3.13]
        valid = np.ones_like(actions, dtype=bool)
        valid[1, :7] = False
        result = unwrap_eef7_window(actions, valid)
        self.assertEqual(result[2, 3], actions[2, 3])
        self.assertGreater(result[1, 10], 3.14)
        self.assertGreater(result[2, 10], 3.14)

    def test_task_loader_applies_only_when_enabled(self):
        episode = toy_episode(width=14)
        episode.action_targets[:, 3:6] = 0
        episode.action_targets[:, 3] = [0, 3.13, -3.13, -3.12, -3.11, -3.1]
        for enabled in (False, True):
            for task, destination in (("action_policy", "target"), ("world_model", "condition")):
                source = {"adapter": "trajectory_test_toy"}
                if enabled:
                    source["representations"] = {"rotation_branch": "window_continuous_v1"}
                dataset = TrajectoryTaskDataset([episode], {"toy": source},
                                                [TaskRule(task, horizon=2)], ["top"], image_size=8)
                try:
                    result = dataset[0][destination]["action"].numpy()
                    if enabled:
                        self.assertLess(abs(float(result[1, 3] - result[0, 3])), 0.03)
                    else:
                        self.assertGreater(abs(float(result[1, 3] - result[0, 3])), 6)
                    self.assertLess(float(episode.action_targets[2, 3]), 0)
                finally:
                    dataset.close()

    def test_exact_identity_keeps_nearest_branch(self):
        actions = np.zeros((4, 7), dtype=np.float32)
        actions[:, 3] = [3.13, -3.13, -0.01, 0]
        result = unwrap_eef7_window(actions, np.ones_like(actions, dtype=bool))
        self.assertAlmostEqual(float(result[3, 3]), 2 * np.pi, places=5)
        self.assertAlmostEqual(abs(np.dot(quaternion(actions[3, 3:6]), quaternion(result[3, 3:6]))), 1, places=6)

    def test_recipe_pins_contract_and_refuses_old_resume(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            for name, flag in (("old", []), ("unwrapped", ["--eef7-unwrap"])):
                argv = ["train_robotwin2", "--stage", "posttrain", "--action", "eef7",
                        "--state", "none", "--sources", "robotwin2_0", "--run-name", name,
                        "--output-root", temporary, "--prepare-only", *flag]
                with patch("sys.argv", argv), patch("sys.stdout", io.StringIO()):
                    launcher.main()
            old_cfg = TrainConfig.from_yaml(Path(temporary) / "old/recipe/train.yaml")
            new_cfg = TrainConfig.from_yaml(Path(temporary) / "unwrapped/recipe/train.yaml")
            old = validate_training_sources(old_cfg.trajectory_config, "hwm_affine")
            new = validate_training_sources(new_cfg.trajectory_config, "hwm_affine")
            self.assertEqual(new["robotwin2_0"]["representations"]["rotation_branch"], "window_continuous_v1")
            with self.assertRaisesRegex(ValueError, "normalization profile"):
                check_trajectory_resume(new_cfg, {"config": {"state_dim": 0}, "trajectory_normalization": old}, new)


if __name__ == "__main__":
    unittest.main()
