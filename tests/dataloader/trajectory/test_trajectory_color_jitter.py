"""Trajectory-only RGB augmentation shares factors within a sample.

Last modified: 2026-11-23.
"""

from unittest import TestCase

import torch

from juice.dataloader.trajectory.color_jitter import TrajectoryColorJitter
from juice.training.config import TrainConfig


class TrajectoryColorJitterTests(TestCase):
    def test_shared_factors_across_frames_and_views_but_independent_samples(self):
        image = torch.arange(48, dtype=torch.uint8).reshape(1, 3, 4, 4) + 70
        options = {"prob": 1.0, "brightness": 0.3, "contrast": 0.3, "saturation": 0.3, "hue": 0.05}
        jitter = TrajectoryColorJitter(options, seed=29)
        examples = []
        for task in ("world_model", "inverse_dynamics", "action_policy"):
            condition = {"vision": image.repeat(2, 1, 1, 1)}
            target = {}
            if task != "action_policy":
                future = condition if task == "inverse_dynamics" else target
                future["future_vision"] = image.clone()
            item = {"task": task, "condition": condition, "target": target}
            jitter(item)
            current = condition["vision"]
            self.assertEqual(current.dtype, torch.uint8)
            self.assertFalse(torch.equal(current[0], image[0]))
            self.assertTrue(torch.equal(current[0], current[1]))
            if task != "action_policy":
                self.assertTrue(torch.equal(current[:1], future["future_vision"]))
            examples.append(current[0])
        self.assertTrue(all(not torch.equal(previous, current)
                            for previous, current in zip(examples, examples[1:])))

    def test_config_default_and_invalid_values(self):
        self.assertIsNone(TrainConfig(run_name="no-jitter").trajectory_color_jitter)
        recipe = {"run_name": "jitter", "trajectory_config": "tasks.yaml", "action_dim": 16}
        self.assertEqual(TrainConfig(**recipe, trajectory_color_jitter={}).trajectory_color_jitter,
                         {"prob": 0.8, "brightness": 0.3, "contrast": 0.3, "saturation": 0.3, "hue": 0.05})
        for options in (True, {"prob": -1}, {"prob": True}, {"brightness": float("nan")},
                        {"hue": 0.6}, {"saturation": -0.1}, {"contrsat": 0.3}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "trajectory_color_jitter"):
                TrainConfig(**recipe, trajectory_color_jitter=options)
        with self.assertRaisesRegex(ValueError, "trajectory_color_jitter requires trajectory_config"):
            TrainConfig(run_name="image-only", trajectory_color_jitter={})
