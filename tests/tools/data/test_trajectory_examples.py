"""CPU checks for trajectory example exports and the prediction CLI. Last modified: 2026-11-24."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples.generate import TASK_NAMES, export_examples
from juice.dataloader.trajectory.tasks import TaskRule
from juice.dataloader.trajectory.common.normalization import HWM_ABC130K_MIN_MAX, normalization_parameters
from juice.dataloader.trajectory.common.schema import LanguageSegment
from juice.training.config import TrainConfig
from tests.helpers.trajectories import FakeTextEncoder, toy_dataset, toy_episode


class TrajectoryVisionCLITest(unittest.TestCase):
    def test_requires_explicit_source_and_output(self):
        from examples import predict_trajectory_vision

        command = ["predict_trajectory_vision.py", "--checkpoint", "model.pt",
                   "--validation-split", "validation_split.json"]
        with patch.object(predict_trajectory_vision, "run") as run:
            with patch("sys.argv", command), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    predict_trajectory_vision.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--source", stderr.getvalue().splitlines()[-1])
            self.assertIn("--output", stderr.getvalue().splitlines()[-1])
            run.assert_not_called()
            with patch("sys.argv", command + ["--source", "custom_source.yaml",
                                               "--output", "examples/.vision/runs/custom"]):
                predict_trajectory_vision.main()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0].source, "custom_source.yaml")
            self.assertEqual(run.call_args.args[0].output, "examples/.vision/runs/custom")


class TrajectoryExamplesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "examples"
        episode = toy_episode(length=8, width=14)
        episode.action_fields = tuple(HWM_ABC130K_MIN_MAX["fields"])
        episode.action_semantics = HWM_ABC130K_MIN_MAX["semantics"]
        episode.language_segments = (LanguageSegment(0, 4, "pick up the object", origin="synthetic"),
                                     LanguageSegment(4, 8, "place the object", origin="synthetic"))
        self.dataset = toy_dataset([TaskRule(name, horizon=2) for name in TASK_NAMES], [episode])
        self.dataset.sources[episode.ref.source]["normalization"] = {
            "mode": "hwm_affine", "profile": "abc130k_hwm_min_max",
        }
        self.dataset.config_signature = "synthetic"
        self.addCleanup(self.dataset.close)
        self.cfg = TrainConfig(run_name="examples_test", image_size=8, action_dim=32, action_mode="padded",
                               action_normalization="hwm_affine", action_horizon=2, text_canvas=8,
                               vla_tasks=dict.fromkeys(TASK_NAMES, 1.0))
        self.tokenizer = FakeTextEncoder().tokenizer

    def test_seven_examples_preserve_target_routing_and_training_actions(self):
        manifest = export_examples(self.dataset, self.cfg, self.tokenizer, self.output, anchor=1)
        self.assertEqual([entry["task"] for entry in manifest], list(TASK_NAMES))
        expected = {"action_policy": {"action", "action_mask"}, "goal_prediction": {"future_vision"},
                    "world_model": {"future_vision"}, "joint_va": {"future_vision", "action", "action_mask"},
                    "joint_la": {"language_plan", "action", "action_mask"},
                    "joint_lv": {"language_plan", "future_vision"},
                    "joint_lva": {"language_plan", "future_vision", "action", "action_mask"}}
        for entry in manifest:
            path = self.output / entry["sample"]
            sample = json.loads(path.read_text())
            self.assertEqual(set(sample["target"]), expected[sample["task"]])
            conditions = {"vision", "instruction"}
            if sample["task"] == "world_model":
                conditions |= {"action", "action_mask"}
            self.assertEqual(set(sample["condition"]), conditions)
            if "future_vision" in sample["target"]:
                self.assertEqual(sample["target_step"], 7 if sample["task"] == "goal_prediction" else 3)
            for group in (sample["condition"], sample["target"]):
                for field in group.values():
                    if isinstance(field, dict) and "path" in field:
                        self.assertTrue((path.parent / field["path"]).is_file())
        native = np.load(self.output / "shared/action_native.npy", allow_pickle=False)
        model = np.load(self.output / "shared/action_model_32.npy", allow_pickle=False)
        np.testing.assert_array_equal(native, self.dataset.episodes[0].action_targets[2:4])
        _, scale, shift = normalization_parameters(self.dataset.sources["toy"]["normalization"])
        np.testing.assert_allclose(model[:, :14], (native - shift.numpy()) / scale.numpy())
        np.testing.assert_array_equal(model[:, 14:], np.zeros((2, 18)))
        mask = np.load(self.output / "shared/action_step_mask.npy", allow_pickle=False)
        np.testing.assert_array_equal(mask, np.ones(2, dtype=bool))
        self.assertEqual(len(list((self.output / "shared").glob("*.png"))), 3)

    def test_cross_segment_anchor_does_not_create_partial_examples(self):
        with self.assertRaisesRegex(ValueError, "not valid for joint_la"):
            export_examples(self.dataset, self.cfg, self.tokenizer, self.output, anchor=2)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_not_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            export_examples(self.dataset, self.cfg, self.tokenizer, self.output, anchor=1)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_bucket_symlink_is_rejected(self):
        alias = self.root / "bucket"
        alias.symlink_to("/horizon-bucket", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "read-only bucket"):
            export_examples(self.dataset, self.cfg, self.tokenizer, alias / "must-not-write", anchor=1)


if __name__ == "__main__":
    unittest.main()
