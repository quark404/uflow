import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.data.trajectory_tasks.inspect import inspect, inspect_joint, main, validate_inspection_config
from juice.dataloader.trajectory.tasks import TaskRule
from tests.helpers.trajectories import toy_dataset


class TrajectoryInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / "tasks.yaml"
        self.output = self.root / "report"
        self.write_config({"sources": [{"max_episodes": 1, "adapter": "abc130k_lmdb"}]})

    def write_config(self, config):
        self.config.write_text(yaml.safe_dump(config))

    def dataset(self):
        dataset = toy_dataset([TaskRule("joint_va", horizon=2)])
        dataset.config_signature = "synthetic"
        self.addCleanup(dataset.close)
        return dataset

    def test_full_and_invalid_limits_fail_before_dataset_or_output_creation(self):
        configs = [
            {"episode_config": "not-read.yaml"},
            {"episode_config": "not-read.yaml", "max_episodes_per_source": 1},
            {"episode_config": "not-read.yaml", "max_episodes": 17},
            {"sources": [{"max_episodes": True}]},
            {"sources": [{"max_episodes": 1}, {}]},
            {"sources": [{"max_episodes": 9}, {"max_episodes": 9}]},
            {"sources": []},
            None,
        ]
        with patch("scripts.data.trajectory_tasks.inspect.build_task_dataset") as build:
            for config in configs:
                with self.subTest(config=config):
                    self.write_config(config)
                    with self.assertRaises(ValueError):
                        inspect(self.config, self.output)
            build.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_bounded_catalog_and_inline_sources_are_accepted(self):
        for config in ({"episode_config": "not-read.yaml", "max_episodes": 2},
                       {"sources": [{"max_episodes": 2}, {"max_episodes": 3}]}):
            self.write_config(config)
            validate_inspection_config(self.config)

    def test_joint_rejects_boolean_limit(self):
        self.write_config({"sources": [{"max_episodes": True, "adapter": "abc130k_lmdb"}]})
        with self.assertRaisesRegex(ValueError, "one inline source"):
            inspect_joint(self.config, self.output)
        self.assertFalse(self.output.exists())

    def test_bucket_symlink_is_rejected_before_loading(self):
        alias = self.root / "bucket"
        alias.symlink_to("/horizon-bucket", target_is_directory=True)
        with patch("scripts.data.trajectory_tasks.inspect.build_task_dataset") as build:
            for inspector in (inspect, inspect_joint):
                with self.assertRaisesRegex(ValueError, "read-only bucket"):
                    inspector(self.config, alias / "must-not-write")
            build.assert_not_called()

    def test_summary_failure_closes_dataset(self):
        dataset = self.dataset()
        with patch("scripts.data.trajectory_tasks.inspect.build_task_dataset", return_value=dataset), \
                patch.object(dataset, "summary", side_effect=RuntimeError("summary failed")), \
                patch.object(dataset, "close", wraps=dataset.close) as close:
            with self.assertRaisesRegex(RuntimeError, "summary failed"):
                inspect(self.config, self.output)
            close.assert_called_once()

    def test_preview_failure_closes_dataset(self):
        dataset = self.dataset()
        with patch("scripts.data.trajectory_tasks.inspect.build_task_dataset", return_value=dataset), \
                patch.object(dataset, "vision", side_effect=RuntimeError("decode failed")), \
                patch.object(dataset, "close", wraps=dataset.close) as close:
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                inspect(self.config, self.output)
            close.assert_called_once()

    def test_preview_writes_report_and_closes_dataset(self):
        dataset = self.dataset()
        with patch("scripts.data.trajectory_tasks.inspect.build_task_dataset", return_value=dataset), \
                patch.object(dataset, "close", wraps=dataset.close) as close, contextlib.redirect_stdout(io.StringIO()):
            report = inspect(self.config, self.output)
            close.assert_called_once()
        self.assertEqual(report["candidate_tasks"], 4)
        self.assertFalse(report["checks"]["model_training_run"])
        self.assertTrue((self.output / "episode_0.jpg").is_file())
        self.assertEqual(json.loads((self.output / "report.json").read_text())["tasks"], {"joint_va": 4})

    def test_joint_cli_routes_to_shared_entry(self):
        with patch("sys.argv", ["inspect", "--joint", "--anchor", "42", "--check-tokenizer"]), \
                patch("scripts.data.trajectory_tasks.inspect.inspect_joint") as joint:
            main()
        joint.assert_called_once_with("examples/abc130k.yaml",
                                      "outputs/data-check/abc-wam-en/joint-example", 42, True, 128)


if __name__ == "__main__":
    unittest.main()
