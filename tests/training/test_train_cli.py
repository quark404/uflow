import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from juice.training.cli import parse_config_overrides
from juice.training.config import TrainConfig
from juice.training.task_head import TaskHeadConfig
from juice.training.text_head import TextHeadConfig


class TrainCliTests(unittest.TestCase):
    def test_yaml_types(self):
        self.assertEqual(parse_config_overrides([
            "micro_batch_size=4", "learning_rate=0.0001", "compile_model=false",
            "init_from=null", "mixed_domain_cycle=[vqa, trajectory]",
            "vla_tasks={action_policy: 1.0}", "run_name=trial=value",
        ]), {
            "micro_batch_size": 4, "learning_rate": 0.0001, "compile_model": False,
            "init_from": None, "mixed_domain_cycle": ["vqa", "trajectory"],
            "vla_tasks": {"action_policy": 1.0}, "run_name": "trial=value",
        })

    def test_empty_and_repeated_overrides(self):
        self.assertEqual(parse_config_overrides([]), {})
        self.assertEqual(parse_config_overrides(["seed=1", "seed=2"]), {"seed": 2})

    def test_missing_separator_is_rejected(self):
        for value in ("micro_batch_size", "=4", " seed=4", "seed =4"):
            with self.subTest(value=value), self.assertRaisesRegex(SystemExit, "--set needs KEY=VALUE"):
                parse_config_overrides([value])

    def test_malformed_yaml_override_is_rejected(self):
        with self.assertRaisesRegex(SystemExit, "invalid YAML for 'train_datasets'"):
            parse_config_overrides(["train_datasets=[unclosed"])

    def test_shared_yaml_loading_preserves_explicit_null_and_false(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for config_type in (TrainConfig, TextHeadConfig, TaskHeadConfig):
                values = {"run_name": "test", "train_manifests": [], "train_manifest_counts": [], "seed": 9}
                if config_type is not TaskHeadConfig:
                    values["init_from"] = "previous_weights"
                path.write_text(json.dumps(values))
                overrides = {"seed": 0}
                if config_type is not TaskHeadConfig:
                    overrides["init_from"] = None
                if config_type is TrainConfig:
                    overrides["compile_model"] = False
                with self.subTest(config=config_type.__name__):
                    cfg = config_type.from_yaml(path, **overrides)
                    self.assertIs(type(cfg), config_type)
                    self.assertEqual(cfg.to_dict(), {**cfg.to_dict(), **overrides})

    def test_shared_yaml_loading_rejects_non_mappings_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for content in ("[]", "false", "scalar", "{1: value}", "{run_name: test, typo: 1}"):
                path.write_text(content)
                for config_type in (TrainConfig, TextHeadConfig, TaskHeadConfig):
                    with self.subTest(config=config_type.__name__, content=content), self.assertRaises(ValueError):
                        config_type.from_yaml(path)

    def test_backbone_entrypoint(self):
        from scripts.train import train as entrypoint

        with patch("sys.argv", ["train", "--config", "run.yaml", "--set", "seed=2",
                                "--resume", "checkpoint.pt", "--max-steps", "3"]), \
                patch.object(entrypoint.TrainConfig, "from_yaml") as config, \
                patch.object(entrypoint, "train") as train:
            config.return_value = TrainConfig(
                run_name="monitored", mixed_training=True, trajectory_config="tasks.yaml",
                action_dim=32, action_mode="padded", train_datasets=["vqa"],
                vla_tasks={"vqa_answer": 1, "action_policy": 1}, validation_every=1000)
            entrypoint.main()
        config.assert_called_once_with("run.yaml", seed=2)
        train.assert_called_once_with(config.return_value, resume="checkpoint.pt", max_steps=3)

    def test_backbone_training_requires_tensorboard_and_validation(self):
        from scripts.train import train as entrypoint

        for options in ({"tensorboard": False}, {"validation_every": 0}):
            with self.subTest(options=options), \
                    patch("sys.argv", ["train", "--config", "run.yaml"]), \
                    patch.object(entrypoint.TrainConfig, "from_yaml",
                                 return_value=TrainConfig(run_name="unmonitored", **options)), \
                    patch.object(entrypoint, "train") as train, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                entrypoint.main()
            train.assert_not_called()

    def test_dry_run_does_not_train_and_uses_planned_world_size(self):
        from scripts.train import train as entrypoint

        for arguments, environment in ((["--world-size", "8"], {}), ([], {"WORLD_SIZE": "8"})):
            output = io.StringIO()
            with self.subTest(arguments=arguments), patch.dict(os.environ, environment, clear=True), \
                    patch("sys.argv", ["train", "--config", "run.yaml", "--dry-run", *arguments]), \
                    patch.object(entrypoint.TrainConfig, "from_yaml") as config, \
                    patch.object(entrypoint, "training_summary", return_value={"hardware_validated": False}) as summary, \
                    patch.object(entrypoint, "train") as train, contextlib.redirect_stdout(output):
                entrypoint.main()
            summary.assert_called_once_with(config.return_value, 8)
            train.assert_not_called()
            self.assertEqual(json.loads(output.getvalue()), {"hardware_validated": False})

    def test_dry_run_options_do_not_change_real_training_topology(self):
        from scripts.train import train as entrypoint

        for arguments in (["--world-size", "8"], ["--dry-run", "--resume", "checkpoint.pt"]):
            with self.subTest(arguments=arguments), \
                    patch("sys.argv", ["train", "--config", "unused.yaml", *arguments]), \
                    patch.object(entrypoint, "train") as train, contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                entrypoint.main()
            train.assert_not_called()

    def test_task_head_entrypoint(self):
        from scripts.train import train_task_head as entrypoint

        with patch("sys.argv", ["train", "--config", "head.yaml", "--set", "seed=2",
                                "--device", "cpu", "--max-steps", "3"]), \
                patch.object(entrypoint.TaskHeadConfig, "from_yaml") as config, \
                patch.object(entrypoint, "train_task_head") as train:
            entrypoint.main()
        config.assert_called_once_with("head.yaml", seed=2)
        train.assert_called_once_with(config.return_value, device="cpu", max_steps=3)

    def test_text_head_init_from_takes_precedence(self):
        from scripts.train import train_text_head as entrypoint

        with patch("sys.argv", ["train", "--config", "head.yaml", "--set", "init_from=old",
                                "--init-from", "new", "--device", "cpu"]), \
                patch.object(entrypoint.TextHeadConfig, "from_yaml") as config, \
                patch.object(entrypoint, "train_text_head") as train:
            entrypoint.main()
        config.assert_called_once_with("head.yaml", init_from="new")
        train.assert_called_once_with(config.return_value, device="cpu", max_steps=None)
