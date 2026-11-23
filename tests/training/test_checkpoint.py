"""Checkpoint formats, resume compatibility and failure-safe retention.

Last modified: 2026-11-23
"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import save_file

from juice.training.checkpoint import (
    check_loss_reduction, checkpoint_payload, load_posttrain_weights, load_weights, prune_checkpoints, save_checkpoint,
)
from juice.training.config import TrainConfig
from tests.helpers.vla import model as vla_model


class CheckpointTests(unittest.TestCase):
    def test_action_prediction_target_checkpoint_and_resume(self):
        network = vla_model()
        opt = torch.optim.SGD(network.parameters(), lr=.1)
        cfg = TrainConfig(run_name="velocity", action_dim=3, action_prediction_target="v")
        payload = checkpoint_payload(cfg, network, network, network, opt, 1)
        self.assertEqual(payload["config"]["action_prediction_target"], "v")
        check_loss_reduction(cfg, payload)
        legacy = replace(cfg, action_prediction_target="x")
        with self.assertRaisesRegex(ValueError, "action_prediction_target"):
            check_loss_reduction(legacy, payload)
        del payload["config"]["action_prediction_target"]
        self.assertEqual(TrainConfig(**payload["config"]).action_prediction_target, "x")
        check_loss_reduction(legacy, payload)
        with self.assertRaisesRegex(ValueError, "action_prediction_target"):
            check_loss_reduction(cfg, payload)

    def test_action_floor_serializes_and_legacy_checkpoint_config_defaults(self):
        model = vla_model()
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        cfg = TrainConfig(run_name="action_floor", action_dim=3, action_flow_time_floor=.20)
        payload = checkpoint_payload(cfg, model, model, model, opt, 1)
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "train.yaml"
            config_path.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
            self.assertEqual(TrainConfig.from_yaml(config_path).action_flow_time_floor, .20)
            checkpoint_path = Path(temporary) / "checkpoint_000001.pt"
            save_checkpoint(payload, checkpoint_path)
            self.assertEqual(torch.load(checkpoint_path, weights_only=True)["config"]["action_flow_time_floor"], .20)
            del payload["config"]["action_flow_time_floor"]
            save_checkpoint(payload, checkpoint_path)
            legacy = torch.load(checkpoint_path, weights_only=True)
            self.assertEqual(TrainConfig(**legacy["config"]).action_flow_time_floor, .05)

    def test_posttrain_inherits_task_embedding_and_loads_every_raw_weight(self):
        from juice.training.checkpoint import resolve_checkpoint_model_config
        from juice.training.config import TrainConfig
        from juice.model.action_schema import check_action_checkpoint
        from juice.model.backbone import MMRiT, MMRiTConfig
        from juice.model.export import trainer_release_config
        from juice.training.objectives.vla import TASKS

        kwargs = dict(image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
                      hidden_size=16, depth=1, text_preamble_depth=1, num_heads=2, head_dim=8,
                      time_tokens=1, action_dim=3, state_dim=4, num_objectives=17)
        cfg = TrainConfig(run_name="posttrain", action_dim=3, state_dim=4, posttrain_from="checkpoint.pt")
        representation = {"action": "eef8", "state": "eef8"}
        contract = {"clean": {"representations": representation}}
        values = (torch.randn(2, 4, 8), torch.full((2,), .3),
                  torch.randn(2, 6, 8), torch.full((2,), .5))
        arguments = {"action": torch.randn(2, 5, 3), "t_action": torch.full((2,), .7),
                     "objective": torch.tensor([0, 1])}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            for enabled, legacy in ((True, True), (True, False), (False, True), (False, False)):
                with self.subTest(enabled=enabled, legacy=legacy):
                    source = MMRiT(MMRiTConfig(**kwargs, use_objective_embedding=enabled))
                    architecture = source.cfg.to_dict()
                    if legacy:
                        del architecture["use_objective_embedding"]
                    resolved = resolve_checkpoint_model_config(cfg, architecture, source.state_dict())
                    self.assertIs(resolved.use_objective_embedding, enabled)
                    self.assertEqual(resolved.num_objectives, 17)
                    self.assertFalse(cfg.use_objective_embedding)
                    self.assertEqual(trainer_release_config(vars(cfg), architecture, "default", source.state_dict())
                                     ["architecture"]["use_objective_embedding"], enabled)
                    payload = {"model": source.state_dict(), "ema": {},
                               "config": cfg.to_dict(), "architecture": architecture,
                               "objective_names": list(TASKS)[:17],
                               "trajectory_normalization": contract}
                    torch.save(payload, path)
                    target = MMRiT(MMRiTConfig.from_checkpoint(architecture, source.state_dict()))
                    load_posttrain_weights(target, resolved, contract, path)
                    torch.testing.assert_close(target.state_dict(), source.state_dict(), rtol=0, atol=0)
                    for expected, actual in zip(source(*values, **arguments), target(*values, **arguments)):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    if not enabled:
                        with self.assertRaisesRegex(ValueError, "use_objective_embedding"):
                            resolve_checkpoint_model_config(replace(cfg, use_objective_embedding=True),
                                                            architecture, source.state_dict())
                    with self.assertRaisesRegex(ValueError, "num_objectives"):
                        resolve_checkpoint_model_config(replace(cfg, num_objectives=12), architecture)
                    incompatible = MMRiT(MMRiTConfig(**kwargs, use_objective_embedding=not enabled))
                    with self.assertRaisesRegex(ValueError, "use_objective_embedding"):
                        check_action_checkpoint(incompatible.cfg, architecture, source.state_dict())
                    with self.assertRaisesRegex(ValueError, "use_objective_embedding"):
                        load_posttrain_weights(incompatible, cfg, contract, path)
                    if enabled:
                        payload["model"] = dict(payload["model"])
                        del payload["model"]["objective_embed.weight"]
                        torch.save(payload, path)
                        with self.assertRaisesRegex((RuntimeError, ValueError), "objective_embed.weight|use_objective_embedding"):
                            load_posttrain_weights(target, resolved, contract, path)

    def test_auto_embedding_detects_legacy_state_dict(self):
        from juice.training.checkpoint import resolve_checkpoint_model_config
        from juice.training.config import TrainConfig

        cfg = TrainConfig(run_name="posttrain", action_dim=3, posttrain_from="checkpoint.pt")
        resolved = resolve_checkpoint_model_config(cfg, {"action_dim": 3},
                                                   {"objective_embed.weight": torch.zeros(17, 16)})
        self.assertTrue(resolved.use_objective_embedding)
        self.assertEqual(resolved.num_objectives, 17)
        resolved = resolve_checkpoint_model_config(cfg, {"action_dim": 3}, {})
        self.assertFalse(resolved.use_objective_embedding)

    def test_only_latest_atomic_checkpoint_remains(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for step in (1, 2, 3):
                save_checkpoint({"step": step}, directory / f"checkpoint_{step:06d}.pt")
                prune_checkpoints(directory, 1, [])
            self.assertEqual([path.name for path in directory.iterdir()], ["checkpoint_000003.pt"])


    def test_milestones_preserve_existing_behavior(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for step in (1, 2, 3):
                save_checkpoint({"step": step}, directory / f"checkpoint_{step:06d}.pt")
            prune_checkpoints(directory, 1, [1])
            self.assertEqual(sorted(path.name for path in directory.iterdir()),
                             ["checkpoint_000001.pt", "checkpoint_000003.pt"])


    def test_failed_save_keeps_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            previous = directory / "checkpoint_000001.pt"
            save_checkpoint({"step": 1}, previous)
            with patch("juice.training.checkpoint.torch.save", side_effect=OSError("disk failure")):
                with self.assertRaises(OSError):
                    save_checkpoint({"step": 2}, directory / "checkpoint_000002.pt")
            self.assertEqual(torch.load(previous, weights_only=True), {"step": 1})


    def test_partial_write_is_removed_and_previous_checkpoint_survives(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint_000001.pt"
            save_checkpoint({"step": 1}, path)

            def fail_after_write(payload, destination):
                destination.write_bytes(b"partial checkpoint")
                raise OSError("disk full")

            with patch("juice.training.checkpoint.torch.save", side_effect=fail_after_write):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_checkpoint({"step": 2}, path)
            self.assertEqual(torch.load(path, weights_only=True), {"step": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failed_replace_does_not_overwrite_or_leave_temporary_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint_000001.pt"
            save_checkpoint({"step": 1}, path)
            with patch("juice.training.checkpoint.os.replace", side_effect=OSError("rename failed")):
                with self.assertRaisesRegex(OSError, "rename failed"):
                    save_checkpoint({"step": 2}, path)
            self.assertEqual(torch.load(path, weights_only=True), {"step": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_load_weights_accepts_all_existing_formats(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            weights = {"weight": torch.arange(6).reshape(2, 3).float()}
            exported = directory / "model.safetensors"
            checkpoint = directory / "checkpoint_000001.pt"
            save_file(weights, exported)
            save_checkpoint({"model": weights, "step": 1}, checkpoint)
            for source in (directory, exported, checkpoint):
                with self.subTest(source=source):
                    torch.testing.assert_close(load_weights(source), weights)

    def test_posttrain_loads_all_raw_weights_with_new_source_statistics(self):
        from juice.training.objectives.vla import TASKS

        model = torch.nn.Linear(2, 1)
        model.cfg = SimpleNamespace(action_mode="padded", action_normalization="hwm_affine")
        cfg = SimpleNamespace(action_dim=16, state_dim=16, action_horizon=16,
                              language_protocol="pre", image_space="siglip2",
                              image_size=224, text_canvas=128)
        cfg_values = vars(cfg).copy()
        representation = {"action": "eef8", "state": "eef8"}
        contract = {"clean": {"representations": representation, "scale": [2]}}
        payload = {
            "model": {"weight": torch.full((1, 2), 3.), "bias": torch.full((1,), 4.)},
            "ema": {"weight": torch.full((1, 2), 30.), "bias": torch.full((1,), 40.)},
            "config": cfg_values,
            "architecture": {"action_mode": "padded", "action_normalization": "hwm_affine"},
            "objective_names": list(TASKS)[:12],
            "trajectory_normalization": {"pretrain": {"representations": representation, "scale": [1]}},
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save(payload, path)
            load_posttrain_weights(model, cfg, contract, path)
            torch.testing.assert_close(model.weight, payload["model"]["weight"])
            torch.testing.assert_close(model.bias, payload["model"]["bias"])

            incompatible = {"clean": {"representations": {"action": "joint", "state": "joint"}}}
            with self.assertRaisesRegex(ValueError, "representation"):
                load_posttrain_weights(model, cfg, incompatible, path)
            payload["objective_names"] = list(reversed(payload["objective_names"]))
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "objective_names"):
                load_posttrain_weights(model, cfg, contract, path)

    def test_loss_reduction_guard_preserves_legacy_and_mixed_contracts(self):
        for mixed in (False, True):
            cfg = SimpleNamespace(mixed_training=mixed, language_protocol="separate_v1")
            expected = "domain_window_v1" if mixed else "micro_v1"
            check_loss_reduction(cfg, {"loss_reduction": expected})
            for marker in (None, "micro_v1", "domain_window_v1", "unknown"):
                payload = {} if marker is None else {"loss_reduction": marker}
                with self.subTest(mixed=mixed, marker=marker):
                    if (marker or "micro_v1") == expected:
                        check_loss_reduction(cfg, payload)
                    else:
                        with self.assertRaisesRegex(ValueError, "loss reduction mismatch"):
                            check_loss_reduction(cfg, payload)


if __name__ == "__main__":
    unittest.main()
