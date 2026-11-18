"""Trajectory state and representations. Last modified: 2026-11-17."""

import copy
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from juice.dataloader.trajectory.tasks import build_task_dataset
from juice.dataloader.trajectory.common.representation import training_representation_source
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.training.checkpoint import check_trajectory_resume, load_backbone_weights
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import encode_trajectory_batch, validate_training_sources
from juice.training.objectives.vla import TASKS, vla_flow_loss
from juice.dataloader.vla import prepare_record
from juice.model.vla_sampling import sample_vla
from tests.helpers.trajectories import FakeImageEncoder, FakeTextEncoder, write_hwm_pack
from tests.helpers.vla import batch, config, model, record


class StateConditionTests(unittest.TestCase):
    def test_fixed_validation_episodes_keep_state_and_do_not_mix_with_training(self):
        from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
        from juice.training.validation import split_trajectory_holdout
        from tests.helpers.trajectories import toy_episode

        episodes = [toy_episode(identity=f"episode-{index}") for index in range(3)]
        for episode in episodes:
            episode.observations["robot/state"] = episode.action_targets.copy()
            episode.observations["robot/state_valid"] = episode.action_valid.copy()
        dataset = TrajectoryTaskDataset(episodes, {"toy": {
            "adapter": "trajectory_test_toy", "state_normalization": {"mode": "hwm_affine"}}},
            [TaskRule("action_policy", horizon=2)], ["top"], image_size=8)
        cfg = TrainConfig(run_name="state_split_test", validation_trajectory_episodes=1)
        held = split_trajectory_holdout(dataset, cfg)
        try:
            training_ids = {dataset[index]["episode_id"] for index in range(len(dataset))}
            validation_ids = {held[index]["episode_id"] for index in range(len(held))}
            self.assertFalse(training_ids & validation_ids)
            self.assertTrue(held[0]["condition"]["state_mask"].all())
            item = held[0]
            np.testing.assert_equal(item["condition"]["state"],
                                    episodes[0].observations["robot/state"][item["anchor_step"]])
        finally:
            held.close()
            dataset.close()

    def test_invalid_current_state_is_filtered_without_using_future_state(self):
        from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
        from tests.helpers.trajectories import toy_episode

        episode = toy_episode()
        episode.observations["robot/state"] = episode.action_targets.copy()
        episode.observations["robot/state_valid"] = np.ones_like(episode.action_valid)
        episode.observations["robot/state_valid"][0] = False
        dataset = TrajectoryTaskDataset([episode], {"toy": {
            "adapter": "trajectory_test_toy", "state_normalization": {"mode": "hwm_affine"}}},
            [TaskRule("action_policy", horizon=2)], ["top"], image_size=8)
        try:
            self.assertNotIn(0, [dataset.task_reference(index).anchor for index in range(len(dataset))])
            item = dataset[0]
            np.testing.assert_equal(item["condition"]["state"], episode.action_targets[item["anchor_step"]])
        finally:
            dataset.close()

    def test_masked_state_does_not_leak_and_observed_state_has_gradients(self):
        network = MMRiT(MMRiTConfig(**{**model().cfg.to_dict(), "state_dim": 4}))
        encoded = batch()
        encoded.update(state=torch.randn(2, 4), state_mask=torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool))
        cfg = config("action_policy")
        torch.manual_seed(14)
        first, _ = vla_flow_loss(network, encoded, cfg)
        first.backward()
        self.assertGreater(network.state_projection.weight.grad.abs().sum().item(), 0)
        encoded["state"][~encoded["state_mask"]] = float("nan")
        torch.manual_seed(14)
        second, _ = vla_flow_loss(network, encoded, cfg)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        encoded["state"][0, :2] += 10
        torch.manual_seed(14)
        third, _ = vla_flow_loss(network, encoded, cfg)
        self.assertNotEqual(first.item(), third.item())
        sampled = sample_vla(network, encoded, steps=2)
        self.assertEqual(sampled["A"].shape, encoded["A"].shape)
        self.assertTrue(torch.isfinite(sampled["A"]).all())

    def test_default_checkpoint_and_absent_vqa_state(self):
        legacy = model()
        self.assertFalse(any("state_projection" in key for key in legacy.state_dict()))
        legacy.load_state_dict(copy.deepcopy(legacy.state_dict()), strict=True)
        network = MMRiT(MMRiTConfig(**{**legacy.cfg.to_dict(), "state_dim": 4}))
        load_backbone_weights(network, legacy.state_dict())
        cfg = TrainConfig(run_name="state_test", action_dim=3, action_horizon=4, text_canvas=8, state_dim=4)
        prepared = prepare_record(record(), cfg)
        self.assertFalse(prepared["state_mask"].any())
        with self.assertRaisesRegex(ValueError, "state_dim mismatch"):
            check_trajectory_resume(cfg, {"config": {"state_dim": 0}}, {})
        with self.assertRaisesRegex(ValueError, "state_dim"):
            prepare_record({**record(), "state": torch.zeros(4)}, TrainConfig(run_name="state_test",
                action_dim=3, action_horizon=4, text_canvas=8))

@unittest.skipUnless(Path("/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814").is_dir(),
                     "pinned URDF assets unavailable")
class TrajectoryStateIntegrationTests(unittest.TestCase):
    def test_sharded_representation_windows_match_full_episode(self):
        from juice.dataloader.trajectory.common.schema import EpisodeWindow, make_adapter
        from juice.dataloader.trajectory.sources import get_source

        with tempfile.TemporaryDirectory() as temporary:
            for name, family, setting in (("interna1_agile_split_aloha", "interna1", "interna1_agile_split_aloha"),
                                          ("table30v2_aloha", "table30v2", "aloha")):
                pack = Path(temporary) / "train" / name
                write_hwm_pack(pack, family, shard_size=4)
                native = {"name": name, "adapter": "hwm_lmdb", "split": "train", "paths": [str(pack)],
                          "max_episodes": 1, "options": {"family": family, "setting_type": setting},
                          "normalization": get_source(name).native_normalization()}
                for mode in ("joint", "eef7", "eef8"):
                    with self.subTest(source=name, mode=mode):
                        source = training_representation_source(native, mode, calibration_provenance="test")
                        adapter = make_adapter(source["adapter"], source)
                        try:
                            reference = adapter.discover(source)[0]
                            episode = adapter.read_episode(reference)
                            for steps in ((0, 3, 4, 5, -1), (2, 2, -1), ()):
                                expected = EpisodeWindow.from_episode(episode, steps)
                                with patch.object(adapter, "read_episode", side_effect=AssertionError("whole episode")):
                                    actual = adapter.read_window(reference, steps)
                                np.testing.assert_allclose(actual.action_targets, expected.action_targets,
                                                           rtol=1e-6, atol=1e-6)
                                np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
                                self.assertEqual(actual.action_fields, expected.action_fields)
                                self.assertEqual(actual.action_semantics, expected.action_semantics)
                        finally:
                            adapter.close()

    def test_native_catalog_is_reused_for_converted_windows_and_anchor_state(self):
        from juice.dataloader.trajectory.catalog import CatalogEpisodes, scan_catalog, signature

        with tempfile.TemporaryDirectory() as temporary:
            pack = Path(temporary) / "train/pack"
            observed = write_hwm_pack(pack, "agilex", shard_size=4)
            native = {"version": 1, "name": "horizon_beijing", "adapter": "hwm_lmdb",
                      "primary_camera": "top", "catalog": str(Path(temporary) / "catalog.sqlite"),
                      "splits": {"train": {"patterns": [str(pack)]}},
                      "options": {"family": "agilex", "setting_type": "horizon_piper_435_low_beijing"},
                      "normalization": {"mode": "hwm_affine", "profile": "agilex_hwm_min_max"}}
            scan_catalog(native, Path(temporary) / "work", workers=1)
            source = training_representation_source(native, "eef8", "joint",
                                                    calibration_provenance="synthetic_fixture_only")
            self.assertEqual(signature(native), signature(source))
            episodes = CatalogEpisodes(source)
            try:
                episodes.resources()
                with patch.object(episodes.adapter, "read_episode", side_effect=AssertionError("whole episode")):
                    window = episodes.read_window(0, (1, 5, -1))
                    with patch.object(episodes.adapter.representation_fk, "convert", side_effect=AssertionError("joint FK")):
                        state, valid = episodes.read_state(0, 4)
                self.assertEqual(window.action_targets.shape, (3, 16))
                self.assertFalse(window.action_valid[-1].any())
                np.testing.assert_equal(state, observed[4])
                self.assertTrue(valid.all())
            finally:
                episodes.close()
            for representation in ("joint", "eef7", "eef8"):
                source = training_representation_source(
                    native, representation, "joint", calibration_provenance="synthetic_fixture_only")
                episodes = CatalogEpisodes(source)
                try:
                    empty = episodes.read_window(0, ())
                    self.assertEqual(empty.action_targets.shape,
                                     (0, 16 if representation == "eef8" else 14))
                    self.assertEqual(empty.action_valid.shape, empty.action_targets.shape)
                finally:
                    episodes.close()

    def test_loader_encoding_training_validation_and_sampling(self):
        tasks = {"action_policy": 1, "goal_prediction": 1, "world_model": 1,
                 "world_model_no_language": 1, "joint_va": 1}
        with tempfile.TemporaryDirectory() as temporary:
            pack = Path(temporary) / "train/pack"
            observed = write_hwm_pack(pack, "agilex", shard_size=4)
            native = {"name": "horizon_beijing", "adapter": "hwm_lmdb", "split": "train",
                      "paths": [str(pack)], "max_episodes": 1,
                      "options": {"family": "agilex", "setting_type": "horizon_piper_435_low_beijing"},
                      "normalization": {"mode": "hwm_affine", "profile": "agilex_hwm_min_max"}}
            cases = [(action, state, None)
                     for action, state in product(("joint", "eef7", "eef8"), (None, "joint", "eef7", "eef8"))]
            cases.extend([("eef7", None, "window_continuous_v1"),
                          ("eef7", "eef7", "window_continuous_v1")])
            for action_mode, state_mode, rotation_branch in cases:
                with self.subTest(action=action_mode, state=state_mode, rotation_branch=rotation_branch):
                    source = training_representation_source(
                        native, action_mode, state_mode, calibration_provenance="synthetic_fixture_only",
                        rotation_branch=rotation_branch)
                    path = Path(temporary) / "tasks.yaml"
                    path.write_text(yaml.safe_dump({
                        "version": 1, "sources": [source], "tasks": [{"name": name, "horizon": 2} for name in tasks],
                        "cameras": ["top"], "image_size": 8}))
                    contracts = validate_training_sources(path, "hwm_affine")
                    self.assertEqual(contracts[source["name"]]["representations"], source["representations"])
                    dataset = build_task_dataset(path)
                    try:
                        selected = {}
                        for index in range(len(dataset)):
                            item = dataset[index]
                            if item["task"] not in selected:
                                item["normalization"] = source["normalization"]
                                selected[item["task"]] = item
                        if state_mode == "joint":
                            for item in selected.values():
                                np.testing.assert_equal(item["condition"]["state"], observed[item["anchor_step"]])
                        cfg = TrainConfig(run_name="state_test", action_dim=16, action_mode="padded", action_normalization="hwm_affine",
                                          state_dim=16 if state_mode else 0, action_horizon=2,
                                          image_size=8, text_canvas=8, vla_tasks=tasks)
                        encoded = encode_trajectory_batch(list(selected.values()), cfg, "cpu",
                                                          FakeImageEncoder(), FakeTextEncoder())
                        network = MMRiT(MMRiTConfig(
                            hidden_size=16, depth=1, text_preamble_depth=0, num_heads=2, head_dim=8,
                            action_dim=16, action_mode="padded", action_normalization="hwm_affine",
                            state_dim=cfg.state_dim, time_tokens=1, num_objectives=len(TASKS)))
                        optimizer = torch.optim.AdamW(network.parameters(), lr=1e-4)
                        loss, metrics = vla_flow_loss(network, encoded, cfg)
                        self.assertTrue(torch.isfinite(loss))
                        loss.backward()
                        optimizer.step()
                        with torch.no_grad():
                            validation, _ = vla_flow_loss(network, encoded, cfg)
                        self.assertTrue(torch.isfinite(validation))
                        sampled = sample_vla(network, encoded, steps=1)
                        self.assertEqual(sampled["A"].shape, encoded["A"].shape)
                        if state_mode:
                            self.assertGreater(network.state_projection.weight.grad.abs().sum().item(), 0)
                            adapter = dataset._adapter(source["name"])
                            reference = dataset.episodes[0].ref
                            with patch.object(adapter, "read_episode", side_effect=AssertionError("whole episode")):
                                state, valid = adapter.read_state(reference, 4)
                            self.assertTrue(valid.all())
                            self.assertEqual(len(state), 16 if state_mode == "eef8" else 14)
                    finally:
                        dataset.close()
