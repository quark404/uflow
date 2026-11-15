"""HWM scalar-affine contract, without importing HWM or scanning real datasets."""

from dataclasses import replace
import unittest

import numpy as np
import torch

from juice.model.action_schema import check_action_checkpoint
from juice.dataloader.trajectory.common.normalization import (
    HWM_ABC130K_MIN_MAX, denormalize_action, normalization_parameters, normalize_action,
    normalize_episode_actions, resolve_normalization, validate_normalization_contract,
)
from juice.model.backbone import MMRiTConfig
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import validate_training_sources
from juice.dataloader.vla import prepare_record


PROFILE = {"mode": "hwm_affine", "profile": "abc130k_hwm_min_max"}


class HWMAffineTest(unittest.TestCase):
    def test_affine_roundtrip_outside_unit_interval_without_clipping(self):
        values = torch.linspace(-3., 3., 42).reshape(3, 14)
        original = values.clone()
        valid = torch.ones_like(values, dtype=torch.bool)
        normalized = normalize_action(values, valid, PROFILE)
        scale = np.asarray(HWM_ABC130K_MIN_MAX["scale"], dtype=np.float32)
        shift = np.asarray(HWM_ABC130K_MIN_MAX["shift"], dtype=np.float32)
        np.testing.assert_allclose(normalized.numpy(), (values.numpy() - shift) / scale, rtol=0, atol=0)
        self.assertGreater(float(normalized.abs().max()), 1.)
        torch.testing.assert_close(denormalize_action(normalized, PROFILE), values, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(values, original, atol=0, rtol=0)

    def test_invalid_values_masked_but_valid_nonfinite_rejected(self):
        values = torch.zeros(2, 14)
        valid = torch.ones_like(values, dtype=torch.bool)
        values[1] = float("nan")
        valid[1] = False
        normalized = normalize_action(values, valid, PROFILE)
        self.assertTrue(torch.isfinite(normalized).all())
        self.assertEqual(float(normalized[1].abs().sum()), 0.)
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_action(values, torch.ones_like(valid), PROFILE)

    def test_profile_is_immutable_and_fields_semantics_checked(self):
        resolved = resolve_normalization(PROFILE)
        resolved["scale"][0] = 100.
        self.assertNotEqual(resolve_normalization(PROFILE)["scale"][0], 100.)
        for changes in ({"scale": [1.] * 14}, {"profile": "unknown"}):
            with self.assertRaises(ValueError):
                resolve_normalization({**PROFILE, **changes})
        with self.assertRaisesRegex(ValueError, "fields"):
            validate_normalization_contract(PROFILE, "hwm_affine", list(reversed(HWM_ABC130K_MIN_MAX["fields"])))
        with self.assertRaisesRegex(ValueError, "semantics"):
            validate_normalization_contract(PROFILE, "hwm_affine", semantics="delta")
        with self.assertRaisesRegex(ValueError, "mode"):
            validate_normalization_contract(PROFILE, "bounded")

    def test_signed_scale_and_invalid_tables(self):
        explicit = {"mode": "hwm_affine", "scale": [-.5], "shift": [.5], "fields": ["gripper"],
                    "semantics": "synthetic", "provenance": "test"}
        values = torch.tensor([[2.]])
        normalized = normalize_action(values, torch.ones_like(values, dtype=torch.bool), explicit)
        torch.testing.assert_close(normalized, torch.tensor([[-3.]]))
        torch.testing.assert_close(denormalize_action(normalized, explicit), values)
        for change in ({"scale": [0.]}, {"scale": [float("nan")]}, {"shift": [float("inf")]},
                       {"fields": []}, {"provenance": ""}):
            with self.assertRaises(ValueError):
                normalization_parameters({**explicit, **change})

    def test_padded_records_require_explicit_profile_and_preserve_values(self):
        cfg = TrainConfig(run_name="affine", action_dim=32, action_mode="padded", action_horizon=2,
                          text_canvas=8, action_normalization="hwm_affine")
        record = {"current_vision": torch.zeros(256, 1152), "instruction": torch.zeros(8, 512),
                  "instruction_mask": torch.ones(8, dtype=torch.bool), "action": torch.full((2, 14), 3.),
                  "action_normalization": PROFILE}
        prepared = prepare_record(record, cfg)
        torch.testing.assert_close(prepared["A"][..., :14], record["action"])
        self.assertEqual(float(prepared["A"][..., 14:].abs().sum()), 0.)
        with self.assertRaisesRegex(ValueError, "mode"):
            prepare_record(record, replace(cfg, action_normalization="bounded"))
        record["action"].zero_()
        with self.assertRaisesRegex(ValueError, "mode"):
            prepare_record(record, replace(cfg, action_normalization="bounded"))
        del record["action_normalization"]
        with self.assertRaises(ValueError):
            prepare_record(record, cfg)

    def test_model_checkpoint_and_codec_modes_do_not_silently_migrate(self):
        cfg = MMRiTConfig(action_dim=32, action_mode="padded", action_normalization="hwm_affine")
        check_action_checkpoint(cfg, cfg.to_dict())
        with self.assertRaisesRegex(ValueError, "normalization"):
            check_action_checkpoint(cfg, replace(cfg, action_normalization="bounded").to_dict())
        check_action_checkpoint(MMRiTConfig(action_dim=14), {"action_dim": 14})
        for settings in ({"action_dim": 0}, {"action_dim": 14, "action_representation": "x_tokenizer"},
                         {"action_dim": 14, "action_mode": "heterogeneous"}):
            with self.assertRaises(ValueError):
                TrainConfig(run_name="bad", action_normalization="hwm_affine", **settings)

    def test_full_and_debug_share_profile_without_opening_dataset(self):
        for name in ("debug", "h20_32gpu"):
            cfg = TrainConfig.from_yaml(f"configs/vla/mixed_vqa_abc130k_{name}.yaml")
            self.assertEqual(cfg.action_normalization, "hwm_affine")
            contracts = validate_training_sources(cfg.trajectory_config, cfg.action_normalization)
            self.assertEqual(list(contracts.values()), [HWM_ABC130K_MIN_MAX])

    def test_episode_normalizer_uses_same_contract(self):
        from tests.helpers.trajectories import toy_episode

        episode = toy_episode(width=14)
        episode.action_fields = tuple(HWM_ABC130K_MIN_MAX["fields"])
        episode.action_semantics = HWM_ABC130K_MIN_MAX["semantics"]
        expected = normalize_action(torch.from_numpy(episode.action_targets), torch.from_numpy(episode.action_valid), PROFILE)
        np.testing.assert_array_equal(normalize_episode_actions(episode, PROFILE), expected.numpy())


if __name__ == "__main__":
    unittest.main()
