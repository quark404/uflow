"""Opt-in EEF8 action slots across training and inference. Last modified: 2026-11-24."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from juice.dataloader.trajectory.common.conversion import source_contract, tcp_fields
from juice.dataloader.trajectory.common.representation import training_representation_source
from juice.dataloader.trajectory.loader import encode_trajectory_batch, validate_training_sources
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.inference import CheckpointPolicy
from juice.training.checkpoint import check_loss_reduction
from juice.training.config import TrainConfig
from juice.training.objectives.vla import TASKS, vla_flow_loss, vla_target_counts
from tests.helpers.trajectories import FakeImageEncoder, FakeTextEncoder
from tests.helpers.vla import batch, config


def affine(width, *, state=False):
    return {
        "mode": "hwm_affine", "fields": list(tcp_fields(width // 8, "eef8")),
        "scale": [float(width + int(state))] * width,
        "shift": [float(-width if state else width)] * width,
        "semantics": ("actual_observed_state_at_t_not_master_or_command" if state
                      else "hwm_joint_target:eef8:absolute_observed_joint_target"),
        "provenance": {"method": "test_only"},
    }


def trajectory_item(width):
    action, state = affine(width), affine(width, state=True)
    return {
        "task": "action_policy", "source": f"arm_width_{width}",
        "action_fields": action["fields"], "normalization": action, "state_normalization": state,
        "condition": {"vision": torch.zeros(1, 3, 8, 8, dtype=torch.uint8), "instruction": "pick cup",
                      "state": torch.full((width,), float(-width)), "state_mask": torch.arange(width) != 1},
        "target": {"action": torch.full((2, width), width * 1.5),
                   "action_mask": (torch.arange(2)[:, None] == 0).expand(2, width)},
    }


class EEF8SlotMaskTests(unittest.TestCase):
    def train_config(self):
        return TrainConfig(run_name="slots", action_mode="padded", action_normalization="hwm_affine",
                           action_padding_mask_mode="eef8_slot_mask", action_dim=16, state_dim=16,
                           action_horizon=2, image_size=8, text_canvas=8)

    def test_native_norm_then_slot_padding_in_mixed_batch(self):
        cfg = self.train_config()
        items = [trajectory_item(8), trajectory_item(16)]
        for item, width in zip(items, (8, 16)):
            item["condition"]["state"] += item["state_normalization"]["scale"][0] * .25
        encode = lambda recipe: encode_trajectory_batch(items, recipe, "cpu", FakeImageEncoder(), FakeTextEncoder())
        encoded = encode(cfg)
        expected = torch.zeros(2, 2, 16, dtype=torch.bool)
        expected[0, 0, :8] = expected[1, 0] = True
        torch.testing.assert_close(encoded["action_dim_mask"], expected)
        torch.testing.assert_close(encoded["A"], expected.float() * .5)
        state_mask = expected[:, 0].clone()
        state_mask[:, 1] = False
        torch.testing.assert_close(encoded["state_mask"], state_mask)
        torch.testing.assert_close(encoded["state"], state_mask.float() * .25)
        legacy = encode(replace(cfg, action_padding_mask_mode="none"))
        self.assertNotIn("action_dim_mask", legacy)
        for key in ("A", "state", "state_mask", "action_native_dims"):
            torch.testing.assert_close(encoded[key], legacy[key], rtol=0, atol=0)

        model = MMRiT(MMRiTConfig(hidden_size=16, depth=1, text_preamble_depth=0, num_heads=2,
                                  head_dim=8, time_tokens=1, action_dim=16, state_dim=16,
                                  action_mode="padded", action_normalization="hwm_affine"))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            loss, _ = vla_flow_loss(model, encoded, cfg)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertTrue(model.state_projection.weight.grad.isfinite().all())

    def test_preflight_accepts_both_widths_with_independent_statistics(self):
        sources = []
        for name in ("rh20t_flexiv_v2", "challenge"):
            contract = source_contract(name)
            native = {"name": name, "adapter": "hwm_lmdb",
                      "options": {"family": contract["family"], "setting_type": contract["setting"]},
                      "normalization": affine(len(contract["joint_min_max"]))}
            native["normalization"]["semantics"] = "absolute_observed_joint_target"
            sources.append(training_representation_source(native, "eef8", "eef8", calibration_provenance="test"))
        with patch("juice.dataloader.trajectory.loader.load_training_sources", return_value=sources):
            result = validate_training_sources("unused", "hwm_affine", action_padding_mask_mode="eef8_slot_mask",
                                               state_dim=16)
        for source, width in zip(sources, (8, 16)):
            resolved = result[source["name"]]
            self.assertEqual(len(resolved["scale"]), width)
            self.assertEqual(resolved["scale"], source["normalization"]["scale"])
            self.assertEqual(resolved["state_normalization"], source["state_normalization"])

    def test_config_source_and_resume_reject_incompatible_modes(self):
        cfg = self.train_config()
        for changes in ({"action_dim": 14}, {"state_dim": 8}, {"action_mode": "fixed"},
                        {"action_padding_mask_mode": "unknown"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "padding_mask|eef8_slot_mask"):
                replace(cfg, **changes)
        with self.assertRaisesRegex(ValueError, "action_padding_mask_mode"):
            check_loss_reduction(cfg, {"config": {}})
        joint = {**affine(8), "fields": [f"joint_{i}" for i in range(8)],
                 "semantics": "absolute_observed_joint_target"}
        with patch("juice.dataloader.trajectory.loader.load_training_sources",
                   return_value=[{"name": "joint8", "normalization": joint}]):
            self.assertIn("joint8", validate_training_sources("unused"))
            with self.assertRaisesRegex(ValueError, "joint8.*EEF8"):
                validate_training_sources("unused", action_padding_mask_mode="eef8_slot_mask", state_dim=16)

    def test_masked_loss_and_gradients_match_native_x_and_v(self):
        for target in ("x", "v"):
            with self.subTest(target=target):
                enc = batch()
                actions = torch.arange(80, dtype=torch.float32).reshape(2, 5, 8) / 80
                enc["valid"]["A"][:, -1] = False
                enc["task_ids"] = torch.full((2,), list(TASKS).index("action_policy"), dtype=torch.long)
                native = torch.nn.Parameter(actions * .3)
                padded = torch.nn.Parameter(torch.cat((native.detach(), torch.full_like(actions, 3.)), -1))
                dim_mask = enc["valid"]["A"][..., None] & (torch.arange(16) < 8)
                slot_enc = dict(enc, A=torch.cat((actions, torch.ones_like(actions)), -1),
                                action_dim_mask=dim_mask, action_native_dims=torch.full((2,), 8))
                cfg = config("action_policy")
                cfg.action_prediction_target = target
                cfg.action_mode = "fixed"
                slot_cfg = SimpleNamespace(**(vars(cfg) | {"action_mode": "padded",
                                                           "action_padding_mask_mode": "eef8_slot_mask"}))
                enc["A"] = actions

                def predict_native(vision, vision_time, text, text_time, **kwargs):
                    return vision, text, native

                def predict_padded(vision, vision_time, text, text_time, **kwargs):
                    self.assertFalse(kwargs["action"][~dim_mask].any())
                    torch.testing.assert_close(kwargs["action_key_mask"], enc["valid"]["A"])
                    return vision, text, padded

                with patch("juice.training.objectives.vla.sample_trajectory_time", return_value=torch.full((2,), .5)), \
                        patch("juice.training.objectives.vla.torch.randn_like", side_effect=torch.ones_like):
                    expected, _ = vla_flow_loss(predict_native, enc, cfg)
                    for normalization in (None, torch.tensor([0., 0., 1 / 8])):
                        actual, metrics = vla_flow_loss(predict_padded, slot_enc, slot_cfg,
                                                        loss_normalization=normalization)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
                        self.assertEqual(metrics["diag_count_loss_A_padding"], 0)
                    counts = vla_target_counts(slot_enc, slot_cfg)
                    self.assertEqual(counts[2], 8)
                expected.backward()
                actual.backward()
                torch.testing.assert_close(padded.grad[..., :8], native.grad, rtol=0, atol=1e-6)
                self.assertFalse(padded.grad[~dim_mask].any())

    def test_inference_state_padding_sampler_and_native_inverse(self):
        cfg = self.train_config()
        model = MMRiT(MMRiTConfig(
            image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
            hidden_size=16, depth=1, text_preamble_depth=1, num_heads=2, head_dim=8,
            time_tokens=1, action_dim=16, state_dim=16, action_mode="padded", action_normalization="hwm_affine"))
        normalizations = {str(width): {**affine(width), "representations": {"action": "eef8", "state": "eef8"},
                                      "state_normalization": affine(width, state=True)} for width in (8, 16)}
        policy = CheckpointPolicy(model, cfg, normalizations, None, None, steps=3)
        with self.assertRaisesRegex(ValueError, "joint.*EEF8"):
            CheckpointPolicy(model, cfg, {"joint": affine(8)}, None, None)

        for width in (8, 16):
            with self.subTest(width=width):
                raw_state = np.full(width, -width + (width + 1) * .25, dtype=np.float32)
                raw_state[1] = np.nan
                example = {"state": raw_state, "state_mask": np.arange(width) != 1,
                           "lang": "pick cup", "image": [np.zeros((8, 8, 3), dtype=np.uint8)]}
                padded_example = {**example, "state": np.pad(raw_state, (0, 16 - width), constant_values=np.nan),
                                  "state_mask": np.pad(example["state_mask"], (0, 16 - width), constant_values=True)}
                encoded = batch()
                encoded["A"] = torch.zeros(2, 2, 16)
                encoded["valid"]["A"] = torch.ones(2, 2, dtype=torch.bool)
                encoded["action_native_dims"] = torch.full((2,), width)
                calls = []

                def forward(vision, vision_time, text, text_time, **kwargs):
                    calls.append(kwargs)
                    return vision, text, torch.full_like(kwargs["action"], .5)

                with patch.object(policy, "_encode", return_value=encoded), patch.object(model, "forward", side_effect=forward):
                    result = policy.predict_action([example, padded_example], unnorm_key=str(width))["actions"]
                self.assertEqual(result.shape, (2, 2, width))
                np.testing.assert_allclose(result, width * 1.5, atol=1e-6, rtol=0)
                self.assertEqual(len(calls), 3)
                for kwargs in calls:
                    self.assertFalse(kwargs["action"][..., width:].any())
                    expected_mask = ((torch.arange(16) < width) & (torch.arange(16) != 1)).expand(2, -1)
                    torch.testing.assert_close(kwargs["state_condition_mask"], expected_mask)
                    torch.testing.assert_close(kwargs["state_condition"], expected_mask.float() * .25)
