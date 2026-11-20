"""Time-frequency action flow and masking contracts.

Last modified: 2026-11-20
"""
import unittest
from unittest.mock import patch

import torch

from juice.model.action_frequency import action_from_frequency, action_to_frequency
from juice.model.action_schema import check_action_checkpoint
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.vla_sampling import sample_vla
from juice.training.config import TrainConfig
from juice.training.engine import build_model
from juice.training.objectives.vla import TASKS, vla_flow_loss, vla_target_counts
from tests.helpers.vla import batch, config, model
from tests.model.test_heterogeneous_action import cfg as heterogeneous_config, enc as heterogeneous_batch, tiny


class ActionFrequencyTest(unittest.TestCase):
    def test_roundtrip_masks_single_and_dual_arm_padding(self):
        torch.manual_seed(1)
        actions = torch.randn(2, 5, 6)
        mask = torch.ones_like(actions, dtype=torch.bool)
        mask[0, :, 3:] = False
        mask[1, 4, :] = False
        scales = [1., .8, .6, .4, .2]
        frequency = action_to_frequency(actions, mask, scales)
        self.assertTrue(torch.equal(frequency[0, :, 3:], torch.zeros_like(frequency[0, :, 3:])))
        reconstructed = action_from_frequency(frequency, mask, scales)
        torch.testing.assert_close(reconstructed, torch.where(mask, actions, 0), atol=1e-6, rtol=1e-6)

    def test_all_tasks_train_and_sample_in_matching_coordinates(self):
        encoded = batch()
        network = model()
        network.cfg.action_frequency_scales = [1., .8, .6, .4, .2]
        for task in ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language"):
            cfg = config(task)
            cfg.action_frequency_scales = network.cfg.action_frequency_scales
            with self.subTest(task=task):
                loss, _ = vla_flow_loss(network, encoded, cfg)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                network.zero_grad()
                output = sample_vla(network, encoded, task=task, steps=2)
                self.assertTrue(torch.isfinite(output["A"]).all())

    def test_sampler_keeps_padding_zero(self):
        encoded = batch()
        encoded["action_native_dims"] = torch.tensor([2, 3])
        network = model()
        network.cfg.action_mode = "padded"
        network.cfg.action_frequency_scales = [1., .8, .6, .4, .2]
        with patch.object(network, "forward", wraps=network.forward) as forward:
            output = sample_vla(network, encoded, steps=2)
        self.assertTrue(torch.equal(output["A"][0, :, 2], torch.zeros(5)))
        for call in forward.call_args_list:
            self.assertTrue(torch.equal(call.kwargs["action"][0, :, 2], torch.zeros(5)))
        self.assertEqual([item.shape for item in output["A_native"]], [torch.Size([5, 2]), torch.Size([5, 3])])

    def test_padded_training_masks_noise_and_counts_all_frequencies(self):
        encoded = batch()
        encoded["action_native_dims"] = torch.tensor([2, 3])
        encoded["valid"]["A"][0, -1] = False
        encoded["task_ids"] = torch.full((2,), list(TASKS).index("action_policy"), dtype=torch.long)
        cfg = config("action_policy")
        cfg.action_mode = "padded"
        cfg.action_frequency_scales = [1., .8, .6, .4, .2]
        network = model()
        network.cfg.action_mode = "padded"
        network.cfg.action_frequency_scales = cfg.action_frequency_scales
        self.assertEqual(vla_target_counts(encoded, cfg)[2].item(), 10)
        with patch.object(network, "forward", wraps=network.forward) as forward:
            loss, _ = vla_flow_loss(network, encoded, cfg)
            loss.backward()
        self.assertTrue(torch.equal(forward.call_args.kwargs["action"][0, :, 2], torch.zeros(5)))
        self.assertTrue(torch.isfinite(loss))

    def test_config_persists_scales_in_model(self):
        cfg = TrainConfig(run_name="frequency", hidden_size=16, depth=1, num_heads=2, head_dim=8,
                          action_dim=3, action_horizon=5, action_frequency_scales=[1., .8, .6, .4, .2])
        network = build_model(cfg)
        self.assertEqual(network.cfg.to_dict()["action_frequency_scales"], cfg.action_frequency_scales)
        with self.assertRaisesRegex(ValueError, "action_frequency_scales"):
            check_action_checkpoint(network.cfg, {**network.cfg.to_dict(), "action_frequency_scales": []})

    def test_eef8_diagnostics_remain_in_physical_action_coordinates(self):
        encoded = batch()
        encoded["A"] = torch.randn(2, 5, 16)
        encoded["action_native_dims"] = torch.tensor([16, 16])
        encoded["state"] = torch.randn(2, 16)
        encoded["state_mask"] = torch.ones(2, 16, dtype=torch.bool)
        cfg = config("action_policy")
        cfg.action_mode = "padded"
        cfg.action_frequency_scales = [1., .8, .6, .4, .2]
        cfg.eef8_diagnostics = "action_state"
        network = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
            hidden_size=16, depth=1, text_preamble_depth=1, num_heads=2, head_dim=8, time_tokens=1,
            action_dim=16, state_dim=16, action_mode="padded", num_objectives=len(TASKS),
            action_frequency_scales=cfg.action_frequency_scales))
        loss, metrics = vla_flow_loss(network, encoded, cfg, record_eef8_diagnostics=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["diag_count_eef8_xyz_prediction_mae"], 0)
        self.assertGreater(metrics["diag_count_eef8_quat_prediction_mae"], 0)
        self.assertGreater(metrics["diag_count_eef8_gripper_prediction_mae"], 0)

    def test_heterogeneous_partial_field_mask_roundtrips_clean_condition(self):
        encoded = heterogeneous_batch()
        encoded["action_dim_mask"][0, -1, 0] = False
        cfg = heterogeneous_config()
        cfg.action_frequency_scales = [1., .8, .6]
        network = tiny()
        network.cfg.action_frequency_scales = cfg.action_frequency_scales
        loss, _ = vla_flow_loss(network, encoded, cfg)
        loss.backward()
        output = sample_vla(network, encoded, task="world_model", steps=2)
        expected = torch.where(encoded["action_dim_mask"], encoded["A"], 0)
        torch.testing.assert_close(output["A"], expected, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
