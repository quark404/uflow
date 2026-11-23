"""Flow ablation contracts. Last modified: 2026-11-23."""

import unittest
from unittest import mock

import torch

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.training.config import TrainConfig
from juice.training.objectives.loss import flow_denominator, sample_time
from juice.training.objectives.vla import TASKS, sample_trajectory_time, vla_flow_loss
from tests.helpers.vla import batch, config


class FlowAblationTests(unittest.TestCase):
    def test_weight_cap_and_legacy_denominator(self):
        time = torch.tensor([0.0, 0.5, 0.9, 0.999])
        torch.testing.assert_close(flow_denominator(time, None), (1 - time).clamp_min(.05))
        weight = flow_denominator(time, 5.).square().reciprocal()
        torch.testing.assert_close(weight, torch.tensor([1., 4., 5., 5.]))

    def test_action_beta_does_not_change_visual_or_language_time(self):
        cfg = TrainConfig(run_name="beta", action_time_distribution="beta_noise")
        torch.manual_seed(12)
        action_time = sample_trajectory_time("A", 50000, cfg, "cpu")
        self.assertAlmostEqual(action_time.mean().item(), .4, delta=.01)
        for modality, parameters in (("V", (cfg.t_lognorm_mu, cfg.t_lognorm_sigma, cfg.t_shift)),
                                     ("L", (cfg.text_t_mu, cfg.text_t_sigma, cfg.text_t_shift))):
            torch.manual_seed(12)
            actual = sample_trajectory_time(modality, 100, cfg, "cpu")
            torch.manual_seed(12)
            torch.testing.assert_close(actual, sample_time(100, *parameters, "cpu"), rtol=0, atol=0)
        self.assertGreaterEqual(action_time.min().item(), .00099)
        self.assertLessEqual(action_time.max().item(), 1.)
        self.assertEqual(TrainConfig(run_name="base").action_time_distribution, "logit_normal")

    def test_default_time_matches_existing_sampler(self):
        cfg = config("action_policy")
        for modality, parameters in (("V", (cfg.t_lognorm_mu, cfg.t_lognorm_sigma, cfg.t_shift)),
                                     ("L", (cfg.text_t_mu, cfg.text_t_sigma, cfg.text_t_shift)),
                                     ("A", (cfg.action_t_mu, cfg.action_t_sigma, cfg.action_t_shift))):
            torch.manual_seed(25)
            actual = sample_trajectory_time(modality, 16, cfg, "cpu")
            torch.manual_seed(25)
            torch.testing.assert_close(actual, sample_time(16, *parameters, "cpu"), rtol=0, atol=0)

    def test_weight_cap_changes_all_trajectory_losses(self):
        encoded = batch()
        for modality in "VLA":
            encoded[modality].zero_()
        cfg = config("joint_lva")
        cfg.lambda_txt = 1.

        def prediction(vision, vision_time, language, language_time, **kwargs):
            return torch.ones_like(vision), torch.ones_like(language), torch.ones_like(kwargs["action"])

        with mock.patch("juice.training.objectives.vla.sample_trajectory_time",
                        side_effect=lambda modality, size, cfg, device: torch.full((size,), .99, device=device)):
            _, baseline = vla_flow_loss(prediction, encoded, cfg)
            cfg.flow_time_weight_max = 5.
            _, capped = vla_flow_loss(prediction, encoded, cfg)
        for modality in "VLA":
            self.assertAlmostEqual(baseline[f"loss_{modality}"].item(), 400., places=3)
            self.assertAlmostEqual(capped[f"loss_{modality}"].item(), 5., places=4)

    def test_state_dropout_masks_tokens_only_during_training(self):
        network = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
            text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
            num_heads=2, head_dim=8, time_tokens=1, action_dim=3, state_dim=3,
            num_objectives=len(TASKS)))
        encoded = batch()
        encoded["state"] = torch.randn(2, 3)
        encoded["state_mask"] = torch.ones(2, 3, dtype=torch.bool)
        cfg = config("action_policy")
        cfg.state_dropout_prob = 1.
        original_mask = encoded["state_mask"].clone()
        with mock.patch.object(network.blocks[0], "forward", wraps=network.blocks[0].forward) as block:
            network.train()
            vla_flow_loss(network, encoded, cfg)
            self.assertFalse(block.call_args.kwargs["joint_key_mask"][:, -1].any())
            network.eval()
            vla_flow_loss(network, encoded, cfg)
            self.assertTrue(block.call_args.kwargs["joint_key_mask"][:, -1].all())
        torch.testing.assert_close(encoded["state_mask"], original_mask)

    def test_dropout_draws_independently_per_sample(self):
        class Capture(torch.nn.Module):
            def forward(self, vision, vision_time, language, language_time, **kwargs):
                self.state_mask = kwargs["state_condition_mask"]
                return vision, language, kwargs["action"]

        encoded = batch()
        encoded = {name: {key: value.repeat_interleave(512, 0) for key, value in values.items()}
                   if isinstance(values, dict) else values.repeat_interleave(512, 0)
                   for name, values in encoded.items()}
        encoded["state"] = torch.randn(1024, 3)
        encoded["state_mask"] = torch.ones(1024, 3, dtype=torch.bool)
        cfg = config("action_policy")
        cfg.state_dropout_prob = .25
        torch.manual_seed(10)
        network = Capture()
        vla_flow_loss(network, encoded, cfg)
        keep = network.state_mask.any(-1)
        self.assertAlmostEqual((~keep).float().mean().item(), .25, delta=.04)
        self.assertTrue(torch.equal(network.state_mask, keep[:, None].expand_as(network.state_mask)))

    def test_five_tasks_backward_for_each_ablation(self):
        for ablation in ({"flow_time_weight_max": 5.},
                         {"action_time_distribution": "beta_noise"},
                         {"state_dropout_prob": .25}):
            for task in ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language"):
                with self.subTest(ablation=ablation, task=task):
                    network = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
                        text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
                        num_heads=2, head_dim=8, time_tokens=1, action_dim=3, state_dim=3,
                        num_objectives=len(TASKS)))
                    encoded = batch()
                    encoded["state"] = torch.randn(2, 3)
                    encoded["state_mask"] = torch.ones(2, 3, dtype=torch.bool)
                    cfg = config(task)
                    for key, value in ablation.items():
                        setattr(cfg, key, value)
                    loss, _ = vla_flow_loss(network, encoded, cfg)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                        for parameter in network.parameters()))

    def test_invalid_options_rejected_at_config_boundary(self):
        for overrides in ({"flow_time_weight_max": 0.}, {"flow_time_weight_max": float("nan")},
                          {"action_time_distribution": "bad"}, {"state_dropout_prob": 1.1}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                TrainConfig(run_name="invalid", **overrides)


if __name__ == "__main__":
    unittest.main()
