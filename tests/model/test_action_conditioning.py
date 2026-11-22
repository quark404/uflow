"""Action-conditioning ablations and their baseline contracts.

Last modified: 2026-11-20
"""
import copy
import unittest

import torch

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.training.checkpoint import load_backbone_weights
from juice.training.config import TrainConfig
from juice.training.engine import build_model
from tests.helpers.vla import batch, config
from juice.training.objectives.vla import TASKS, vla_flow_loss


FLAGS = ("state_film", "action_vision_gate", "action_temporal_conv", "action_objective_injection")


def network(**flags):
    return MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
        text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
        num_heads=2, head_dim=8, time_tokens=1, action_dim=3, state_dim=4, num_objectives=len(TASKS), **flags))


def inputs():
    encoded = batch()
    encoded.update(state=torch.randn(2, 4), state_mask=torch.tensor([[True, True, False, False],
                                                                   [True, True, True, True]]))
    return encoded


def capture(network, encoded):
    captured = {}
    handle = network.blocks[0].register_forward_pre_hook(
        lambda module, args, kwargs: captured.update(action=kwargs["act"].detach().clone()),
        with_kwargs=True)
    torch.manual_seed(3)
    vla_flow_loss(network, encoded, config("action_policy"))
    handle.remove()
    return captured["action"]


class ActionConditioningTest(unittest.TestCase):
    def test_task_embedding_is_opt_in_and_controls_all_time_tokens(self):
        torch.manual_seed(7)
        values = inputs()
        time = torch.full((2,), 0.4)

        def forward(model, objective):
            captured = {}
            handle = model.blocks[0].register_forward_pre_hook(
                lambda module, args, kwargs: captured.update(time=args[1][:, -3:].detach().clone()),
                with_kwargs=True)
            output = model(values["V"], time, values["L"], time, action=values["A"], t_action=time,
                           objective=torch.full((2,), objective, dtype=torch.long))
            handle.remove()
            return output, captured["time"]

        baseline = network()
        self.assertFalse(hasattr(baseline, "objective_embed"))
        first, first_time = forward(baseline, 0)
        second, second_time = forward(baseline, 1)
        for actual, expected in zip(first, second):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(first_time, second_time, rtol=0, atol=0)

        legacy = network(use_task_embedding=True)
        with torch.no_grad():
            legacy.objective_embed.weight[0].zero_()
            legacy.objective_embed.weight[1].fill_(2)
        _, legacy_first = forward(legacy, 0)
        _, legacy_second = forward(legacy, 1)
        torch.testing.assert_close(legacy_second - legacy_first, torch.full_like(legacy_first, 2))
        with self.assertRaisesRegex(ValueError, "use_task_embedding"):
            TrainConfig(run_name="bad", action_dim=3, use_task_embedding=False, action_objective_injection=True)

    def test_baseline_weights_load_and_zero_initialized_branches_match(self):
        baseline = network()
        baseline.init_weights()
        encoded = inputs()
        for flag in FLAGS[:3]:
            with self.subTest(flag=flag):
                variant = network(**{flag: True})
                variant.init_weights()
                variant.load_state_dict(baseline.state_dict(), strict=False)
                torch.manual_seed(9)
                expected = vla_flow_loss(baseline, encoded, config("action_policy"))[0]
                torch.manual_seed(9)
                actual = vla_flow_loss(variant, encoded, config("action_policy"))[0]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                load_backbone_weights(variant, baseline.state_dict())

    def test_zero_initialized_branches_preserve_baseline_initialization(self):
        torch.manual_seed(4242)
        baseline = network()
        baseline.init_weights()
        for flag in FLAGS[:3]:
            with self.subTest(flag=flag):
                torch.manual_seed(4242)
                variant = network(**{flag: True})
                variant.init_weights()
                for name, value in baseline.state_dict().items():
                    self.assertTrue(torch.equal(value, variant.state_dict()[name]), name)

    def test_film_masks_padding_and_absent_state(self):
        baseline = network()
        variant = network(state_film=True)
        variant.load_state_dict(baseline.state_dict(), strict=False)
        with torch.no_grad():
            variant.state_film.weight.fill_(0.1)
            variant.state_film.bias.fill_(0.1)
        encoded = inputs()
        changed = copy.deepcopy(encoded)
        changed["state"][0, 2:] = 9999
        torch.testing.assert_close(capture(variant, encoded), capture(variant, changed), rtol=0, atol=0)
        encoded["state_mask"].zero_()
        torch.testing.assert_close(capture(baseline, encoded), capture(variant, encoded), rtol=0, atol=0)
        encoded["state_mask"].fill_(True)
        self.assertFalse(torch.equal(capture(baseline, encoded), capture(variant, encoded)))

    def test_vision_gate_modulates_only_condition_prefix(self):
        model = network(action_vision_gate=True)
        with torch.no_grad():
            model.action_vision_gate.bias.fill_(0.5)
        encoded = inputs()
        captured = []
        handle = model.latent_in.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
        torch.manual_seed(8)
        vla_flow_loss(model, encoded, config("action_policy"))
        handle.remove()
        torch.testing.assert_close(captured[0][:, :4], encoded["current_vision"] * 1.5)
        self.assertTrue(torch.equal(captured[0][:, 4:], torch.zeros_like(captured[0][:, 4:])))

    def test_temporal_conv_only_mixes_nearby_horizon_positions(self):
        model = network(action_temporal_conv=True)
        with torch.no_grad():
            model.action_temporal_conv.weight.fill_(1)
            model.action_temporal_conv.bias.zero_()
        value = torch.zeros(1, 16, 5)
        value[:, :, 2] = 1
        output = model.action_temporal_conv(value)
        self.assertTrue(torch.equal(output[:, :, 0], torch.zeros_like(output[:, :, 0])))
        self.assertTrue(torch.equal(output[:, :, 4], torch.zeros_like(output[:, :, 4])))
        self.assertGreater(output[:, :, 1:4].abs().sum().item(), 0)

    def test_objective_is_injected_into_action_tokens(self):
        baseline = network(use_task_embedding=True)
        variant = network(use_task_embedding=True, action_objective_injection=True)
        variant.load_state_dict(baseline.state_dict())
        encoded = inputs()
        baseline_tokens, variant_tokens = capture(baseline, encoded), capture(variant, encoded)
        difference = variant_tokens[:, :-1] - baseline_tokens[:, :-1]
        expected = variant.objective_embed.weight[0].detach().expand_as(difference)
        torch.testing.assert_close(difference, expected)

    def test_train_config_is_saved_in_architecture(self):
        for flag in FLAGS:
            options = {"use_task_embedding": True} if flag == "action_objective_injection" else {}
            cfg = TrainConfig(run_name="test", hidden_size=16, depth=1, num_heads=2, head_dim=8,
                              action_dim=3, state_dim=4, **{flag: True}, **options)
            built = build_model(cfg)
            self.assertTrue(built.cfg.to_dict()[flag])
            restored = MMRiT(MMRiTConfig(**built.cfg.to_dict()))
            restored.load_state_dict(built.state_dict())

    def test_all_ablation_parameters_receive_finite_gradients(self):
        for flag in FLAGS:
            for task in ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language"):
                with self.subTest(flag=flag, task=task):
                    options = {"use_task_embedding": True} if flag == "action_objective_injection" else {}
                    model = network(**{flag: True}, **options)
                    loss, _ = vla_flow_loss(model, inputs(), config(task))
                    loss.backward()
                    self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                        for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
