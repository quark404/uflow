"""Small CPU regression tests, without pretrained weights or model downloads. Last modified: 2026-11-23."""
import copy
import unittest
from types import SimpleNamespace
from unittest import mock
import torch
from juice.training.config import TrainConfig
from juice.training.objectives.vla import TASKS, summarize_vla_metrics, validate_tasks, vla_flow_loss
from juice.model.vla_sampling import sample_vla
from tests.helpers.vla import batch, config, model


class VLATest(unittest.TestCase):
    def test_trajectory_checkpointing_preserves_gradients_and_weights(self):
        baseline = model()
        baseline.blocks.append(copy.deepcopy(baseline.blocks[0]))
        checkpointed = copy.deepcopy(baseline)
        checkpointed.trajectory_checkpoint_every = 2
        encoded = batch()
        for task in ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language"):
            results = []
            for network in (baseline, checkpointed):
                network.zero_grad(set_to_none=True)
                torch.manual_seed(79)
                loss, metrics = vla_flow_loss(network, encoded, config(task))
                loss.backward()
                results.append((loss.detach(), metrics, {name: parameter.grad for name, parameter in
                                                        network.named_parameters()}, torch.get_rng_state()))
            with self.subTest(task=task):
                torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
        self.assertEqual(list(baseline.state_dict()), list(checkpointed.state_dict()))
        checkpointed.eval()
        with mock.patch("juice.model.backbone.checkpoint", side_effect=AssertionError("eval recomputed")):
            vla_flow_loss(checkpointed, encoded, config("world_model"))
        checkpointed.train()
        with mock.patch("juice.model.backbone.checkpoint", side_effect=AssertionError("no-grad recomputed")):
            with torch.no_grad():
                vla_flow_loss(checkpointed, encoded, config("world_model"))
        with mock.patch("juice.model.backbone.checkpoint", side_effect=AssertionError("image/text recomputed")):
            checkpointed(encoded["V"], torch.zeros(2), encoded["L"], torch.zeros(2), image_text=True)

    def test_trajectory_checkpointing_configuration_reaches_model(self):
        from juice.training.engine import build_model

        cfg = TrainConfig(run_name="checkpointing", hidden_size=16, depth=2,
                          num_heads=2, head_dim=8, action_dim=3, trajectory_checkpoint_every=2)
        self.assertEqual(build_model(cfg).trajectory_checkpoint_every, 2)
        self.assertEqual(TrainConfig(run_name="default").trajectory_checkpoint_every, 0)
        for value in (-1, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "trajectory_checkpoint_every"):
                TrainConfig(run_name="invalid", trajectory_checkpoint_every=value)

    def test_explicit_tasks_preserve_loss_metrics_gradients_and_rng(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            network = model().to(device)
            cpu_encoded = batch()
            encoded = {name: {key: value.to(device) for key, value in values.items()}
                       if isinstance(values, dict) else values.to(device) for name, values in cpu_encoded.items()}
            for task in TASKS:
                with self.subTest(device=device, task=task):
                    cfg = config(task)
                    metadata = copy.deepcopy(cpu_encoded)
                    metadata["task_ids"] = torch.full((2,), list(TASKS).index(task), dtype=torch.long)
                    encoded["task_ids"] = metadata["task_ids"].to(device)
                    snapshots = []
                    for repeat in range(2):
                        network.zero_grad(set_to_none=True)
                        torch.manual_seed(57)
                        loss, metrics = vla_flow_loss(network, encoded, cfg)
                        loss.backward()
                        random_state = [torch.get_rng_state()]
                        if device == "cuda":
                            random_state.append(torch.cuda.get_rng_state())
                        snapshots.append((loss.detach(), metrics, random_state,
                                          [parameter.grad.clone() for parameter in network.parameters()]))
                    torch.testing.assert_close(snapshots[0], snapshots[1], rtol=0, atol=0)

    def test_explicit_tasks_reject_ineligible_or_malformed_tasks(self):
        encoded = batch()
        cfg = config("action_policy")
        for invalid in ("missing_action", "unconfigured_task", "task_dtype", "batch_size"):
            metadata = copy.deepcopy(encoded)
            metadata["task_ids"] = torch.full((2,), list(TASKS).index("action_policy"), dtype=torch.long)
            if invalid == "missing_action":
                metadata["present"]["A"].zero_()
            elif invalid == "unconfigured_task":
                metadata["task_ids"].fill_(list(TASKS).index("vqa_answer"))
            elif invalid == "task_dtype":
                metadata["task_ids"] = metadata["task_ids"].float()
            else:
                metadata["A"] = metadata["A"][:1]
            network = mock.Mock()
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                vla_flow_loss(network, metadata, cfg)
            network.assert_not_called()

    def test_every_task_backward_both_adapters(self):
        for mode in ("continuous", "mlp"):
            m = model(mode)
            for task in TASKS:
                with self.subTest(mode=mode, task=task):
                    m.zero_grad(set_to_none=True)
                    loss, metrics = vla_flow_loss(m, batch(), config(task))
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
                    for key in "VLA":
                        self.assertEqual(metrics[f"active_{key}"] > 0, key in TASKS[task][1])

    def test_action_policy_cannot_see_future_or_plan(self):
        m, enc = model(), batch()
        torch.manual_seed(42)
        first = vla_flow_loss(m, enc, config("action_policy"))[0]
        enc["V"] += 1000
        enc["L"] -= 1000
        enc["goal_vision"] += 1000
        torch.manual_seed(42)
        second = vla_flow_loss(m, enc, config("action_policy"))[0]
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_legacy_no_action_keys_and_shapes(self):
        m, enc = model(enabled=False), batch()
        self.assertFalse(any("act_" in k or k.startswith("action.") for k in m.state_dict()))
        outputs = m(enc["V"], torch.rand(2), enc["L"], torch.rand(2))
        self.assertEqual(len(outputs), 2)

    def test_missing_targets_fail(self):
        enc = batch()
        enc["present"]["A"].fill_(False)
        with self.assertRaisesRegex(ValueError, "eligible"):
            vla_flow_loss(model(), enc, config("action_policy"))

    def test_sampler_hides_ground_truth_action(self):
        m, enc = model(), batch()
        first = sample_vla(m, enc, steps=3, generator=torch.Generator().manual_seed(2))
        enc["A"] += 1000
        second = sample_vla(m, enc, steps=3, generator=torch.Generator().manual_seed(2))
        torch.testing.assert_close(first["A"], second["A"], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(first["A"]).all())

    def test_twenty_euler_steps_match_in_both_action_parameterizations(self):
        network, encoded = model(), batch()
        encoded["A"] = encoded["A"].double()

        for target, value in (("x", 30.), ("v", 20.)):
            def prediction(vision, vision_time, language, language_time, **kwargs):
                return vision, language, torch.full_like(kwargs["action"], value)

            with self.subTest(target=target), mock.patch.object(network, "forward", side_effect=prediction), \
                    mock.patch("juice.model.vla_sampling.torch.randn",
                               side_effect=lambda shape, **kwargs: torch.full(shape, 10., dtype=kwargs["dtype"])):
                result = sample_vla(network, encoded, steps=20, action_prediction_target=target)
                self.assertTrue(torch.equal(result["A"], torch.full_like(result["A"], 30.)), result["A"])

    def test_understanding_predicts_instruction_not_plan(self):
        m, enc = model(), batch()
        enc["present"]["L"].fill_(False)
        torch.manual_seed(5)
        loss, metrics = vla_flow_loss(m, enc, config("task_understanding"))
        enc["L"] += 1000
        torch.manual_seed(5)
        same, _ = vla_flow_loss(m, enc, config("task_understanding"))
        torch.testing.assert_close(loss, same, rtol=0, atol=0)
        self.assertEqual(int(metrics["active_L"]), int(enc["instruction_mask"].sum()))

    def test_goal_prediction_uses_goal_not_next_frame(self):
        m, enc = model(), batch()
        enc["present"]["V"].fill_(False)
        torch.manual_seed(6)
        first, _ = vla_flow_loss(m, enc, config("goal_prediction"))
        enc["V"] += 1000
        torch.manual_seed(6)
        second, _ = vla_flow_loss(m, enc, config("goal_prediction"))
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_task_validation(self):
        for tasks in ({"bad": 1}, {"action_policy": -1}, {"action_policy": float("nan")}):
            with self.assertRaises(ValueError):
                validate_tasks(tasks)

    def test_modality_times_use_config_and_never_expose_target_length(self):
        network, encoded, cfg = model(), batch(), config("joint_lva")
        encoded["valid"]["L"][0, 2:] = False
        captured = {}
        def capture(module, arguments, keywords):
            captured.update(image_time=arguments[1], text_time=arguments[3], **keywords)
        handle = network.register_forward_pre_hook(capture, with_kwargs=True)
        self.addCleanup(handle.remove)
        with mock.patch("juice.training.objectives.vla.sample_time", side_effect=[torch.full((2,), value) for value in (.2, .4, .6)]) as sampler:
            vla_flow_loss(network, encoded, cfg)
        self.assertEqual([call.args[1:4] for call in sampler.call_args_list],
                         [(0., 1., 8.485), (-1.5, .8, 1.), (0., 1., 1.)])
        for key, expected in (("image_time", .2), ("text_time", .4), ("t_action", .6)):
            torch.testing.assert_close(captured[key], torch.full_like(captured[key], expected))
        self.assertTrue(captured["txt_key_mask"].all())
        vla_flow_loss(network, encoded, config("world_model"))
        self.assertTrue((captured["t_action"] == 1).all())
        torch.testing.assert_close(captured["action"], encoded["A"])
        self.assertFalse(captured["txt_key_mask"].any())

    def test_each_schedule_parameter_changes_its_own_stream(self):
        encoded = batch()
        captured = {}
        def predict(vision, vision_time, language, language_time, **keywords):
            captured.update(V=vision_time.clone(), L=language_time.clone(), A=keywords["t_action"].clone())
            return vision, language, keywords["action"]
        cfg = config("joint_lva")
        torch.manual_seed(83)
        vla_flow_loss(predict, encoded, cfg)
        original = dict(captured)
        for modality, parameter in (("V", "t_shift"), ("L", "text_t_mu"), ("A", "action_t_shift")):
            changed = SimpleNamespace(**vars(cfg))
            setattr(changed, parameter, getattr(changed, parameter) + 2.)
            torch.manual_seed(83)
            vla_flow_loss(predict, encoded, changed)
            for other in "VLA":
                if other == modality:
                    self.assertFalse(torch.equal(original[other], captured[other]))
                else:
                    torch.testing.assert_close(original[other], captured[other], atol=0, rtol=0)

    def test_weighted_loss_and_padding_diagnostics_match_manual_formula(self):
        encoded, cfg = batch(), config("joint_lva")
        cfg.action_mode = "padded"
        encoded["A"] = torch.zeros(2, 5, 32)
        encoded["action_native_dims"] = torch.full((2,), 14, dtype=torch.long)
        for modality in "VL":
            encoded[modality].zero_()
        predictions = [torch.full_like(encoded[modality], offset) for modality, offset in zip("VLA", (1., 2., 3.))]
        predictions[2][..., 14:] = 4.
        for prediction in predictions:
            prediction.requires_grad_()
        with mock.patch("juice.training.objectives.vla.sample_time", return_value=torch.full((2,), .5)):
            loss, metrics = vla_flow_loss(lambda *args, **kwargs: predictions, encoded, cfg)
        summary = summarize_vla_metrics({name: float(value) for name, value in metrics.items()}, cfg)
        expected_action = (14 * 36. + 18 * 64.) / 32
        self.assertAlmostEqual(loss.item(), 4. + .25 * 16. + expected_action)
        self.assertAlmostEqual(summary["loss_A_native"], 36.)
        self.assertAlmostEqual(summary["loss_A_padding"], 64.)
        self.assertAlmostEqual(summary["loss_task_joint_lva"], float(loss))
        self.assertAlmostEqual(sum(summary[f"weighted_loss_{modality}"] for modality in "VLA"), float(loss))
        self.assertFalse(any(name.startswith("diag_") for name in summary))
        loss.backward()
        self.assertGreater(predictions[2].grad[..., :14].abs().sum(), 0)
        self.assertGreater(predictions[2].grad[..., 14:].abs().sum(), 0)
        for value in metrics.values():
            self.assertFalse(value.requires_grad)

    def test_inactive_modalities_and_padding_cannot_change_vqa_loss(self):
        encoded, cfg = batch(), config("vqa_answer")
        encoded["valid"]["L"][0, 2:] = False
        encoded["valid"]["L"][1, 3:] = False
        predictions = [torch.zeros_like(encoded[modality], requires_grad=True) for modality in "VLA"]
        with mock.patch("juice.training.objectives.vla.sample_time", return_value=torch.full((2,), .5)):
            loss, metrics = vla_flow_loss(lambda *args, **kwargs: predictions, encoded, cfg)
        loss.backward()
        self.assertEqual(float(metrics["loss_V"]), 0.)
        self.assertEqual(float(metrics["loss_A"]), 0.)
        self.assertEqual(predictions[0].grad.abs().sum(), 0)
        self.assertEqual(predictions[2].grad.abs().sum(), 0)
        self.assertEqual(predictions[1].grad[~encoded["valid"]["L"]].abs().sum(), 0)

    def test_diagnostic_reduction_uses_counts_not_mean_of_means(self):
        cfg = config("joint_lva")
        values = {"diag_sum_loss_target_L": (8. + 80.) / 2,
                  "diag_count_loss_target_L": (2. + 8.) / 2,
                  "diag_sum_time_A": 0., "diag_count_time_A": 0.}
        summary = summarize_vla_metrics(values, cfg)
        self.assertAlmostEqual(summary["loss_target_L"], 8.8)
        self.assertEqual(summary["time_A"], 0.)

    def test_invalid_time_noise_and_loss_parameters_fail_early(self):
        for parameter in ("t_lognorm_mu", "text_t_mu", "action_t_mu", "t_lognorm_sigma", "text_t_sigma",
                          "action_t_sigma", "t_shift", "text_t_shift", "action_t_shift", "noise_scale",
                          "text_noise_scale", "action_noise_scale", "lambda_img", "lambda_txt", "lambda_action"):
            for value in (float("nan"), float("inf"), True):
                with self.subTest(parameter=parameter, value=value), self.assertRaises(ValueError):
                    TrainConfig(run_name="invalid", **{parameter: value})
        for parameter in ("t_shift", "text_t_shift", "action_t_shift", "noise_scale", "text_noise_scale", "action_noise_scale"):
            with self.subTest(parameter=parameter), self.assertRaises(ValueError):
                TrainConfig(run_name="invalid", **{parameter: 0.})
        for parameter in ("t_lognorm_sigma", "text_t_sigma", "action_t_sigma", "lambda_img", "lambda_txt", "lambda_action"):
            with self.subTest(parameter=parameter), self.assertRaises(ValueError):
                TrainConfig(run_name="invalid", **{parameter: -1.})
        TrainConfig(run_name="deterministic", action_t_sigma=0., lambda_action=0.)


if __name__ == "__main__":
    unittest.main()
