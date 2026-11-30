"""Detached EEF8 metrics and output levels. Last modified: 2026-12-01."""

import copy
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.representations import TextBatch
from juice.dataloader.mixed import mixed_window_normalizations
from juice.training.config import TrainConfig
from juice.training.engine import micro_step_loss, update_ema
from juice.training.monitoring.eef8_diagnostics import (
    eef8_diagnostic_labels, eef8_diagnostics, validate_eef8_diagnostic_sources,
)
from juice.training.monitoring.tensorboard import write_training_scalars, write_validation_scalars
from juice.training.validation import HeldOutValidation, validation_metric_keys
from juice.training.objectives.vla import TASKS, summarize_vla_metrics, vla_flow_loss
from tests.helpers.vla import batch, config


def distributed_diagnostic_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(101)
        network = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
                         text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
                         num_heads=2, head_dim=8, time_tokens=1, action_dim=16,
                         action_mode="padded", state_dim=16, num_objectives=len(TASKS)))
        reference = copy.deepcopy(network)
        encoded = batch()
        encoded["A"] = torch.randn(2, 5, 16)
        encoded["action_native_dims"] = torch.full((2,), 16, dtype=torch.long)
        encoded["state"] = torch.randn(2, 16)
        encoded["state_mask"] = torch.ones(2, 16, dtype=torch.bool)
        if rank == 1:
            encoded["valid"]["A"].zero_()
        cfg = config("action_policy")
        cfg.action_mode, cfg.eef8_diagnostics, cfg.mixed_training = "padded", "action_state", True
        torch.manual_seed(55 + rank)
        baseline, _ = vla_flow_loss(reference, encoded, cfg)
        baseline.backward()
        torch.manual_seed(55 + rank)
        measured, metrics = vla_flow_loss(network, encoded, cfg, record_eef8_diagnostics=True)
        measured.backward()
        torch.testing.assert_close(baseline, measured, rtol=0, atol=0)
        for first, second in zip(reference.parameters(), network.parameters()):
            if first.grad is not None:
                torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)
        assert int(metrics["diag_count_eef8_xyz_flow_mse"]) == 60
        assert int(metrics["diag_count_eef8_arm0_gripper_target_mean"]) == 10
    finally:
        dist.destroy_process_group()


def deferred_metrics_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        torch.manual_seed(101)
        initial = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
                         text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
                         num_heads=2, head_dim=8, time_tokens=1, action_dim=16,
                         action_mode="padded", state_dim=16, num_objectives=len(TASKS)))
        cfg = TrainConfig(run_name="defer", batch_size=16, micro_batch_size=2, grad_accum_steps=4,
                          action_dim=16, state_dim=16, action_mode="padded", mixed_training=True,
                          trajectory_config="test.yaml", train_datasets=["test"],
                          vla_tasks={"vqa_answer": 1., "joint_lva": 1.}, eef8_diagnostics="action_state")
        torch.manual_seed(102 + rank)
        text = TextBatch.from_ids(torch.tensor([[3, 4, 5, 6, 1, 0, 0, 0]]).repeat(2, 1),
                                  torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]]).repeat(2, 1))
        window, normalization_inputs = [], []
        for _ in range(2):
            question = {"image_text": True, "img": torch.randn(2, 4, 8), "txt": torch.randn(2, 8, 8),
                        "text": text, "spans": torch.full((2,), 3), "qa_cond": torch.randn(2, 8, 8)}
            action = batch()
            action["A"] = torch.randn(2, 5, 16)
            action["action_native_dims"] = torch.tensor([8, 16])
            action["state"] = torch.randn(2, 16)
            action["state_mask"] = torch.ones(2, 16, dtype=torch.bool)
            action["valid"]["A"][rank, -2:] = False
            action["valid"]["L"][rank, -2:] = False
            action["task_ids"] = torch.full((2,), list(TASKS).index("joint_lva"))
            window.extend((question, action))
            normalization_inputs.extend(({"task_ids": torch.empty(2, dtype=torch.long)}, action))
        normalizations = mixed_window_normalizations(
            normalization_inputs, ["vqa", "trajectory"] * 2, cfg, "cpu")
        histories = []
        for defer in (False, True):
            settings = replace(cfg, mixed_defer_metrics=defer)
            model, ema, ema_fast = (copy.deepcopy(initial) for _ in range(3))
            ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True,
                                                            gradient_as_bucket_view=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            history = []
            for step in range(3):
                loss_values, totals = [], {}
                with mock.patch("juice.training.engine.torch.autocast", return_value=nullcontext()), \
                        mock.patch("juice.training.objectives.vla.dist.all_reduce", wraps=dist.all_reduce) as reduce:
                    for position, (encoded, normalization) in enumerate(zip(window, normalizations)):
                        torch.manual_seed(300 + 10 * step + rank + position)
                        with ddp.no_sync() if position < len(window) - 1 else nullcontext():
                            loss, metrics = micro_step_loss(ddp, encoded, settings,
                                loss_normalization=normalization, record_eef8_diagnostics=step != 1)
                            (loss / settings.grad_accum_steps).backward()
                        loss_values.append(loss.detach())
                        for name, value in metrics.items():
                            totals[name] = totals.get(name, 0.) + value
                    assert reduce.call_count == (0 if defer else 2 if step == 1 else 4)
                keys = sorted(totals)
                values = torch.stack([totals[name] for name in keys]) / settings.grad_accum_steps
                dist.all_reduce(values)
                reduced = dict(zip(keys, (values / dist.get_world_size()).unbind()))
                if step != 1:
                    assert reduced["diag_count_eef8_xyz_flow_mse"] > 0
                gradients = [parameter.grad.clone() for parameter in model.parameters() if parameter.grad is not None]
                optimizer.step()
                optimizer.zero_grad(set_to_none=False)
                update_ema(ema, model, .99)
                update_ema(ema_fast, model, .9)
                history.append((copy.deepcopy((loss_values, gradients, model.state_dict(), optimizer.state_dict(),
                                               ema.state_dict(), ema_fast.state_dict())), reduced))
            histories.append(history)
        for (reference, expected_metrics), (candidate, actual_metrics) in zip(*histories):
            torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
            torch.testing.assert_close(actual_metrics, expected_metrics, rtol=2e-6, atol=1e-6)
            for name in actual_metrics:
                if name.startswith("diag_count_"):
                    torch.testing.assert_close(actual_metrics[name], expected_metrics[name], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class EEF8DiagnosticsTests(unittest.TestCase):
    def test_components_mask_padded_arms_and_compare_adjacent_steps_and_state(self):
        target = torch.zeros(2, 3, 16)
        prediction = torch.zeros_like(target)
        target[0, :, 7] = torch.tensor([0., 1., 3.])
        target[1, :, 7] = torch.tensor([2., 4., 8.])
        target[1, :, 15] = torch.tensor([3., 5., 9.])
        prediction.copy_(target + 1.)
        target[0, :, 15] = 1000.
        prediction[0, :, 15] = -1000.
        active = torch.tensor([[True, True, False], [True, True, True]])
        native_dims = torch.tensor([8, 16])
        state = torch.zeros(2, 16)
        state[1, 15] = 1.
        state_mask = torch.ones_like(state, dtype=torch.bool)
        state_mask[0, 15] = False
        details = eef8_diagnostics(prediction, target, torch.full((2, 3), .5),
                                   active, native_dims, "action_state", state, state_mask)
        values = {name: float(numerator / denominator) for name, (numerator, denominator) in details.items()
                  if denominator}
        self.assertAlmostEqual(values["eef8_xyz_flow_mse"], 4.)
        self.assertAlmostEqual(values["eef8_quat_flow_mse"], 4.)
        self.assertAlmostEqual(values["eef8_gripper_flow_mse"], 4.)
        self.assertAlmostEqual(values["eef8_xyz_prediction_mae"], 1.)
        self.assertAlmostEqual(values["eef8_quat_prediction_mae"], 1.)
        self.assertAlmostEqual(values["eef8_gripper_prediction_mae"], 1.)
        self.assertAlmostEqual(values["eef8_arm0_gripper_target_mean"], 3.)
        self.assertAlmostEqual(values["eef8_arm0_gripper_prediction_mae"], 1.)
        self.assertAlmostEqual(values["eef8_arm0_gripper_target_step_abs_change"], 7. / 3, places=6)
        self.assertAlmostEqual(values["eef8_arm0_gripper_target_step_change_fraction"], 1.)
        self.assertAlmostEqual(values["eef8_arm0_gripper_target_state_moving_fraction"], .8, places=6)
        self.assertAlmostEqual(values["eef8_arm0_gripper_prediction_state_moving_fraction"], 1.)
        self.assertAlmostEqual(values["eef8_arm0_gripper_state_delta_direction_agreement"], 1.)
        self.assertAlmostEqual(values["eef8_arm1_gripper_target_step_abs_change"], 3.)
        self.assertAlmostEqual(values["eef8_arm1_gripper_state_mean"], 1.)
        self.assertAlmostEqual(values["eef8_arm1_gripper_target_state_delta"], 14. / 3, places=6)
        self.assertAlmostEqual(values["eef8_arm1_gripper_prediction_state_delta"], 17. / 3, places=6)
        self.assertEqual(int(details["eef8_arm1_gripper_target_mean"][1]), 3)
        self.assertFalse(any(value.requires_grad for pair in details.values() for value in pair))

    def test_diagnostics_leave_loss_gradients_parameters_and_rng_unchanged(self):
        torch.manual_seed(2026)
        network = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
                         text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
                         num_heads=2, head_dim=8, time_tokens=1, action_dim=16,
                         action_mode="padded", state_dim=16, num_objectives=len(TASKS)))
        other = copy.deepcopy(network)
        encoded = batch()
        encoded["A"] = torch.randn(2, 5, 16)
        encoded["action_native_dims"] = torch.full((2,), 16, dtype=torch.long)
        encoded["state"] = torch.randn(2, 16)
        encoded["state_mask"] = torch.ones(2, 16, dtype=torch.bool)
        cfg = config("action_policy")
        cfg.action_mode = "padded"
        cfg.eef8_diagnostics = "action_state"
        optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-4) for model in (network, other)]
        results = []
        for model, optimizer, enabled in zip((network, other), optimizers, (False, True)):
            torch.manual_seed(77)
            loss, metrics = vla_flow_loss(model, encoded, cfg, record_eef8_diagnostics=enabled)
            rng = torch.get_rng_state().clone()
            loss.backward()
            gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                         if parameter.grad is not None}
            optimizer.step()
            results.append((loss.detach(), metrics, rng, gradients))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
        self.assertTrue(torch.equal(results[0][2], results[1][2]))
        self.assertEqual(results[0][3].keys(), results[1][3].keys())
        for name in results[0][3]:
            torch.testing.assert_close(results[0][3][name], results[1][3][name], rtol=0, atol=0)
        for first, second in zip(network.parameters(), other.parameters()):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        metrics = results[1][1]
        self.assertEqual(set(eef8_diagnostic_labels("action_state")),
                         {key.removeprefix("diag_sum_") for key in metrics if key.startswith("diag_sum_eef8_")})
        scalar = summarize_vla_metrics({key: float(value) for key, value in metrics.items()}, cfg)
        combined = (6 * scalar["eef8_xyz_flow_mse"] + 8 * scalar["eef8_quat_flow_mse"]
                    + 2 * scalar["eef8_gripper_flow_mse"]) / 16
        self.assertAlmostEqual(combined, scalar["loss_A"], places=5)

    def test_partitioned_additive_metrics_and_missing_state_are_not_zero_filled(self):
        torch.manual_seed(13)
        prediction = torch.randn(3, 4, 16)
        target = torch.randn_like(prediction)
        time = torch.full((3, 4), .4)
        active = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
        widths = torch.tensor([16, 8, 8])
        state = torch.randn(3, 16)
        state_mask = torch.zeros(3, 16, dtype=torch.bool)
        whole = eef8_diagnostics(prediction, target, time, active, widths, "action_state", state, state_mask)
        parts = [eef8_diagnostics(prediction[rows], target[rows], time[rows], active[rows], widths[rows],
                                  "action_state", state[rows], state_mask[rows])
                 for rows in (slice(0, 1), slice(1, 3))]
        for name, (numerator, denominator) in whole.items():
            torch.testing.assert_close(numerator, parts[0][name][0] + parts[1][name][0])
            torch.testing.assert_close(denominator, parts[0][name][1] + parts[1][name][1])
        cfg = config("action_policy")
        pairs = {f"diag_{kind}_{name}": float(pair[index]) for name, pair in whole.items()
                 for index, kind in enumerate(("sum", "count"))}
        summarized = summarize_vla_metrics(pairs, cfg)
        self.assertNotIn("eef8_arm0_gripper_state_mean", summarized)
        self.assertIn("eef8_arm0_gripper_target_mean", summarized)
        action_only = eef8_diagnostics(prediction, target, time, active, widths, "action")
        self.assertFalse(any("state" in key for key in action_only))

    def test_config_contract_and_validation_metrics(self):
        base = TrainConfig(run_name="test")
        for mode in ("action", "action_state", "wrong"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                replace(base, eef8_diagnostics=mode)
        with self.assertRaisesRegex(ValueError, "eef8_diagnostics_detailed"):
            replace(base, eef8_diagnostics_detailed=True)
        cfg = TrainConfig(run_name="eef8", action_dim=16, state_dim=16, action_mode="padded",
                          trajectory_config="tasks.yaml", mixed_training=True, trajectory_only_training=True,
                          mixed_domain_cycle=["trajectory"], eef8_diagnostics="action_state")
        self.assertFalse(cfg.eef8_diagnostics_detailed)
        with self.assertRaisesRegex(ValueError, "eef8_diagnostics_detailed"):
            replace(cfg, eef8_diagnostics_detailed="true")
        keys = validation_metric_keys(cfg)
        for label in eef8_diagnostic_labels("action_state"):
            self.assertIn(f"diag_sum_{label}", keys)
            self.assertIn(f"diag_count_{label}", keys)
        self.assertNotIn("diag_sum_eef8_xyz_flow_mse", validation_metric_keys(base))
        contracts = {"fixture": {"representations": {"action": "eef8", "state": "eef8"},
                                 "state_normalization": {"mode": "hwm_affine"}}}
        validate_eef8_diagnostic_sources(contracts, "action_state")
        for invalid in ({}, {"representations": {"action": "joint", "state": "eef8"}},
                        {"representations": {"action": "eef8", "state": "joint"}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_eef8_diagnostic_sources({"fixture": invalid}, "action_state")
        validate_eef8_diagnostic_sources({"fixture": {}}, "off")

    def test_mixed_diagnostics_skip_image_text_without_changing_metric_keys(self):
        cfg = TrainConfig(run_name="mixed-eef8", action_dim=16, state_dim=16, action_mode="padded",
                          trajectory_config="tasks.yaml", mixed_training=True, train_datasets=["qa"],
                          grad_accum_steps=2, vla_tasks={"action_policy": 1.0, "vqa_answer": 1.0},
                          eef8_diagnostics="action")
        for mode in ("action", "action_state"):
            with self.subTest(mode=mode):
                settings = replace(cfg, eef8_diagnostics=mode)
                baseline = torch.tensor(1., requires_grad=True)
                with mock.patch("juice.training.objectives.pre_vl.image_text_loss", return_value=(baseline, {})), \
                        mock.patch("juice.training.monitoring.eef8_diagnostics.eef8_diagnostics") as diagnostics:
                    loss, metrics = vla_flow_loss(None, {"image_text": True}, settings, record_eef8_diagnostics=True)
                diagnostics.assert_not_called()
                self.assertIs(loss, baseline)
                self.assertEqual(set(metrics), {key for key in validation_metric_keys(settings) if "_eef8_" in key})
                self.assertTrue(all(not value.requires_grad and not value.item() for value in metrics.values()))
                self.assertEqual(summarize_vla_metrics(metrics, settings), {})
        with self.assertRaisesRegex(ValueError, "EEF8 diagnostics require trajectory training"):
            replace(cfg, trajectory_config=None, image_text_only_training=True, mixed_streaming_image_text=True)

    def test_fixed_validation_and_tensorboard_include_diagnostics(self):
        torch.manual_seed(101)
        network = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
                         text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
                         num_heads=2, head_dim=8, time_tokens=1, action_dim=16,
                         action_mode="padded", state_dim=16, num_objectives=len(TASKS)))
        encoded = batch()
        encoded["A"] = torch.randn(2, 5, 16)
        encoded["action_native_dims"] = torch.full((2,), 16, dtype=torch.long)
        encoded["state"] = torch.randn(2, 16)
        encoded["state_mask"] = torch.ones(2, 16, dtype=torch.bool)
        cfg = config("action_policy")
        cfg.action_mode, cfg.eef8_diagnostics = "padded", "action_state"
        cfg.eef8_diagnostics_detailed = False
        cfg.seed, cfg.validation_seed = 123, None
        validator = HeldOutValidation.__new__(HeldOutValidation)
        validator.cfg, validator.rank = cfg, 0
        validator.datasets = {"trajectory": [0, 1]}
        validator.loaders = {"trajectory": [[0, 1]]}
        validator.pending = {}
        validator.fingerprint = "fixture"
        validator.manifest = {"trajectory_episodes": 2}
        cfg.mixed_domain_cycle = ["trajectory"]
        random_before = torch.get_rng_state().clone()
        with mock.patch("juice.training.validation.prepare_batch", return_value=None), \
                mock.patch("juice.training.validation.encode_batch", return_value=encoded):
            first = validator.run(network, None, SimpleNamespace(tokenizer=None), "cpu", 1)
            second = validator.run(network, None, SimpleNamespace(tokenizer=None), "cpu", 2)
            cfg.eef8_diagnostics_detailed = True
            detailed = validator.run(network, None, SimpleNamespace(tokenizer=None), "cpu", 3)
        self.assertTrue(torch.equal(random_before, torch.get_rng_state()))
        self.assertTrue(network.training)
        self.assertEqual(first["domains"], second["domains"])
        trajectory = first["domains"]["trajectory"]
        core = {label for label in eef8_diagnostic_labels("action_state") if not label.startswith("eef8_arm")}
        self.assertEqual({label for label in trajectory if label.startswith("eef8_")}, core)
        expanded = detailed["domains"]["trajectory"]
        self.assertEqual({key: expanded[key] for key in trajectory}, trajectory)
        self.assertIn("eef8_arm1_gripper_prediction_step_abs_change", expanded)
        self.assertIn("eef8_arm1_gripper_target_state_abs_delta", expanded)
        with mock.patch("juice.training.monitoring.tensorboard._write_scalars") as write:
            writer = mock.Mock()
            write_training_scalars(writer, {"step": 1, "eef8_xyz_flow_mse": .1})
            self.assertEqual(write.call_args.args[1]["train/eef8_xyz_flow_mse"], .1)
            write_validation_scalars(writer, first)
            self.assertIn("validation/trajectory/eef8_xyz_flow_mse", write.call_args.args[1])
            self.assertFalse(any("eef8_arm" in tag for tag in write.call_args.args[1]))
            write_validation_scalars(writer, detailed)
            self.assertIn("validation/trajectory/eef8_arm1_gripper_prediction_step_abs_change", write.call_args.args[1])

    def test_two_rank_diagnostics_reduce_even_when_one_rank_has_no_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(distributed_diagnostic_worker,
                                  args=((Path(directory) / "rendezvous").as_uri(),), nprocs=2, join=True)

    def test_deferred_metrics_preserve_global_diagnostics_and_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(deferred_metrics_worker,
                                  args=((Path(directory) / "deferred").as_uri(),), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
