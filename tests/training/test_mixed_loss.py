"""Partition-invariant mixed losses and two-rank Gloo/AdamW regression. Last modified: 2026-12-01."""

import contextlib
import copy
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
from juice.training.config import TrainConfig
from juice.training.objectives.loss import T_EPS
from juice.dataloader.mixed import mixed_window_normalizations, start_window_normalizations
from juice.model.action import eef8_slot_mask
from juice.training.engine import update_ema, wrap_distributed_model
from juice.training.objectives.vla import TASKS, summarize_vla_metrics, vla_flow_loss
from tests.helpers import vla as flow_fixtures


def ddp_batch(rank, domain):
    torch.manual_seed(100 + rank)
    encoded = flow_fixtures.batch()
    encoded["A"] = torch.zeros(2, 5, 32)
    encoded["A"][..., :14] = .1 * (rank + 1)
    encoded["action_native_dims"] = torch.full((2,), 14, dtype=torch.long)
    if domain == "vqa":
        for modality in "VA":
            encoded["present"][modality].fill_(False)
            encoded["valid"][modality].fill_(False)
        encoded["action_native_dims"].zero_()
        names = ["vqa_answer"] * 2
    else:
        names = ["action_policy", "joint_lva"] if rank == 0 else ["joint_lv", "world_model"]
    encoded["valid"]["L"][..., 3 + rank:] = False
    encoded["task_ids"] = torch.tensor([list(TASKS).index(name) for name in names])
    return encoded


def concatenate(first, second):
    return {key: concatenate(value, second[key]) if isinstance(value, dict)
            else torch.cat((value, second[key])) for key, value in first.items()}


def select_encoded(encoded, indices):
    return {key: select_encoded(value, indices) if isinstance(value, dict) else value[indices]
            for key, value in encoded.items()}


def ddp_worker(rank, rendezvous, bucket_views=False):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(5)
        model = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
                      hidden_size=16, depth=1, text_preamble_depth=1, num_heads=2, head_dim=8,
                      time_tokens=1, action_dim=32, action_mode="padded", num_objectives=len(TASKS)))
        distributed = torch.nn.parallel.DistributedDataParallel(model, gradient_as_bucket_view=bucket_views)
        reference = copy.deepcopy(model)
        cfg = flow_fixtures.config("vqa_answer")
        cfg.vla_tasks = {name: 1. for name in ("vqa_answer", "action_policy", "world_model", "joint_lv", "joint_lva")}
        cfg.action_mode, cfg.mixed_training = "padded", True
        local_cfg = copy.copy(cfg)
        local_cfg.mixed_training = False
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01)
        with mock.patch("juice.training.objectives.vla.sample_time", side_effect=lambda batch, *args: torch.full((batch,), .5)), \
                mock.patch("juice.training.objectives.vla.torch.randn_like", side_effect=torch.zeros_like):
            for iteration in range(3):
                optimizer.zero_grad(set_to_none=not bucket_views)
                reference_optimizer.zero_grad(set_to_none=True)
                if bucket_views and iteration:
                    for parameter in model.parameters():
                        assert parameter.grad is not None and parameter.grad._base is not None
                        assert not torch.count_nonzero(parameter.grad)
                for domain in ("vqa", "trajectory"):
                    sync = distributed.no_sync() if domain == "vqa" else contextlib.nullcontext()
                    with sync:
                        loss, metrics = vla_flow_loss(distributed, ddp_batch(rank, domain), cfg)
                        (loss / 2).backward()
                    if bucket_views and iteration:
                        assert all(parameter.grad._base is not None for parameter in model.parameters())
                    expected, expected_metrics = vla_flow_loss(reference, concatenate(ddp_batch(0, domain), ddp_batch(1, domain)), local_cfg)
                    (expected / 2).backward()
                    torch.testing.assert_close(metrics["loss"], expected_metrics["loss"], rtol=2e-5, atol=2e-5)
                    diagnostic_keys = [name for name in metrics if name.startswith(("diag_", "weighted_loss_"))]
                    for name in diagnostic_keys:
                        torch.testing.assert_close(metrics[name], expected_metrics[name], rtol=2e-5, atol=2e-5)
                for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
                    assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
                    torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=2e-4, atol=3e-5)
                optimizer.step()
                reference_optimizer.step()
                for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter, expected_parameter, rtol=2e-5, atol=2e-6)
                    for name in ("step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(optimizer.state[parameter][name],
                                                   reference_optimizer.state[expected_parameter][name],
                                                   rtol=2e-4, atol=3e-6)
    finally:
        dist.destroy_process_group()


class LossPartitionFixture:
    def __init__(self):
        self.cfg = flow_fixtures.config("vqa_answer")
        names = ["action_policy", "goal_prediction", "world_model", "joint_va",
                 "joint_la", "joint_lv", "joint_lva", "action_policy"]
        self.cfg.vla_tasks = dict.fromkeys(["vqa_answer", *names], 1.)
        self.cfg.action_mode = "padded"
        self.domains = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(107)
            self.model = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
                text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
                num_heads=2, head_dim=8, time_tokens=1, action_dim=32,
                action_mode="padded", num_objectives=len(TASKS)))
            for domain in ("vqa", "trajectory"):
                encoded = flow_fixtures.batch()
                for _ in range(4):
                    encoded = concatenate(encoded, encoded)
                for key in ("V", "L", "current_vision", "instruction", "goal_vision"):
                    encoded[key] = torch.randn_like(encoded[key])
                encoded["A"] = torch.randn(32, 5, 32)
                encoded["A"][..., 14:] = 0.
                encoded["action_native_dims"] = torch.full((32,), 14, dtype=torch.long)
                encoded["valid"]["L"] = torch.arange(6)[None] < (1 + torch.arange(32) % 6)[:, None]
                encoded["valid"]["A"] = torch.arange(5)[None] < (1 + torch.arange(32) % 5)[:, None]
                tasks = names * 4 if domain == "trajectory" else ["vqa_answer"] * 32
                if domain == "vqa":
                    encoded["A"].zero_()
                    encoded["action_native_dims"].zero_()
                    for modality in "VA":
                        encoded["present"][modality].fill_(False)
                        encoded["valid"][modality].fill_(False)
                encoded["task_ids"] = torch.tensor([list(TASKS).index(task) for task in tasks])
                states = {modality: encoded[modality].clone() for modality in "VLA"}
                goal_rows = torch.tensor([task == "goal_prediction" for task in tasks])
                states["V"][goal_rows] = encoded["goal_vision"][goal_rows]
                active = {}
                for modality in "VLA":
                    valid = encoded["valid"][modality] & encoded["present"][modality][:, None]
                    if modality == "V":
                        valid = torch.where(goal_rows[:, None], encoded["goal_valid"], valid)
                    active[modality] = valid & torch.tensor([modality in TASKS[task][1] for task in tasks])[:, None]
                times = {modality: .1 + .7 * torch.rand(32) for modality in "VLA"}
                noise = {modality: torch.randn_like(encoded[modality]) for modality in "VLA"}
                self.domains[domain] = encoded, states, active, times, noise


    def run_partition(self, micro, reduction, updates=3):
        """Concatenate four rank slices; exercise real MMRiT and vla_flow_loss."""
        if micro not in (1, 2, 4, 8) or reduction not in ("micro", "domain_window", "production_window"):
            raise ValueError("unsupported partition reference")
        model = copy.deepcopy(self.model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=.01)
        predictions = []
        hook = model.register_forward_hook(lambda module, inputs, output: predictions.append(output))
        history = []
        normalizations = {}
        if reduction == "production_window":
            prepared, domains, keys = [], [], []
            for offset in range(0, 8, micro):
                indices = (torch.arange(4)[:, None] * 8 + torch.arange(offset, offset + micro)).flatten()
                for domain, (encoded, *_) in self.domains.items():
                    prepared.append(select_encoded(encoded, indices))
                    domains.append(domain)
                    keys.append((offset, domain))
            window_cfg = copy.copy(self.cfg)
            window_cfg.grad_accum_steps = 16 // micro
            normalizations = dict(zip(keys, mixed_window_normalizations(prepared, domains, window_cfg, "cpu")))
        try:
            for _ in range(updates):
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.
                for offset in range(0, 8, micro):
                    indices = (torch.arange(4)[:, None] * 8 + torch.arange(offset, offset + micro)).flatten()
                    for domain, (encoded, states, active, times, noise) in self.domains.items():
                        selected = select_encoded(encoded, indices)
                        with mock.patch("juice.training.objectives.vla.sample_time", side_effect=[times[modality][indices] for modality in "VLA"]), \
                             mock.patch("torch.randn_like", side_effect=[noise[modality][indices] for modality in "VLA"]):
                            loss, _ = vla_flow_loss(model, selected, self.cfg,
                                loss_normalization=normalizations.get((offset, domain)))
                        prediction = predictions.pop()
                        if reduction != "domain_window":
                            loss = loss / (16 // micro)
                        else:
                            terms = []
                            for modality, predicted, scale in zip("VLA", prediction, (1., .25, 1.)):
                                delta = (predicted - states[modality][indices]) / (1 - times[modality][indices, None, None]).clamp_min(T_EPS)
                                numerator = (delta.square().mean(-1) * active[modality][indices]).sum()
                                terms.append(scale * numerator / active[modality].sum().clamp_min(1))
                            loss = .5 * sum(terms)
                        total_loss += loss.detach().item()
                        loss.backward()
                gradients = torch.cat([parameter.grad.flatten() for parameter in model.parameters()])
                optimizer.step()
                history.append({"loss": total_loss, "gradients": gradients,
                    "parameters": torch.cat([parameter.detach().flatten() for parameter in model.parameters()]),
                    **{name: torch.cat([optimizer.state[parameter][name].flatten() for parameter in model.parameters()])
                       for name in ("step", "exp_avg", "exp_avg_sq")}})
        finally:
            hook.remove()
        return history



class LossPartitionTest(unittest.TestCase):
    """CPU references for fixed samples, not a replacement training objective."""

    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        self.fixture = LossPartitionFixture()
    def run_partition(self, micro, reduction, updates=3):
        """Concatenate four rank slices; exercise real MMRiT and vla_flow_loss."""
        if micro not in (1, 2, 4, 8) or reduction not in ("micro", "domain_window", "production_window"):
            raise ValueError("unsupported partition reference")
        model = copy.deepcopy(self.fixture.model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=.01)
        predictions = []
        hook = model.register_forward_hook(lambda module, inputs, output: predictions.append(output))
        history = []
        normalizations = {}
        if reduction == "production_window":
            prepared, domains, keys = [], [], []
            for offset in range(0, 8, micro):
                indices = (torch.arange(4)[:, None] * 8 + torch.arange(offset, offset + micro)).flatten()
                for domain, (encoded, *_) in self.fixture.domains.items():
                    prepared.append(select_encoded(encoded, indices))
                    domains.append(domain)
                    keys.append((offset, domain))
            window_cfg = copy.copy(self.fixture.cfg)
            window_cfg.grad_accum_steps = 16 // micro
            normalizations = dict(zip(keys, mixed_window_normalizations(prepared, domains, window_cfg, "cpu")))
        try:
            for _ in range(updates):
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.
                for offset in range(0, 8, micro):
                    indices = (torch.arange(4)[:, None] * 8 + torch.arange(offset, offset + micro)).flatten()
                    for domain, (encoded, states, active, times, noise) in self.fixture.domains.items():
                        selected = select_encoded(encoded, indices)
                        with mock.patch("juice.training.objectives.vla.sample_time", side_effect=[times[modality][indices] for modality in "VLA"]), \
                             mock.patch("torch.randn_like", side_effect=[noise[modality][indices] for modality in "VLA"]):
                            loss, _ = vla_flow_loss(model, selected, self.fixture.cfg,
                                loss_normalization=normalizations.get((offset, domain)))
                        prediction = predictions.pop()
                        if reduction != "domain_window":
                            loss = loss / (16 // micro)
                        else:
                            terms = []
                            for modality, predicted, scale in zip("VLA", prediction, (1., .25, 1.)):
                                delta = (predicted - states[modality][indices]) / (1 - times[modality][indices, None, None]).clamp_min(T_EPS)
                                numerator = (delta.square().mean(-1) * active[modality][indices]).sum()
                                terms.append(scale * numerator / active[modality].sum().clamp_min(1))
                            loss = .5 * sum(terms)
                        total_loss += loss.detach().item()
                        loss.backward()
                gradients = torch.cat([parameter.grad.flatten() for parameter in model.parameters()])
                optimizer.step()
                history.append({"loss": total_loss, "gradients": gradients,
                    "parameters": torch.cat([parameter.detach().flatten() for parameter in model.parameters()]),
                    **{name: torch.cat([optimizer.state[parameter][name].flatten() for parameter in model.parameters()])
                       for name in ("step", "exp_avg", "exp_avg_sq")}})
        finally:
            hook.remove()
        return history

    def test_variable_length_vqa_has_different_micro_means(self):
        class ConstantPrediction(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.zeros(3))

            def forward(self, image, image_time, text, text_time, *, action, **kwargs):
                return tuple(value.expand_as(target) for value, target in zip(self.value, (image, text, action)))

        encoded = flow_fixtures.batch()
        encoded["L"][0].fill_(.5)
        encoded["L"][1].fill_(1.5)
        encoded["valid"]["L"] = torch.arange(6)[None] < torch.tensor([1, 3])[:, None]
        for modality in "VA":
            encoded["present"][modality].fill_(False)
            encoded["valid"][modality].fill_(False)
        for micro, expected_loss, expected_gradient in ((1, 1.25, -2.), (2, 1.75, -2.5)):
            with self.subTest(micro=micro):
                model = ConstantPrediction()
                total_loss = 0.
                for offset in range(0, 2, micro):
                    selected = {key: {modality: value[offset:offset + micro] for modality, value in values.items()}
                                if isinstance(values, dict) else values[offset:offset + micro]
                                for key, values in encoded.items()}
                    with mock.patch("juice.training.objectives.vla.sample_time", return_value=torch.full((micro,), .5)), \
                         mock.patch("torch.randn_like", side_effect=torch.zeros_like):
                        loss, _ = vla_flow_loss(model, selected, flow_fixtures.config("vqa_answer"))
                    loss = loss / (2 // micro)
                    total_loss += loss.detach().item()
                    loss.backward()
                self.assertAlmostEqual(total_loss, expected_loss)
                self.assertAlmostEqual(model.value.grad[1].item(), expected_gradient)
                self.assertEqual(model.value.grad[[0, 2]].abs().sum().item(), 0.)

    def test_legacy_micro_reduction_is_not_partition_invariant(self):
        reference = self.fixture.run_partition(1, "micro", updates=1)[0]
        for micro in (2, 4):
            with self.subTest(micro=micro):
                actual = self.fixture.run_partition(micro, "micro", updates=1)[0]
                self.assertGreater(abs(actual["loss"] - reference["loss"]), .01)
                relative_error = (actual["gradients"] - reference["gradients"]).norm() / reference["gradients"].norm()
                self.assertGreater(relative_error.item(), .01)

    def test_domain_window_reference_matches_whole_domain_adamw(self):
        reference = self.fixture.run_partition(8, "micro")
        for micro in (1, 2, 4):
            with self.subTest(micro=micro):
                for actual, expected in zip(self.fixture.run_partition(micro, "domain_window"), reference):
                    self.assertAlmostEqual(actual["loss"], expected["loss"], places=4)
                    for name in ("gradients", "parameters", "step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(actual[name], expected[name], rtol=3e-4, atol=2e-6)


    def test_production_window_matches_reference_adamw(self):
        reference = self.fixture.run_partition(8, "micro")
        for micro in (1, 2, 4):
            with self.subTest(micro=micro):
                for actual, expected in zip(self.fixture.run_partition(micro, "production_window"), reference):
                    self.assertAlmostEqual(actual["loss"], expected["loss"], places=4)
                    for name in ("gradients", "parameters", "step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(actual[name], expected[name], rtol=3e-4, atol=2e-6)

    def test_window_preserves_unequal_domain_weights_and_separate_counts(self):
        self.fixture.cfg.grad_accum_steps = 4
        encoded = [self.fixture.domains[name][0] for name in ("vqa", "trajectory", "trajectory", "trajectory")]
        normalization = mixed_window_normalizations(encoded, ["vqa", "trajectory", "trajectory", "trajectory"], self.fixture.cfg, "cpu")
        torch.testing.assert_close(normalization[0], torch.tensor([1., 1 / 108, 1.]))
        torch.testing.assert_close(normalization[1], torch.tensor([1 / 80, 1 / 42, 1 / 60]))
        with self.assertRaisesRegex(ValueError, "complete accumulation"):
            mixed_window_normalizations(encoded[:1], ["vqa"], self.fixture.cfg, "cpu")


def window_ddp_worker(rank, rendezvous, defer_metrics=False, prepare_tasks=False):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    fixture = LossPartitionFixture()
    try:
        for micro in (1, 2, 4):
            model = copy.deepcopy(fixture.model)
            reference = copy.deepcopy(model)
            distributed = torch.nn.parallel.DistributedDataParallel(model, gradient_as_bucket_view=True)
            cfg = copy.copy(fixture.cfg)
            cfg.mixed_training, cfg.grad_accum_steps = True, 16 // micro
            cfg.action_dim, cfg.mixed_defer_metrics = 32, defer_metrics
            cfg.mixed_prepare_tasks = prepare_tasks
            reference_cfg = copy.copy(cfg)
            reference_cfg.mixed_training = False
            reference_cfg.mixed_prepare_tasks = False
            windows = []
            for offset in range(0, 8, micro):
                indices = torch.arange(rank * 8 + offset, rank * 8 + offset + micro)
                for domain, (encoded, states, active, times, noise) in fixture.domains.items():
                    windows.append((domain, select_encoded(encoded, indices), times, noise, indices))
            normalizations = mixed_window_normalizations([entry[1] for entry in windows],
                [entry[0] for entry in windows], cfg, "cpu")
            if prepare_tasks:
                from juice.training.objectives.vla import prepare_task_sampling

                for entry in windows:
                    entry[1]["task_sampling"] = prepare_task_sampling(entry[1], cfg)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=.01)
            reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=.01)
            for _ in range(3):
                optimizer.zero_grad(set_to_none=False)
                reference_optimizer.zero_grad(set_to_none=False)
                total_loss = 0.
                metric_totals = {}
                with mock.patch("juice.training.objectives.vla.dist.all_reduce", wraps=dist.all_reduce) as loss_collectives:
                    for position, ((domain, encoded, times, noise, indices), normalization) in enumerate(zip(windows, normalizations)):
                        sync = contextlib.nullcontext() if position == len(windows) - 1 else distributed.no_sync()
                        with sync, mock.patch("juice.training.objectives.vla.sample_time", side_effect=[times[modality][indices] for modality in "VLA"]), \
                             mock.patch("torch.randn_like", side_effect=[noise[modality][indices] for modality in "VLA"]):
                            if defer_metrics:
                                from juice.training.engine import micro_step_loss

                                with mock.patch("juice.training.engine.torch.autocast", return_value=contextlib.nullcontext()):
                                    loss, metrics = micro_step_loss(distributed, encoded, cfg,
                                                                   loss_normalization=normalization)
                            else:
                                loss, metrics = vla_flow_loss(distributed, encoded, cfg, loss_normalization=normalization)
                            (loss / cfg.grad_accum_steps).backward()
                            total_loss += metrics["loss"] / cfg.grad_accum_steps
                            for name, value in metrics.items():
                                metric_totals[name] = metric_totals.get(name, 0.) + value
                    assert loss_collectives.call_count == (0 if defer_metrics else cfg.grad_accum_steps)
                keys = sorted(metric_totals)
                values = torch.stack([metric_totals[name] for name in keys]) / cfg.grad_accum_steps
                dist.all_reduce(values)
                values /= dist.get_world_size()
                actual_metrics = summarize_vla_metrics(dict(zip(keys, values.tolist())), cfg)
                dist.all_reduce(total_loss)
                total_loss /= dist.get_world_size()
                expected_loss = 0.
                expected_totals = {}
                for encoded, states, active, times, noise in fixture.domains.values():
                    indices = torch.arange(16)
                    with mock.patch("juice.training.objectives.vla.sample_time", side_effect=[times[modality][indices] for modality in "VLA"]), \
                         mock.patch("torch.randn_like", side_effect=[noise[modality][indices] for modality in "VLA"]):
                        loss, metrics = vla_flow_loss(reference, select_encoded(encoded, indices), reference_cfg)
                        (loss / 2).backward()
                        expected_loss += metrics["loss"] / 2
                        for name, value in metrics.items():
                            expected_totals[name] = expected_totals.get(name, 0.) + float(value) / 2
                torch.testing.assert_close(total_loss, expected_loss, rtol=2e-5, atol=2e-5)
                expected_metrics = summarize_vla_metrics(expected_totals, reference_cfg)
                for name in expected_metrics:
                    if name.startswith(("loss", "weighted_loss", "time_")):
                        torch.testing.assert_close(actual_metrics[name], expected_metrics[name], rtol=2e-5, atol=2e-5)
                for parameter, expected in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter.grad, expected.grad, rtol=3e-4, atol=3e-6)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(reference.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                reference_optimizer.step()
                for parameter, expected in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter, expected, rtol=3e-4, atol=3e-6)
                    for name in ("step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(optimizer.state[parameter][name], reference_optimizer.state[expected][name],
                                                   rtol=3e-4, atol=3e-6)
    finally:
        dist.destroy_process_group()


def pre_vqa_batch(trajectory):
    return {"image_text": True, "img": trajectory["current_vision"][:1], "txt": trajectory["L"][:1],
            "text": TextBatch.from_ids(torch.tensor([[3, 4, 5, 6, 1, 0]]), torch.tensor([[1, 1, 1, 1, 1, 0]])),
            "spans": torch.tensor([3]), "qa_cond": trajectory["instruction"][:1],
            "task_ids": torch.tensor([list(TASKS).index("vqa_answer")])}


def async_window_ddp_worker(rank, rendezvous):
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        fixture = LossPartitionFixture()
        cfg = TrainConfig(run_name="async-window").to_dict()
        cfg.update(vars(fixture.cfg), language_protocol="pre", grad_accum_steps=3, mixed_training=True)
        config = SimpleNamespace(**cfg)
        trajectory = select_encoded(fixture.domains["trajectory"][0], torch.arange(rank, rank + 2))
        question = pre_vqa_batch(trajectory)
        all_reduce = dist.all_reduce

        vqa, traj = (question, "vqa"), (trajectory, "trajectory")
        for batches in ((vqa, traj, traj), (traj, traj, vqa), (vqa, vqa, vqa)):
            encodings, domains = zip(*batches)
            config.image_text_only_training = "trajectory" not in domains
            results, orders = [], []
            for asynchronous in (False, True):
                model = copy.deepcopy(fixture.model)
                ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True,
                                                                gradient_as_bucket_view=True)
                ddp.register_comm_hook(None, allreduce_hook)
                optimizer = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
                order, timing = [], []

                def reduce(tensor, *args, **kwargs):
                    order.append((tensor.shape, tensor.dtype, kwargs.get("op", dist.ReduceOp.SUM),
                                  kwargs.get("group") or dist.group.WORLD))
                    work = all_reduce(tensor, *args, **kwargs)
                    if len(order) == 1 and asynchronous:
                        def wait():
                            timing.append("wait")
                            return work.wait()
                        return mock.Mock(wait=wait)
                    return work

                torch.manual_seed(407 + rank)
                with mock.patch.object(dist, "all_reduce", side_effect=reduce) as reductions:
                    denominators = start_window_normalizations(encodings, domains, config, "cpu",
                                                               async_op=asynchronous)
                    assert reductions.call_args.kwargs.get("async_op", False) == asynchronous
                    norms, losses = [], []
                    for position, (encoded, domain) in enumerate(batches):
                        timing.append(domain)
                        norm = denominators.for_microbatch(position)
                        norms.append(norm)
                        with ddp.no_sync() if position < len(batches) - 1 else contextlib.nullcontext():
                            loss, _ = vla_flow_loss(ddp, encoded, config, loss_normalization=norm)
                            (loss / len(batches)).backward()
                        losses.append(loss.detach())
                    denominators.wait()
                if asynchronous:
                    expected_timing = list(domains)
                    wait_position = len(domains) if config.image_text_only_training else domains.index("trajectory") + 1
                    expected_timing.insert(wait_position, "wait")
                    assert timing == expected_timing, timing
                assert norms[domains.index("vqa")] is None
                if not config.image_text_only_training:
                    assert denominators.totals[1, 1] == 0
                    assert norms[domains.index("trajectory")][1] == 4.8
                gradients = [parameter.grad for parameter in model.parameters()]
                optimizer.step()
                results.append((denominators.totals, norms, losses, gradients, model.state_dict(), optimizer.state_dict(),
                                torch.random.get_rng_state()))
                orders.append(order)
            assert orders[0] == orders[1]
            assert orders[0][0][:3] == ((len(set(domains)), 4), torch.float32, dist.ReduceOp.SUM)
            assert len(orders[0]) == 2 + domains.count("trajectory"), orders[0]
            torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def trajectory_ddp_config():
    return TrainConfig(run_name="trajectory-ddp", action_dim=16, state_dim=16, action_mode="padded",
                       action_padding_mask_mode="eef8_slot_mask", action_normalization="hwm_affine", mixed_training=True,
                       trajectory_config="trajectory.yaml", train_datasets=["test-vqa"],
                       vla_tasks={"vqa_answer": 1., "action_policy": 6.}, grad_accum_steps=2,
                       depth=2, ddp_bucket_cap_mb=.01, ddp_gradient_as_bucket_view=True)


def trajectory_ending_ddp_worker(rank, rendezvous):
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        cfg = trajectory_ddp_config()
        trajectory = ddp_batch(rank, "trajectory")
        trajectory["A"] = trajectory["A"][..., :cfg.action_dim].contiguous()
        trajectory["action_native_dims"].fill_(8 if rank == 0 else 16)
        trajectory["action_dim_mask"] = eef8_slot_mask(trajectory["action_native_dims"], trajectory["valid"]["A"])
        trajectory["A"].masked_fill_(~trajectory["action_dim_mask"], 0)
        trajectory["task_ids"].fill_(list(TASKS).index("action_policy"))
        trajectory["state"] = torch.zeros(2, cfg.state_dim)
        trajectory["state_mask"] = torch.zeros_like(trajectory["state"], dtype=torch.bool)
        batches = (pre_vqa_batch(trajectory), trajectory)
        torch.manual_seed(301)
        initial = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
            hidden_size=16, depth=cfg.depth, text_preamble_depth=1, num_heads=2, head_dim=8, time_tokens=1,
            action_dim=cfg.action_dim, action_mode=cfg.action_mode, state_dim=cfg.state_dim))
        ddp_type = torch.nn.parallel.DistributedDataParallel

        def cpu_ddp(module, *, device_ids, **options):
            return ddp_type(module, **options)

        results, rebuilt = [], []
        for baseline in (True, False):
            model = copy.deepcopy(initial)
            if baseline:
                ddp = ddp_type(model, find_unused_parameters=True, gradient_as_bucket_view=cfg.ddp_gradient_as_bucket_view,
                               bucket_cap_mb=cfg.ddp_bucket_cap_mb)
            else:
                with mock.patch.object(torch.nn.parallel, "DistributedDataParallel", side_effect=cpu_ddp):
                    ddp = wrap_distributed_model(model, cfg, rank)
            ddp.register_comm_hook(None, bf16_compress_hook)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                          betas=(.9, cfg.adam_beta2), weight_decay=cfg.weight_decay)
            ema, ema_fast = (copy.deepcopy(model).requires_grad_(False) for _ in range(2))
            torch.manual_seed(601 + rank)
            steps = []
            for step in range(4):
                denominators = start_window_normalizations(batches, cfg.mixed_domain_cycle, cfg, "cpu")
                with ddp.no_sync():
                    vqa_loss, _ = vla_flow_loss(ddp, batches[0], cfg)
                    (vqa_loss / cfg.grad_accum_steps).backward()
                if step == 0:
                    assert model.state_projection.weight.grad is None
                trajectory_loss, _ = vla_flow_loss(ddp, batches[1], cfg,
                                                    loss_normalization=denominators.for_microbatch(1))
                (trajectory_loss / cfg.grad_accum_steps).backward()
                gradients = [parameter.grad.detach().clone() for parameter in model.parameters()]
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=False)
                update_ema(ema, model, cfg.ema_decay)
                update_ema(ema_fast, model, cfg.ema_fast_decay)
                steps.append((vqa_loss.detach(), trajectory_loss.detach(), gradients, copy.deepcopy(model.state_dict()),
                              copy.deepcopy(optimizer.state_dict()), copy.deepcopy(ema.state_dict()),
                              copy.deepcopy(ema_fast.state_dict()), torch.random.get_rng_state()))
            results.append(steps)
            rebuilt.append(ddp._get_ddp_logging_data()["has_rebuilt_buckets"])
        assert rebuilt == [0, 1], rebuilt
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class MixedDDPTest(unittest.TestCase):
    def test_ddp_only_skips_unused_search_for_proven_trajectory_endings(self):
        cfg = trajectory_ddp_config()
        variants = [
            (cfg, False),
            (replace(cfg, grad_accum_steps=4, mixed_domain_cycle=["vqa", "trajectory", "vqa", "trajectory"]), False),
            (replace(cfg, mixed_domain_cycle=["trajectory", "vqa"]), True),
            (replace(cfg, image_text_only_training=True, mixed_streaming_image_text=True, trajectory_config=None,
                     mixed_domain_cycle=["vqa"], vla_tasks={"vqa_answer": 1.}), True),
            (replace(cfg, trajectory_only_training=True, train_datasets=[], mixed_domain_cycle=["trajectory"],
                     vla_tasks={"action_policy": 6.}), True),
            (replace(cfg, action_adapter="mlp"), True),
            (replace(cfg, use_objective_embedding=True), True),
            (replace(cfg, trajectory_checkpoint_every=1), True),
            (replace(cfg, language_protocol="separate_v1"), False),
        ]
        for config, expected in variants:
            with self.subTest(config=config), mock.patch.object(torch.nn.parallel, "DistributedDataParallel") as ddp:
                wrap_distributed_model(mock.sentinel.model, config, 0)
                self.assertIs(ddp.call_args.kwargs["find_unused_parameters"], expected)

    def test_trajectory_ending_rebuilds_bf16_buckets_without_changing_training(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(trajectory_ending_ddp_worker, args=(str(Path(directory) / "trajectory-ending"),),
                                  nprocs=2, join=True)

    def test_async_window_matches_sync_adamw_and_collective_order(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(async_window_ddp_worker, args=(str(Path(directory) / "async-window"),),
                                  nprocs=2, join=True)

    def test_prepared_tasks_preserve_global_adamw(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(window_ddp_worker, args=(str(Path(directory) / "prepared-window"), False, True),
                                  nprocs=2, join=True)

    def test_deferred_metrics_preserve_global_adamw(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(window_ddp_worker, args=(str(Path(directory) / "deferred-window"), True),
                                  nprocs=2, join=True)

    def test_window_micro_partitions_match_global_adamw(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(window_ddp_worker, args=(str(Path(directory) / "window"),), nprocs=2, join=True)

    def test_bucket_views_survive_zeroing_and_no_sync_without_changing_gradients(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(ddp_worker, args=(str(Path(directory) / "rendezvous"), True), nprocs=2, join=True)

    def test_two_ranks_match_global_batch_with_missing_modalities(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(ddp_worker, args=(str(Path(directory) / "rendezvous"),), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
