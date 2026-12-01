"""Training runtime checks. Last modified: 2026-12-01."""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from juice.training.config import TrainConfig
from juice.training.monitoring.profiling import check_cuda_headroom
from juice.training.engine import build_model, micro_step_loss, runtime_stop_reason, train, training_summary
from tests.helpers import vla as flow_fixtures


class TrainRuntimeTests(unittest.TestCase):
    def test_posttrain_preserves_unused_objective_embeddings(self):
        cfg = TrainConfig(run_name="posttrain", action_dim=16, state_dim=16, hidden_size=32,
                          depth=1, num_heads=2, head_dim=16, num_objectives=17, use_objective_embedding=True,
                          vla_tasks={"action_policy": 0.6, "world_model_no_language": 0.1})
        model = build_model(cfg)
        self.assertEqual(model.objective_embed.num_embeddings, 17)
        with self.assertRaisesRegex(ValueError, "num_objectives"):
            build_model(replace(cfg, num_objectives=12))

    def test_posttrain_starts_fresh_optimizer_and_emas(self):
        copies, optimizers = [], []
        initial = flow_fixtures.model()
        real_deepcopy = copy.deepcopy

        class CPUTorch:
            cuda = Mock()

            def __getattr__(self, name):
                return getattr(torch, name)

            def device(self, *args):
                return torch.device("cpu")

        cpu_torch = CPUTorch()

        def clone(model):
            result = real_deepcopy(model)
            copies.append(result)
            return result

        def raw_weights(model, cfg, contract, path, *, payload):
            self.assertTrue(cfg.use_objective_embedding)
            self.assertEqual(cfg.num_objectives, 17)
            self.assertTrue(payload["architecture"]["use_task_embedding"])
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.fill_(3.)

        def optimizer(parameters, **kwargs):
            kwargs.pop("fused")
            result = torch.optim.AdamW(parameters, **kwargs)
            optimizers.append(result)
            return result

        with tempfile.TemporaryDirectory() as directory:
            cfg = TrainConfig(run_name="posttrain", output_dir=directory, action_dim=3,
                              batch_size=1, micro_batch_size=1, grad_accum_steps=1, num_steps=1,
                              posttrain_from="checkpoint.pt", compile_model=False, tensorboard=False)
            with patch.dict(os.environ, {}, clear=True), \
                    patch("juice.training.engine.torch", cpu_torch), \
                    patch.object(cpu_torch, "load", return_value={"architecture": {
                        "action_dim": 3, "use_task_embedding": True, "num_objectives": 17},
                        "model": {}}, create=True), \
                    patch("juice.training.engine.build_model", return_value=initial), \
                    patch("juice.training.engine.load_posttrain_weights", side_effect=raw_weights), \
                    patch("juice.training.engine.copy", SimpleNamespace(deepcopy=clone)), \
                    patch.object(cpu_torch, "optim", SimpleNamespace(AdamW=optimizer), create=True), \
                    patch("juice.dataloader.vla.make_vla_loader", return_value=[{}]) as loader, \
                    contextlib.redirect_stdout(io.StringIO()):
                train(cfg, max_steps=0)
            self.assertEqual(len(copies), 2)
            for ema in copies:
                torch.testing.assert_close(ema.state_dict(), initial.state_dict())
            self.assertFalse(optimizers[0].state)
            self.assertEqual(loader.call_args.kwargs["resume_key"], 0)
            saved_config = json.loads((Path(directory) / "posttrain/config.json").read_text())
            self.assertTrue(saved_config["use_objective_embedding"])
            self.assertEqual(saved_config["num_objectives"], 17)
            self.assertEqual(json.loads((Path(directory) / "posttrain/result.json").read_text())["step"], 0)

    def test_compiled_cudnn_rejects_torch_27_before_data_preparation(self):
        cfg = TrainConfig(run_name="runtime-check", batch_size=512,
                          compile_model=True, mmrit_sdpa_backend="cudnn")
        for version, compile_model, backend, blocked in (
            ("2.7.1+cu128", True, "cudnn", True),
            ("2.8.0+cu128", True, "cudnn", False),
            ("2.7.1+cu128", False, "cudnn", False),
            ("2.7.1+cu128", True, "auto", False),
        ):
            cfg.compile_model, cfg.mmrit_sdpa_backend = compile_model, backend
            with self.subTest(version=version, compile_model=compile_model, backend=backend), \
                    patch.dict(os.environ, {}, clear=True), \
                    patch("juice.training.engine.torch.__version__", version), \
                    patch("juice.training.engine.check_tensorboard_available", side_effect=ValueError("reached setup")):
                message = "PyTorch 2.7" if blocked else "reached setup"
                with self.assertRaisesRegex((RuntimeError, ValueError), message):
                    train(cfg)

    def test_deferred_metrics_dispatch_requires_window_and_preserves_default(self):
        cfg = flow_fixtures.config("action_policy")
        cfg.action_dim, cfg.mixed_training, cfg.mixed_defer_metrics = 3, True, True
        normalization = torch.ones(3)
        with patch("juice.training.engine.torch.autocast", return_value=contextlib.nullcontext()), \
                patch("juice.training.objectives.vla.vla_flow_loss", return_value=(torch.tensor(1.), {})) as objective:
            with self.assertRaisesRegex(ValueError, "window normalization"):
                micro_step_loss(None, {}, cfg)
            objective.assert_not_called()
            micro_step_loss(None, {}, cfg, loss_normalization=normalization)
            self.assertFalse(objective.call_args.kwargs["reduce_metrics"])
            self.assertIs(objective.call_args.kwargs["loss_normalization"], normalization)

    def test_loss_preserves_default_metric_collectives(self):
        cfg = flow_fixtures.config("action_policy")
        cfg.action_dim = 3
        encoded = flow_fixtures.batch()
        for normalization in (None, torch.ones(3)):
            with self.subTest(normalization=normalization), \
                    patch("juice.training.engine.torch.autocast", return_value=contextlib.nullcontext()), \
                    patch("juice.training.objectives.vla.vla_flow_loss", return_value=(torch.tensor(1.), {})) as objective:
                micro_step_loss(None, encoded, cfg, loss_normalization=normalization)
                self.assertNotIn("reduce_metrics", objective.call_args.kwargs)
                self.assertNotIn("task_metadata", objective.call_args.kwargs)
                self.assertIs(objective.call_args.kwargs["loss_normalization"], normalization)

    def test_resume_restores_adamw_after_backward_without_changing_updates_or_ema(self):
        torch.manual_seed(17)
        initial = flow_fixtures.model()
        initial = type(initial)(replace(initial.cfg, use_objective_embedding=True))
        seed_optimizer = torch.optim.AdamW(initial.parameters(), lr=.002)
        for parameter in initial.parameters():
            parameter.grad = torch.full_like(parameter, .1)
        seed_optimizer.step()
        seed_optimizer.zero_grad(set_to_none=True)
        for state in seed_optimizer.state.values():
            state['step'].fill_(100)
        payload = {'step': 100, 'model': initial.state_dict(),
                   'ema': {name: value + .05 for name, value in initial.state_dict().items()},
                   'ema_fast': {name: value - .05 for name, value in initial.state_dict().items()},
                   'optimizer': seed_optimizer.state_dict(), 'architecture': initial.cfg.to_dict(),
                   'loss_reduction': 'micro_v1'}
        del payload['architecture']['use_objective_embedding']
        results = []
        with tempfile.TemporaryDirectory() as directory:
            for eager in (True, False):
                events, optimizers = [], []
                snapshot = copy.deepcopy(payload)
                if eager:
                    snapshot['optimizer'] = None

                class TrackingAdamW(torch.optim.AdamW):
                    def __init__(self, *args, **kwargs):
                        kwargs.pop('fused')
                        super().__init__(*args, **kwargs)
                        optimizers.append(self)
                        if eager:
                            self.load_state_dict(copy.deepcopy(payload['optimizer']))

                    def load_state_dict(self, state):
                        events.append('restore')
                        return super().load_state_dict(state)

                    def step(self, *args, **kwargs):
                        events.append('update')
                        return super().step(*args, **kwargs)

                class CPUTorch:
                    cuda = Mock()
                    optim = SimpleNamespace(AdamW=TrackingAdamW)

                    def __getattr__(self, name):
                        return getattr(torch, name)

                    def device(self, *args):
                        return torch.device('cpu')

                cpu_torch = CPUTorch()
                cpu_torch.cuda.max_memory_allocated.return_value = 0
                cpu_torch.cuda.max_memory_reserved.return_value = 0

                def loss(model, encoded, config, **kwargs):
                    events.append('forward')
                    if not eager and events.count('forward') <= config.grad_accum_steps:
                        self.assertFalse(optimizers[0].state)
                    value = sum(parameter.square().sum() for parameter in model.parameters())
                    value.register_hook(lambda gradient: events.append('backward'))
                    return value, {'loss': value.detach()}

                cfg = TrainConfig(run_name=f'resume-{eager}', output_dir=directory, action_dim=3,
                                  action_horizon=5, batch_size=16, micro_batch_size=4, grad_accum_steps=4,
                                  num_steps=102, compile_model=False, vla_tasks={'joint_lva': 1.})
                with patch.dict(os.environ, {}, clear=True), \
                        patch('juice.training.engine.torch', cpu_torch), \
                        patch('juice.training.engine.torch.load', return_value=snapshot), \
                        patch('juice.training.engine.build_model', side_effect=lambda *args: copy.deepcopy(initial)), \
                        patch('juice.training.engine.micro_step_loss', side_effect=loss), \
                        patch('juice.dataloader.vla.make_vla_loader', return_value=[{}] * 8), \
                        contextlib.redirect_stdout(io.StringIO()):
                    train(cfg, resume='fixture.pt')
                expected_prefix = ['restore'] if eager else ['forward', 'backward'] * 4 + ['restore']
                self.assertEqual(events[:len(expected_prefix)], expected_prefix)
                self.assertEqual(events.count('restore'), 1)
                self.assertEqual(events.count('update'), 2)
                saved_config = json.loads((Path(directory) / cfg.run_name / 'config.json').read_text())
                self.assertTrue(saved_config['use_objective_embedding'])
                self.assertEqual(saved_config['num_objectives'], initial.cfg.num_objectives)
                result = torch.load(Path(directory) / cfg.run_name / 'checkpoints/checkpoint_000102.pt',
                                    weights_only=True)
                results.append(result)
                self.assertEqual(result['step'], 102)
                for state in result['optimizer']['state'].values():
                    self.assertEqual(state['step'].item(), 102)
            for key in ('model', 'ema', 'ema_fast', 'optimizer'):
                torch.testing.assert_close(results[0][key], results[1][key], rtol=0, atol=0)

    def test_disabled_headroom_check_does_not_query_cuda(self):
        with patch("torch.cuda.mem_get_info") as memory:
            check_cuda_headroom(torch.device("cuda", 0), 0)
        memory.assert_not_called()

    def test_headroom_check_accepts_required_memory(self):
        device = torch.device("cuda", 2)
        with patch("torch.cuda.mem_get_info", return_value=(94 * 1024 ** 3, 96 * 1024 ** 3)) as memory:
            check_cuda_headroom(device, 94)
        memory.assert_called_once_with(device)

    def test_headroom_check_rejects_occupied_gpu(self):
        with patch("torch.cuda.mem_get_info", return_value=(43 * 1024 ** 3, 96 * 1024 ** 3)):
            with self.assertRaisesRegex(RuntimeError, "after data preparation"):
                check_cuda_headroom(torch.device("cuda", 0), 94)

    def test_headroom_check_rejects_invalid_threshold(self):
        for minimum in (-1, float("inf"), float("nan")):
            with self.subTest(minimum=minimum), patch("torch.cuda.mem_get_info") as memory:
                with self.assertRaises(ValueError):
                    check_cuda_headroom(torch.device("cuda", 0), minimum)
                memory.assert_not_called()

    def test_disabled_profiler_does_not_create_cuda_events(self):
        from juice.training.monitoring.profiling import StepProfiler

        profiler = StepProfiler(False, torch.device("cuda"))
        with patch("torch.cuda.Event") as event:
            with profiler.phase("forward"):
                pass
            event.assert_not_called()
        self.assertEqual(profiler.results(), {})

    def test_batch_wait_profiling_preserves_samples_and_attributes_domains(self):
        from juice.training.monitoring.profiling import StepProfiler

        batches = [{"domain": "vqa", "items": [1]}, {"domain": "trajectory", "items": [2]}]
        iterator = iter(batches)
        profiler = StepProfiler(True, torch.device("cpu"))
        with patch("juice.training.monitoring.profiling.time.perf_counter", side_effect=[1., 1.25, 2., 2.75]):
            for batch in batches:
                self.assertIs(profiler.next_batch(iterator), batch)
        self.assertEqual(profiler.results(), {"cpu_data_wait_seconds": 1.,
                                             "cpu_data_wait_vqa_seconds": .25,
                                             "cpu_data_wait_trajectory_seconds": .75})
        with self.assertRaises(StopIteration):
            profiler.next_batch(iterator)

    def test_disabled_batch_profiling_does_not_time_or_copy_samples(self):
        from juice.training.monitoring.profiling import StepProfiler

        batch = {"domain": "vqa", "items": [1]}
        profiler = StepProfiler(False, torch.device("cpu"))
        with patch("juice.training.monitoring.profiling.time.perf_counter") as timer:
            self.assertIs(profiler.next_batch(iter([batch])), batch)
            timer.assert_not_called()
        self.assertEqual(profiler.results(), {})

    def test_batch_profiling_accepts_non_mixed_batches(self):
        from juice.training.monitoring.profiling import StepProfiler

        profiler = StepProfiler(True, torch.device("cpu"))
        with patch("juice.training.monitoring.profiling.time.perf_counter", side_effect=[0., .5]):
            self.assertEqual(profiler.next_batch(iter([[1, 2]])), [1, 2])
        self.assertEqual(profiler.results(), {"cpu_data_wait_seconds": .5})

    def test_log_clock_counts_only_batch_fetch_without_detailed_profiling(self):
        from juice.training.monitoring.profiling import StepProfiler

        profiler = StepProfiler(False, torch.device("cpu"), track_data_wait=True)
        trajectory = {"domain": "trajectory", "items": [{"_data_profile": "not inspected"}]}
        vqa = {"domain": "vqa", "items": []}
        batches = iter((trajectory, vqa))
        with patch("juice.training.monitoring.profiling.time.perf_counter", side_effect=[2., 2.25, 30., 30.5]):
            self.assertIs(profiler.next_batch(batches, mixed=True), trajectory)
            self.assertIs(profiler.next_batch(batches, mixed=True), vqa)
        self.assertEqual(profiler.data_wait_s, .75)
        self.assertEqual(profiler.domain_wait_s, {"trajectory": .25, "vqa": .5})
        self.assertEqual(profiler.data_samples, [])
        self.assertEqual(profiler.results(), {})

    def test_usage_max_keeps_domains_independent_and_resolves_rank_ties(self):
        from juice.training.monitoring.metrics import step_usage

        profiler = SimpleNamespace(data_wait_s=1., domain_wait_s={"vqa": .5, "trajectory": .5})

        def cross_rank_max(usage, *, op):
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            self.assertEqual(usage.tolist(), [2., 1., .5, .5, 2.5, 1., 0., 0.])
            usage.copy_(torch.tensor([3., 2., 1.5, 2., 3., 1., 2., 2.]))

        with patch("juice.training.monitoring.metrics.process_rss_gib", return_value=2.5), \
                patch("juice.training.monitoring.metrics.dist.all_reduce", side_effect=cross_rank_max) as reduce:
            record = step_usage(profiler, 2., 1., "cpu", 0, 3)
            reduce.assert_called_once()
        self.assertEqual(record, {"last_step_seconds": 3., "peak_allocated_gib": 2., "data_wait_s": 2.,
                                  "data_wait_vqa_s": 1.5, "data_wait_trajectory_s": 2., "data_wait_max_rank": 1,
                                  "rss_max_gib": 3., "rss_rank0_gib": 2.5})

    def test_runtime_validation(self):
        for values in ({"max_runtime_seconds": 0}, {"max_runtime_seconds": float("inf")},
                       {"checkpoint_reserve_seconds": -1}, {"max_runtime_seconds": 300},
                       {"save_keep": 0}, {"ckpt_every": 0}, {"log_every": 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrainConfig(run_name="test", **values)

    def test_deadline_and_stop_request(self):
        config = TrainConfig(run_name="test", max_runtime_seconds=1000, checkpoint_reserve_seconds=100)
        self.assertIsNone(runtime_stop_reason(config, 899, False))
        self.assertEqual(runtime_stop_reason(config, 900, False), "time_budget")
        self.assertEqual(runtime_stop_reason(config, 5, True), "stop_file")
        self.assertIsNone(runtime_stop_reason(TrainConfig(run_name="test"), 100000, False))

    def test_full_mixed_recipe_preserves_backbone_and_unsharded_state(self):
        config = TrainConfig.from_yaml(Path(__file__).resolve().parents[2] / "deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml")
        with patch("torch.cuda.init", side_effect=AssertionError("dry-run must not initialize CUDA")), \
                patch("torch.load", side_effect=AssertionError("dry-run must not load weights")):
            summary = training_summary(config, 32)
            fewer_gpus = training_summary(replace(config, batch_size=128), 8)
        self.assertEqual(summary["parameter_count"], 3_112_126_112)
        self.assertEqual(summary["parameter_bytes"], 3_112_126_112 * 4)
        self.assertEqual(summary["minimum_model_state_bytes_per_rank"], 3_112_126_112 * 24)
        self.assertEqual(summary["minimum_model_state_bytes_per_rank"], fewer_gpus["minimum_model_state_bytes_per_rank"])
        self.assertFalse(summary["hardware_validated"])
        self.assertEqual(summary["world_size"], 32)
        self.assertEqual(summary["global_batch_size"], 512)
        self.assertEqual(summary["num_steps"], config.num_steps)
        self.assertEqual(summary["planned_samples"], 512 * config.num_steps)
        self.assertIsNone(config.init_from)
        self.assertEqual(config.save_keep, 1)
        self.assertEqual(config.ckpt_milestones, [])

    def test_posttrain_dry_run_does_not_guess_checkpoint_parameters(self):
        cfg = TrainConfig(run_name="posttrain", action_dim=3, posttrain_from="checkpoint.pt",
                          batch_size=1, micro_batch_size=1, grad_accum_steps=1)
        with patch("torch.load", side_effect=AssertionError("dry-run must not load weights")):
            summary = training_summary(cfg, 1)
            explicit_count = training_summary(replace(cfg, num_objectives=17), 1)
        self.assertTrue(summary["checkpoint_architecture_unresolved"])
        self.assertIsNone(summary["parameter_count"])
        self.assertIsNone(summary["parameter_bytes"])
        self.assertIsNone(summary["minimum_model_state_bytes_per_rank"])
        self.assertTrue(explicit_count["checkpoint_architecture_unresolved"])
        self.assertIsNone(explicit_count["parameter_count"])

    def test_batch_dimensions_must_be_positive_integers(self):
        for name in ("batch_size", "micro_batch_size", "grad_accum_steps", "num_steps"):
            for value in (0, -1, True, 1.5, None):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    TrainConfig(run_name="test", **{name: value})

    def test_global_batch_validation_is_hardware_independent(self):
        for world_size in (1, 4, 8, 32):
            config = TrainConfig(run_name="test", batch_size=world_size * 8,
                                 micro_batch_size=2, grad_accum_steps=4)
            config.validate_batch_size(world_size)
            with self.assertRaisesRegex(ValueError, "batch_size"):
                config.validate_batch_size(world_size + 1)
        for invalid in (0, -1, True, 1.5):
            with self.subTest(world_size=invalid), self.assertRaisesRegex(ValueError, "world_size"):
                config.validate_batch_size(invalid)

    def test_invalid_batch_fails_before_checkpoint_data_or_cuda(self):
        config = TrainConfig(run_name="test", batch_size=2, micro_batch_size=1, grad_accum_steps=2)
        with patch.dict(os.environ, {"WORLD_SIZE": "4"}), \
                patch("juice.training.engine.dist.is_initialized", return_value=False), \
                patch("torch.load") as load, patch("torch.cuda.set_device") as cuda, \
                patch("juice.dataloader.trajectory.loader.validate_training_sources") as data:
            with self.assertRaisesRegex(ValueError, "batch_size"):
                train(config, resume="unused.pt")
        load.assert_not_called()
        cuda.assert_not_called()
        data.assert_not_called()

    def test_existing_process_group_sets_batch_validation_world_size(self):
        config = TrainConfig(run_name="test", batch_size=2, micro_batch_size=1, grad_accum_steps=2)
        with patch.dict(os.environ, {"WORLD_SIZE": "1"}), \
                patch("juice.training.engine.dist.is_initialized", return_value=True), \
                patch("juice.training.engine.dist.get_world_size", return_value=4), \
                patch("torch.load") as load, self.assertRaisesRegex(ValueError, "GPUs 4"):
            train(config, resume="unused.pt")
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
