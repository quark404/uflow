"""Training tail diagnostics and opt-in config tests. Last modified: 2026-12-01."""

import contextlib
import copy
import gc
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import mock_open, patch

import torch

from juice.model.representations import SigLIP2Encoder, compile_siglip2_encoder
from juice.training.config import TrainConfig
from juice.training.monitoring import metrics, profiling
from juice.training.monitoring.profiling import StepProfiler, StepTailMonitor, StepTraceWindow
from juice.training.engine import micro_step_loss, update_ema
from juice.training.objectives.vla import vla_flow_loss
from tests.helpers import vla as fixtures


class TrainTailTests(unittest.TestCase):
    def test_siglip_compile_keeps_exact_frozen_features_across_batch_sizes(self):
        from torch._dynamo.utils import counters
        from transformers import SiglipVisionConfig, SiglipVisionModel

        with torch.random.fork_rng():
            torch.manual_seed(4242)
            encoder = SigLIP2Encoder.__new__(SigLIP2Encoder)
            torch.nn.Module.__init__(encoder)
            encoder.vision = SiglipVisionModel(SiglipVisionConfig(
                hidden_size=16, intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
                image_size=8, patch_size=4, attention_dropout=0.))
            encoder.eval().requires_grad_(False)
            compiled = compile_siglip2_encoder(encoder)
            initial = counters["stats"]["unique_graphs"]
            with torch.autocast("cpu", dtype=torch.bfloat16):
                for batch in (2, 5, 7, 2):
                    image = torch.rand(batch, 3, 8, 8).mul_(2).sub_(1).requires_grad_()
                    expected, actual = encoder(image), compiled(image)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertFalse(actual.requires_grad)
            self.assertEqual(counters["stats"]["unique_graphs"] - initial, 1)

    def test_rss_sampling_and_single_max_reduction(self):
        opened = mock_open(read_data="VmHWM:\t9000000 kB\nVmRSS:\t2097152 kB\n")
        with patch("builtins.open", opened):
            self.assertEqual(profiling.process_rss_gib(), 2.0)
        opened.assert_called_once_with("/proc/self/status")
        profiler = StepProfiler(False, torch.device("cpu"))

        def rank_max(usage, *, op):
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            usage[4] = 3.0
            usage[-1] = 0.75

        with patch.object(metrics, "process_rss_gib", return_value=2.0), \
                patch.object(metrics.dist, "all_reduce", side_effect=rank_max) as reduce, \
                patch.object(torch.cuda, "synchronize") as synchronize:
            stats = metrics.step_usage(profiler, 1., 4., "cpu", 0, 2)
        reduce.assert_called_once()
        synchronize.assert_not_called()
        self.assertEqual((stats["rss_max_gib"], stats["rss_rank0_gib"], stats["data_wait_max_rank"]),
                         (3.0, 2.0, 1))

    def test_trace_config_is_bounded_and_opt_in(self):
        self.assertEqual(TrainConfig(run_name="test").profile_trace_steps, 0)
        for steps in (-1, 9, True, 1.5):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                TrainConfig(run_name="test", profile_trace_steps=steps, profile_steps=500)
        with self.assertRaises(ValueError):
            TrainConfig(run_name="test", profile_trace_steps=4, profile_steps=103)
        with self.assertRaises(ValueError):
            TrainConfig(run_name="test", profile_trace_steps=4, profile_steps=500, num_steps=103)

    def test_cpu_trace_is_bounded_and_has_phase_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            with StepTraceWindow(Path(directory), 0, torch.device("cpu"), 2) as trace:
                with patch("torch.profiler.profile") as factory:
                    trace.begin_step(100)
                    factory.assert_not_called()
                    with trace.scope("disabled"):
                        pass
                for step in (101, 102):
                    trace.begin_step(step)
                    profiler = StepProfiler(True, torch.device("cpu"), trace=trace)
                    self.assertEqual(profiler.next_batch(iter([42])), 42)
                    with profiler.phase("model_forward"):
                        torch.ones(4).mul_(2)
                    trace.end_step(step)
                self.assertFalse(trace.active)
                trace.begin_step(103)
                self.assertFalse(trace.active)
            payload = json.loads((Path(directory) / "trace_rank0_steps101-102.json").read_text())
            names = {event["name"] for event in payload["traceEvents"] if "name" in event}
            self.assertIn("juice/model_forward", names)
            self.assertIn("juice/data_wait", names)
            self.assertNotIn("juice/disabled", names)

    def test_partial_trace_is_saved_on_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "failure"):
                with StepTraceWindow(Path(directory), 1, torch.device("cpu"), 4) as trace:
                    trace.begin_step(101)
                    with trace.scope("test"):
                        torch.ones(4)
                    raise ValueError("failure")
            self.assertFalse(trace.active)
            self.assertTrue((Path(directory) / "trace_rank1_steps101-101.json").is_file())

    def test_gpu_trace_rejects_cpu_only_activity(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("torch.profiler.supported_activities", return_value={torch.profiler.ProfilerActivity.CPU}):
            with StepTraceWindow(Path(directory), 0, torch.device("cuda"), 4) as trace:
                with self.assertRaisesRegex(RuntimeError, "CPU-only"):
                    trace.begin_step(101)
                self.assertFalse(trace.active)

    def test_configuration_is_opt_in(self):
        cfg = TrainConfig(run_name="test")
        self.assertFalse(cfg.profile_tail)
        self.assertFalse(cfg.ema_cache_parameters)
        self.assertFalse(cfg.compile_vision_encoder)
        for changes in ({"profile_tail": True}, {"profile_tail": 1, "profile_steps": 1},
                        {"ema_cache_parameters": "true"}, {"compile_vision_encoder": "true"},
                        {"compile_vision_encoder": True, "image_space": "webssl_dino"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                TrainConfig(run_name="test", **changes)
        TrainConfig(run_name="test", profile_tail=True, profile_steps=500, ema_cache_parameters=True)

    def test_production_optimizations_do_not_require_profiling(self):
        options = dict(gc_after_first_step="collect", mixed_pin_memory=True, mixed_non_blocking=True,
                       mixed_copy_stream=True, mixed_defer_metrics=True, trajectory_io_threads=12,
                       ddp_bucket_cap_mb=50, compile_vision_encoder=True)
        cfg = TrainConfig.from_yaml("deployment/5090/configs/v0_local_4gpu_smoke.yaml",
                                    profile_tail=False, profile_steps=0, **options)
        self.assertEqual({name: getattr(cfg, name) for name in options}, options)
        with self.assertRaisesRegex(ValueError, "profile_gc_objects"):
            TrainConfig.from_yaml("deployment/5090/configs/v0_local_4gpu_smoke.yaml",
                                  profile_tail=False, profile_steps=0, profile_gc_objects=True, **options)

    def test_gc_attribution_watchdog_cleanup_and_no_policy_change(self):
        thresholds, enabled, callbacks = gc.get_threshold(), gc.isenabled(), list(gc.callbacks)
        with tempfile.TemporaryDirectory() as directory, \
                patch("juice.training.monitoring.profiling.faulthandler.dump_traceback_later") as arm, \
                patch("juice.training.monitoring.profiling.faulthandler.cancel_dump_traceback_later") as cancel:
            monitor = StepTailMonitor(Path(directory), 1)
            with self.assertRaisesRegex(RuntimeError, "failure"), monitor:
                monitor.begin_step(1, watchdog=False)
                arm.assert_not_called()
                profiler = StepProfiler(True, torch.device("cpu"), monitor)
                monitor.microbatch = 3
                with profiler.phase("ema"), profiler.phase("ema_parameter_views", cuda=False):
                    monitor.gc_event("start", {"generation": 2})
                    monitor.gc_event("stop", {"generation": 2, "collected": 7, "uncollectable": 0})
                gc.collect(0)
                monitor.end_step()
                cancel.assert_not_called()
                monitor.begin_step(2)
                arm.assert_called_once_with(3, repeat=True, file=monitor.stacks)
                raise RuntimeError("failure")
            cancel.assert_called_once()
            self.assertTrue(monitor.stream.closed)
            self.assertTrue(monitor.stacks.closed)
            rows = [json.loads(line) for line in (Path(directory) / "tail_rank1.jsonl").read_text().splitlines()]
            event = next(row for row in rows if row["event"] == "tail_gc" and row["generation"] == 2)
            self.assertEqual((event["rank"], event["step"], event["microbatch"]), (1, 1, 3))
            self.assertEqual(event["phases"], ["ema", "ema_parameter_views"])
            self.assertEqual(event["collected"], 7)
            self.assertGreaterEqual(event["seconds"], 0)
            self.assertTrue(event["main_thread"])
            self.assertEqual([row["step"] for row in rows if row["event"] == "tail_step"], [1, 2])
            self.assertTrue(any(row["event"] == "tail_gc" and row["generation"] == 0 for row in rows))
            self.assertEqual(monitor.phases, [])
        self.assertEqual(gc.get_threshold(), thresholds)
        self.assertEqual(gc.isenabled(), enabled)
        self.assertEqual(gc.callbacks, callbacks)

    def test_tail_files_append_on_resume_and_phase_unwinds(self):
        with tempfile.TemporaryDirectory() as directory:
            for step in (1, 2):
                with StepTailMonitor(Path(directory), 0) as monitor:
                    monitor.begin_step(step, watchdog=False)
                    profiler = StepProfiler(True, torch.device("cpu"), monitor)
                    with self.assertRaises(ValueError), profiler.phase("model_forward"):
                        raise ValueError("test")
                    self.assertEqual(monitor.phases, [])
                    self.assertEqual(profiler.next_batch(iter([42])), 42)
                    self.assertIn("cpu_data_wait_seconds", profiler.results())
            rows = [json.loads(line) for line in (Path(directory) / "tail_rank0.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in rows if row["event"] == "tail_step"], [1, 2])

    def test_cached_ema_is_exact_across_optimizer_updates_and_restore(self):
        torch.manual_seed(17)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        for decay in (.99995, .9996):
            original, cached = copy.deepcopy(model), copy.deepcopy(model)
            parameter_lists = (list(cached.parameters()), list(model.parameters()))
            for step in range(20):
                optimizer.zero_grad(set_to_none=True)
                model(torch.ones(2, 4)).square().mean().backward()
                optimizer.step()
                gradients = [parameter.grad.clone() for parameter in model.parameters()]
                if step == 10:
                    state = {name: value + .1 for name, value in original.state_dict().items()}
                    original.load_state_dict(state)
                    cached.load_state_dict(state)
                update_ema(original, model, decay)
                profiler = None if step % 3 == 0 else StepProfiler(step % 3 == 1, torch.device("cpu"))
                update_ema(cached, model, decay, parameter_lists=parameter_lists, profiler=profiler)
                torch.testing.assert_close(original.state_dict(), cached.state_dict(), rtol=0, atol=0)
                torch.testing.assert_close([parameter.grad for parameter in model.parameters()], gradients, rtol=0, atol=0)
                self.assertTrue(all(parameter.grad is None for parameter in cached.parameters()))
                if profiler is not None and profiler.enabled:
                    self.assertEqual(set(profiler.results()), {
                        "cpu_ema_parameter_views_seconds", "cpu_ema_mul_seconds", "cpu_ema_add_seconds"})

    def test_profiled_loss_preserves_values_gradients_rng_and_collectives(self):
        network, encoded, cfg = fixtures.model(), fixtures.batch(), fixtures.config("action_policy")
        cfg.mixed_training = True
        results = []
        with patch("juice.training.objectives.vla.dist.is_initialized", return_value=True), \
                patch("juice.training.objectives.vla.dist.get_world_size", return_value=2), \
                patch("juice.training.objectives.vla.dist.all_reduce", side_effect=lambda tensor: tensor.mul_(2)) as reduce:
            for profiler in (None, StepProfiler(True, torch.device("cpu"))):
                network.zero_grad(set_to_none=True)
                torch.manual_seed(42)
                loss, metrics = vla_flow_loss(network, encoded, cfg, profiler=profiler)
                loss.backward()
                results.append((loss.detach(), metrics, torch.get_rng_state(),
                                [parameter.grad.clone() for parameter in network.parameters()]))
            self.assertEqual(reduce.call_count, 2)
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
        self.assertIn("cpu_model_forward_seconds", profiler.results())
        self.assertIn("cpu_metrics_reduce_seconds", profiler.results())

    def test_micro_step_dispatch_keeps_default_and_forwards_opt_in(self):
        cfg = fixtures.config("action_policy")
        cfg.action_dim = 3
        profiler = StepProfiler(True, torch.device("cpu"))
        with patch("juice.training.engine.torch.autocast", return_value=contextlib.nullcontext()), \
                patch("juice.training.objectives.vla.vla_flow_loss", return_value=(torch.tensor(1.), {})) as objective:
            micro_step_loss(None, {}, cfg)
            self.assertNotIn("profiler", objective.call_args.kwargs)
            micro_step_loss(None, {}, cfg, profiler=profiler)
            self.assertIs(objective.call_args.kwargs["profiler"], profiler)


if __name__ == "__main__":
    unittest.main()
