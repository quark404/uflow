"""GC maintenance and profiling regression tests. Last modified: 2026-11-30."""

import contextlib
import gc
import io
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from juice.training.config import TrainConfig
from juice.training.monitoring.profiling import GCExperiment
from juice.training.engine import train
from tests.helpers.mixed_training import MixedDataTestCase, cpu_training


class TrainGCTests(unittest.TestCase):
    def config(self, **changes):
        return TrainConfig(run_name="test", num_steps=500, profile_steps=500, profile_tail=True, **changes)

    def test_config_is_explicit_and_allows_production_gc(self):
        config = TrainConfig(run_name="test")
        self.assertEqual(config.gc_after_first_step, "off")
        self.assertFalse(config.profile_gc_objects)
        for changes in ({"gc_after_first_step": None}, {"gc_after_first_step": "disable"},
                        {"profile_gc_objects": 1}, {"profile_gc_objects": True, "num_steps": 100}):
            values = {"num_steps": 500, "profile_steps": 500, "profile_tail": True} | changes
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                TrainConfig(run_name="test", **values)
        for mode in ("off", "collect", "freeze"):
            self.config(gc_after_first_step=mode, profile_gc_objects=True)
            prod = TrainConfig(run_name="test", gc_after_first_step=mode, profile_tail=False)
            self.assertEqual(prod.gc_after_first_step, mode)

    def test_collect_runs_once_and_keeps_default_policy(self):
        enabled, thresholds = gc.isenabled(), gc.get_threshold()
        synchronize = Mock()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                patch("juice.training.monitoring.profiling.gc.collect", return_value=7) as collect, \
                patch("juice.training.monitoring.profiling.gc.freeze") as freeze:
            with GCExperiment(Path(directory), 1, "collect", synchronize=synchronize) as experiment:
                experiment.after_step(1)
                experiment.after_step(2)
                experiment.after_step(500, final=True)
            collect.assert_called_once_with(2)
            self.assertEqual(synchronize.call_count, 2)
            freeze.assert_not_called()
            rows = [json.loads(line) for line in (Path(directory) / "gc_experiment_rank1.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["event"], rows[0]["collected"], rows[0]["step"]), ("gc_maintenance", 7, 1))
            self.assertTrue(experiment.stream.closed)
        self.assertEqual((gc.isenabled(), gc.get_threshold()), (enabled, thresholds))

    def test_freeze_is_restored_on_exception(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                patch("juice.training.monitoring.profiling.gc.get_freeze_count", return_value=0), \
                patch("juice.training.monitoring.profiling.gc.collect", return_value=3), \
                patch("juice.training.monitoring.profiling.gc.freeze") as freeze, \
                patch("juice.training.monitoring.profiling.gc.unfreeze") as unfreeze:
            with self.assertRaisesRegex(RuntimeError, "failure"):
                with GCExperiment(Path(directory), 0, "freeze") as experiment:
                    experiment.after_step(1)
                    self.assertTrue(experiment.frozen)
                    raise RuntimeError("failure")
            freeze.assert_called_once()
            unfreeze.assert_called_once()
            self.assertFalse(experiment.frozen)
            self.assertTrue(experiment.stream.closed)

    def test_existing_frozen_objects_are_not_modified(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("juice.training.monitoring.profiling.gc.get_freeze_count", return_value=1), \
                patch("juice.training.monitoring.profiling.gc.unfreeze") as unfreeze:
            with self.assertRaisesRegex(RuntimeError, "initially unfrozen"):
                GCExperiment(Path(directory), 0, "freeze")
            self.assertEqual(list(Path(directory).iterdir()), [])
            unfreeze.assert_not_called()

    def test_census_records_only_types_and_restores_enabled_state(self):
        enabled = gc.isenabled()
        try:
            for initially_enabled in (True, False):
                gc.enable() if initially_enabled else gc.disable()
                with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                        patch("juice.training.monitoring.profiling.gc.get_objects", return_value=[{}, [], []]):
                    with GCExperiment(Path(directory), 0, "off", census=True) as experiment:
                        experiment.after_step(1)
                        experiment.after_step(100)
                        experiment.after_step(2000, final=True)
                    rows = [json.loads(line) for line in (Path(directory) / "gc_experiment_rank0.jsonl").read_text().splitlines()]
                    self.assertEqual([row["step"] for row in rows], [0, 1, 100, 2000])
                    self.assertEqual(rows[0]["tracked_objects"], 3)
                    self.assertEqual(rows[0]["types"], [{"type": "builtins.list", "count": 2},
                                                       {"type": "builtins.dict", "count": 1}])
                    self.assertTrue(all(row["diagnostic_only"] for row in rows))
                self.assertEqual(gc.isenabled(), initially_enabled)
        finally:
            gc.enable() if enabled else gc.disable()

    def test_census_failure_closes_file_and_restores_gc(self):
        enabled = gc.isenabled()
        with tempfile.TemporaryDirectory() as directory:
            experiment = GCExperiment(Path(directory), 0, "off", census=True)
            with patch("juice.training.monitoring.profiling.gc.get_objects", side_effect=RuntimeError("failure")):
                with self.assertRaisesRegex(RuntimeError, "failure"):
                    experiment.__enter__()
            self.assertTrue(experiment.stream.closed)
        self.assertEqual(gc.isenabled(), enabled)

    def test_gc_interventions_reject_resume_before_data_or_cuda(self):
        config = self.config(gc_after_first_step="collect")
        config.batch_size = config.micro_batch_size * config.grad_accum_steps
        with patch.dict(os.environ, {}, clear=True), patch(
                "juice.training.engine.torch.load", return_value={"step": 100}), \
                patch("juice.training.engine.torch.cuda.set_device") as set_device:
            with self.assertRaisesRegex(ValueError, "fresh training"):
                train(config, resume="checkpoint.pt")
            set_device.assert_not_called()

    def test_real_freeze_preserves_torch_values_rng_and_cleans_up(self):
        program = """
import contextlib, copy, gc, io, tempfile
from pathlib import Path
import torch
from juice.training.monitoring.profiling import GCExperiment
torch.set_num_threads(1)
torch.manual_seed(42)
model = torch.nn.Linear(4, 2)
optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
model(torch.ones(2, 4)).sum().backward()
optimizer.step()
state = {name: value.detach().clone() for name, value in model.state_dict().items()}
gradients = [parameter.grad.clone() for parameter in model.parameters()]
rng = torch.get_rng_state().clone()
reference = copy.deepcopy(model)
reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=.001)
reference_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
enabled, thresholds = gc.isenabled(), gc.get_threshold()
with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
    with GCExperiment(Path(directory), 0, "freeze") as experiment:
        experiment.after_step(1)
        assert gc.get_freeze_count() > 0
        torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
        torch.testing.assert_close([parameter.grad for parameter in model.parameters()], gradients, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), rng)
        for update in range(3):
            for network, optim in ((model, optimizer), (reference, reference_optimizer)):
                optim.zero_grad(set_to_none=True)
                network(torch.ones(2, 4)).square().mean().backward()
                optim.step()
            torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(
                [parameter.grad for parameter in model.parameters()],
                [parameter.grad for parameter in reference.parameters()], rtol=0, atol=0)
assert gc.get_freeze_count() == 0
assert (gc.isenabled(), gc.get_threshold()) == (enabled, thresholds)
"""
        subprocess.run([sys.executable, "-c", program], check=True, timeout=60)


class GCTrainingTests(MixedDataTestCase):
    def test_full_training_path_preserves_model_ema_optimizer_and_checkpoints(self):
        import torch

        snapshots = []
        for mode in ("off", "collect", "freeze"):
            config = replace(self.cfg, output_dir=str(self.root / "runs"), run_name=f"gc_{mode}",
                             num_steps=500, profile_steps=500,
                             profile_tail=True, gc_after_first_step=mode, compile_model=False,
                             ckpt_every=4, save_checkpoints=True, seed=4242)
            with cpu_training(self.image_encoder, self.text_encoder), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    patch("juice.training.monitoring.profiling.faulthandler.dump_traceback_later"), \
                    patch("juice.training.monitoring.profiling.faulthandler.cancel_dump_traceback_later"):
                train(config, max_steps=4)
            directory = Path(config.output_dir) / config.run_name
            snapshots.append(torch.load(directory / "checkpoints/checkpoint_000004.pt", weights_only=True))
            if mode != "off":
                rows = [json.loads(line) for line in (directory / "gc_experiment_rank0.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 1)
                self.assertEqual((rows[0]["step"], rows[0]["mode"]), (1, mode))
            self.assertEqual(gc.get_freeze_count(), 0)
        for snapshot in snapshots[1:]:
            for key in ("model", "ema", "ema_fast", "optimizer"):
                torch.testing.assert_close(snapshot[key], snapshots[0][key], rtol=0, atol=0)

    def test_explicit_freeze_resume_preserves_training_state(self):
        import torch

        base = replace(self.cfg, output_dir=str(self.root / "runs"), run_name="source",
                       num_steps=500, profile_steps=500, profile_tail=True, compile_model=False,
                       ckpt_every=3, save_checkpoints=True, seed=4242)
        with cpu_training(self.image_encoder, self.text_encoder), \
                patch("juice.training.monitoring.profiling.faulthandler.dump_traceback_later"), \
                patch("juice.training.monitoring.profiling.faulthandler.cancel_dump_traceback_later"):
            train(base, max_steps=3)
            checkpoint = Path(base.output_dir) / base.run_name / "checkpoints/checkpoint_000003.pt"
            snapshots = []
            for mode in ("off", "freeze"):
                config = replace(base, run_name=f"resume_{mode}", gc_after_first_step=mode)
                with patch.dict(os.environ, {"JUICE_GC_RESUME_EXPERIMENT": "1"} if mode == "freeze" else {}):
                    train(config, resume=str(checkpoint), max_steps=3)
                directory = Path(config.output_dir) / config.run_name
                snapshots.append(torch.load(directory / "checkpoints/checkpoint_000006.pt", weights_only=True))
                if mode == "freeze":
                    rows = [json.loads(line) for line in
                            (directory / "gc_experiment_rank0.jsonl").read_text().splitlines()]
                    self.assertEqual([(row["step"], row["mode"]) for row in rows], [(4, "freeze")])
                self.assertEqual(gc.get_freeze_count(), 0)
        for key in ("model", "ema", "ema_fast", "optimizer"):
            torch.testing.assert_close(snapshots[0][key], snapshots[1][key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
