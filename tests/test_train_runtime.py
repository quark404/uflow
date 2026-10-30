import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from juice.train.config import TrainConfig
from juice.train.profiling import check_cuda_headroom
from juice.train.trainer import runtime_stop_reason, train, training_summary


class TrainRuntimeTests(unittest.TestCase):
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
        from juice.train.profiling import StepProfiler

        profiler = StepProfiler(False, torch.device("cuda"))
        with patch("torch.cuda.Event") as event:
            with profiler.phase("forward"):
                pass
            event.assert_not_called()
        self.assertEqual(profiler.results(), {})

    def test_batch_wait_profiling_preserves_samples_and_attributes_domains(self):
        from juice.train.profiling import StepProfiler

        batches = [{"domain": "vqa", "items": [1]}, {"domain": "trajectory", "items": [2]}]
        iterator = iter(batches)
        profiler = StepProfiler(True, torch.device("cpu"))
        with patch("juice.train.profiling.time.perf_counter", side_effect=[1., 1.25, 2., 2.75]):
            for batch in batches:
                self.assertIs(profiler.next_batch(iterator), batch)
        self.assertEqual(profiler.results(), {"cpu_data_wait_seconds": 1.,
                                             "cpu_data_wait_vqa_seconds": .25,
                                             "cpu_data_wait_trajectory_seconds": .75})
        with self.assertRaises(StopIteration):
            profiler.next_batch(iterator)

    def test_disabled_batch_profiling_does_not_time_or_copy_samples(self):
        from juice.train.profiling import StepProfiler

        batch = {"domain": "vqa", "items": [1]}
        profiler = StepProfiler(False, torch.device("cpu"))
        with patch("juice.train.profiling.time.perf_counter") as timer:
            self.assertIs(profiler.next_batch(iter([batch])), batch)
            timer.assert_not_called()
        self.assertEqual(profiler.results(), {})

    def test_batch_profiling_accepts_non_mixed_batches(self):
        from juice.train.profiling import StepProfiler

        profiler = StepProfiler(True, torch.device("cpu"))
        with patch("juice.train.profiling.time.perf_counter", side_effect=[0., .5]):
            self.assertEqual(profiler.next_batch(iter([[1, 2]])), [1, 2])
        self.assertEqual(profiler.results(), {"cpu_data_wait_seconds": .5})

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
        config = TrainConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml")
        with patch("torch.cuda.init", side_effect=AssertionError("dry-run must not initialize CUDA")), \
                patch("torch.load", side_effect=AssertionError("dry-run must not load weights")):
            summary = training_summary(config, 32)
            fewer_gpus = training_summary(replace(config, batch_size=128), 8)
        self.assertEqual(summary["parameter_count"], 3_112_149_408)
        self.assertEqual(summary["parameter_bytes"], 3_112_149_408 * 4)
        self.assertEqual(summary["minimum_model_state_bytes_per_rank"], 3_112_149_408 * 24)
        self.assertEqual(summary["minimum_model_state_bytes_per_rank"], fewer_gpus["minimum_model_state_bytes_per_rank"])
        self.assertFalse(summary["hardware_validated"])
        self.assertEqual(summary["world_size"], 32)
        self.assertEqual(summary["global_batch_size"], 512)
        self.assertIsNone(config.init_from)
        self.assertEqual(config.save_keep, 1)
        self.assertEqual(config.ckpt_milestones, [])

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
        config = TrainConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs/vla/mixed_vqa_abc130k_debug.yaml")
        with patch.dict(os.environ, {"WORLD_SIZE": "4"}), \
                patch("juice.train.trainer.dist.is_initialized", return_value=False), \
                patch("torch.load") as load, patch("torch.cuda.set_device") as cuda, \
                patch("juice.train.trajectory_data.validate_training_sources") as data:
            with self.assertRaisesRegex(ValueError, "batch_size"):
                train(config, resume="unused.pt")
        load.assert_not_called()
        cuda.assert_not_called()
        data.assert_not_called()

    def test_existing_process_group_sets_batch_validation_world_size(self):
        config = TrainConfig(run_name="test", batch_size=2, micro_batch_size=1, grad_accum_steps=2)
        with patch.dict(os.environ, {"WORLD_SIZE": "1"}), \
                patch("juice.train.trainer.dist.is_initialized", return_value=True), \
                patch("juice.train.trainer.dist.get_world_size", return_value=4), \
                patch("torch.load") as load, self.assertRaisesRegex(ValueError, "GPUs 4"):
            train(config, resume="unused.pt")
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
