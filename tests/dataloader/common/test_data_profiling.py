"""Data profiling configuration and instrumentation. Last modified: 2026-12-01."""

import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import torch

from juice.dataloader.common.profiling import (
    attach_data_timings, captured_data_call, data_phase, image_read_details, merge_data_timings, sample_timings,
)
from juice.training.config import TrainConfig
from juice.training.monitoring.profiling import StepProfiler


class DataProfilingTests(unittest.TestCase):
    def test_thread_timings_merge_without_changing_parent_total(self):
        def read(frame):
            with data_phase("read"):
                image_read_details(frame=frame)
            return frame

        with sample_timings(True, image_io=True) as timings, ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(copy_context().run, captured_data_call, read, frame) for frame in (3, 0)]
            for frame, future in zip((3, 0), futures):
                result, child = future.result()
                self.assertEqual(result, frame)
                merge_data_timings(child)
            self.assertNotIn("sample_total_seconds", timings)
        self.assertEqual([row["frame"] for row in timings["image_reads"]], [3, 0])
        self.assertGreaterEqual(timings["read_seconds"], 0)
        self.assertIn("sample_total_seconds", timings)
        with sample_timings(True) as ordinary:
            image_read_details(frame=0)
        self.assertNotIn("image_reads", ordinary)

    def test_slow_unsampled_records_are_kept_and_fast_ones_are_not(self):
        for sampled, seconds, expected in ((False, .1, False), (False, .25, True), (True, .01, True)):
            with self.subTest(sampled=sampled, seconds=seconds):
                item = {}
                attach_data_timings(item, {"sample_total_seconds": seconds}, sampled=sampled,
                                    image_io=True, worker=2, sample_number=17)
                self.assertEqual("_data_profile" in item, expected)
                if expected:
                    self.assertEqual(item["_data_profile"]["worker_sample_number"], 17)
                    self.assertEqual(item["_data_profile"]["sampled"], sampled)

    def test_image_configuration_requires_explicit_bounded_diagnostics(self):
        cfg = TrainConfig(run_name="test")
        self.assertFalse(cfg.profile_image_io)
        self.assertEqual(cfg.trajectory_image_read_mode, "parallel")
        for changes in ({"profile_image_io": True}, {"trajectory_image_read_mode": "unknown"},
                        {"profile_image_io": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                TrainConfig(run_name="test", **changes)
        self.assertEqual(TrainConfig(run_name="test", trajectory_image_read_mode="serial").trajectory_image_read_mode,
                         "serial")

    def test_disabled_timing_does_not_read_clock(self):
        with patch("juice.dataloader.common.profiling.time.perf_counter", side_effect=AssertionError("disabled clock")):
            with sample_timings(False) as timings, data_phase("read"):
                self.assertIsNone(timings)

    def test_nested_and_exception_contexts_restore_worker_state(self):
        with sample_timings(True) as outer:
            with data_phase("read"):
                pass
            with self.assertRaises(RuntimeError), sample_timings(True) as inner:
                with data_phase("decode"):
                    raise RuntimeError("bad media")
            with data_phase("resize"):
                pass
        self.assertIn("decode_seconds", inner)
        self.assertNotIn("decode_seconds", outer)
        self.assertIn("resize_seconds", outer)
        self.assertIn("sample_total_seconds", outer)
        with patch("juice.dataloader.common.profiling.time.perf_counter", side_effect=AssertionError("leaked context")):
            with data_phase("read"):
                pass

    def test_profiler_collects_only_consumed_sample_metadata(self):
        profiler = StepProfiler(True, torch.device("cpu"))
        batch = {"domain": "vqa", "items": [
            {"source": "fixture", "task": "vqa_answer", "_data_profile": {"sample_total_seconds": .1}},
            {"source": "fixture", "task": "vqa_answer"},
        ]}
        self.assertIs(profiler.next_batch(iter([batch])), batch)
        self.assertEqual(len(profiler.data_samples), 1)
        self.assertEqual(profiler.data_samples[0]["source"], "fixture")
        self.assertEqual(profiler.data_samples[0]["sample_total_seconds"], .1)
        disabled = StepProfiler(False, torch.device("cpu"))
        disabled.next_batch(iter([batch]))
        self.assertEqual(disabled.data_samples, [])

    def test_invalid_sampling_interval(self):
        for value in (-1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TrainConfig(run_name="profile-test", data_profile_every=value)


if __name__ == "__main__":
    unittest.main()
