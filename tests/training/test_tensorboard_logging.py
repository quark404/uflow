"""TensorBoard training and validation logging. Last modified: 2026-11-20."""

import contextlib
from dataclasses import replace
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from urllib.parse import urlencode
import urllib.request

from juice.training.config import TrainConfig
from juice.training.monitoring.tensorboard import (
    check_tensorboard_available, create_tensorboard_writer, tensorboard_directory,
    write_training_scalars, write_validation_scalars,
)
from juice.training.engine import train
from tests.helpers import trajectories as trajectory_fixtures
from tests.helpers.mixed_training import MixedDataTestCase, cpu_training


HAS_TENSORBOARD = importlib.util.find_spec("tensorboard") is not None


class TensorBoardConfigurationTests(unittest.TestCase):
    def test_platform_training_recipes_keep_monitoring(self):
        paths = [*Path("deployment/H20/configs").glob("*.yaml"),
                 *Path("deployment/5090/configs").glob("*.yaml")]
        for path in paths:
            with self.subTest(path=path):
                cfg = TrainConfig.from_yaml(path)
                cfg.validate_training_monitoring()

    def test_strict_options_and_enabled_default(self):
        cfg = TrainConfig(run_name="example")
        self.assertTrue(cfg.tensorboard)
        self.assertIsNone(cfg.tensorboard_dir)
        for options in ({"tensorboard": 1}, {"tensorboard": "true"}, {"tensorboard_dir": ""},
                        {"tensorboard_dir": " "}, {"tensorboard_dir": 123}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(cfg, **options)

    def test_directory_priority_and_local_default(self):
        cfg = TrainConfig(run_name="example", tensorboard=True)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(tensorboard_directory(cfg, "/jfs/runs/example"), Path("/jfs/runs/example/tensorboard"))
        with mock.patch.dict(os.environ, {"TENSORBOARD_DIR": "/job_tboard"}, clear=True):
            self.assertEqual(tensorboard_directory(cfg, "/job_data/example"), Path("/job_tboard/example"))
            self.assertEqual(tensorboard_directory(replace(cfg, tensorboard_dir="/custom"), "/job_data/example"),
                             Path("/custom/example"))

    def test_bucket_paths_and_symlinks_are_read_only(self):
        cfg = TrainConfig(run_name="example", tensorboard=True, tensorboard_dir="/horizon-bucket/robot_lab/logs")
        with self.assertRaisesRegex(ValueError, "bucket"):
            tensorboard_directory(cfg, "/tmp/example")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bucket"
            path.symlink_to("/horizon-bucket/robot_lab")
            with self.assertRaisesRegex(ValueError, "bucket"):
                tensorboard_directory(replace(cfg, tensorboard_dir=str(path)), "/tmp/example")

    def test_missing_dependency_fails_explicitly_but_disabled_and_other_ranks_do_not_open_writer(self):
        cfg = TrainConfig(run_name="example", tensorboard=False)
        with mock.patch.dict(sys.modules, {"torch.utils.tensorboard": None}):
            check_tensorboard_available(cfg)
            self.assertIsNone(create_tensorboard_writer(cfg, "/unused", 0))
            self.assertIsNone(create_tensorboard_writer(replace(cfg, tensorboard=True), "/unused", 1))
            with self.assertRaisesRegex(RuntimeError, "rebuild the cluster image"):
                check_tensorboard_available(replace(cfg, tensorboard=True))


@unittest.skipUnless(HAS_TENSORBOARD, "install the optional tensorboard extra")
class TensorBoardEventsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = TrainConfig(run_name="example", tensorboard=True, tensorboard_dir=str(self.root))

    def accumulator(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        return EventAccumulator(str(self.root / self.cfg.run_name), size_guidance={"scalars": 0}).Reload()

    def test_writer_has_a_flushed_startup_scalar_before_training(self):
        with create_tensorboard_writer(self.cfg, self.root, 0):
            events = self.accumulator()
            self.assertEqual([(event.step, event.value) for event in events.Scalars("startup/writer_ready")],
                             [(0, 1.0)])
            self.assertNotIn("train/loss", events.Tags()["scalars"])

    def test_http_dashboard_reads_startup_live_metrics_and_resume(self):
        for load_fast in ("false", "true"):
            with self.subTest(load_fast=load_fast):
                self.cfg = replace(self.cfg, run_name=f"dashboard-{load_fast}")
                self.check_http_dashboard(load_fast)

    def check_http_dashboard(self, load_fast):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        self.addCleanup(writer.close)
        with tempfile.TemporaryFile(mode="w+") as output:
            server = subprocess.Popen(
                [sys.executable, "-m", "tensorboard.main", "--logdir", str(self.root),
                 "--host", "127.0.0.1", "--port", "0", "--load_fast", load_fast,
                 "--reload_interval", "1", "--samples_per_plugin", "scalars=10000"],
                stdout=output, stderr=output,
            )
            try:
                address = None
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline and server.poll() is None:
                    output.seek(0)
                    match = re.search(r"http://127\.0\.0\.1:\d+", output.read())
                    if match:
                        address = match[0]
                        break
                    time.sleep(.1)
                output.seek(0)
                self.assertIsNotNone(address, output.read())

                def points(tag, expected_steps):
                    deadline = time.monotonic() + 10
                    records = []
                    while time.monotonic() < deadline:
                        with urllib.request.urlopen(address + "/data/plugin/scalars/tags", timeout=5) as response:
                            tags = json.load(response)
                        if tag in tags.get(self.cfg.run_name, {}):
                            query = urlencode({"run": self.cfg.run_name, "tag": tag})
                            with urllib.request.urlopen(
                                    address + "/data/plugin/scalars/scalars?" + query, timeout=5) as response:
                                records = json.load(response)
                            if [record[1] for record in records] == expected_steps:
                                return records
                        time.sleep(.2)
                    self.fail(f"TensorBoard HTTP {tag}: expected steps {expected_steps}, got {records}")

                self.assertEqual(points("startup/writer_ready", [0])[0][2], 1.0)
                write_training_scalars(writer, {"step": 10, "loss": 1.5})
                write_training_scalars(writer, {"step": 20, "loss": 9.0})
                write_validation_scalars(writer, {"step": 10, "loss": 1.2, "seconds": .1, "domains": {}})
                self.assertEqual([record[2] for record in points("train/loss", [10, 20])], [1.5, 9.0])
                self.assertAlmostEqual(points("validation/loss", [10])[0][2], 1.2)
                writer.close()
                writer = create_tensorboard_writer(self.cfg, self.root, 0, start_step=10)
                self.addCleanup(writer.close)
                write_training_scalars(writer, {"step": 11, "loss": .9})
                writer.flush()
                self.assertAlmostEqual(points("train/loss", [10, 11])[-1][2], .9)
                self.assertEqual([record[1] for record in points("validation/loss", [10])], [10])
            finally:
                server.terminate()
                server.wait(timeout=10)

    def test_events_are_readable_live_and_after_close(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        self.addCleanup(writer.close)
        write_training_scalars(writer, {"step": 10, "loss": 1.5, "loss_vqa": .2, "loss_target_A": .8,
                                       "lr": .0001, "grad_norm": 2., "last_step_seconds": 2.1,
                                       "peak_allocated_gib": 88., "event": "train"})
        record = {"step": 10, "loss": 1.2, "seconds": 19., "trajectory_episodes": 100,
                  "domains": {"vqa": {"loss": .1, "examples": 1000, "loss_target_L": .4,
                                      "loss_target_V": 0., "loss_target_A": 0., "time_L": .2},
                              "trajectory": {"loss": 2.3, "examples": 700, "loss_target_L": 0.,
                                             "loss_target_V": 1.5, "loss_target_A": .8,
                                             "loss_A_native": 1.1, "loss_A_padding": .2,
                                             "loss_task_action_policy": .7, "loss_task_goal_prediction": 1.4,
                                             "loss_task_world_model": 1.3, "loss_task_joint_va": 1.6,
                                             "loss_task_world_model_no_language": 1.1,
                                             "loss_task_joint_va_L": 0., "rows_joint_va": 100}}}
        original = json.dumps(record, sort_keys=True)
        with mock.patch.object(writer.file_writer, "add_summary", wraps=writer.file_writer.add_summary) as append:
            write_validation_scalars(writer, record)
            append.assert_called_once()
            self.assertEqual(len(append.call_args.args[0].value), 13)
        self.assertEqual(json.dumps(record, sort_keys=True), original)
        events = self.accumulator()
        self.assertAlmostEqual(events.Scalars("train/loss")[0].value, 1.5)
        self.assertAlmostEqual(events.Scalars("validation/loss")[0].value, 1.2)
        self.assertEqual(events.Scalars("validation/trajectory/loss_task_joint_va")[0].step, 10)
        expected = {
            "validation/loss": 1.2, "validation/seconds": 19.,
            "validation/vqa/loss": .1, "validation/trajectory/loss": 2.3,
            "validation/loss_L": .4, "validation/loss_V": 1.5, "validation/loss_A": .8,
            "validation/trajectory/loss_A_native": 1.1,
            "validation/trajectory/loss_task_action_policy": .7,
            "validation/trajectory/loss_task_goal_prediction": 1.4,
            "validation/trajectory/loss_task_world_model": 1.3,
            "validation/trajectory/loss_task_joint_va": 1.6,
            "validation/trajectory/loss_task_world_model_no_language": 1.1,
        }
        self.assertEqual({tag for tag in events.Tags()["scalars"] if tag.startswith("validation/")}, set(expected))
        for tag, value in expected.items():
            with self.subTest(tag=tag):
                self.assertAlmostEqual(events.Scalars(tag)[0].value, value, places=6)
        self.assertIn("optim/lr", events.Tags()["scalars"])
        self.assertIn("memory/peak_allocated_gib", events.Tags()["scalars"])
        self.assertIn("performance/last_step_seconds", events.Tags()["scalars"])
        self.assertEqual(list(self.root.rglob("events.out.tfevents.*")), list((self.root / "example").glob("events.*")))
        writer.close()
        self.assertEqual(self.accumulator().Scalars("train/loss")[0].step, 10)

    def test_streaming_validation_includes_caption_and_image_text_modalities(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        self.addCleanup(writer.close)
        write_validation_scalars(writer, {
            "step": 10, "loss": 1.0, "seconds": 2.0,
            "domains": {"vqa": {"loss": .8, "loss_target_L": .4, "loss_target_V": .7,
                                "rows_vqa_answer": 3, "loss_task_vqa_answer": .1,
                                "rows_caption_joint": 2, "loss_task_caption_joint": .9,
                                "rows_caption_t2i": 0, "loss_task_caption_t2i": 0.0}},
        })
        events = self.accumulator()
        self.assertAlmostEqual(events.Scalars("validation/image_text/loss_V")[0].value, .7, places=6)
        self.assertAlmostEqual(events.Scalars("validation/image_text/loss_task_caption_joint")[0].value, .9, places=6)
        self.assertNotIn("validation/image_text/loss_task_caption_t2i", events.Tags()["scalars"])
        self.assertNotIn("validation/vqa/loss", events.Tags()["scalars"])

    def test_resume_keeps_checkpoint_step_and_purges_abandoned_future(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        write_training_scalars(writer, {"step": 10, "loss": 1.})
        write_training_scalars(writer, {"step": 20, "loss": 9.})
        writer.close()
        writer = create_tensorboard_writer(self.cfg, self.root, 0, start_step=10)
        write_training_scalars(writer, {"step": 11, "loss": .9})
        writer.close()
        self.assertEqual([event.step for event in self.accumulator().Scalars("train/loss")], [10, 11])

    def test_resume_legacy_events_purges_future_in_dashboard_reader(self):
        from tensorboard.backend.event_processing.plugin_event_accumulator import EventAccumulator
        from torch.utils.tensorboard import SummaryWriter

        directory = self.root / self.cfg.run_name
        with SummaryWriter(str(directory)) as writer:
            writer.add_scalar("train/loss", 1.0, 10)
            writer.add_scalar("train/loss", 9.0, 20)
        with create_tensorboard_writer(self.cfg, self.root, 0, start_step=10) as writer:
            write_training_scalars(writer, {"step": 11, "loss": .9})
        events = EventAccumulator(str(directory)).Reload()
        self.assertEqual([event.step for event in events.Tensors("train/loss")], [10, 11])
        self.assertEqual([event.step for event in self.accumulator().Scalars("train/loss")], [10, 11])

    def test_resume_purges_future_at_event_filename_counter_boundary(self):
        from tensorboard.summary.writer import event_file_writer
        from juice.training.monitoring import tensorboard

        current_time = [1700000000.0]
        clock = SimpleNamespace(
            time=lambda: current_time[0],
            sleep=lambda seconds: current_time.__setitem__(0, current_time[0] + seconds),
        )
        with mock.patch.object(event_file_writer, "time", clock), \
                mock.patch.object(tensorboard, "time", clock), \
                mock.patch.object(event_file_writer._global_uid, "get", side_effect=[9, 10]):
            self.test_resume_keeps_checkpoint_step_and_purges_abandoned_future()

    def test_future_event_timestamp_fails_without_waiting_or_rewriting(self):
        from juice.training.monitoring import tensorboard

        directory = self.root / self.cfg.run_name
        directory.mkdir()
        previous = directory / "events.out.tfevents.1700000010.test.1.0"
        previous.write_bytes(b"existing-events")
        with mock.patch.object(tensorboard.time, "time", return_value=1700000000.0), \
                mock.patch.object(tensorboard.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "system clock"):
                create_tensorboard_writer(self.cfg, self.root, 0, start_step=10)
        sleep.assert_not_called()
        self.assertEqual(previous.read_bytes(), b"existing-events")
        self.assertEqual(list(directory.iterdir()), [previous])

    def test_many_metrics_use_one_event_per_record(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        self.addCleanup(writer.close)
        with mock.patch.object(writer.file_writer, "add_summary", wraps=writer.file_writer.add_summary) as append:
            write_training_scalars(writer, {"step": 10, "loss": 1., "lr": .1, "loss_vqa": .2})
            append.assert_called_once()
            self.assertEqual(len(append.call_args.args[0].value), 3)

    def test_training_keeps_distinct_losses_and_omits_redundant_curves(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        self.addCleanup(writer.close)
        record = {"step": 10, "loss": 1., "loss_V": .2, "loss_L": .3, "loss_A": .4,
                  "weighted_loss_V": .2, "weighted_loss_L": .075, "weighted_loss_A": .4,
                  "loss_target_V": .5, "loss_target_L": .6, "loss_target_A": .7,
                  "loss_vqa": .15, "loss_trajectory": .8, "loss_task_vqa_answer": .15,
                  "loss_task_vqa_answer_L": .6, "loss_task_action_policy": .4,
                  "loss_task_action_policy_A": .4, "loss_task_action_policy_V": 0.,
                  "loss_task_joint_va": .9, "loss_task_joint_va_V": .5,
                  "loss_task_joint_va_A": .4, "loss_task_joint_va_L": 0.,
                  "domain_vqa": .5, "domain_trajectory": .5,
                  "rows_vqa_answer": 16., "rows_action_policy": 4., "rows_goal_prediction": 4.,
                  "rows_world_model": 4., "rows_joint_va": 4.,
                  "rows_source_bucket_vqav2_train": 2., "rows_source_bucket_gqa_train": 2.,
                  "rows_source_bucket_textvqa_train": 2., "rows_source_bucket_aokvqa_train": 2.,
                  "rows_source_bucket_robo2vlm_train": 8., "rows_source_other": 1., "rows_t2i": 3.,
                  "last_step_seconds": 2., "samples_per_second": 16.}
        original = dict(record)
        write_training_scalars(writer, record)
        writer.flush()
        tags = set(self.accumulator().Tags()["scalars"])
        self.assertEqual(record, original)
        self.assertTrue({"train/loss", "train/loss_V", "train/loss_L", "train/loss_A",
                         "train/loss_target_V", "train/loss_target_L", "train/loss_target_A",
                         "train/loss_vqa", "train/loss_trajectory", "train/loss_task_action_policy",
                         "train/loss_task_joint_va", "train/loss_task_joint_va_V",
                         "train/loss_task_joint_va_A", "train/domain_vqa", "train/rows_t2i",
                         "performance/last_step_seconds"}.issubset(tags))
        self.assertTrue({"train/weighted_loss_V", "train/weighted_loss_L", "train/weighted_loss_A",
                         "train/loss_task_vqa_answer", "train/loss_task_vqa_answer_L",
                         "train/loss_task_action_policy_A", "train/loss_task_action_policy_V",
                         "train/loss_task_joint_va_L", "train/domain_trajectory",
                         "train/rows_vqa_answer", "train/rows_action_policy", "train/rows_goal_prediction",
                         "train/rows_world_model", "train/rows_joint_va", "train/rows_source_bucket_vqav2_train",
                         "train/rows_source_bucket_gqa_train", "train/rows_source_bucket_textvqa_train",
                         "train/rows_source_bucket_aokvqa_train", "train/rows_source_bucket_robo2vlm_train",
                         "train/rows_source_other",
                         "performance/samples_per_second"}.isdisjoint(tags))

    def test_partial_and_nonmixed_training_metrics_are_preserved(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        self.addCleanup(writer.close)
        write_training_scalars(writer, {"step": 1, "weighted_loss_V": .2, "loss_task_vqa_answer": .3,
                                        "loss_task_action_policy_A": .4, "samples_per_second": 16.})
        writer.flush()
        tags = set(self.accumulator().Tags()["scalars"])
        self.assertTrue({"train/weighted_loss_V", "train/loss_task_vqa_answer",
                         "train/loss_task_action_policy_A", "performance/samples_per_second"}.issubset(tags))

    def test_writer_is_closed_when_managed_training_scope_fails(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        with mock.patch.object(writer, "close", wraps=writer.close) as close:
            with self.assertRaisesRegex(ValueError, "failure"), contextlib.ExitStack() as resources:
                resources.callback(writer.close)
                write_training_scalars(writer, {"step": 1, "loss": 2.})
                raise ValueError("failure")
            close.assert_called_once()
        self.assertEqual(self.accumulator().Scalars("train/loss")[0].step, 1)


@unittest.skipUnless(HAS_TENSORBOARD, "install the optional tensorboard extra")
class TensorBoardTrainerTests(MixedDataTestCase):
    def test_real_training_and_validation_events_match_json_logs(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        pack = self.root / "trajectory/train/task/chunk_001"
        trajectory_fixtures.write_pack(pack, identity="held-out-candidate")
        trajectory_fixtures.write_config(self.path, {**self.source, "paths": [*self.source["paths"], str(pack)],
                                                   "episode_ids": [], "max_episodes": 2})
        cfg = replace(self.cfg, output_dir=str(self.root), run_name="tensorboard-cadence",
                      train_dataset_samples=[0], validation_every=2, validation_vqa_samples=3,
                      validation_trajectory_episodes=1, tensorboard=True, tensorboard_dir=str(self.root / "events"),
                      num_steps=8, compile_model=False, log_every=1, save_checkpoints=True,
                      ckpt_every=2, save_keep=1, ckpt_milestones=[2, 4, 6, 8])
        with cpu_training(self.image_encoder, self.text_encoder):
            train(cfg)
        directory = self.root / cfg.run_name
        events = EventAccumulator(str(self.root / "events" / cfg.run_name)).Reload()
        for filename, tag in (("log.jsonl", "train/loss"), ("validation.jsonl", "validation/loss")):
            records = [json.loads(line) for line in (directory / filename).read_text().splitlines()]
            scalars = events.Scalars(tag)
            self.assertEqual([entry.step for entry in scalars], [entry["step"] for entry in records])
            for entry, record in zip(scalars, records):
                self.assertTrue(math.isclose(entry.value, record["loss"], rel_tol=1e-6, abs_tol=1e-6))
        self.assertEqual([entry.step for entry in events.Scalars("validation/vqa/loss")], [2, 4, 6, 8])
        self.assertEqual([entry.step for entry in events.Scalars("validation/trajectory/loss")], [2, 4, 6, 8])
        validation_records = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
        for modality, domain in (("V", "trajectory"), ("L", "vqa"), ("A", "trajectory")):
            scalars = events.Scalars(f"validation/loss_{modality}")
            self.assertEqual([entry.step for entry in scalars], [2, 4, 6, 8])
            for entry, record in zip(scalars, validation_records):
                self.assertTrue(math.isclose(entry.value, record["domains"][domain][f"loss_target_{modality}"],
                                             rel_tol=1e-6, abs_tol=1e-6))
        self.assertNotIn("validation/trajectory/examples", events.Tags()["scalars"])
        self.assertIn("examples", validation_records[0]["domains"]["trajectory"])
        self.assertIn("loss_target_L", validation_records[0]["domains"]["trajectory"])
        import torch

        checkpoints = sorted((directory / "checkpoints").glob("checkpoint_*.pt"))
        self.assertEqual([path.name for path in checkpoints],
                         [f"checkpoint_{step:06d}.pt" for step in (2, 4, 6, 8)])
        for path, step in zip(checkpoints, (2, 4, 6, 8)):
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(payload["step"], step)
            self.assertTrue(all(payload[key] for key in ("model", "ema", "ema_fast", "optimizer")))
