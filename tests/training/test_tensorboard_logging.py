"""TensorBoard training and validation logging. Last modified: 2026-11-23."""

import contextlib
from dataclasses import replace
import importlib.util
import io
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
from juice.training.monitoring.metrics import training_loss_fields, vla_loss_fields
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
        write_training_scalars(writer, {"step": 10, "loss": 1.5, "loss_vqa": .2, "loss_A": .8,
                                       "lr": .0001, "grad_norm": 2., "last_step_seconds": 2.1,
                                       "peak_allocated_gib": 88.})
        record = {"step": 10, "loss": 1.2, "seconds": 19.,
                  "domains": {"vqa": {"loss": .1, "loss_L": .4, "loss_task_vqa_answer": .1},
                              "trajectory": {"loss": 2.3, "loss_V": 1.5, "loss_A": .8,
                                             "loss_A_native": 1.1, "loss_task_action_policy": .7,
                                             "loss_task_joint_va": 1.6, "loss_task_joint_va_V": 1.2,
                                             "loss_task_joint_va_A": .4}}}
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
            "validation/vqa/loss_L": .4, "validation/vqa/loss_task_vqa_answer": .1,
            "validation/trajectory/loss_V": 1.5, "validation/trajectory/loss_A": .8,
            "validation/trajectory/loss_A_native": 1.1,
            "validation/trajectory/loss_task_action_policy": .7,
            "validation/trajectory/loss_task_joint_va": 1.6,
            "validation/trajectory/loss_task_joint_va_V": 1.2,
            "validation/trajectory/loss_task_joint_va_A": .4,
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

    def test_writer_is_closed_when_managed_training_scope_fails(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        with mock.patch.object(writer, "close", wraps=writer.close) as close:
            with self.assertRaisesRegex(ValueError, "failure"), contextlib.ExitStack() as resources:
                resources.callback(writer.close)
                write_training_scalars(writer, {"step": 1, "loss": 2.})
                raise ValueError("failure")
            close.assert_called_once()
        self.assertEqual(self.accumulator().Scalars("train/loss")[0].step, 1)


class LossFieldTests(unittest.TestCase):
    def test_legacy_image_text_route_keeps_only_active_modality_names(self):
        reduced = {"loss": .25, "loss_img": 0., "loss_txt": 1., "loss_txt_qa_tail": .2,
                   "img_active_tokens": 0., "txt_flow_tokens": 8., "rows_qa": 2.}
        self.assertEqual(training_loss_fields(reduced, TrainConfig(run_name="legacy"), 1),
                         {"loss": .25, "loss_L": 1., "loss_txt_qa_tail": .2})

    def test_activity_is_not_inferred_from_nonzero_loss_or_task_name(self):
        expected = {
            "loss": 1., "loss_V": 0., "loss_L": .5, "loss_A": .7,
            "loss_task_action_policy": .3, "loss_task_vqa_answer": .1,
            "loss_task_joint_va": .4, "loss_task_joint_va_V": 0., "loss_task_joint_va_A": .4,
            "loss_task_caption_joint": .2, "loss_task_caption_joint_V": .1, "loss_task_caption_joint_L": .4,
            "loss_A_native": .8, "loss_txt_qa_tail": 0.,
        }
        summary = {**expected, "loss_task_action_policy_A": .3, "loss_task_vqa_answer_L": .4,
                   "loss_task_caption_t2i": 0., "loss_task_joint_va_L": 0., "loss_A_padding": 0.,
                   "loss_target_V": 0., "loss_target_L": .4, "loss_target_A": .6, "rows_caption_t2i": 0.}
        targets = ("loss_target_V", "loss_target_L", "loss_target_A", "loss_task_action_policy_A",
                   "loss_task_vqa_answer_L", "loss_task_joint_va_A", "loss_task_joint_va_V",
                   "loss_task_caption_joint_V", "loss_task_caption_joint_L", "loss_A_native",
                   "loss_A_padding", "loss_txt_qa_tail")
        counts = {f"diag_count_{label}": 1 for label in targets}
        self.assertEqual(vla_loss_fields(summary, counts), expected)
        self.assertEqual(vla_loss_fields(summary, counts, validation=True),
                         {**expected, "loss_L": .4, "loss_A": .6})
        summary["loss_A_padding"] = .2
        self.assertEqual(vla_loss_fields(summary, counts), {**expected, "loss_A_padding": .2})
        counts["diag_count_loss_A_padding"] = 0
        del expected["loss_A_native"]
        self.assertEqual(vla_loss_fields(summary, counts), expected)


@unittest.skipUnless(HAS_TENSORBOARD, "install the optional tensorboard extra")
class TensorBoardTrainerTests(MixedDataTestCase):
    def single_domain_configs(self):
        pack = self.root / "trajectory/train/task/chunk_001"
        trajectory_fixtures.write_pack(pack, identity="held-out-candidate")
        trajectory_fixtures.write_config(self.path, {**self.source, "paths": [*self.source["paths"], str(pack)],
                                                   "episode_ids": [], "max_episodes": 2})
        base = replace(self.cfg, output_dir=str(self.root), train_dataset_samples=[0], validation_every=1,
                       validation_vqa_samples=3, validation_trajectory_episodes=1, tensorboard=True,
                       tensorboard_dir=str(self.root / "events"), num_steps=1, compile_model=False,
                       log_every=1, save_checkpoints=False)
        return (
            replace(base, run_name="trajectory", trajectory_only_training=True, mixed_domain_cycle=["trajectory"],
                    train_datasets=[], train_dataset_samples=[],
                    vla_tasks={name: weight for name, weight in base.vla_tasks.items() if name != "vqa_answer"}),
            replace(base, run_name="vqa", image_text_only_training=True, mixed_streaming_image_text=True,
                    mixed_domain_cycle=["vqa"], trajectory_config=None, language_protocol="pre",
                    vla_tasks={"vqa_answer": 1.}),
        )

    def test_single_domain_channels_omit_inactive_losses_and_duplicate_tasks(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        for cfg in self.single_domain_configs():
            with self.subTest(domain=cfg.run_name):
                output = io.StringIO()
                with cpu_training(self.image_encoder, self.text_encoder), contextlib.redirect_stdout(output):
                    train(cfg)
                directory = self.root / cfg.run_name
                training = json.loads((directory / "log.jsonl").read_text())
                validation = json.loads((directory / "validation.jsonl").read_text())
                printed = [json.loads(line) for line in output.getvalue().splitlines() if line.startswith("{")]
                self.assertIn(training, printed)
                self.assertIn(validation, printed)
                self.assertFalse(any("cuda_initialized" in record for record in printed))
                self.assertFalse({"step_profile", "step_profile_rank", "data_profile", "gc_object_census", "tail_step"}
                                 & {record.get("event") for record in printed})
                self.assertTrue({"loss", "step", "lr", "grad_norm", "last_step_seconds", "sec_per_step",
                                 "peak_allocated_gib", "rss_max_gib", "rss_rank0_gib"} <= training.keys())
                self.assertFalse(any(name.startswith(("rows_", "domain_", "active_", "loss_target_",
                                                      "weighted_loss_", "time_")) for name in training))
                self.assertEqual(validation["split_sha256"], json.loads(
                    (directory / "validation_split.json").read_text())["split_sha256"])
                self.assertEqual(set(validation["domains"]), {cfg.run_name})
                domain = validation["domains"][cfg.run_name]
                for record in (training, domain):
                    self.assertFalse({"loss_vqa", "loss_trajectory", "loss_task_action_policy_A",
                                      "loss_task_vqa_answer_L", "examples"} & record.keys())
                    if cfg.trajectory_only_training:
                        self.assertFalse({"loss_L", "loss_task_vqa_answer", "loss_txt_qa_tail"} & record.keys())
                    else:
                        self.assertTrue({"loss_L", "loss_task_vqa_answer", "loss_txt_qa_tail"} <= record.keys())
                        self.assertFalse({"loss_V", "loss_A", "loss_A_native", "loss_A_padding"} & record.keys())
                events = EventAccumulator(str(self.root / "events" / cfg.run_name)).Reload()
                tags = set(events.Tags()["scalars"])
                groups = {"lr": "optim", "grad_norm": "optim", "last_step_seconds": "performance",
                          "sec_per_step": "performance", "peak_allocated_gib": "memory"}
                self.assertEqual(tags, {"startup/writer_ready", "validation/loss", "validation/seconds"}
                                 | {f"{groups.get(name, 'train')}/{name}" for name in training if name != "step"}
                                 | {f"validation/{cfg.run_name}/{name}" for name in domain})

    def test_real_training_and_validation_events_match_json_logs(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        import torch
        from juice.dataloader.mixed import summarize_mixed_metrics

        pack = self.root / "trajectory/train/task/chunk_001"
        trajectory_fixtures.write_pack(pack, identity="held-out-candidate")
        trajectory_fixtures.write_config(self.path, {**self.source, "paths": [*self.source["paths"], str(pack)],
                                                   "episode_ids": [], "max_episodes": 2})
        cfg = replace(self.cfg, output_dir=str(self.root), run_name="tensorboard-cadence",
                      train_dataset_samples=[0], validation_every=2, validation_vqa_samples=3,
                      validation_trajectory_episodes=1, tensorboard=True, tensorboard_dir=str(self.root / "events"),
                      num_steps=8, compile_model=False, log_every=1, save_checkpoints=True,
                      ckpt_every=2, save_keep=1, ckpt_milestones=[2, 4, 6, 8])
        output = io.StringIO()
        with cpu_training(self.image_encoder, self.text_encoder), contextlib.redirect_stdout(output):
            train(cfg)
        directory = self.root / cfg.run_name
        events = EventAccumulator(str(self.root / "events" / cfg.run_name)).Reload()
        printed = [json.loads(line) for line in output.getvalue().splitlines() if line.startswith("{")]
        for filename, tag in (("log.jsonl", "train/loss"), ("validation.jsonl", "validation/loss")):
            records = [json.loads(line) for line in (directory / filename).read_text().splitlines()]
            scalars = events.Scalars(tag)
            self.assertEqual([entry.step for entry in scalars], [entry["step"] for entry in records])
            for entry, record in zip(scalars, records):
                self.assertTrue(math.isclose(entry.value, record["loss"], rel_tol=1e-6, abs_tol=1e-6))
                self.assertIn(record, printed)
        training_records = [json.loads(line) for line in (directory / "log.jsonl").read_text().splitlines()]
        self.assertTrue({"loss_V", "loss_L", "loss_A"} <= set().union(*(record.keys() for record in training_records)))
        for record in training_records:
            self.assertTrue({"loss_L", "loss_vqa", "loss_trajectory", "loss_task_vqa_answer"} <= record.keys())
            self.assertEqual("loss_A" in record, "loss_task_action_policy" in record)
            self.assertFalse({"loss_target_A", "loss_task_vqa_answer_L", "domain_vqa", "rows_vqa_answer",
                              "validation_seconds", "samples_per_second"} & record.keys())
        self.assertEqual([entry.step for entry in events.Scalars("validation/vqa/loss")], [2, 4, 6, 8])
        self.assertEqual([entry.step for entry in events.Scalars("validation/trajectory/loss")], [2, 4, 6, 8])
        validation_records = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
        for modality, domain in (("V", "trajectory"), ("L", "vqa"), ("A", "trajectory")):
            scalars = events.Scalars(f"validation/{domain}/loss_{modality}")
            self.assertEqual([entry.step for entry in scalars], [2, 4, 6, 8])
            for entry, record in zip(scalars, validation_records):
                self.assertTrue(math.isclose(entry.value, record["domains"][domain][f"loss_{modality}"],
                                             rel_tol=1e-6, abs_tol=1e-6))
        self.assertNotIn("validation/trajectory/examples", events.Tags()["scalars"])
        self.assertNotIn("examples", validation_records[0]["domains"]["trajectory"])
        self.assertNotIn("loss_L", validation_records[0]["domains"]["trajectory"])

        checkpoints = sorted((directory / "checkpoints").glob("checkpoint_*.pt"))
        self.assertEqual([path.name for path in checkpoints],
                         [f"checkpoint_{step:06d}.pt" for step in (2, 4, 6, 8)])
        for path, step in zip(checkpoints, (2, 4, 6, 8)):
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(payload["step"], step)
            self.assertTrue(all(payload[key] for key in ("model", "ema", "ema_fast", "optimizer")))
        reference = replace(cfg, run_name="unfiltered", tensorboard=False)
        with cpu_training(self.image_encoder, self.text_encoder), \
                mock.patch("juice.training.engine.training_loss_fields", side_effect=summarize_mixed_metrics), \
                mock.patch("juice.training.validation.vla_loss_fields", side_effect=lambda summary, *args, **kwargs: summary):
            train(reference)
        reference_root = self.root / reference.run_name

        def losses(root, filename):
            return [json.loads(line)["loss"] for line in (root / filename).read_text().splitlines()]

        for filename in ("log.jsonl", "validation.jsonl"):
            self.assertEqual(losses(directory, filename), losses(reference_root, filename))
        initial = torch.load(reference_root / "checkpoints/checkpoint_000008.pt", weights_only=True)
        for key in ("model", "ema", "ema_fast", "optimizer"):
            torch.testing.assert_close(payload[key], initial[key], rtol=0, atol=0)
