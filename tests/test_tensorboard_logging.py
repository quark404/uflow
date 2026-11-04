import contextlib
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from juice.train.config import TrainConfig
from juice.train.tensorboard import (
    check_tensorboard_available, create_tensorboard_writer, tensorboard_directory,
    write_training_scalars, write_validation_scalars,
)
from juice.train.trainer import train
from tests.helpers import trajectories as trajectory_fixtures
from tests.helpers.mixed_training import MixedDataTestCase, cpu_training


HAS_TENSORBOARD = importlib.util.find_spec("tensorboard") is not None


class TensorBoardConfigurationTests(unittest.TestCase):
    def test_strict_options_and_compatible_default(self):
        cfg = TrainConfig(run_name="example")
        self.assertFalse(cfg.tensorboard)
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
        cfg = TrainConfig(run_name="example")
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

    def test_events_are_readable_live_and_after_close(self):
        writer = create_tensorboard_writer(self.cfg, self.root, 0)
        self.addCleanup(writer.close)
        write_training_scalars(writer, {"step": 10, "loss": 1.5, "loss_vqa": .2, "loss_target_A": .8,
                                       "lr": .0001, "grad_norm": 2., "last_step_seconds": 2.1,
                                       "peak_allocated_gib": 88., "event": "train"})
        write_validation_scalars(writer, {"step": 10, "loss": 1.2, "seconds": 19., "trajectory_episodes": 100,
                                         "domains": {"vqa": {"loss": .1, "examples": 1000},
                                                     "trajectory": {"loss": 2.3, "examples": 700,
                                                                    "loss_task_joint_va": 1.6}}})
        events = self.accumulator()
        self.assertAlmostEqual(events.Scalars("train/loss")[0].value, 1.5)
        self.assertAlmostEqual(events.Scalars("validation/loss")[0].value, 1.2)
        self.assertEqual(events.Scalars("validation/trajectory/examples")[0].value, 700)
        self.assertEqual(events.Scalars("validation/trajectory/loss_task_joint_va")[0].step, 10)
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
                      num_steps=5, compile_model=False, log_every=1, save_checkpoints=False)
        with cpu_training(self.image_encoder, self.text_encoder):
            train(cfg)
        directory = self.root / cfg.run_name
        events = EventAccumulator(str(self.root / "events" / cfg.run_name)).Reload()
        for filename, tag in (("log.jsonl", "train/loss"), ("validation.jsonl", "validation/loss")):
            records = [json.loads(line) for line in (directory / filename).read_text().splitlines()]
            scalars = events.Scalars(tag)
            self.assertEqual([entry.step for entry in scalars], [entry["step"] for entry in records])
            for entry, record in zip(scalars, records):
                self.assertAlmostEqual(entry.value, record["loss"], places=5)
        self.assertEqual([entry.step for entry in events.Scalars("validation/vqa/loss")], [2, 4])
        self.assertEqual([entry.step for entry in events.Scalars("validation/trajectory/loss")], [2, 4])
