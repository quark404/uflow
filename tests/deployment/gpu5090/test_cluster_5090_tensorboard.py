from dataclasses import replace
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.helpers.submission_5090 import CLUSTER, ROOT, SUBMIT
from juice.training.config import TrainConfig


class TensorBoard5090Tests(unittest.TestCase):
    def recipe(self):
        return TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_4gpu_20k.yaml")

    def test_full_recipe_and_checkpoint_validation_schedule(self):
        cfg = self.recipe()
        CLUSTER.validate_recipe(cfg, tensorboard_4gpu=True)
        self.assertEqual((cfg.batch_size, cfg.micro_batch_size, cfg.grad_accum_steps), (256, 8, 8))
        self.assertEqual((cfg.data_preparation_ranks, cfg.data_preparation_threads), (32, 16))
        for overrides in ({"num_steps": 100}, {"micro_batch_size": 1, "batch_size": 32},
                          {"data_preparation_ranks": 4}, {"mixed_merge_text": False},
                          {"vqa_compact_index": True}, {"trajectory_image_read_mode": "batched"},
                          {"save_keep": 1}, {"ckpt_milestones": []}, {"tensorboard": False},
                          {"validation_every": 10000}, {"validation_seed": 1}, {"seed": 1},
                          {"learning_rate": 1e-5}, {"warmup_steps": 100},
                          {"train_dataset_samples": [64] * 5}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                CLUSTER.validate_recipe(replace(cfg, **overrides), tensorboard_4gpu=True)

    def test_controller_launches_four_gpu_preflight_then_32_preparation_ranks(self):
        environment = {"WORKING_PATH": str(ROOT), "JUICE_CLUSTER_IO_CONFIRMED": "1"}
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(CLUSTER.sys, "prefix", "/opt/juice-5090"), \
                patch.object(CLUSTER.sys, "argv", ["cluster_train.py", "--tensorboard-4gpu", "--run-name", "tb-test"]), \
                patch.object(CLUSTER.subprocess, "run") as run:
            CLUSTER.main()
            self.assertEqual(run.call_count, 2)
            preflight, training = [call.args[0] for call in run.call_args_list]
            self.assertIn("--nproc_per_node=4", preflight)
            self.assertIn("--gpu-preflight", preflight)
            self.assertIn("--nproc_per_node=32", training)
            self.assertEqual(training[training.index("--training-world-size") + 1], "4")
            self.assertEqual(training[training.index("--set") + 1], "run_name=tb-test")
            self.assertTrue(all(call.kwargs == {"check": True} for call in run.call_args_list))

    def test_preflight_failure_stops_controller_before_training(self):
        environment = {"WORKING_PATH": str(ROOT), "JUICE_CLUSTER_IO_CONFIRMED": "1"}
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(CLUSTER.sys, "prefix", "/opt/juice-5090"), \
                patch.object(CLUSTER.sys, "argv", ["cluster_train.py", "--tensorboard-4gpu", "--run-name", "tb-test"]), \
                patch.object(CLUSTER.subprocess, "run", side_effect=RuntimeError("preflight failed")) as run:
            with self.assertRaisesRegex(RuntimeError, "preflight failed"):
                CLUSTER.main()
            run.assert_called_once()

    def test_controller_rejects_outer_torchrun(self):
        environment = {"RANK": "0", "WORKING_PATH": str(ROOT), "JUICE_CLUSTER_IO_CONFIRMED": "1"}
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(CLUSTER.sys, "prefix", "/opt/juice-5090"), \
                patch.object(CLUSTER.sys, "argv", ["cluster_train.py", "--tensorboard-4gpu", "--run-name", "tb-test"]), \
                patch.object(CLUSTER.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "not an outer torchrun"):
                CLUSTER.main()
            run.assert_not_called()

    def test_gpu_preflight_never_starts_training(self):
        environment = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "4",
                       "WORKING_PATH": str(ROOT), "JUICE_CLUSTER_IO_CONFIRMED": "1"}
        with patch.dict(os.environ, environment), \
                patch.object(CLUSTER.sys, "argv", ["cluster_train.py", "--tensorboard-4gpu", "--gpu-preflight",
                                                   "--run-name", "tb-test"]), \
                patch.object(CLUSTER, "preflight") as preflight, patch.object(CLUSTER, "train") as train, \
                patch.object(CLUSTER, "verify_debug_result") as debug, \
                patch.object(CLUSTER.torch.cuda, "set_device"), \
                patch.object(CLUSTER.dist, "init_process_group"), patch.object(CLUSTER.dist, "destroy_process_group"):
            CLUSTER.main()
            cfg = preflight.call_args.args[0]
            self.assertEqual((cfg.num_steps, cfg.data_preparation_ranks), (20000, 32))
            preflight.assert_called_once_with(cfg, 0, 0, world_size=4, gpus_per_worker=4)
            train.assert_not_called()
            debug.assert_not_called()

    def test_platform_events_require_existing_root_and_no_run_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outputs = root / "job_data" / "juice_train"
            outputs.parent.mkdir()
            events = root / "job_tboard"
            cfg = replace(self.recipe(), output_dir=str(outputs), tensorboard_dir=str(events))
            env = {variable: "/tmp/juice-test" for variable in CLUSTER.CACHE_VARIABLES}
            with patch.object(CLUSTER, "OUTPUT_ROOT", outputs), patch.object(CLUSTER, "TENSORBOARD_ROOT", events), \
                    patch.dict(os.environ, env), \
                    patch.object(CLUSTER.shutil, "disk_usage", return_value=SimpleNamespace(free=200 * 2**30)):
                with self.assertRaisesRegex(RuntimeError, "/job_tboard"):
                    CLUSTER.storage_preflight(cfg)
                events.mkdir()
                report = CLUSTER.storage_preflight(cfg)
                self.assertEqual(report["tensorboard_directory"], str(events / cfg.run_name))
                self.assertEqual(list((events / cfg.run_name).iterdir()), [])
                (events / cfg.run_name).rmdir()
                (events / cfg.run_name).symlink_to(root)
                with self.assertRaisesRegex(RuntimeError, "/job_tboard"):
                    CLUSTER.storage_preflight(cfg)

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "install the optional tensorboard extra")
    def test_preflight_writes_readable_scalars_without_training(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        with tempfile.TemporaryDirectory() as temporary:
            cfg = replace(self.recipe(), output_dir=temporary, tensorboard_dir=temporary)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                CLUSTER.tensorboard_preflight(cfg)
            report = json.loads(output.getvalue())
            self.assertTrue(report["event_readback"])
            self.assertFalse(report["training_started"])
            directory = Path(temporary) / cfg.run_name
            events = EventAccumulator(str(directory)).Reload()
            self.assertEqual(events.Scalars("startup/preflight_ready")[0].value, 1.0)
            self.assertIn("startup/writer_ready", events.Tags()["scalars"])
            self.assertNotIn("train/loss", events.Tags()["scalars"])
            with patch.object(CLUSTER, "create_tensorboard_writer") as create:
                CLUSTER.tensorboard_preflight(replace(cfg, tensorboard=False))
            create.assert_not_called()

    def manifest(self, queue, cluster):
        return dict(tensorboard_4gpu=True, debug_4gpu=False, full_48gpu=False, queue=queue, cluster=cluster,
                    run_name="tb-test", training_ranks=4, num_workers=1, gpus_per_worker=4, num_steps=20000,
                    preparation_ranks=32, preparation_io_threads=16, log_every=100, checkpoint_every=5000,
                    global_batch_size=256, micro_batch_size=8, grad_accum_steps=8, save_keep=4,
                    learning_rate=4e-4, warmup_steps=5000,
                    ckpt_milestones=[5000, 10000, 15000, 20000], validation_every=5000,
                    validation_vqa_samples=1000, validation_trajectory_episodes=100, validation_seed=4242,
                    seed=4242, tensorboard=True, data_scope="full", vqa_samples_per_source=[0] * 5,
                    trajectory_max_episodes=None, output_bucket=None, output_storage="job_data",
                    image_digest=SUBMIT.TENSORBOARD_IMAGE_DIGEST,
                    wall_time_minutes=SUBMIT.TENSORBOARD_WALL_TIMES[queue],
                    tensorboard_directory="/job_tboard/tb-test")

    def test_prepared_submission_uses_the_controller_and_final_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evidence = root / "evidence.json"
            evidence.write_text(json.dumps({
                "status": "PASS", "bucket_read_only": True, "jfs_mounted": False,
                "checkpoint_readback": True, "container_exit_code": 0,
                "image": "test@" + SUBMIT.IMAGE_DIGEST,
                "verification_kind": "cpu_training_tensorboard_validation_checkpoint",
                "tensorboard_event_readback": True, "validation_readback": True, "cuda_training_tested": False,
            }))
            regression = root / "regression.log"
            regression.write_text("OK\n")
            directory = root / "submission"
            plan = SimpleNamespace(sdk_submit_config=SimpleNamespace(to_str=lambda **kwargs: "{}"))
            submitter = Mock()
            sdk_modules = {
                "robo_orchard_jobs.job_submit.aidi.job_config":
                    SimpleNamespace(JobSubmitParamForAIDI=SimpleNamespace),
                "robo_orchard_jobs.job_submit.aidi.submitter":
                    SimpleNamespace(AIDIJobSubmitter=submitter),
            }
            with patch.dict("sys.modules", sdk_modules), \
                    patch.object(SUBMIT, "protect_launcher"):
                submitter.return_value.prepare_submission.return_value = plan
                SUBMIT.prepare(directory, evidence, regression, tensorboard_4gpu=True, queue=SUBMIT.QUEUE)
            spec = submitter.call_args.args[0]
            self.assertEqual(spec.python_launcher, "python3")
            self.assertIn("--tensorboard-4gpu", spec.python_executable)
            self.assertEqual(spec.env["GLOO_SOCKET_IFNAME"], "lo")
            manifest = json.loads((directory / "run_manifest.json").read_text())
            self.assertEqual((manifest["preparation_ranks"], manifest["training_ranks"],
                              manifest["micro_batch_size"], manifest["global_batch_size"]), (32, 4, 8, 256))
            self.assertEqual((manifest["learning_rate"], manifest["warmup_steps"]), (4e-4, 5000))
            self.assertFalse((directory / "source/scripts/data/cambrian7m_mmu_valprobe1024.linehash").exists())

    def test_all_three_routes_reach_queue_scoped_duplicate_guard(self):
        self.assertEqual(len(SUBMIT.TENSORBOARD_QUEUES), 3)
        self.assertEqual(SUBMIT.TENSORBOARD_WALL_TIMES[SUBMIT.DEBUG_QUEUE], 240)
        self.assertEqual(SUBMIT.TENSORBOARD_WALL_TIMES[SUBMIT.QUEUE], 1440)
        self.assertEqual(SUBMIT.TENSORBOARD_WALL_TIMES[SUBMIT.LANGFANG_QUEUE], 1440)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for queue, cluster in SUBMIT.TENSORBOARD_QUEUES.items():
                (directory / "run_manifest.json").write_text(json.dumps(self.manifest(queue, cluster)))
                with patch.object(SUBMIT, "manager") as manager:
                    manager.return_value.list_jobs.return_value = [
                        SimpleNamespace(job_id="existing", job_name="juice_999m_4x5090_tb20k_active")]
                    with self.assertRaisesRegex(RuntimeError, "Existing matching active jobs"):
                        SUBMIT.submit(directory)
                    manager.return_value.list_jobs.assert_called_once_with(
                        cluster=cluster, queue=queue, history=False, limit=200)

    def test_invalid_recipe_blocked_before_api(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            valid = self.manifest(SUBMIT.QUEUE, "bcloud-bj-zone1")
            for overrides in ({"micro_batch_size": 1}, {"preparation_ranks": 4}, {"save_keep": 1}, {"validation_every": 0},
                              {"cluster": "acloud-langfang"}, {"ckpt_milestones": []},
                              {"wall_time_minutes": 241},
                              {"learning_rate": 1e-5}, {"warmup_steps": 100},
                              {"tensorboard": False}, {"debug_4gpu": True}):
                (directory / "run_manifest.json").write_text(json.dumps(valid | overrides))
                with self.subTest(overrides=overrides), patch.object(SUBMIT, "manager") as manager:
                    with self.assertRaisesRegex(RuntimeError, "blocked"):
                        SUBMIT.submit(directory)
                    manager.assert_not_called()
