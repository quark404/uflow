"""Four-GPU cluster acceptance and the full-data training recipe. Last modified: 2026-11-29."""

from dataclasses import replace
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from juice.training.config import TrainConfig
from juice.training.engine import training_summary
from tests.helpers.submission_5090 import CLUSTER, ROOT, SUBMIT


class Cluster5090Test(unittest.TestCase):
    def test_cluster_markers_use_atomic_local_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "node_0_io.json"
            with patch.object(Path, "replace", autospec=True, side_effect=Path.replace) as replace_file:
                CLUSTER.write_json(path, {"status": "PASS"})
                self.assertEqual(json.loads(path.read_text()), {"status": "PASS"})
                replace_file.assert_called_once()
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_fixed_steps_and_preparation_pool_preserve_full_recipe(self):
        cfg = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml")
        single = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_full.yaml")
        CLUSTER.validate_recipe(cfg)
        self.assertEqual(training_summary(cfg, 48)["parameter_count"], 998707616)
        self.assertEqual((cfg.micro_batch_size, cfg.grad_accum_steps, cfg.batch_size), (8, 8, 3072))
        changed = {key for key, value in cfg.to_dict().items() if value != single.to_dict()[key]}
        self.assertEqual(changed, {"run_name", "batch_size", "num_steps", "log_every",
                                   "data_preparation_ranks", "max_runtime_seconds", "output_dir",
                                   "compile_model", "mixed_merge_text",
                                   "learning_rate", "warmup_steps"})
        self.assertEqual(Path(cfg.output_dir), CLUSTER.OUTPUT_ROOT)
        self.assertEqual((cfg.num_steps, cfg.log_every), (40000, 100))
        self.assertEqual((cfg.data_preparation_ranks, cfg.data_preparation_threads), (32, 16))

    def test_preparation_pool_rejects_invalid_sizes_and_excess_ranks(self):
        cfg = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml")
        for value in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "data_preparation_ranks"):
                replace(cfg, data_preparation_ranks=value)
        with self.assertRaisesRegex(ValueError, "32 preparation ranks"):
            CLUSTER.validate_recipe(replace(cfg, data_preparation_ranks=49))
        for overrides in ({"num_steps": 1000}, {"log_every": 1}, {"data_preparation_ranks": 48},
                          {"data_preparation_threads": 4}, {"max_runtime_seconds": 10800}):
            with self.assertRaises(ValueError):
                CLUSTER.validate_recipe(replace(cfg, **overrides))

    def test_debug_recipe_preserves_model_and_full_data(self):
        full = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml")
        debug = CLUSTER.debug_config(full)
        changed = {key for key, value in full.to_dict().items() if value != debug.to_dict()[key]}
        self.assertEqual(changed, {"batch_size", "data_preparation_ranks", "num_steps", "log_every", "ckpt_every",
                                   "validation_every"})
        self.assertEqual((debug.batch_size, debug.data_preparation_ranks, debug.data_preparation_threads), (256, 4, 16))
        self.assertEqual((debug.num_steps, debug.log_every, debug.ckpt_every, debug.save_keep), (100, 10, 50, 1))
        debug.validate_batch_size(4)

    def test_debug_result_marks_pretraining_learning_rate(self):
        environment = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "4",
                       "WORKING_PATH": str(ROOT), "JUICE_CLUSTER_IO_CONFIRMED": "1"}
        with patch.dict(os.environ, environment), \
                patch.object(CLUSTER.sys, "argv", ["launcher.py", "--debug-4gpu", "--run-name", "debug-test"]), \
                patch.object(CLUSTER, "preflight"), patch.object(CLUSTER, "train"), \
                patch.object(CLUSTER, "verify_debug_result", return_value={"status": "PASS"}), \
                patch.object(CLUSTER, "write_json") as write, \
                patch.object(CLUSTER.torch.cuda, "set_device"), \
                patch.object(CLUSTER.dist, "init_process_group"), patch.object(CLUSTER.dist, "destroy_process_group"):
            CLUSTER.main()
        report = write.call_args.args[1]
        self.assertEqual((report["learning_rate"], report["warmup_steps"]), (4e-4, 5000))

    def test_large_runs_are_blocked_before_launch_or_submission(self):
        with patch.object(CLUSTER.sys, "argv", ["launcher.py", "--run-name", "blocked"]):
            with self.assertRaisesRegex(RuntimeError, "blocked"):
                CLUSTER.main()
        with self.assertRaisesRegex(RuntimeError, "blocked"):
            SUBMIT.prepare(Path("unused"), Path("unused"), Path("unused"))
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "run_manifest.json").write_text(json.dumps({"training_ranks": 64}))
            with patch.object(SUBMIT, "manager") as manager:
                with self.assertRaisesRegex(RuntimeError, "blocked"):
                    SUBMIT.submit(directory)
                manager.assert_not_called()

    def test_small_data_recipe_only_bounds_inputs(self):
        full = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml")
        debug = CLUSTER.debug_config(full)
        small = CLUSTER.debug_config(full, small_data=True)
        changed = {key for key, value in debug.to_dict().items() if value != small.to_dict()[key]}
        self.assertEqual(changed, {"train_dataset_samples", "trajectory_config",
                                   "validation_vqa_samples", "validation_trajectory_episodes"})
        self.assertEqual(small.train_dataset_samples, [64] * 5)
        self.assertEqual(training_summary(small, 4)["parameter_count"], 998707616)
        task = CLUSTER.yaml.safe_load((ROOT / small.trajectory_config).read_text())
        full_task = CLUSTER.yaml.safe_load((ROOT / full.trajectory_config).read_text())
        self.assertEqual(task, full_task | {"max_episodes": 10})
        small.validate_batch_size(4)

    def test_small_data_acceptance_checks_observed_dataset_counts(self):
        cfg = CLUSTER.debug_config(TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml"),
                                   small_data=True)
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            for case in ("pass", "missing_vqa", "wrong_vqa_count", "missing_source", "missing_traj", "full_traj"):
                with self.subTest(case=case):
                    sources = [{"dataset": name, "selected": 63 if case == "wrong_vqa_count" else 64}
                               for name in cfg.train_datasets]
                    if case == "missing_source":
                        sources.pop()
                    records = [] if case == "missing_vqa" else [{"mixed_vqa_sources": sources}]
                    if case != "missing_traj":
                        records.append({"trajectory_tasks": {"episodes": 106165 if case == "full_traj" else 8}})
                    (run_dir / "node_0.console.log").write_text("non-JSON startup line\n"
                        + "\n".join(json.dumps(record) for record in records))
                    if case == "pass":
                        self.assertEqual(CLUSTER.verify_small_data(run_dir, cfg),
                                         {"data_scope": "bounded", "trajectory_episodes": 10, "vqa_samples": 320})
                    else:
                        with self.assertRaisesRegex(RuntimeError, "Small-data acceptance"):
                            CLUSTER.verify_small_data(run_dir, cfg)

    def test_hwm_recipe_keeps_matching_bounded_debug_tasks(self):
        cfg = replace(TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml"),
                      trajectory_config="data/trajectory/tasks/hwm_selected.yaml")
        CLUSTER.validate_recipe(cfg)
        small = CLUSTER.debug_config(cfg, small_data=True)
        full_task = CLUSTER.yaml.safe_load((ROOT / cfg.trajectory_config).read_text())
        small_task = CLUSTER.yaml.safe_load((ROOT / small.trajectory_config).read_text())
        expected = full_task | {"max_episodes": 10,
                                "episode_config": "../../../../data/trajectory/sources/hwm_selected.yaml"}
        self.assertEqual(small_task, expected)

    def test_small_debug_bounds_validation_and_counts_held_out_episodes(self):
        full = replace(TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml"),
                       validation_every=1000)
        small = CLUSTER.debug_config(full, small_data=True)
        self.assertEqual((small.validation_every, small.validation_vqa_samples,
                          small.validation_trajectory_episodes), (100, 32, 2))
        self.assertEqual((full.validation_every, full.validation_vqa_samples,
                          full.validation_trajectory_episodes), (1000, 1000, 100))
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            records = [{"mixed_vqa_sources": [{"dataset": name, "selected": 64} for name in small.train_datasets]},
                       {"trajectory_tasks": {"episodes": 8}}]
            (run_dir / "node_0.console.log").write_text("\n".join(json.dumps(record) for record in records))
            self.assertEqual(CLUSTER.verify_small_data(run_dir, small)["trajectory_episodes"], 10)

    def test_trajectory_preflight_checks_collection_inputs_and_optional_annotations(self):
        sources = [
            {"catalog": "/horizon-bucket/robot_lab/abc.sqlite",
             "splits": {"train": "/horizon-bucket/robot_lab2/abc/train"},
             "annotations": {"root": "/horizon-bucket/robot_lab/annotations"}},
            {"catalog": "/horizon-bucket/robot_lab/hwm.sqlite",
             "splits": {"train": {"patterns": ["/horizon-bucket/robot_lab2/hwm/packs*/*"],
                                  "exclude_patterns": ["/horizon-bucket/robot_lab2/hwm/skip*"]}},
             "options": {"instruction_paths": ["/horizon-bucket/robot_lab2/instructions"]}},
        ]
        with patch.object(CLUSTER, "load_training_sources", return_value=sources), \
                patch.object(CLUSTER, "require_bucket_input") as check:
            CLUSTER.check_trajectory_inputs("tasks.yaml")
        self.assertEqual({str(call.args[0]) for call in check.call_args_list}, {
            "/horizon-bucket/robot_lab/abc.sqlite", "/horizon-bucket/robot_lab2/abc/train",
            "/horizon-bucket/robot_lab/annotations", "/horizon-bucket/robot_lab/hwm.sqlite",
            "/horizon-bucket/robot_lab2/hwm", "/horizon-bucket/robot_lab2/instructions"})
        for path in ("/jfs-public/data/*", "/horizon-bucket/../jfs-public/data/*"):
            sources[1]["splits"]["train"]["patterns"] = [path]
            with patch.object(CLUSTER, "load_training_sources", return_value=sources), \
                    patch.object(Path, "exists", return_value=True), \
                    self.assertRaisesRegex(ValueError, "remain in bucket"):
                CLUSTER.check_trajectory_inputs("tasks.yaml")

    def test_training_source_resolution_preserves_collection_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tasks.yaml").write_text("episode_config: episodes.yaml\nepisode_sources: [robotwin2_0]\n")
            (root / "episodes.yaml").write_text("kind: collection\n")
            sources = [{"name": "robotwin2_0"}]
            with patch("juice.dataloader.trajectory.collection.collection_sources",
                       return_value=({}, sources, "inventory-hash")) as resolve:
                self.assertEqual(CLUSTER.load_training_sources(root / "tasks.yaml"), sources)
                resolve.assert_called_once_with(root / "episodes.yaml", ["robotwin2_0"])

    def test_four_gpu_preflight_checks_one_host_and_four_rank_collectives(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = SimpleNamespace(output_dir=temporary, run_name="debug", data_preparation_ranks=4,
                                  data_preparation_threads=16)
            run_dir = Path(temporary) / cfg.run_name
            run_dir.mkdir()
            preparation = SimpleNamespace(checked=lambda operation: operation(), exchange=lambda report: [report] * 4)
            probe = CLUSTER.torch.tensor([10.0])
            group = object()
            with patch.object(CLUSTER, "DataPreparation", return_value=preparation) as prepare, \
                    patch.object(CLUSTER, "node_preflight", return_value={"hostname": "debug-node"}) as node, \
                    patch.object(CLUSTER.dist, "init_process_group") as initialize, \
                    patch.object(CLUSTER.dist, "new_group", return_value=group), \
                    patch.object(CLUSTER.dist, "destroy_process_group") as destroy, \
                    patch.object(CLUSTER.dist, "barrier"), patch.object(CLUSTER.dist, "all_reduce"), \
                    patch.object(CLUSTER.torch.cuda, "set_device"), patch.object(CLUSTER.torch.cuda, "empty_cache"), \
                    patch.object(CLUSTER.torch.cuda, "mem_get_info", return_value=(32 * 2**30, 32 * 2**30)), \
                    patch.object(CLUSTER.torch.cuda.nccl, "version", return_value=(2, 27, 3)), \
                    patch.object(CLUSTER.torch, "tensor", return_value=probe):
                CLUSTER.preflight(cfg, 0, 0, world_size=4, gpus_per_worker=4)
            prepare.assert_called_once_with(0, 4, group=group)
            node.assert_called_once_with(cfg, 0, 4)
            initialize.assert_not_called()
            destroy.assert_called_once_with(group)
            report = json.loads((run_dir / "cluster_preflight.json").read_text())
            self.assertEqual((report["world_size"], report["hosts"], report["nccl_all_reduce"]), (4, ["debug-node"], 10.0))

    def test_debug_submission_rejects_wrong_queue_route_and_large_shapes(self):
        valid = {"debug_4gpu": True, "training_ranks": 4, "num_workers": 1, "gpus_per_worker": 4,
                 "queue": SUBMIT.LANGFANG_QUEUE, "cluster": "acloud-langfang"}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for overrides in ({"queue": SUBMIT.QUEUE}, {"cluster": "bcloud-bj-zone1"},
                              {"queue": SUBMIT.DEBUG_QUEUE}, {"debug_4gpu": False},
                              {"training_ranks": 40, "num_workers": 5, "gpus_per_worker": 8},
                              {"training_ranks": 48, "num_workers": 6, "gpus_per_worker": 8},
                              {"training_ranks": 64, "num_workers": 8, "gpus_per_worker": 8}):
                with self.subTest(overrides=overrides), patch.object(SUBMIT, "manager") as manager:
                    (directory / "run_manifest.json").write_text(json.dumps(valid | overrides))
                    with self.assertRaisesRegex(RuntimeError, "blocked"):
                        SUBMIT.submit(directory)
                    manager.assert_not_called()
        with self.assertRaisesRegex(ValueError, "allowed queue"):
            SUBMIT.prepare(Path("unused"), Path("unused"), Path("unused"),
                           debug_4gpu=True, queue=SUBMIT.QUEUE)

    def test_debug_duplicate_check_uses_selected_queue_and_cluster(self):
        expected = {SUBMIT.DEBUG_QUEUE: "bcloud-bj-zone1", SUBMIT.LANGFANG_QUEUE: "acloud-langfang"}
        self.assertEqual(SUBMIT.DEBUG_QUEUES, expected)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for queue, cluster in expected.items():
                manifest = {"debug_4gpu": True, "training_ranks": 4, "num_workers": 1,
                            "gpus_per_worker": 4, "queue": queue, "cluster": cluster}
                (directory / "run_manifest.json").write_text(json.dumps(manifest))
                with self.subTest(queue=queue), patch.object(SUBMIT, "manager") as manager:
                    manager.return_value.list_jobs.return_value = [SimpleNamespace(
                        job_id="active-test", job_name="juice_999m_4x5090_debug_active")]
                    with self.assertRaisesRegex(RuntimeError, "Existing matching active jobs"):
                        SUBMIT.submit(directory)
                    manager.return_value.list_jobs.assert_called_once_with(
                        cluster=cluster, queue=queue, history=False, limit=200)

    def test_full_recipe_rejects_bounded_data_and_changed_training_settings(self):
        cfg = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml")
        for overrides in ({"train_dataset_samples": [64] * 5},
                          {"train_datasets": ["bucket_vqav2_train"] * 5},
                          {"trajectory_config": "deployment/5090/configs/trajectory_tasks/abc130k_va_cluster_small.yaml"},
                          {"ckpt_every": 50}, {"save_keep": 2}, {"warmup_steps": 4},
                          {"learning_rate": 1e-4}, {"micro_batch_size": 2, "grad_accum_steps": 4},
                          {"micro_batch_size": 1, "batch_size": 384},
                          {"grad_accum_steps": 4, "batch_size": 384},
                          {"compile_model": False}, {"mixed_worker_tokenize": False},
                          {"mixed_merge_text": False}, {"vqa_compact_index": True},
                          {"trajectory_image_read_mode": "batched"}, {"num_workers": 8}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                CLUSTER.validate_recipe(replace(cfg, **overrides))
        with patch.object(CLUSTER.yaml, "safe_load", return_value={"max_episodes": 10}):
            with self.assertRaisesRegex(ValueError, "must not limit episodes"):
                CLUSTER.validate_recipe(cfg)

    def test_full_main_uses_48_ranks_and_preserves_the_default_process_group(self):
        for rank in (0, 8, 47):
            environment = {"RANK": str(rank), "LOCAL_RANK": str(rank % 8), "WORLD_SIZE": "48",
                           "LOCAL_WORLD_SIZE": "8", "WORKING_PATH": str(ROOT), "JUICE_CLUSTER_IO_CONFIRMED": "1"}
            with self.subTest(rank=rank), patch.dict(os.environ, environment), \
                    patch.object(CLUSTER.sys, "argv", ["launcher.py", "--full-48gpu", "--run-name", "full-test"]), \
                    patch.object(CLUSTER, "preflight") as preflight, patch.object(CLUSTER, "train") as train, \
                    patch.object(CLUSTER, "verify_debug_result") as debug_result, \
                    patch.object(CLUSTER.torch.cuda, "set_device") as device, \
                    patch.object(CLUSTER.dist, "init_process_group") as initialize, \
                    patch.object(CLUSTER.dist, "destroy_process_group") as destroy:
                CLUSTER.main()
                cfg = train.call_args.args[0]
                self.assertEqual((cfg.batch_size, cfg.num_steps, cfg.data_preparation_ranks), (3072, 40000, 32))
                self.assertEqual(cfg.train_dataset_samples, [0] * 5)
                preflight.assert_called_once_with(cfg, rank, rank % 8, world_size=48, gpus_per_worker=8)
                device.assert_called_once_with(rank % 8)
                self.assertEqual(initialize.call_args.args, ("nccl",))
                initialize.assert_called_once()
                destroy.assert_called_once_with()
                debug_result.assert_not_called()

    def test_full_main_rejects_small_data_and_wrong_world_size(self):
        with patch.object(CLUSTER.sys, "argv", ["launcher.py", "--full-48gpu", "--small-data", "--run-name", "bad"]):
            with self.assertRaisesRegex(ValueError, "Small data"):
                CLUSTER.main()
        for world_size in (4, 40, 64):
            with patch.dict(os.environ, {"WORLD_SIZE": str(world_size), "LOCAL_WORLD_SIZE": "8", "RANK": "0",
                                        "LOCAL_RANK": "0", "JUICE_CLUSTER_IO_CONFIRMED": "1"}), \
                    patch.object(CLUSTER.sys, "argv", ["launcher.py", "--full-48gpu", "--run-name", "bad"]):
                with self.assertRaisesRegex(ValueError, "6x8 submission"):
                    CLUSTER.main()

    def test_full_preflight_requires_six_distinct_eight_gpu_hosts(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = SimpleNamespace(output_dir=temporary, run_name="full", data_preparation_ranks=32,
                                  data_preparation_threads=16)
            run_dir = Path(temporary) / cfg.run_name
            run_dir.mkdir()
            reports = [{"hostname": f"node-{rank // 8}"} for rank in range(48)]
            preparation = SimpleNamespace(checked=lambda operation: operation(), exchange=lambda report: reports)
            probe = CLUSTER.torch.tensor([1176.0])
            group = object()
            with patch.object(CLUSTER, "DataPreparation", return_value=preparation) as prepare, \
                    patch.object(CLUSTER, "node_preflight", return_value=reports[0]), \
                    patch.object(CLUSTER.dist, "new_group", return_value=group), \
                    patch.object(CLUSTER.dist, "destroy_process_group") as destroy, \
                    patch.object(CLUSTER.dist, "barrier"), patch.object(CLUSTER.dist, "all_reduce"), \
                    patch.object(CLUSTER.torch.cuda, "set_device"), patch.object(CLUSTER.torch.cuda, "empty_cache"), \
                    patch.object(CLUSTER.torch.cuda, "mem_get_info", return_value=(32 * 2**30, 32 * 2**30)), \
                    patch.object(CLUSTER.torch.cuda.nccl, "version", return_value=(2, 27, 3)), \
                    patch.object(CLUSTER.torch, "tensor", return_value=probe):
                CLUSTER.preflight(cfg, 0, 0)
            prepare.assert_called_once_with(0, 48, group=group)
            destroy.assert_called_once_with(group)
            report = json.loads((run_dir / "cluster_preflight.json").read_text())
            self.assertEqual(report["hosts"], [f"node-{worker}" for worker in range(6)])
            self.assertEqual((report["world_size"], report["preparation_ranks"], report["nccl_all_reduce"]),
                             (48, 32, 1176.0))
            self.assertEqual(len(json.loads((run_dir / "node_reports.json").read_text())), 6)

    def test_full_submission_acceptance_requires_platform_success_and_remote_pass(self):
        marker = {"event": "cluster_debug_result", "status": "PASS", "steps": 100, "training_ranks": 4,
                  "checkpoint_readback": True, "output_directory": "/job_data/juice_train/accepted",
                  "data_scope": "bounded", "optimization_recipe": "O05CL", "micro_batch_size": 8,
                  "grad_accum_steps": 8, "learning_rate": 4e-4, "warmup_steps": 5000}
        for case in ("pass", "running", "wrong_queue", "wrong_gpu_count", "missing_marker", "failed_marker",
                     "short_run", "missing_checkpoint", "bucket_output", "old_recipe", "wrong_micro",
                     "old_learning_rate", "old_warmup", "missing_learning_rate"):
            with self.subTest(case=case):
                job = SimpleNamespace(status="Running" if case == "running" else "Succeeded",
                                      queue_name=SUBMIT.QUEUE if case == "wrong_queue" else SUBMIT.DEBUG_QUEUE,
                                      resource_summary={"gpu": 8 if case == "wrong_gpu_count" else 4})
                report = dict(marker)
                if case == "failed_marker":
                    report["status"] = "FAIL"
                if case == "short_run":
                    report["steps"] = 10
                if case == "missing_checkpoint":
                    report["checkpoint_readback"] = False
                if case == "bucket_output":
                    report["output_directory"] = "/horizon-bucket/accepted"
                if case == "old_recipe":
                    report.pop("optimization_recipe")
                if case == "wrong_micro":
                    report["micro_batch_size"] = 1
                if case == "old_learning_rate":
                    report["learning_rate"] = 1e-5
                if case == "old_warmup":
                    report["warmup_steps"] = 100
                if case == "missing_learning_rate":
                    report.pop("learning_rate")
                api = Mock()
                api.get_job.return_value = job
                api.get_job_logs.return_value = SimpleNamespace(content="" if case == "missing_marker" else json.dumps(report))
                if case == "pass":
                    result = SUBMIT.verified_cluster_acceptance("debug-job", api=api)
                    self.assertEqual(result["result"]["data_scope"], "bounded")
                    self.assertEqual(result["result"]["status"], "PASS")
                else:
                    with self.assertRaisesRegex(RuntimeError, "Full training requires"):
                        SUBMIT.verified_cluster_acceptance("debug-job", api=api)
        with patch.object(SUBMIT, "manager") as manager:
            with self.assertRaisesRegex(RuntimeError, "acceptance job"):
                SUBMIT.prepare(Path("unused"), Path("unused"), Path("unused"), full_48gpu=True, queue=SUBMIT.QUEUE)
            manager.assert_not_called()

    def test_full_submission_gates_and_duplicate_check_are_queue_scoped(self):
        expected = {SUBMIT.QUEUE: "bcloud-bj-zone1", SUBMIT.LANGFANG_QUEUE: "acloud-langfang"}
        self.assertEqual(SUBMIT.FULL_QUEUES, expected)
        valid = {"full_48gpu": True, "debug_4gpu": False, "training_ranks": 48, "num_workers": 6,
                 "gpus_per_worker": 8, "num_steps": 40000, "preparation_ranks": 32, "preparation_io_threads": 16,
                 "log_every": 100, "checkpoint_every": 500, "global_batch_size": 3072, "data_scope": "full",
                 "learning_rate": 4e-4, "warmup_steps": 5000,
                 "vqa_samples_per_source": [0] * 5, "trajectory_max_episodes": None, "output_bucket": None,
                 "output_storage": "job_data", "acceptance_job_id": "debug-job"}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for queue, cluster in expected.items():
                manifest = valid | {"queue": queue, "cluster": cluster}
                (directory / "run_manifest.json").write_text(json.dumps(manifest))
                with self.subTest(queue=queue), patch.object(SUBMIT, "manager") as manager, \
                        patch.object(SUBMIT, "verified_cluster_acceptance") as acceptance:
                    manager.return_value.list_jobs.return_value = [SimpleNamespace(
                        job_id="active-full", job_name="juice_999m_48x5090_40k_active")]
                    with self.assertRaisesRegex(RuntimeError, "Existing matching active jobs"):
                        SUBMIT.submit(directory)
                    acceptance.assert_called_once_with("debug-job", api=manager.return_value)
                    manager.return_value.list_jobs.assert_called_once_with(
                        cluster=cluster, queue=queue, history=False, limit=200)
                for overrides in ({"training_ranks": 40}, {"training_ranks": 64}, {"num_workers": 5},
                                  {"num_steps": 100}, {"preparation_ranks": 4}, {"data_scope": "bounded"},
                                  {"vqa_samples_per_source": [64] * 5}, {"trajectory_max_episodes": 10},
                                  {"queue": SUBMIT.DEBUG_QUEUE}, {"cluster": "wrong-cluster"},
                                  {"output_bucket": "robot_lab"}, {"global_batch_size": 384},
                                  {"learning_rate": 1e-5}, {"warmup_steps": 100}):
                    (directory / "run_manifest.json").write_text(json.dumps(manifest | overrides))
                    with self.subTest(queue=queue, overrides=overrides), patch.object(SUBMIT, "manager") as manager:
                        with self.assertRaisesRegex(RuntimeError, "blocked"):
                            SUBMIT.submit(directory)
                        manager.assert_not_called()

    def test_preflight_then_preparation_share_one_default_group_under_torchrun(self):
        with tempfile.TemporaryDirectory() as temporary:
            script = textwrap.dedent('''
                import os
                from pathlib import Path
                from types import SimpleNamespace
                from unittest.mock import patch
                import torch
                import torch.distributed as dist
                from juice.dataloader.common.preparation import collective_preparation
                from tests.helpers.submission_5090 import CLUSTER

                rank = int(os.environ["RANK"])
                cfg = SimpleNamespace(output_dir=os.environ["TEST_OUTPUT"], run_name="debug",
                                      data_preparation_ranks=4, data_preparation_threads=16)
                (Path(cfg.output_dir) / cfg.run_name).mkdir(parents=True, exist_ok=True)
                dist.init_process_group("gloo")
                try:
                    tensor = torch.tensor
                    def cpu_tensor(*args, **kwargs):
                        kwargs["device"] = "cpu"
                        return tensor(*args, **kwargs)
                    with patch.object(CLUSTER, "node_preflight", return_value={"hostname": "debug-node"}), \\
                            patch.object(torch.cuda, "set_device"), patch.object(torch.cuda, "empty_cache"), \\
                            patch.object(torch.cuda, "mem_get_info", return_value=(32 * 2**30, 32 * 2**30)), \\
                            patch.object(torch.cuda.nccl, "version", return_value=(2, 27, 3)), \\
                            patch.object(torch, "tensor", side_effect=cpu_tensor):
                        CLUSTER.preflight(cfg, rank, rank, world_size=4, gpus_per_worker=4)
                    assert dist.is_initialized()
                    with collective_preparation(rank, 4, io_threads=16, worker_ranks=4) as preparation:
                        preparation.agree({"phase": "training_data"})
                        assert list(preparation.map(lambda value: value * 2, range(8))) == [(value, value * 2) for value in range(8)]
                    assert dist.is_initialized()
                    total = torch.tensor(rank + 1)
                    dist.all_reduce(total)
                    assert total.item() == 10
                finally:
                    dist.destroy_process_group()
            ''')
            result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr=127.0.0.1", "--nnodes=1",
                                     "--nproc-per-node=4", "--no-python", sys.executable, "-c", script],
                                    env={**os.environ, "TEST_OUTPUT": temporary, "GLOO_SOCKET_IFNAME": "lo"},
                                    capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-8000:])

    def test_debug_acceptance_requires_training_logs_and_checkpoint_readback(self):
        cases = ("pass", "incomplete", "stopped", "missing_log", "nan_loss", "nan_gradient", "old_checkpoint",
                 "temporary_checkpoint", "wrong_checkpoint_step", "missing_optimizer", "nan_weight")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                run_dir = Path(temporary)
                result = {"step": 99 if case == "incomplete" else 100,
                          "reason": "stop_file" if case == "stopped" else "num_steps"}
                (run_dir / "result.json").write_text(json.dumps(result))
                records = [{"step": step, "loss": 1.0, "grad_norm": 0.1} for step in [1, *range(10, 101, 10)]]
                if case == "missing_log":
                    records.pop()
                if case in ("nan_loss", "nan_gradient"):
                    records[0]["loss" if case == "nan_loss" else "grad_norm"] = float("nan")
                (run_dir / "log.jsonl").write_text("\n".join(json.dumps(record) for record in records))
                checkpoint_dir = run_dir / "checkpoints"
                checkpoint_dir.mkdir()
                payload = {key: {"weight": CLUSTER.torch.tensor([1.0])} for key in ("model", "ema", "ema_fast", "optimizer")}
                payload["step"] = 50 if case == "wrong_checkpoint_step" else 100
                if case == "missing_optimizer":
                    del payload["optimizer"]
                if case == "nan_weight":
                    payload["model"]["weight"].fill_(float("nan"))
                CLUSTER.torch.save(payload, checkpoint_dir / "checkpoint_000100.pt")
                if case in ("old_checkpoint", "temporary_checkpoint"):
                    (checkpoint_dir / ("checkpoint_000050.pt" if case == "old_checkpoint" else "checkpoint_000100.tmp")).touch()
                if case == "pass":
                    report = CLUSTER.verify_debug_result(run_dir)
                    self.assertEqual((report["status"], report["training_ranks"], report["steps"]), ("PASS", 4, 100))
                    self.assertTrue(report["checkpoint_readback"])
                else:
                    with self.assertRaises(RuntimeError):
                        CLUSTER.verify_debug_result(run_dir)

    def test_submission_uses_verified_tag_and_does_not_replace_runtime(self):
        spec = json.loads((ROOT / "deployment/5090/configs/submit_48gpu_40k.json").read_text())
        self.assertEqual((spec["num_workers"], spec["gpu_per_worker"]), (6, 8))
        self.assertEqual(spec["queue_name"], "project-5090-robot-lab-bcloud-bj")
        self.assertEqual(spec["project_id"], "horizon-labs")
        self.assertEqual(spec["docker_image"], "docker.hobot.cc/imagesys/juice:m-n_1.1")
        self.assertEqual(spec["input_bucket"], "robot_lab,robot_lab2")
        self.assertIsNone(spec["output_bucket"])
        self.assertEqual(str(CLUSTER.OUTPUT_ROOT), "/job_data/juice_train")
        self.assertEqual(SUBMIT.OUTPUT_ROOT, CLUSTER.OUTPUT_ROOT)
        self.assertFalse(spec["execute"])
        self.assertEqual(spec["max_retries"], 0)
        self.assertEqual(spec["env"]["JUICE_CLUSTER_IO_CONFIRMED"], "0")
        self.assertEqual(spec["env"]["PYTHON_EXEC"], "/opt/juice-5090/bin/python")
        self.assertEqual(spec["python_launcher"], "torchrun")
        self.assertIn("submit/launcher.py", spec["python_executable"])
        self.assertTrue(spec["python_executable"].startswith("deployment/5090/"))
        self.assertIn("deployment/5090", spec["to_upload"])
        self.assertIn("data", spec["to_upload"])
        self.assertIn("evaluation", spec["to_upload"])
        self.assertIn("scripts", spec["to_upload"])
        self.assertNotIn("configs", spec["to_upload"])
        for path in spec["to_upload"]:
            self.assertTrue((ROOT / path).exists(), path)
        robotwin_spec = importlib.util.spec_from_file_location(
            "robotwin_submission", ROOT / "deployment/5090/submit/submit.py")
        robotwin_submission = importlib.util.module_from_spec(robotwin_spec)
        robotwin_spec.loader.exec_module(robotwin_submission)
        self.assertNotIn("configs", robotwin_submission.ROBOTWIN_UPLOAD)
        for path in robotwin_submission.ROBOTWIN_UPLOAD[:-1]:
            self.assertTrue((ROOT / path).exists(), path)
        self.assertNotIn("deployment", spec["to_upload"])
        self.assertFalse(any(".output" in path or ".docker" in path for path in spec["to_upload"]))
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            shutil.copytree(ROOT / "data", workspace / "data")
            shutil.copytree(ROOT / "deployment/5090", workspace / "5090")
            subprocess.run(["bash", "-ec", spec["cmd"][-3]], cwd=workspace, check=True)
            subprocess.run(["bash", "-ec", spec["cmd"][-1]], cwd=workspace, check=True)
            self.assertTrue((workspace / "deployment/5090/submit/launcher.py").is_file())
            self.assertEqual(SUBMIT.ROOT, ROOT)
            for config_path in (workspace / "deployment/5090/configs").glob("*.yaml"):
                cfg = TrainConfig.from_yaml(config_path)
                self.assertTrue((workspace / cfg.trajectory_config).is_file())
            for task_path in (workspace / "deployment/5090/configs/trajectory_tasks").glob("*.yaml"):
                task = CLUSTER.yaml.safe_load(task_path.read_text())
                if "episode_config" in task:
                    episode_path = (task_path.parent / task["episode_config"]).resolve()
                    self.assertTrue(episode_path.is_file())
                    episode = CLUSTER.yaml.safe_load(episode_path.read_text())
                    if episode.get("kind") == "collection":
                        self.assertTrue((episode_path.parent / episode["inventory"]).is_file())
                else:
                    self.assertTrue(task["sources"])
            self.assertTrue((workspace / "data/trajectory/inventory.json").is_file())
            self.assertTrue((workspace / "data/trajectory/tasks").is_dir())
        self.assertNotIn("pip install", "\n".join(spec["cmd"]))
        self.assertIn("/opt/juice-5090/bin", "\n".join(spec["cmd"]))
        self.assertIn("source deployment/5090/submit/cluster_storage.sh", spec["cmd"])

    def test_storage_requires_job_data_local_caches_and_free_space_without_origin(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "job_data" / "juice_train"
            root.parent.mkdir()
            run_dir = root / "test_run"
            cfg = SimpleNamespace(output_dir=str(root), run_name="test_run")
            env = {variable: "/tmp/juice-test" for variable in CLUSTER.CACHE_VARIABLES}
            with patch.object(CLUSTER, "OUTPUT_ROOT", root), patch.dict(os.environ, env), \
                    patch.object(CLUSTER.shutil, "disk_usage", return_value=SimpleNamespace(free=200 * 2**30)) as usage:
                self.assertEqual(CLUSTER.storage_preflight(cfg), {
                    "output_storage": "job_data", "output_directory": str(run_dir), "cache_storage": "/tmp"})
                self.assertTrue(run_dir.is_dir())
                self.assertEqual(list(run_dir.iterdir()), [])
                for forbidden in ("/horizon-bucket/output", "/jfs-public/output", "/tmp/output"):
                    with self.assertRaisesRegex(RuntimeError, "platform /job_data"):
                        CLUSTER.storage_preflight(SimpleNamespace(output_dir=forbidden, run_name="test_run"))
                with patch.dict(os.environ, {"HF_HOME": "/jfs-public/cache"}):
                    with self.assertRaisesRegex(RuntimeError, "HF_HOME"):
                        CLUSTER.storage_preflight(cfg)
                usage.return_value = SimpleNamespace(free=10 * 2**30)
                with self.assertRaisesRegex(RuntimeError, "100 GiB"):
                    CLUSTER.storage_preflight(cfg)

    def test_tensorboard_cannot_redirect_cluster_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "job_data" / "juice_train"
            root.parent.mkdir()
            cfg = replace(TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml"),
                          output_dir=str(root), run_name="events", tensorboard=True)
            env = {variable: "/tmp/juice-test" for variable in CLUSTER.CACHE_VARIABLES}
            env["TENSORBOARD_DIR"] = ""
            with patch.object(CLUSTER, "OUTPUT_ROOT", root), patch.dict(os.environ, env), \
                    patch.object(CLUSTER.shutil, "disk_usage", return_value=SimpleNamespace(free=200 * 2**30)):
                CLUSTER.storage_preflight(cfg)
                for directory in ("/jfs-public/events", "/tmp/events"):
                    with self.subTest(directory=directory), self.assertRaisesRegex(RuntimeError, "TensorBoard"):
                        CLUSTER.storage_preflight(replace(cfg, tensorboard_dir=directory))
                with patch.dict(os.environ, {"TENSORBOARD_DIR": "/jfs-public/events"}), \
                        self.assertRaisesRegex(RuntimeError, "TensorBoard"):
                    CLUSTER.storage_preflight(cfg)

    def test_cluster_cache_script_is_local_only_and_has_no_output_fallback(self):
        script = ROOT / "deployment/5090/submit/cluster_storage.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)
        text = script.read_text()
        self.assertIn("[[ ! -d /job_data ]]", text)
        self.assertIn("${JUICE_INPUT_BUCKETS:-robot_lab,robot_lab2}", text)
        self.assertIn('mountpoint -q "/horizon-bucket/$bucket"', text)
        self.assertIn("/tmp|/tmp/*)", text)
        self.assertIn('export HOME="$cache_root/juice-$JUICE_RUN_NAME"', text)
        self.assertIn('export TMPDIR="$(mktemp -d "$cache_root/juice-ipc.XXXXXXXX")"', text)
        self.assertIn('output_root="${JUICE_OUTPUT_ROOT:-/job_data/juice_train}"', text)
        self.assertIn('mkdir -p "$output_root/$JUICE_RUN_NAME"', text)
        self.assertNotIn("storage_origin", text)
        self.assertIn("node_${MACHINE_RANK:-0}.console.log", text)

    def test_shell_and_python_allow_platform_mapping_but_reject_output_redirects(self):
        script = (ROOT / "deployment/5090/submit/cluster_storage.sh").read_text()
        allowed = {"directory", "platform_link", "platform_link_chain"}
        cases = (*sorted(allowed), "missing_platform", "dangling_platform", "root_redirect", "run_redirect",
                 "bucket_platform", "jfs_platform", "bucket_alias_platform", "bucket_root", "jfs_run")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                disk = base / "node_disk"
                disk.mkdir()
                platform = base / "job_data"
                forbidden = (base / "bucket", base / "jfs")
                for location in forbidden:
                    location.mkdir()
                if case == "directory":
                    platform.mkdir()
                elif case == "platform_link_chain":
                    alias = base / "node_alias"
                    alias.symlink_to(disk, target_is_directory=True)
                    platform.symlink_to(alias, target_is_directory=True)
                elif case in ("bucket_platform", "jfs_platform"):
                    target = forbidden[case == "jfs_platform"] / "output"
                    target.mkdir()
                    platform.symlink_to(target, target_is_directory=True)
                elif case == "bucket_alias_platform":
                    forbidden[0].rmdir()
                    forbidden[0].symlink_to(disk, target_is_directory=True)
                    platform.symlink_to(disk, target_is_directory=True)
                elif case == "dangling_platform":
                    platform.symlink_to(base / "missing_disk", target_is_directory=True)
                elif case != "missing_platform":
                    platform.symlink_to(disk, target_is_directory=True)
                root = platform / "juice_train"
                run_dir = root / "test_run"
                if case in ("root_redirect", "run_redirect", "bucket_root", "jfs_run"):
                    outside = base / "outside"
                    outside.mkdir()
                    target = forbidden[0] if case == "bucket_root" else forbidden[1] if case == "jfs_run" else outside
                    redirected = root if case in ("root_redirect", "bucket_root") else run_dir
                    redirected.parent.mkdir(parents=True, exist_ok=True)
                    redirected.symlink_to(target, target_is_directory=True)
                mapped_script = script.replace("/tmp", str(base)).replace("/job_data", str(platform))
                mapped_script = mapped_script.replace("/horizon-bucket", str(forbidden[0]))
                mapped_script = mapped_script.replace("/jfs-public", str(forbidden[1]))
                result = subprocess.run(["bash", "-c", "mountpoint() { return 0; }\n" + mapped_script
                                         + '\nprintf "storage-ready\\n"\n'], capture_output=True, text=True,
                                        env={**os.environ, "JUICE_RUN_NAME": "test_run", "MACHINE_RANK": "0"}, timeout=10)
                cfg = SimpleNamespace(output_dir=str(root), run_name="test_run")
                env = {variable: str(base / "cache-test_run") for variable in CLUSTER.CACHE_VARIABLES}
                with patch.object(CLUSTER, "OUTPUT_ROOT", root), \
                        patch.object(CLUSTER, "NODE_CACHE_ROOT", base.resolve()), \
                        patch.object(CLUSTER, "FORBIDDEN_OUTPUT_ROOTS", forbidden), patch.dict(os.environ, env), \
                        patch.object(CLUSTER.shutil, "disk_usage", return_value=SimpleNamespace(free=200 * 2**30)):
                    if case in allowed:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn(f"Job output: {run_dir} -> {run_dir.resolve()}", result.stdout)
                        self.assertEqual(CLUSTER.storage_preflight(cfg)["output_directory"], str(run_dir))
                        self.assertIn("storage-ready", (run_dir / "node_0.console.log").read_text())
                    else:
                        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                        with self.assertRaises(RuntimeError):
                            CLUSTER.storage_preflight(cfg)
                        self.assertFalse((run_dir / "node_0.console.log").exists())
                        self.assertFalse((base / "juice-test_run").exists())

    def test_inputs_cannot_escape_bucket(self):
        with self.assertRaisesRegex(ValueError, "must remain in bucket"):
            CLUSTER.require_bucket_input("/jfs-public/input")

    def test_ssh_environment_skips_readonly_variables_and_preserves_quoted_values(self):
        value = "spaces ' quotes \" dollar $HOME; $(printf unexpected)"
        command = SUBMIT.forwarded_environment({"UID": "0", "EUID": "0", "BASH_FUNC_bad%%": "() {}", "TEST_VALUE": value})
        result = subprocess.run(["bash", "-e", "-c", command + ' printf "%s" "$TEST_VALUE"'],
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, value)
        self.assertNotIn("export UID=", command)
        self.assertNotIn("export EUID=", command)
        self.assertNotIn("BASH_FUNC", command)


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
                patch.object(CLUSTER.sys, "argv", ["launcher.py", "--tensorboard-4gpu", "--run-name", "tb-test"]), \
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
                patch.object(CLUSTER.sys, "argv", ["launcher.py", "--tensorboard-4gpu", "--run-name", "tb-test"]), \
                patch.object(CLUSTER.subprocess, "run", side_effect=RuntimeError("preflight failed")) as run:
            with self.assertRaisesRegex(RuntimeError, "preflight failed"):
                CLUSTER.main()
            run.assert_called_once()

    def test_controller_rejects_outer_torchrun(self):
        environment = {"RANK": "0", "WORKING_PATH": str(ROOT), "JUICE_CLUSTER_IO_CONFIRMED": "1"}
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(CLUSTER.sys, "prefix", "/opt/juice-5090"), \
                patch.object(CLUSTER.sys, "argv", ["launcher.py", "--tensorboard-4gpu", "--run-name", "tb-test"]), \
                patch.object(CLUSTER.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "not an outer torchrun"):
                CLUSTER.main()
            run.assert_not_called()

    def test_gpu_preflight_never_starts_training(self):
        environment = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "4",
                       "WORKING_PATH": str(ROOT), "JUICE_CLUSTER_IO_CONFIRMED": "1"}
        with patch.dict(os.environ, environment), \
                patch.object(CLUSTER.sys, "argv", ["launcher.py", "--tensorboard-4gpu", "--gpu-preflight",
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
            with patch.dict("sys.modules", sdk_modules), patch.object(SUBMIT, "protect_launcher"):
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
                              {"wall_time_minutes": 241}, {"learning_rate": 1e-5}, {"warmup_steps": 100},
                              {"tensorboard": False}, {"debug_4gpu": True}):
                (directory / "run_manifest.json").write_text(json.dumps(valid | overrides))
                with self.subTest(overrides=overrides), patch.object(SUBMIT, "manager") as manager:
                    with self.assertRaisesRegex(RuntimeError, "blocked"):
                        SUBMIT.submit(directory)
                    manager.assert_not_called()


if __name__ == "__main__":
    unittest.main()
