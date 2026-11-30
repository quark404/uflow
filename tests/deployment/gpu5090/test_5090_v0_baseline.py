"""Checks for the current 5090 full-data smoke baseline. Last modified: 2026-11-30."""

from zipfile import ZipFile

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import yaml

from juice.training.config import TrainConfig
from tests.helpers.submission_5090 import ROOT, load_5090
SUBMIT_DIR = ROOT / "deployment/5090"
CONFIG = SUBMIT_DIR / "configs/v0_local_4gpu_smoke.yaml"


class V0BaselineTests(unittest.TestCase):
    def test_runtime_tensorboard_events_are_readable_by_platform_service(self):
        from juice.training.monitoring.tensorboard import create_tensorboard_writer

        module = load_5090("submit/submit")
        cluster = Mock()
        with tempfile.TemporaryDirectory() as temporary:
            config = TrainConfig.from_yaml(CONFIG, output_dir=temporary, tensorboard_dir=temporary,
                                           run_name="permissions")

            def preflight(cfg):
                with create_tensorboard_writer(cfg, temporary, 0) as writer:
                    writer.add_scalar("startup/preflight_ready", 1.0, 0)
                    writer.flush()
                directory = Path(temporary) / cfg.run_name
                self.assertEqual(directory.stat().st_mode & 0o777, 0o755)
                events = list(directory.glob("events.out.tfevents.*"))
                self.assertTrue(events)
                for event in events:
                    self.assertEqual(event.stat().st_mode & 0o777, 0o644)
                raise RuntimeError("permissions verified")

            cluster.tensorboard_preflight.side_effect = preflight
            previous_umask = os.umask(0o077)
            try:
                with patch.object(TrainConfig, "from_yaml", return_value=config), \
                        patch.dict(sys.modules, {"deployment.5090.submit.launcher": cluster}), \
                        self.assertRaisesRegex(RuntimeError, "permissions verified"):
                    module.run("permissions")
            finally:
                os.umask(previous_umask)

    def test_tensorboard_two_gpu_500_step_recipe(self):
        module = load_5090("submit/submit")
        cfg, world, overrides = module.training_config("tensorboard-test", tensorboard_2gpu=True)
        self.assertEqual((world, cfg.micro_batch_size, cfg.grad_accum_steps, cfg.batch_size),
                         (2, 8, 2, 32))
        self.assertTrue(cfg.tensorboard and cfg.ddp_bf16_compress and cfg.compile_model)
        self.assertEqual((cfg.num_steps, cfg.validation_every, cfg.ckpt_every), (500, 250, 250))
        self.assertTrue(cfg.save_checkpoints)
        self.assertEqual(cfg.ckpt_milestones, [250, 500])
        self.assertEqual((cfg.validation_vqa_samples, cfg.validation_trajectory_episodes), (1000, 100))
        command = module.training_command(overrides, world)
        self.assertIn("ddp_bf16_compress=true", command)
        self.assertIn("grad_accum_steps=2", command)
        self.assertEqual(command[command.index("--training-world-size") + 1], "2")
        with self.assertRaisesRegex(ValueError, "own two-GPU"):
            module.training_config("invalid", tensorboard_2gpu=True, full_nodes=1)

    def test_local_validation_launcher_keeps_inputs_read_only_and_compile_cache(self):
        launcher = (SUBMIT_DIR / "scripts/run_local_validation.sh").read_text()
        storage = (SUBMIT_DIR / "submit/cluster_storage.sh").read_text()
        self.assertIn("source deployment/5090/submit/cluster_storage.sh", launcher)
        self.assertIn('export USER="${USER:-juice}" LOGNAME="${LOGNAME:-juice}"', launcher)
        self.assertIn('export TORCHINDUCTOR_CACHE_DIR="$HOME/torchinductor"', storage)
        self.assertIn('export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"', storage)
        self.assertIn("from torch._inductor.runtime.cache_dir_utils import cache_dir", launcher)
        self.assertIn("grep -qx ro", launcher)
        self.assertIn("--training-world-size 2", launcher)
        self.assertIn("micro_batch_size=8 grad_accum_steps=8 batch_size=128 num_steps=500", launcher)
        self.assertIn("validation_every=250 ckpt_every=250", launcher)
        self.assertIn("save_checkpoints=true", launcher)
        self.assertIn("'ckpt_milestones=[250,500]'", launcher)
        self.assertIn("--query-compute-apps=", launcher)
        self.assertNotIn("trajectory_config=", launcher)
        self.assertNotIn("trajectory_task_cache_dir=null", launcher)

    def test_robotwin_training_scripts_use_5090_loader_baseline(self):
        for name in ("run_full_pretrain_smoke.sh", "run_robotwin2_smoke.sh"):
            with self.subTest(script=name):
                launcher = (SUBMIT_DIR / "scripts" / name).read_text()
                self.assertIn("num_workers=16 prefetch=32", launcher)
        full_launcher = (SUBMIT_DIR / "scripts/run_full_pretrain_smoke.sh").read_text()
        self.assertIn("micro_batch_size=8 grad_accum_steps=16", full_launcher)
        self.assertIn("--merged-catalog /horizon-bucket/", full_launcher)

    def test_full_data_configuration(self):
        config = TrainConfig.from_yaml(CONFIG, num_steps=500)
        config.validate_batch_size(4)
        self.assertEqual((config.micro_batch_size, config.grad_accum_steps, config.batch_size), (8, 8, 256))
        self.assertEqual((config.data_preparation_ranks, config.data_preparation_threads), (32, 16))
        self.assertEqual((config.num_workers, config.prefetch), (16, 32))
        self.assertEqual((config.learning_rate, config.warmup_steps), (4e-4, 5000))
        self.assertTrue(config.compile_model and config.mixed_worker_tokenize and config.mixed_merge_text)
        self.assertTrue(config.ddp_bf16_compress)
        self.assertEqual(config.trajectory_checkpoint_every, 2)
        self.assertTrue(config.mixed_streaming_image_text)
        self.assertEqual(config.mixed_domain_cycle, ["vqa", "trajectory"])
        self.assertEqual((config.train_dataset_samples, config.vqa_source_weights), ([0] * 20, [1.] * 20))
        self.assertNotIn("bucket_coco_karpathy_caption_train", config.train_datasets)
        self.assertNotIn("bucket_cocotextv2_gpt4o_vqa_train", config.train_datasets)
        self.assertNotIn("bucket_robopoint_vqa_images_01_train", config.train_datasets)
        self.assertNotIn("bucket_visualwebinstruct_vqa_images_01_train", config.train_datasets)
        self.assertNotIn("allava_caption_laion", config.train_datasets)
        self.assertIn("allava_caption_vflan", config.train_datasets)
        self.assertEqual(config.shuffle_buffer, 8)
        self.assertTrue(config.save_checkpoints)
        self.assertEqual((config.validation_every, config.ckpt_every, config.save_keep), (1000, 5000, 8))
        self.assertFalse(config.mixed_defer_metrics)
        self.assertEqual(config.trajectory_image_read_mode, "batched")
        self.assertEqual(config.ckpt_milestones, list(range(5000, 40001, 5000)))
        self.assertTrue(config.tensorboard)
        catalog = json.loads((ROOT / config.dataset_info_path).read_text())
        self.assertTrue(set(catalog["datasets"]) < set(config.train_datasets))
        self.assertTrue(all(spec["root"].startswith("/horizon-bucket/") for spec in catalog["datasets"].values()))
        self.assertEqual(set(catalog["extensions"]["datasets"]),
                         {"sat", "infovqa", "docmatix", "pixelprose",
                          "coco_internvl", "coco_karpathy", "cocorem", "cocotextv2",
                          "okvqa", "tallyqa"})
        self.assertIsNone(config.image_text_dedup_index)
        self.assertTrue(config.trajectory_task_cache_dir.startswith("/horizon-bucket/robot_lab/users/yaoting.huang-labs/"))
        tasks = yaml.safe_load((ROOT / config.trajectory_config).read_text())
        source = yaml.safe_load(
            (ROOT / config.trajectory_config).parent.joinpath(tasks["episode_config"]).read_text())
        for path in (source["catalog"], source["annotations"]["root"], *source["splits"].values()):
            self.assertTrue(path.startswith("/horizon-bucket/"), path)
        self.assertNotIn("max_episodes", tasks)
        self.assertEqual({rule["name"] for rule in tasks["tasks"]},
                         {"action_policy", "goal_prediction", "world_model", "joint_va",
                          "world_model_no_language"})
        self.assertEqual(set(config.vla_tasks),
                         {"vqa_answer", "caption_joint", "caption_t2i", "caption_i2t",
                          "action_policy", "goal_prediction", "world_model", "joint_va",
                          "world_model_no_language"})
        self.assertEqual(config.vla_tasks["world_model_no_language"], 1.0)

    def test_cluster_run_uses_full_config_and_records_gpu(self):
        module = load_5090("submit/submit")
        with tempfile.TemporaryDirectory() as temporary:
            config = TrainConfig.from_yaml(CONFIG, output_dir=temporary, num_steps=500,
                                           validation_every=250, ckpt_every=250,
                                           save_checkpoints=True, ckpt_milestones=[250, 500])
            monitor = Mock()
            cluster = Mock()
            stages = Mock()
            stages.attach_mock(cluster.tensorboard_preflight, "tensorboard")
            with patch.object(TrainConfig, "from_yaml", return_value=config), \
                    patch.dict(sys.modules, {"deployment.5090.submit.launcher": cluster}), \
                    patch.object(module, "verify_bucket_inputs") as inputs, \
                    patch.object(module.subprocess, "Popen", return_value=monitor) as popen, \
                    patch.object(module.subprocess, "run") as run:
                stages.attach_mock(inputs, "inputs")
                module.run("test")
            cluster.tensorboard_preflight.assert_called_once_with(config)
            self.assertEqual([call[0] for call in stages.mock_calls], ["tensorboard", "inputs"])
            command = run.call_args.args[0]
            self.assertIn("--nproc_per_node=32", command)
            self.assertIn("--training-world-size", command)
            self.assertIn("num_steps=500", command)
            self.assertEqual(command[command.index("--training-world-size") + 1], "4")
            self.assertIn("validation_every=250", command)
            self.assertIn("ckpt_every=250", command)
            self.assertIn("ckpt_milestones=[250, 500]", command)
            self.assertIn("save_checkpoints=true", command)
            self.assertIn(module.CONFIG, command)
            inputs.assert_called_once_with(config)
            self.assertEqual(popen.call_args.args[0][0], "nvidia-smi")
            self.assertTrue((Path(temporary) / "test/gpu.csv").is_file())
            monitor.terminate.assert_called_once()
            monitor.wait.assert_called_once()

    def test_tensorboard_failure_stops_before_bucket_checks_or_training(self):
        module = load_5090("submit/submit")
        cluster = Mock()
        cluster.tensorboard_preflight.side_effect = RuntimeError("event readback failed")
        with tempfile.TemporaryDirectory() as temporary:
            config = TrainConfig.from_yaml(CONFIG, output_dir=temporary)
            with patch.object(TrainConfig, "from_yaml", return_value=config), \
                    patch.dict(sys.modules, {"deployment.5090.submit.launcher": cluster}), \
                    patch.object(module, "verify_bucket_inputs") as inputs, \
                    patch.object(module.subprocess, "Popen") as monitor, \
                    self.assertRaisesRegex(RuntimeError, "event readback failed"):
                module.run("broken-events")
            inputs.assert_not_called()
            monitor.assert_not_called()

    def test_only_head_node_runs_tensorboard_preflight(self):
        module = load_5090("submit/submit")
        cluster = Mock()
        with tempfile.TemporaryDirectory() as temporary:
            config = TrainConfig.from_yaml(CONFIG, output_dir=temporary)
            with patch.object(module, "training_config", return_value=(config, 32, {})), \
                    patch.dict(sys.modules, {"deployment.5090.submit.launcher": cluster}), \
                    patch.object(module.shutil, "disk_usage", return_value=SimpleNamespace(free=1000 * 2**30)), \
                    patch.object(module, "verify_bucket_inputs"), \
                    patch.object(module.subprocess, "Popen"), patch.object(module.subprocess, "run"):
                module.run("worker-events", full_nodes=4, node_rank=1, master_addr="10.0.0.1")
        cluster.tensorboard_preflight.assert_not_called()

    def test_cluster_two_gpu_validation_and_checkpoint_settings(self):
        module = load_5090("submit/submit")
        with tempfile.TemporaryDirectory() as temporary:
            config = TrainConfig.from_yaml(
                CONFIG, output_dir=temporary, batch_size=128, num_steps=200, validation_every=10,
                ckpt_every=100, save_checkpoints=True, save_keep=8, ckpt_milestones=[100, 200])
            config.validate_batch_size(2)
            monitor = Mock()
            with patch.object(TrainConfig, "from_yaml", return_value=config) as load, \
                    patch.dict(sys.modules, {"deployment.5090.submit.launcher": Mock()}), \
                    patch.object(module, "verify_bucket_inputs"), \
                    patch.object(module.subprocess, "Popen", return_value=monitor), \
                    patch.object(module.subprocess, "run") as run:
                module.run("validation-test", validation_2gpu=True)
            overrides = load.call_args.kwargs
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--training-world-size") + 1], "2")
            self.assertIn("--nproc_per_node=32", command)
            serialized = dict(item.split("=", 1) for item in command[command.index("--set") + 1:])
            self.assertEqual({key: json.loads(value) for key, value in serialized.items()}, overrides)
            self.assertEqual((overrides["num_steps"], overrides["batch_size"]), (200, 128))
            self.assertEqual((overrides["validation_every"], overrides["ckpt_every"]), (10, 100))
            self.assertTrue(overrides["save_checkpoints"])
            self.assertEqual(overrides["ckpt_milestones"], [100, 200])
            self.assertEqual((config.validation_vqa_samples, config.validation_trajectory_episodes), (1000, 100))
            self.assertEqual(config.validation_seed, 4242)
            monitor.terminate.assert_called_once()
            monitor.wait.assert_called_once()

    def test_full_training_preserves_baseline_and_all_5k_checkpoints(self):
        from juice.training.checkpoint import prune_checkpoints

        module = load_5090("submit/submit")
        baseline = TrainConfig.from_yaml(CONFIG)
        for nodes, batch in ((4, 2048), (1, 512)):
            with self.subTest(nodes=nodes):
                cfg, world, overrides = module.training_config("full-test", full_nodes=nodes)
                self.assertEqual((world, cfg.batch_size), (nodes * 8, batch))
                self.assertEqual((cfg.num_steps, cfg.validation_every, cfg.ckpt_every), (40000, 1000, 5000))
                self.assertEqual(cfg.ckpt_milestones, list(range(5000, 40001, 5000)))
                self.assertEqual(cfg.save_keep, 8)
                self.assertTrue(cfg.save_checkpoints and cfg.tensorboard)
                for key, value in baseline.to_dict().items():
                    if key not in overrides:
                        self.assertEqual(cfg.to_dict()[key], value, key)
                self.assertEqual((cfg.validation_vqa_samples, cfg.validation_trajectory_episodes,
                                  cfg.validation_seed), (1000, 100, 4242))
                with tempfile.TemporaryDirectory() as temporary:
                    directory = Path(temporary)
                    for step in cfg.ckpt_milestones:
                        (directory / f"checkpoint_{step:06d}.pt").touch()
                        prune_checkpoints(directory, cfg.save_keep, cfg.ckpt_milestones)
                    self.assertEqual(len(list(directory.glob("checkpoint_*.pt"))), 8)

    def test_full_training_commands_use_correct_global_and_local_ranks(self):
        module = load_5090("submit/submit")
        for nodes in (1, 4):
            cfg, world, overrides = module.training_config("full-test", full_nodes=nodes)
            for rank in range(nodes):
                command = module.training_command(
                    overrides, world, full_nodes=nodes, node_rank=rank, master_addr="10.0.0.1")
                self.assertIn(f"--nnodes={nodes}", command)
                self.assertIn(f"--nproc_per_node={32 // nodes}", command)
                self.assertEqual(command[command.index("--training-world-size") + 1], str(world))
                self.assertIn("validation_every=1000", command)
                self.assertIn("ckpt_every=5000", command)
                self.assertIn(f"batch_size={cfg.batch_size}", command)
                if nodes == 1:
                    self.assertIn("--standalone", command)
                else:
                    self.assertNotIn("--standalone", command)
                    self.assertIn(f"--node-rank={rank}", command)
                    self.assertIn("--master-addr=10.0.0.1", command)
                    self.assertIn("--master-port=1227", command)
        with self.assertRaisesRegex(ValueError, "reachable master"):
            module.training_command({}, 32, full_nodes=4)
        with self.assertRaisesRegex(ValueError, "node rank"):
            module.training_command({}, 32, full_nodes=4, node_rank=4)
        with self.assertRaises(ValueError):
            module.training_config("full-test", full_nodes=4, validation_2gpu=True)

    def test_large_batch_budget_changes_only_accumulation_and_training_length(self):
        from juice.training.checkpoint import prune_checkpoints

        module = load_5090("submit/submit")
        for nodes, accumulation in ((1, 64), (4, 16)):
            with self.subTest(nodes=nodes):
                baseline, _, _ = module.training_config("pretrain-test", full_nodes=nodes, optimized=True)
                config, world, overrides = module.training_config(
                    "pretrain-test", full_nodes=nodes, optimized=True,
                    global_batch_size=4096, num_steps=60000)
                self.assertEqual(config.to_dict(), baseline.to_dict() | {
                    "batch_size": 4096, "grad_accum_steps": accumulation, "num_steps": 60000,
                    "save_keep": 12, "ckpt_milestones": list(range(5000, 60001, 5000)),
                })
                self.assertEqual(world * config.micro_batch_size * config.grad_accum_steps, 4096)
                command = module.training_command(
                    overrides, world, full_nodes=nodes, master_addr="10.0.0.1")
                for setting in ("batch_size=4096", f"grad_accum_steps={accumulation}", "num_steps=60000"):
                    self.assertIn(setting, command)
                with tempfile.TemporaryDirectory() as temporary:
                    directory = Path(temporary)
                    for step in config.ckpt_milestones:
                        (directory / f"checkpoint_{step:06d}.pt").touch()
                        prune_checkpoints(directory, config.save_keep, config.ckpt_milestones)
                    self.assertEqual(len(list(directory.glob("checkpoint_*.pt"))), 12)

    def test_large_batch_budget_rejects_invalid_topology_and_incomplete_domain_cycles(self):
        module = load_5090("submit/submit")
        for overrides in ({"global_batch_size": 0}, {"global_batch_size": -4096},
                          {"global_batch_size": True}, {"global_batch_size": 4097},
                          {"global_batch_size": 96}, {"num_steps": 0}, {"num_steps": 1.5}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                module.training_config("invalid", full_nodes=1, optimized=True, **overrides)
        for overrides in ({"global_batch_size": 4096}, {"num_steps": 60000}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "full training"):
                module.training_config("invalid", **overrides)

    def test_bf16_comparison_changes_only_gradient_communication(self):
        module = load_5090("submit/submit")
        baseline, world, _ = module.training_config("compression-test", bf16_compress=False)
        compressed, compressed_world, overrides = module.training_config("compression-test", bf16_compress=True)
        self.assertEqual((world, compressed_world), (4, 4))
        self.assertEqual(compressed.to_dict(), baseline.to_dict() | {"ddp_bf16_compress": True})
        self.assertEqual((baseline.micro_batch_size, baseline.grad_accum_steps, baseline.batch_size), (8, 8, 256))
        self.assertEqual((baseline.num_steps, baseline.validation_every, baseline.ckpt_every), (500, 250, 250))
        self.assertEqual(baseline.ckpt_milestones, [250, 500])
        self.assertTrue(baseline.compile_model and baseline.tensorboard)
        self.assertEqual(baseline.language_protocol, "pre")
        command = module.training_command(overrides, world)
        self.assertIn("ddp_bf16_compress=true", command)
        self.assertIn("batch_size=256", command)
        for mode in ({"optimized": True}, {"full_nodes": 1}, {"ablation": "baseline"}, {"validation_2gpu": True}):
            with self.assertRaisesRegex(ValueError, "four-GPU recipe"):
                module.training_config("invalid", bf16_compress=True, **mode)

    def test_bf16_comparison_runs_both_variants_sequentially(self):
        module = load_5090("submit/submit")
        original_run = module.run
        with patch.dict(sys.modules, {"deployment.5090.submit.launcher": Mock()}), patch.object(module, "run") as run:
            original_run("comparison", bf16_comparison=True)
        self.assertEqual(run.call_args_list, [
            unittest.mock.call("comparison_fp32", bf16_compress=False),
            unittest.mock.call("comparison_bf16", bf16_compress=True),
        ])

    def test_ablation_matrix_changes_only_registered_options(self):
        module = load_5090("submit/submit")
        expected = {
            "baseline": {},
            "pin": {"mixed_pin_memory": True, "mixed_non_blocking": True},
            "copy": {"mixed_pin_memory": True, "mixed_non_blocking": True, "mixed_copy_stream": True},
            "ema": {"ema_cache_parameters": True},
            "tasks": {"mixed_prepare_tasks": True},
            "batched": {"trajectory_image_read_mode": "batched"},
            "vision": {"mixed_merge_vision": True},
            "diagnostic": {"profile_steps": 200, "data_profile_every": 8,
                           "profile_image_io": True, "profile_tail": True},
        }
        self.assertEqual(module.ABLATIONS, expected)
        baseline, _, _ = module.training_config("ablation-test")
        for name, changes in expected.items():
            with self.subTest(ablation=name):
                cfg, world, overrides = module.training_config("ablation-test", ablation=name)
                self.assertEqual(world, 4)
                self.assertEqual(cfg.to_dict(), baseline.to_dict() | changes)
                self.assertEqual((cfg.num_steps, cfg.batch_size, cfg.validation_every, cfg.ckpt_every),
                                 (500, 256, 250, 250))
                self.assertEqual(cfg.ckpt_milestones, [250, 500])
                command = module.training_command(overrides, world)
                serialized = dict(item.split("=", 1) for item in command[command.index("--set") + 1:])
                self.assertEqual({key: json.loads(value) for key, value in serialized.items()}, overrides)
                for kwargs in ({"full_nodes": 1}, {"full_nodes": 4}, {"validation_2gpu": True}):
                    with self.assertRaisesRegex(ValueError, "four-GPU"):
                        module.training_config("invalid", ablation=name, **kwargs)
        with self.assertRaisesRegex(ValueError, "registered"):
            module.training_config("invalid", ablation="unknown")

    def test_optimized_recipe_preserves_data_batch_and_original_baseline(self):
        module = load_5090("submit/submit")
        expected = {
            "micro_batch_size": 8,
            "grad_accum_steps": 4,
            "mixed_defer_metrics": False,
            "trajectory_image_read_mode": "batched",
        }
        self.assertEqual(module.OPTIMIZED, expected)
        for nodes in (None, 1, 4):
            with self.subTest(nodes=nodes):
                baseline, world, _ = module.training_config("recipe-test", full_nodes=nodes)
                cfg, optimized_world, overrides = module.training_config(
                    "recipe-test", full_nodes=nodes, optimized=True)
                expected_changes = expected | ({"grad_accum_steps": 8} if nodes else {})
                self.assertEqual(optimized_world, world)
                self.assertEqual(cfg.to_dict(), baseline.to_dict() | expected_changes | {
                    "batch_size": world * 8 * (8 if nodes else 4),
                })
                self.assertEqual(cfg.batch_size, world * (64 if nodes else 32))
                self.assertEqual((cfg.num_workers, cfg.prefetch), (16, 32))
                self.assertFalse(cfg.mixed_merge_vision or cfg.mixed_pin_memory or cfg.mixed_copy_stream)
                self.assertFalse(cfg.mixed_prepare_tasks or cfg.ema_cache_parameters)
                command = module.training_command(
                    overrides, world, full_nodes=nodes,
                    master_addr="10.0.0.1" if nodes == 4 else None)
                serialized = dict(item.split("=", 1) for item in command[command.index("--set") + 1:])
                self.assertEqual({key: json.loads(value) for key, value in serialized.items()}, overrides)
                for key, value in expected_changes.items():
                    self.assertEqual(overrides[key], value)
                unchanged, _, _ = module.training_config("recipe-test", full_nodes=nodes)
                self.assertEqual(unchanged.to_dict(), baseline.to_dict())
        batched, _, _ = module.training_config("recipe-test", ablation="batched")
        micro8, _, _ = module.training_config("recipe-test", optimized=True)
        self.assertEqual(micro8.to_dict(), batched.to_dict() | {
            "micro_batch_size": 8, "grad_accum_steps": 4, "batch_size": 128,
        })
        for kwargs in ({"ablation": "baseline"}, {"ablation": "batched"}, {"validation_2gpu": True}):
            with self.assertRaisesRegex(ValueError, "optimized recipe"):
                module.training_config("invalid", optimized=True, **kwargs)

    def test_submit_rejects_unsafe_custom_run_name(self):
        module = load_5090("submit/submit")
        with self.assertRaisesRegex(ValueError, "invalid run name"):
            module.submit(Path("."), apsw_wheel=Path(module.APSW_WHEEL), run_name="unsafe name")

    def test_full_submissions_select_queue_and_network_without_submitting(self):
        try:
            from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig
            from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
            from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
        except ModuleNotFoundError:
            self.skipTest("cluster submission SDK is not installed")

        module = load_5090("submit/submit")
        fake_plan = Mock()
        fake_plan.sdk_submit_config.to_str.return_value = "{}"
        cases = [{"full_nodes": nodes} for nodes in (1, 4)]
        cases += [{"full_nodes": 4, "full_queue": "project-5090-robot-lab-acloud-langfang",
                   "num_steps": 100000, "global_batch_size": 4096}]
        cases += [{"ablation": name} for name in module.ABLATIONS]
        cases += [{"optimized": True}, *({"optimized": True, "full_nodes": nodes} for nodes in (1, 4))]
        cases += [{"optimized": True, "full_nodes": 1, "full_queue": "project-5090-horizon-labs-aidc"}]
        cases += [{"full_nodes": 1, "run_name": "c19-mixed-5090-r1"}]
        cases += [{"optimized": True, "full_nodes": nodes, "global_batch_size": 4096, "num_steps": 60000}
                  for nodes in (1, 4)]
        cases += [{"bf16_comparison": True}, {"tensorboard_2gpu": True},
                  {"tensorboard_2gpu": True, "tensorboard_queue": module.QUEUE}]
        for nodes, queue in (
                (None, "project-5090-horizon-labs-aidc"),
                (4, "project-5090-horizon-labs-aidc"),
                (1, "project-5090-robot-lab-bcloud-bj"),
                (1, "unknown")):
            with self.subTest(invalid_queue=queue, nodes=nodes), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                wheel = root / module.APSW_WHEEL
                wheel.write_bytes(b"test-wheel")
                with self.assertRaisesRegex(ValueError, "full queue"):
                    module.submit(root / "submission", apsw_wheel=wheel, full_nodes=nodes, full_queue=queue)
        for mode in cases:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                wheel = root / module.APSW_WHEEL
                wheel.write_bytes(b"test-wheel")
                langfang_4x8 = (mode.get("full_nodes") == 4
                               and mode.get("full_queue") == "project-5090-robot-lab-acloud-langfang")
                digest = module.LANGFANG_IMAGE_DIGEST if langfang_4x8 else module.TENSORBOARD_IMAGE_DIGEST
                image = [{"RepoDigests": ["image@" + digest]}]
                fk_wheels = None
                if langfang_4x8:
                    wheel = None
                    fk_wheels = root / "wheels"
                    fk_wheels.mkdir()
                    with ZipFile(fk_wheels / "pytorch_kinematics-0.7.6-py3-none-any.whl", "w") as archive:
                        archive.writestr("pytorch_kinematics-0.7.6.dist-info/WHEEL", "Wheel-Version: 1.0\n")
                directory = root / "submission"
                def prepare_submission(*args):
                    upload = directory / "upload"
                    upload.mkdir()
                    (upload / "robo_orchard_to_upload.tar").write_bytes(b"uploaded")
                    return fake_plan

                with patch.object(module, "manager") as manager, \
                        patch.object(module.subprocess, "check_output", return_value=json.dumps(image).encode()), \
                        patch.object(module.shutil, "copytree", side_effect=lambda source, target, **kwargs: target.mkdir(parents=True)) as copytree, \
                        patch.object(module.shutil, "copy2"), \
                        patch.object(module, "protect_launcher"), \
                        patch("robo_orchard_jobs.job_submit.aidi.job_config.JobSubmitParamForAIDI",
                              wraps=JobSubmitParamForAIDI) as config, \
                        patch.object(AIDIJobSubmitter, "prepare_submission", side_effect=prepare_submission), \
                        patch.object(AIDISDKSubmitConfig, "from_str") as sdk:
                    manager.return_value.list_jobs.return_value = [
                        SimpleNamespace(job_name="juice_v0_ablation_unrelated_20261106")]
                    sdk.return_value.command_impl.return_value = SimpleNamespace(job_id="fake", job_name="fake")
                    module.submit(directory, apsw_wheel=wheel, fk_wheels=fk_wheels, **mode)
                for copied in copytree.call_args_list:
                    self.assertEqual(copied.kwargs["ignore"]("", [".result", "policy.py"]), {".result"})
                self.assertFalse((directory / "upload/robo_orchard_to_upload.tar").exists())
                self.assertTrue((directory / "source").is_dir())
                self.assertTrue((directory / "accepted_job.json").is_file())
                params = config.call_args.kwargs
                nodes = mode.get("full_nodes")
                receipt = json.loads((directory / "accepted_job.json").read_text())
                if run_name := mode.get("run_name"):
                    self.assertEqual(params["job_name"], run_name)
                    self.assertIn(f"--run-name {run_name}", params["python_executable"])
                    self.assertEqual(params["env"]["JUICE_RUN_NAME"], run_name)
                    frozen = json.loads((directory / "training_config.json").read_text())
                    self.assertEqual(frozen["run_name"], run_name)
                optimized = mode.get("optimized", False)
                self.assertEqual(receipt["optimized"], optimized)
                expected_recipe = module.OPTIMIZED | ({"grad_accum_steps": 8} if nodes else {})
                if mode.get("global_batch_size") is not None:
                    expected_recipe["grad_accum_steps"] = mode["global_batch_size"] // (nodes * 8 * 8)
                self.assertEqual(receipt["recipe_overrides"], expected_recipe if optimized else {})
                self.assertEqual("--optimized" in params["python_executable"], optimized)
                if optimized:
                    self.assertTrue(params["job_name"].startswith("juice_v0_optimized_"))
                    self.assertEqual((receipt["micro_batch_size"], receipt["grad_accum_steps"]),
                                     (8, expected_recipe["grad_accum_steps"]))
                    frozen = json.loads((directory / "training_config.json").read_text())
                    self.assertFalse(frozen["mixed_defer_metrics"])
                    self.assertEqual(frozen["trajectory_image_read_mode"], "batched")
                if nodes is None:
                    name = mode.get("ablation")
                    comparison = mode.get("bf16_comparison", False)
                    tensorboard = mode.get("tensorboard_2gpu", False)
                    queue, cluster = ((module.BF16_QUEUE, "hcloud") if comparison or tensorboard
                                      else (module.QUEUE, module.CLUSTER))
                    if mode.get("tensorboard_queue") == module.QUEUE:
                        queue, cluster = module.QUEUE, module.CLUSTER
                    manager.return_value.list_jobs.assert_called_once_with(
                        cluster=cluster, queue=queue, history=False, limit=200)
                    receipt = json.loads((directory / "accepted_job.json").read_text())
                    self.assertEqual((receipt["queue"], receipt["gpu"], receipt["nodes"]),
                                     (queue, 2 if tensorboard else 4, 1))
                    self.assertEqual((params["num_workers"], params["gpu_per_worker"]),
                                     (1, 2 if tensorboard else 4))
                    self.assertEqual(params["wall_time"], 240)
                    if tensorboard:
                        self.assertIn("--tensorboard-2gpu", params["python_executable"])
                        self.assertNotIn("evaluation", [Path(path).name for path in params["to_upload"]])
                        self.assertEqual((receipt["steps"], receipt["global_batch_size"]), (500, 32))
                        self.assertTrue(receipt["ddp_bf16_compress"])
                        self.assertEqual((receipt["validation_every"], receipt["checkpoint_every"]), (250, 250))
                        self.assertEqual(receipt["checkpoint_milestones"], [250, 500])
                        continue
                    self.assertEqual((receipt["steps"], receipt["global_batch_size"]),
                                     (500, 128 if optimized else 256))
                    self.assertEqual((receipt["validation_every"], receipt["checkpoint_every"]), (250, 250))
                    self.assertEqual(receipt["checkpoint_milestones"], [250, 500])
                    self.assertEqual(receipt["ablation_overrides"], module.ABLATIONS[name] if name else {})
                    if name:
                        self.assertIn(f"--ablation {name}", params["python_executable"])
                        self.assertTrue(params["job_name"].startswith(f"juice_v0_ablation_{name}_"))
                    self.assertEqual(params["env"]["NCCL_SOCKET_IFNAME"], "lo")
                    if comparison:
                        self.assertIn("--bf16-comparison", params["python_executable"])
                        self.assertNotIn("evaluation", [Path(path).name for path in params["to_upload"]])
                        self.assertEqual(receipt["total_training_steps"], 1000)
                        configs = json.loads((directory / "comparison_configs.json").read_text())
                        self.assertEqual(configs["bf16"], configs["fp32"] | {
                            "run_name": configs["fp32"]["run_name"].removesuffix("_fp32") + "_bf16",
                            "ddp_bf16_compress": True,
                        })
                        self.assertEqual(receipt["comparison_order"], ["fp32", "bf16"])
                        self.assertEqual(set(receipt["comparison_runs"]), {"fp32", "bf16"})
                    continue
                queue, cluster = module.FULL_QUEUES[nodes]
                if mode.get("full_queue"):
                    queue = mode["full_queue"]
                    cluster = ("acloud-langfang" if queue.endswith("acloud-langfang") else "hcloud")
                manager.return_value.list_jobs.assert_called_once_with(
                    cluster=cluster, queue=queue, history=False, limit=200)
                receipt = json.loads((directory / "accepted_job.json").read_text())
                self.assertEqual((receipt["queue"], receipt["gpu"], receipt["nodes"]), (queue, nodes * 8, nodes))
                steps = mode.get("num_steps", 40000)
                batch = mode.get("global_batch_size", nodes * 512)
                self.assertEqual((receipt["steps"], receipt["global_batch_size"]),
                                 (steps, batch))
                self.assertEqual((receipt["validation_every"], receipt["checkpoint_every"]), (1000, 5000))
                self.assertEqual(receipt["checkpoint_milestones"], list(range(5000, steps + 1, 5000)))
                self.assertEqual((params["num_workers"], params["gpu_per_worker"]), (nodes, 8))
                self.assertEqual(params["wall_time"], 10080)
                self.assertIn(f"--full-nodes {nodes}", params["python_executable"])
                if mode.get("global_batch_size") is not None:
                    self.assertIn("--global-batch-size 4096", params["python_executable"])
                    self.assertIn(f"--num-steps {steps}", params["python_executable"])
                    self.assertIn(f"_{steps // 1000}k_batch4096_", params["job_name"])
                    frozen = json.loads((directory / "training_config.json").read_text())
                    self.assertEqual((frozen["batch_size"], frozen["num_steps"]), (4096, steps))
                if langfang_4x8:
                    self.assertTrue(params["docker_image"].endswith("@" + digest))
                    self.assertIn("/opt/juice-5090/bin/python -c 'import pytorch_kinematics'", params["cmd"])
                    self.assertTrue(params["env"]["JUICE_NEW_RUN_MARKER"].startswith(".launch-"))
                    self.assertIsNone(receipt["apsw_wheel"])
                if nodes == 4:
                    self.assertNotIn("NCCL_SOCKET_IFNAME", params["env"])
                    self.assertNotIn("GLOO_SOCKET_IFNAME", params["env"])
                    self.assertIn("unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE", params["cmd"])
                    self.assertIn('--node-rank "$MACHINE_RANK"', params["python_executable"])
                    self.assertIn('--master-addr "$MAIN_PROCESS_IP"', params["python_executable"])
                else:
                    self.assertEqual(params["env"]["NCCL_SOCKET_IFNAME"], "lo")

    def test_bucket_path_rejects_non_bucket_and_symlink_escape(self):
        module = load_5090("submit/submit")
        with self.assertRaisesRegex(ValueError, "absolute bucket"):
            module.bucket_input("relative/path")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "input bucket"):
                module.bucket_input(temporary)
            with patch.object(Path, "resolve", return_value=Path(temporary)):
                with self.assertRaisesRegex(ValueError, "input bucket"):
                    module.bucket_input("/horizon-bucket/robot_lab/escaped")

    def test_bucket_preflight_checks_nested_members_and_catalog_packs(self):
        module = load_5090("submit/submit")
        root = "/horizon-bucket/robot_lab"
        cfg = TrainConfig.from_yaml(CONFIG, image_text_dedup_index=f"{root}/dedup.sqlite")
        image_catalog = {name: {"root": f"{root}/images", "adapter": "lmdb_vqa"}
                         for name in cfg.train_datasets}
        source = {"catalog": f"{root}/catalog.sqlite", "splits": {"train": f"{root}/train"},
                  "annotations": {"root": f"{root}/annotations"}}
        member = [(Path(f"{root}/images/train"), {}, 5, 5)]
        connection = MagicMock()
        connection.__enter__.return_value.execute.return_value = [(f"{root}/train/pack",)]
        with patch.object(Path, "resolve", autospec=True, side_effect=lambda path, **kwargs: path), \
                patch("juice.dataloader.vqa.catalog.load_catalog", return_value=image_catalog), \
                patch("juice.dataloader.vqa.deduplication.DedupIndex") as dedup, \
                patch("juice.dataloader.common.shard_catalog.collection_members", return_value=member) as members, \
                patch("juice.dataloader.trajectory.loader.load_training_sources", return_value=[source]), \
                patch("juice.dataloader.common.trajectory_cache_io.read_index_connection", return_value=connection), \
                patch.dict(module.os.environ, JUICE_T5_DIR=f"{root}/t5", JUICE_SIGLIP2_DIR=f"{root}/siglip"):
            module.verify_bucket_inputs(cfg)
            dedup.assert_called_once_with(Path(cfg.image_text_dedup_index))
            dedup.return_value.__enter__.return_value.require_members.assert_called_once_with(
                {name: member for name in cfg.train_datasets})
            self.assertEqual(members.call_count, len(cfg.train_datasets))
            members.return_value = [(Path("/jfs-public/images/train"), {}, 5, 5)]
            with self.assertRaisesRegex(ValueError, "input bucket"):
                module.verify_bucket_inputs(cfg)
            members.return_value = member
            connection.__enter__.return_value.execute.return_value = [(f"{root}/val/pack",)]
            with self.assertRaisesRegex(ValueError, "escapes the train split"):
                module.verify_bucket_inputs(cfg)
            connection.__enter__.return_value.execute.return_value = [("/jfs-public/train/pack",)]
            with self.assertRaisesRegex(ValueError, "input bucket"):
                module.verify_bucket_inputs(cfg)


if __name__ == "__main__":
    unittest.main()
