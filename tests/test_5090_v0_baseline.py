"""Checks for the current 5090 full-data smoke baseline."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import yaml

from juice.train.config import TrainConfig


ROOT = Path(__file__).resolve().parents[1]
SUBMIT_DIR = ROOT / "training_submit/5090"
CONFIG = SUBMIT_DIR / "configs/v0_local_4gpu_smoke.yaml"


class V0BaselineTests(unittest.TestCase):
    def test_local_validation_launcher_keeps_inputs_read_only_and_compile_cache(self):
        launcher = (SUBMIT_DIR / "run_local_validation.sh").read_text()
        storage = (SUBMIT_DIR / "cluster_storage.sh").read_text()
        self.assertIn("source training_submit/5090/cluster_storage.sh", launcher)
        self.assertIn('export USER="${USER:-juice}" LOGNAME="${LOGNAME:-juice}"', launcher)
        self.assertIn('export TORCHINDUCTOR_CACHE_DIR="$HOME/torchinductor"', storage)
        self.assertIn("from torch._inductor.runtime.cache_dir_utils import cache_dir", launcher)
        self.assertIn("grep -qx ro", launcher)
        self.assertIn("--training-world-size 2", launcher)
        self.assertIn("batch_size=32 num_steps=200 validation_every=10 ckpt_every=100", launcher)
        self.assertIn("save_checkpoints=true", launcher)
        self.assertIn("'ckpt_milestones=[100,200]'", launcher)

    def test_full_data_configuration(self):
        config = TrainConfig.from_yaml(CONFIG, num_steps=500)
        config.validate_batch_size(4)
        self.assertEqual((config.micro_batch_size, config.grad_accum_steps, config.batch_size), (2, 8, 64))
        self.assertEqual((config.data_preparation_ranks, config.data_preparation_threads), (32, 16))
        self.assertEqual((config.num_workers, config.prefetch), (4, 4))
        self.assertEqual((config.learning_rate, config.warmup_steps), (4e-4, 5000))
        self.assertTrue(config.compile_model and config.mixed_worker_tokenize and config.mixed_merge_text)
        self.assertTrue(config.mixed_streaming_image_text)
        self.assertEqual(config.mixed_domain_cycle, ["vqa", "trajectory"])
        self.assertEqual((config.train_dataset_samples, config.vqa_source_weights), ([0] * 10, [1.] * 10))
        self.assertEqual(config.shuffle_buffer, 8)
        self.assertTrue(config.save_checkpoints)
        self.assertEqual((config.validation_every, config.ckpt_every, config.save_keep), (500, 5000, 8))
        self.assertEqual(config.ckpt_milestones, list(range(5000, 40001, 5000)))
        self.assertTrue(config.tensorboard)
        catalog = json.loads((ROOT / config.dataset_info_path).read_text())["datasets"]
        self.assertEqual(set(config.train_datasets), set(catalog))
        self.assertTrue(all(catalog[name]["root"].startswith("/horizon-bucket/") for name in config.train_datasets))
        self.assertTrue(config.trajectory_task_cache_dir.startswith("/horizon-bucket/robot_lab/users/yaoting.huang-labs/"))
        tasks = yaml.safe_load((ROOT / config.trajectory_config).read_text())
        source = yaml.safe_load(
            (ROOT / config.trajectory_config).parent.joinpath(tasks["episode_config"]).read_text())
        for path in (source["catalog"], source["annotations"]["root"], *source["splits"].values()):
            self.assertTrue(path.startswith("/horizon-bucket/"), path)
        self.assertNotIn("max_episodes", tasks)
        self.assertEqual({rule["name"] for rule in tasks["tasks"]},
                         {"action_policy", "goal_prediction", "world_model", "joint_va"})
        self.assertEqual(set(config.vla_tasks),
                         {"vqa_answer", "caption_joint", "caption_t2i", "caption_i2t",
                          "action_policy", "goal_prediction", "world_model", "joint_va"})

    def test_cluster_run_uses_full_config_and_records_gpu(self):
        spec = importlib.util.spec_from_file_location("v0_cluster_smoke", SUBMIT_DIR / "v0_cluster_smoke.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(SUBMIT_DIR), *sys.path]):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            config = TrainConfig.from_yaml(CONFIG, output_dir=temporary, num_steps=500,
                                           validation_every=250, ckpt_every=250,
                                           save_checkpoints=True, ckpt_milestones=[250, 500])
            monitor = Mock()
            with patch.object(TrainConfig, "from_yaml", return_value=config), \
                    patch.dict(sys.modules, {"cluster_train": Mock()}), \
                    patch.object(module, "verify_bucket_inputs") as inputs, \
                    patch.object(module.subprocess, "Popen", return_value=monitor) as popen, \
                    patch.object(module.subprocess, "run") as run:
                module.run("test")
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

    def test_cluster_two_gpu_validation_and_checkpoint_settings(self):
        spec = importlib.util.spec_from_file_location("v0_cluster_smoke", SUBMIT_DIR / "v0_cluster_smoke.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(SUBMIT_DIR), *sys.path]):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            config = TrainConfig.from_yaml(
                CONFIG, output_dir=temporary, batch_size=32, num_steps=200, validation_every=10,
                ckpt_every=100, save_checkpoints=True, save_keep=8, ckpt_milestones=[100, 200])
            config.validate_batch_size(2)
            monitor = Mock()
            with patch.object(TrainConfig, "from_yaml", return_value=config) as load, \
                    patch.dict(sys.modules, {"cluster_train": Mock()}), \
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
            self.assertEqual((overrides["num_steps"], overrides["batch_size"]), (200, 32))
            self.assertEqual((overrides["validation_every"], overrides["ckpt_every"]), (10, 100))
            self.assertTrue(overrides["save_checkpoints"])
            self.assertEqual(overrides["ckpt_milestones"], [100, 200])
            self.assertEqual((config.validation_vqa_samples, config.validation_trajectory_episodes), (1000, 100))
            self.assertEqual(config.validation_seed, 4242)
            monitor.terminate.assert_called_once()
            monitor.wait.assert_called_once()

    def test_full_training_preserves_baseline_and_all_5k_checkpoints(self):
        from juice.train.checkpoint import prune_checkpoints

        spec = importlib.util.spec_from_file_location("v0_cluster_smoke", SUBMIT_DIR / "v0_cluster_smoke.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(SUBMIT_DIR), *sys.path]):
            spec.loader.exec_module(module)
        baseline = TrainConfig.from_yaml(CONFIG)
        for nodes, batch in ((4, 512), (1, 128)):
            with self.subTest(nodes=nodes):
                cfg, world, overrides = module.training_config("full-test", full_nodes=nodes)
                self.assertEqual((world, cfg.batch_size), (nodes * 8, batch))
                self.assertEqual((cfg.num_steps, cfg.validation_every, cfg.ckpt_every), (40000, 5000, 5000))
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
        spec = importlib.util.spec_from_file_location("v0_cluster_smoke", SUBMIT_DIR / "v0_cluster_smoke.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(SUBMIT_DIR), *sys.path]):
            spec.loader.exec_module(module)
        for nodes in (1, 4):
            cfg, world, overrides = module.training_config("full-test", full_nodes=nodes)
            for rank in range(nodes):
                command = module.training_command(
                    overrides, world, full_nodes=nodes, node_rank=rank, master_addr="10.0.0.1")
                self.assertIn(f"--nnodes={nodes}", command)
                self.assertIn(f"--nproc_per_node={32 // nodes}", command)
                self.assertEqual(command[command.index("--training-world-size") + 1], str(world))
                self.assertIn("validation_every=5000", command)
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

    def test_full_submissions_select_queue_and_network_without_submitting(self):
        try:
            from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig
            from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
            from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
        except ModuleNotFoundError:
            self.skipTest("cluster submission SDK is not installed")

        spec = importlib.util.spec_from_file_location("v0_cluster_smoke", SUBMIT_DIR / "v0_cluster_smoke.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(SUBMIT_DIR), *sys.path]):
            spec.loader.exec_module(module)
        fake_plan = Mock()
        fake_plan.sdk_submit_config.to_str.return_value = "{}"
        image = [{"RepoDigests": ["image@" + module.TENSORBOARD_IMAGE_DIGEST]}]
        for nodes in (1, 4):
            with self.subTest(nodes=nodes), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                wheel = root / module.APSW_WHEEL
                wheel.write_bytes(b"test-wheel")
                directory = root / "submission"
                with patch.object(module, "manager") as manager, \
                        patch.object(module.hashlib, "sha256", return_value=Mock(hexdigest=lambda: module.APSW_SHA256)), \
                        patch.object(module.subprocess, "check_output", return_value=json.dumps(image).encode()), \
                        patch.object(module.shutil, "copytree", side_effect=lambda source, target, **kwargs: target.mkdir(parents=True)), \
                        patch.object(module.shutil, "copy2"), \
                        patch.object(module, "protect_launcher"), \
                        patch("robo_orchard_jobs.job_submit.aidi.job_config.JobSubmitParamForAIDI",
                              wraps=JobSubmitParamForAIDI) as config, \
                        patch.object(AIDIJobSubmitter, "prepare_submission", return_value=fake_plan), \
                        patch.object(AIDISDKSubmitConfig, "from_str") as sdk:
                    manager.return_value.list_jobs.return_value = []
                    sdk.return_value.command_impl.return_value = SimpleNamespace(job_id="fake", job_name="fake")
                    module.submit(directory, apsw_wheel=wheel, full_nodes=nodes)
                params = config.call_args.kwargs
                queue, cluster = module.FULL_QUEUES[nodes]
                manager.return_value.list_jobs.assert_called_once_with(
                    cluster=cluster, queue=queue, history=False, limit=200)
                receipt = json.loads((directory / "accepted_job.json").read_text())
                self.assertEqual((receipt["queue"], receipt["gpu"], receipt["nodes"]), (queue, nodes * 8, nodes))
                self.assertEqual((receipt["steps"], receipt["global_batch_size"]), (40000, nodes * 128))
                self.assertEqual((receipt["validation_every"], receipt["checkpoint_every"]), (5000, 5000))
                self.assertEqual(receipt["checkpoint_milestones"], list(range(5000, 40001, 5000)))
                self.assertEqual((params["num_workers"], params["gpu_per_worker"]), (nodes, 8))
                self.assertEqual(params["wall_time"], 10080)
                self.assertIn(f"--full-nodes {nodes}", params["python_executable"])
                if nodes == 4:
                    self.assertNotIn("NCCL_SOCKET_IFNAME", params["env"])
                    self.assertNotIn("GLOO_SOCKET_IFNAME", params["env"])
                    self.assertIn("unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE", params["cmd"])
                    self.assertIn('--node-rank "$MACHINE_RANK"', params["python_executable"])
                    self.assertIn('--master-addr "$MAIN_PROCESS_IP"', params["python_executable"])
                else:
                    self.assertEqual(params["env"]["NCCL_SOCKET_IFNAME"], "lo")

    def test_bucket_path_rejects_non_bucket_and_symlink_escape(self):
        spec = importlib.util.spec_from_file_location("v0_cluster_smoke", SUBMIT_DIR / "v0_cluster_smoke.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(SUBMIT_DIR), *sys.path]):
            spec.loader.exec_module(module)
        with self.assertRaisesRegex(ValueError, "absolute bucket"):
            module.bucket_input("relative/path")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "input bucket"):
                module.bucket_input(temporary)
            with patch.object(Path, "resolve", return_value=Path(temporary)):
                with self.assertRaisesRegex(ValueError, "input bucket"):
                    module.bucket_input("/horizon-bucket/robot_lab/escaped")

    def test_bucket_preflight_checks_nested_members_and_catalog_packs(self):
        spec = importlib.util.spec_from_file_location("v0_cluster_smoke", SUBMIT_DIR / "v0_cluster_smoke.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(SUBMIT_DIR), *sys.path]):
            spec.loader.exec_module(module)
        cfg = TrainConfig.from_yaml(CONFIG)
        root = "/horizon-bucket/robot_lab"
        image_catalog = {name: {"root": f"{root}/images"} for name in cfg.train_datasets}
        source = {"catalog": f"{root}/catalog.sqlite", "splits": {"train": f"{root}/train"},
                  "annotations": {"root": f"{root}/annotations"}}
        member = [(Path(f"{root}/images/train"), {}, 5, 5, None)]
        connection = MagicMock()
        connection.__enter__.return_value.execute.return_value = [(f"{root}/train/pack",)]
        with patch.object(Path, "resolve", autospec=True, side_effect=lambda path, **kwargs: path), \
                patch("juice.data.catalog.load_catalog", return_value=image_catalog), \
                patch("juice.data.shard_catalog.collection_members", return_value=member) as members, \
                patch("juice.train.trajectory_data.load_training_sources", return_value=[source]), \
                patch("juice.data.trajectory_cache_io.read_index_connection", return_value=connection), \
                patch.dict(module.os.environ, JUICE_T5_DIR=f"{root}/t5", JUICE_SIGLIP2_DIR=f"{root}/siglip"):
            module.verify_bucket_inputs(cfg)
            members.return_value = [(Path("/jfs-public/images/train"), {}, 5, 5, None)]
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
