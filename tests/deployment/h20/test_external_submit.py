"""Offline tests for external H20 submission. Last modified: 2026-12-01."""

from zipfile import ZipFile

import builtins
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

from deployment.H20.submit import submit


ROOT = Path(__file__).resolve().parents[3]


def fixture_source(root):
    source = root / "input_source"
    for path in ("juice", "scripts/train", "deployment/H20/environment", "data", "runtime_site", "run_recipe"):
        (source / path).mkdir(parents=True, exist_ok=True)
    (source / "deployment/H20/environment/install_runtime.py").write_text("")
    (source / "pyproject.toml").write_text("")
    (source / "scripts/train/train.py").write_text(
        "import json, sys\n"
        "print(json.dumps({'world_size': int(sys.argv[sys.argv.index('--world-size') + 1])}))\n"
    )
    names = [f"source_{index:02d}" for index in range(18)] + ["robotwin2_clean_2500"]
    held = [{"source": "source_00", "episode_id": str(index)} for index in range(92)]
    stats = {"validation_seed": 4242, "validation_episodes": held}
    collection = {
        "sources": names,
        "merged_catalog": "/horizon-bucket/user/pretrain19_clean2500/v2/catalog.sqlite",
        "overrides": {name: {"representations": {"xyz_stats": stats}} for name in names},
    }
    recipe = source / "run_recipe"
    (recipe / "episodes.yaml").write_text(yaml.safe_dump(collection))
    (recipe / "tasks.yaml").write_text(yaml.safe_dump({"episode_config": "episodes.yaml"}))
    config = {
        "run_name": "test_external",
        "trajectory_config": "run_recipe/tasks.yaml",
        "trajectory_task_cache_dir": "/horizon-bucket/user/pretrain19_clean2500/v2/indexes",
        "train_datasets": [f"vqa_{index}" for index in range(20)],
        "validation_trajectory_episodes": 92,
        "output_dir": "/job_data/uflow",
        "tensorboard_dir": "/job_tboard",
        "batch_size": 4096,
        "micro_batch_size": 64,
        "grad_accum_steps": 2,
        "num_steps": 60000,
        "learning_rate": 0.0004,
    }
    (recipe / "train.yaml").write_text(yaml.safe_dump(config))
    return source, recipe / "train.yaml", names


class ExternalSubmitTests(unittest.TestCase):
    def test_locked_h20_reuses_dual_gpu_dry_run_with_runtime_overrides(self):
        self.check_locked_h20_dual_gpu_submission("lfh20-2g", 1, 2)

    def test_locked_h20_cross_node_packages_two_single_gpu_workers(self):
        self.check_locked_h20_dual_gpu_submission("lfh20-2x1", 2, 1)

    def check_locked_h20_dual_gpu_submission(self, profile, nodes, gpus_per_node):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, config, _ = fixture_source(root)
            frozen = yaml.safe_load(config.read_text()) | {"micro_batch_size": 8, "grad_accum_steps": 16}
            config.write_text(yaml.safe_dump(frozen))
            effective = SimpleNamespace(to_dict=lambda: frozen | {
                "batch_size": 256, "micro_batch_size": 64, "grad_accum_steps": 2, "cameras": ("top",),
                "run_name": "test_external_2g", "validation_every": 0, "data_preparation_ranks": 2,
            })
            verified = SimpleNamespace(sources={"fixture": None}, image_text={"members": {}})
            wheels = root / "wheels"
            wheels.mkdir()
            wheel = wheels / "pytorch_kinematics-0.7.6-py3-none-any.whl"
            with ZipFile(wheel, "w") as archive:
                archive.writestr("pytorch_kinematics-0.7.6.dist-info/WHEEL", "Wheel-Version: 1.0\n")
            directory = root / "h20"
            env = {"JUICE_RECIPE_LOCK": "/bucket/v1/recipe.lock.yaml", "JUICE_RECIPE_PROFILE": profile,
                   "JUICE_RECIPE_DIGEST": "fixture-digest", "JUICE_FROZEN_COMMIT": "fixture-commit",
                   "JUICE_RECIPE_RUNTIME": json.dumps({"overrides": {"batch_size": 256}, "max_steps": 300})}
            args = ["submit", "langfang", "--directory", str(directory), "--source-root", str(source),
                    "--config", str(config), "--locked-profile", profile, "--fk-wheels", str(wheel)]
            submitter = Mock()
            command = submitter.return_value.prepare_submission.return_value.sdk_submit_config.command_impl
            command.return_value = SimpleNamespace(job_id="fake", job_name="test_external_fake")
            modules = {
                "robo_orchard_jobs.job_submit.aidi.job_config": SimpleNamespace(JobSubmitParamForAIDI=Mock()),
                "robo_orchard_jobs.job_submit.aidi.submitter": SimpleNamespace(AIDIJobSubmitter=submitter),
                "sdk": SimpleNamespace(manager=lambda: Mock(list_jobs=Mock(return_value=[])), protect_launcher=Mock()),
            }
            with (patch.dict(os.environ, env), patch.dict(sys.modules, modules),
                  patch.object(sys, "path", list(sys.path)),
                  patch("scripts.launch.train_recipe.load_worker_recipe",
                        return_value=(config, effective, 2, verified)) as load,
                  patch.object(submit, "inspect_recipe") as legacy, contextlib.redirect_stdout(io.StringIO())):
                with patch.object(sys, "argv", args + ["--dry-run"]):
                    submit.main()
                self.assertFalse((directory / "submit_started.json").exists())
                with patch.object(sys, "argv", args + ["--reuse-prepared"]):
                    submit.main()
            legacy.assert_not_called()
            self.assertEqual(load.call_count, 2)
            load.assert_called_with(Path(env["JUICE_RECIPE_LOCK"]), profile, env["JUICE_RECIPE_DIGEST"])
            command.assert_called_once()
            report = json.loads((directory / "submission_spec.json").read_text())
            spec = report["spec"]
            self.assertEqual((spec["num_workers"], spec["gpu_per_worker"]), (nodes, gpus_per_node))
            self.assertEqual(spec["queue_name"], "project-h20-robot-lab-acloud-langfang")
            self.assertEqual(report["training_config"]["batch_size"], 256)
            self.assertEqual(report["training_config"]["micro_batch_size"], 64)
            self.assertEqual(report["training_config"]["grad_accum_steps"], 2)
            self.assertEqual(report["training_config"]["cameras"], ["top"])
            self.assertEqual(spec["env"]["JUICE_RECIPE_PROFILE"], profile)
            self.assertEqual(spec["env"]["JUICE_RECIPE_RUNTIME"], env["JUICE_RECIPE_RUNTIME"])
            self.assertIn(str(directory / "source/fk_wheels"), spec["to_upload"])
            self.assertIn("--no-index", " ".join(spec["cmd"]))
            self.assertEqual((directory / "source/fk_wheels" / wheel.name).read_bytes(), wheel.read_bytes())
            self.assertEqual(json.loads((directory / "accepted_job.json").read_text())["job_id"], "fake")

    def test_two_gpu_bundle_dry_run_preserves_cpu_preparation_and_freezes_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, config, _ = fixture_source(root)
            settings = yaml.safe_load(config.read_text())
            checkpoint = "/horizon-bucket/robot_lab/test/checkpoint_060000.pt"
            settings.update(trajectory_config=str(config.with_name("tasks.yaml")), batch_size=256,
                            data_preparation_ranks=32, mixed_training=True, train_datasets=[],
                            validation_trajectory_episodes=1,
                            posttrain_from=checkpoint)
            config.write_text(yaml.safe_dump(settings))
            catalog = "/horizon-bucket/robot_lab/test/catalog.sqlite"
            index = "/horizon-bucket/robot_lab/test/tasks.sqlite"
            source_name = "robotwin2_clean_2500"
            bundle = config.with_name("source.yaml")
            holdout = [{"source": source_name, "episode_id": "held"}]
            bundle.write_text(yaml.safe_dump({
                "schema_version": 1, "source": source_name, "catalog": catalog, "task_index": index,
                "validation_episodes": holdout, "camera_layout": "t_mosaic_3view",
            }))
            config.with_name("episodes.yaml").write_text(yaml.safe_dump({
                "version": 1, "kind": "collection", "inventory": "inventory.json", "source_bundles": [bundle.name],
            }))
            config.with_name("inventory.json").write_text(json.dumps({
                "sources": {source_name: {"dataset_type": "robotwin", "path_patterns": ["/horizon-bucket/test/packs/*"]}},
            }))
            destination = root / "two_gpus"
            argv = ["submit", "beijing", "--directory", str(destination), "--source-root", str(source),
                    "--config", str(config), "--nodes", "1", "--gpus-per-node", "2", "--dry-run"]
            is_file = Path.is_file
            access = os.access
            paths = (checkpoint, catalog, index)
            with patch.object(sys, "argv", argv), \
                    patch.object(Path, "is_file", lambda path: str(path) in paths or is_file(path)), \
                    patch.object(os, "access", lambda path, mode: str(path) in paths or access(path, mode)), \
                    contextlib.redirect_stdout(io.StringIO()):
                submit.main()
                with self.assertRaisesRegex(FileNotFoundError, "task_index"):
                    with patch.object(Path, "is_file", lambda path: str(path) in (checkpoint, catalog) or is_file(path)):
                        submit.inspect_recipe(destination / "source", config)
            report = json.loads((destination / "submission_spec.json").read_text())
            spec = report["spec"]
            self.assertEqual((spec["num_workers"], spec["gpu_per_worker"]), (1, 2))
            self.assertEqual(spec["python_launcher"], "python3")
            self.assertEqual(spec["python_executable"],
                             "-m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=32 "
                             "-m scripts.train.train --config run_recipe/train.yaml --training-world-size 2")
            self.assertEqual(report["training_config"]["trajectory_config"], "run_recipe/tasks.yaml")
            self.assertEqual(report["training_dry_run"]["world_size"], 2)
            self.assertEqual(report["recipe"]["posttrain_from"], checkpoint)
            self.assertEqual(report["recipe"]["validation_by_source"], {source_name: 1})
            self.assertEqual(report["recipe"]["task_indexes"], {source_name: index})
            self.assertEqual(report["recipe"]["source_camera_layouts"], {source_name: "t_mosaic_3view"})
            self.assertFalse((destination / "submit_started.json").exists())

    def test_two_gpu_topology_requires_one_explicit_external_node(self):
        for options in ([], ["--config", "/tmp/unused.yaml", "--nodes", "2"]):
            argv = ["submit", "beijing", "--directory", "/tmp/unused", "--gpus-per-node", "2", *options]
            with self.subTest(options=options), patch.object(sys, "argv", argv), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                submit.main()

    def test_pure_vqa_dry_run_freezes_catalog_and_only_references_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, config, _ = fixture_source(root)
            (source / "data/trajectory").mkdir()
            (source / "eef_site").mkdir()
            catalog = source / "data/vqa/datasets.json"
            catalog.parent.mkdir()
            catalog.write_text(json.dumps({"version": 1, "datasets": {"bucket_vqav2_train": {}}}))
            checkpoint = "/horizon-bucket/robot_lab/test/checkpoint_060000.pt"
            settings = {
                "run_name": "test_vqa", "dataset_info_path": "data/vqa/datasets.json",
                "train_datasets": ["bucket_vqav2_train"], "posttrain_from": checkpoint,
                "output_dir": "/job_data/uflow", "tensorboard_dir": "/job_tboard",
                "batch_size": 1024, "micro_batch_size": 64, "grad_accum_steps": 2,
                "num_steps": 30000, "validation_vqa_samples": 1000,
            }
            config = root / "recipe/train.yaml"
            config.parent.mkdir()
            import_module = builtins.__import__

            def offline_import(name, *args, **kwargs):
                if name.startswith("robo_orchard_jobs"):
                    raise AssertionError("dry run must not import the SDK")
                return import_module(name, *args, **kwargs)

            is_file = Path.is_file
            access = os.access
            for name, extra in (("missing", {}), ("null", {"trajectory_config": None}),
                                ("empty", {"trajectory_config": ""})):
                with self.subTest(name=name):
                    config.write_text(yaml.safe_dump(settings | extra))
                    destination = root / name
                    argv = ["submit", "langfang", "--directory", str(destination), "--source-root", str(source),
                            "--config", str(config), "--nodes", "1", "--dry-run"]
                    with patch.object(sys, "argv", argv), \
                            patch.object(Path, "is_file", lambda path: str(path) == checkpoint or is_file(path)), \
                            patch.object(os, "access", lambda path, mode: str(path) == checkpoint or access(path, mode)), \
                            patch.object(builtins, "__import__", side_effect=offline_import), \
                            contextlib.redirect_stdout(io.StringIO()):
                        submit.main()
                    report = json.loads((destination / "submission_spec.json").read_text())
                    snapshot = destination / "source"
                    self.assertEqual(report["recipe"]["trajectory_source_count"], 0)
                    self.assertEqual(report["recipe"]["image_text_sources"], 1)
                    self.assertEqual(report["recipe"]["posttrain_from"], checkpoint)
                    self.assertEqual(report["recipe"]["validation_vqa_samples"], 1000)
                    self.assertEqual((report["spec"]["num_workers"], report["spec"]["gpu_per_worker"]), (1, 8))
                    self.assertIn("--config run_recipe/train.yaml", report["spec"]["python_executable"])
                    self.assertEqual((snapshot / "data/vqa/datasets.json").read_bytes(), catalog.read_bytes())
                    expected = settings if name == "empty" else settings | extra
                    self.assertEqual(yaml.safe_load((snapshot / "run_recipe/train.yaml").read_text()), expected)
                    self.assertFalse((snapshot / "data/trajectory").exists())
                    self.assertFalse((snapshot / "eef_site").exists())
                    self.assertFalse((destination / "submit_started.json").exists())

    def test_pure_vqa_requires_readable_bucket_checkpoint_and_registered_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            recipe = source / "run_recipe/train.yaml"
            recipe.parent.mkdir()
            catalog = recipe.with_name("catalog.json")
            catalog.write_text(json.dumps({"version": 1, "datasets": {}}))
            settings = {"dataset_info_path": "run_recipe/catalog.json", "train_datasets": ["unknown"],
                        "posttrain_from": "/tmp/checkpoint.pt"}
            recipe.write_text(yaml.safe_dump(settings))
            with self.assertRaisesRegex(ValueError, "posttrain_from"):
                submit.inspect_recipe(source, recipe)
            settings["posttrain_from"] = "/horizon-bucket/robot_lab/test/missing.pt"
            recipe.write_text(yaml.safe_dump(settings))
            with self.assertRaisesRegex(FileNotFoundError, "posttrain_from"):
                submit.inspect_recipe(source, recipe)
            checkpoint = settings["posttrain_from"]
            is_file = Path.is_file
            access = os.access
            with patch.object(Path, "is_file", lambda path: str(path) == checkpoint or is_file(path)), \
                    patch.object(os, "access", lambda path, mode: str(path) == checkpoint or access(path, mode)), \
                    self.assertRaisesRegex(ValueError, "unregistered image-text"):
                submit.inspect_recipe(source, recipe)

    def test_beijing_external_nodes_override_and_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, config, _ = fixture_source(root)
            base = ["submit", "beijing", "--source-root", str(source), "--config", str(config), "--dry-run"]
            destination = root / "four_nodes"
            with patch.object(sys, "argv", base + ["--directory", str(destination), "--nodes", "4"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                submit.main()
            report = json.loads((destination / "submission_spec.json").read_text())
            self.assertEqual(report["spec"]["queue_name"], "project-h20-robot-lab-tcloud-bj")
            self.assertEqual((report["spec"]["num_workers"], report["spec"]["gpu_per_worker"]), (4, 8))
            self.assertEqual(report["training_config"]["grad_accum_steps"], 2)

            settings = yaml.safe_load(config.read_text())
            settings["batch_size"] = 2048
            config.write_text(yaml.safe_dump(settings))
            destination = root / "default_nodes"
            with patch.object(sys, "argv", base + ["--directory", str(destination)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                submit.main()
            report = json.loads((destination / "submission_spec.json").read_text())
            self.assertEqual((report["spec"]["num_workers"], report["spec"]["gpu_per_worker"]), (2, 8))

    def test_nodes_must_be_positive_and_require_external_config(self):
        with patch.object(sys, "argv", ["submit", "beijing", "--directory", "/tmp/unused", "--nodes", "0"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            submit.main()
        with patch.object(sys, "argv", ["submit", "beijing", "--directory", "/tmp/unused", "--nodes", "4"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            submit.main()

    def test_external_dry_run_freezes_recipe_and_reports_facts_without_sdk(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, config, names = fixture_source(root)
            destination = root / "operation"
            before = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
            argv = ["submit", "langfang", "--directory", str(destination), "--source-root", str(source),
                    "--config", str(config), "--dry-run"]
            sdk = Mock(side_effect=AssertionError("dry run must not contact SDK"))
            output = io.StringIO()
            with patch.object(sys, "argv", argv), patch.dict(os.environ, {
                name: "test-proxy" for name in
                ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
            }), patch.dict(sys.modules, {"robo_orchard_jobs.job_submit.aidi.submitter": sdk}), \
                    contextlib.redirect_stdout(output):
                submit.main()
                for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                    self.assertEqual(os.environ[name], "test-proxy")
            report = json.loads(output.getvalue())
            saved = json.loads((destination / "submission_spec.json").read_text())
            self.assertEqual(report, saved)
            self.assertEqual(report["recipe"]["trajectory_sources"], names)
            self.assertEqual(report["recipe"]["image_text_sources"], 20)
            self.assertEqual(report["recipe"]["validation_count"], 92)
            self.assertEqual(report["recipe"]["validation_by_source"].get("robotwin2_clean_2500", 0), 0)
            self.assertEqual(report["recipe"]["external_config"], str(config))
            self.assertEqual(report["recipe"]["remote_config"], "run_recipe/train.yaml")
            self.assertIn("--config run_recipe/train.yaml", report["spec"]["python_executable"])
            self.assertNotIn("deployment/H20/configs", report["spec"]["python_executable"])
            self.assertIn("pretrain19_clean2500/v2", report["recipe"]["merged_catalog"])
            self.assertIn("pretrain19_clean2500/v2", report["recipe"]["index_root"])
            self.assertEqual(report["spec"]["queue_name"], "project-h20-robot-lab-acloud-langfang")
            self.assertEqual((report["spec"]["num_workers"], report["spec"]["gpu_per_worker"]), (4, 8))
            self.assertEqual(report["output"], "/job_data/uflow/test_external")
            self.assertEqual(report["tensorboard"], "/job_tboard/test_external")
            self.assertFalse((destination / "submit_started.json").exists())
            self.assertNotIn("job_password", report["spec"])
            self.assertEqual((destination / "source/run_recipe/train.yaml").read_text(), config.read_text())
            sdk.assert_not_called()
            self.assertEqual(before, subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True))

    def test_external_config_is_never_replaced_by_legacy_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, config, _ = fixture_source(root)
            argv = ["submit", "langfang", "--directory", str(root / "output"),
                    "--source-root", str(source), "--config", str(config), "--dry-run"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                submit.main()
            spec = json.loads((root / "output/submission_spec.json").read_text())
            self.assertEqual(spec["recipe"]["external_config"], str(config))
            self.assertEqual(spec["spec"]["python_executable"], "scripts/train/train.py --config run_recipe/train.yaml")

    def test_submit_requires_preflight_and_uses_same_snapshot_with_sanitized_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, config, _ = fixture_source(root)
            destination = root / "operation"
            base = ["submit", "langfang", "--directory", str(destination), "--source-root", str(source),
                    "--config", str(config)]
            with patch.object(sys, "argv", base), self.assertRaisesRegex(ValueError, "dry-run first"):
                submit.main()
            with patch.object(sys, "argv", base + ["--dry-run"]), contextlib.redirect_stdout(io.StringIO()):
                submit.main()

            def fake_submit():
                self.assertFalse("HTTP_PROXY" in os.environ)
                self.assertLess(len(os.fsencode(os.environ["TMPDIR"])), 20)
                return SimpleNamespace(job_id="fake", job_name="test_external_fake")

            submitter = Mock()
            submitter.return_value.prepare_submission.return_value.sdk_submit_config.command_impl.side_effect = fake_submit
            job_config = Mock()
            manager = Mock()
            manager.list_jobs.return_value = []
            modules = {
                "robo_orchard_jobs.job_submit.aidi.job_config": SimpleNamespace(JobSubmitParamForAIDI=job_config),
                "robo_orchard_jobs.job_submit.aidi.submitter": SimpleNamespace(AIDIJobSubmitter=submitter),
                "sdk": SimpleNamespace(manager=lambda: manager, protect_launcher=Mock()),
            }
            with patch.object(sys, "argv", base + ["--reuse-prepared"]), patch.dict(sys.modules, modules), \
                    patch.object(sys, "path", list(sys.path)), patch.dict(os.environ, {"HTTP_PROXY": "test-proxy"}), \
                    contextlib.redirect_stdout(io.StringIO()):
                manager.list_jobs.return_value = [SimpleNamespace(job_name="test_external_existing")]
                with self.assertRaisesRegex(RuntimeError, "already exists"):
                    submit.main()
                submitter.assert_not_called()
                manager.list_jobs.return_value = [SimpleNamespace(job_name="test_external2")]
                submit.main()
                self.assertEqual(os.environ["HTTP_PROXY"], "test-proxy")
            receipt = json.loads((destination / "accepted_job.json").read_text())
            marker = json.loads((destination / "submit_started.json").read_text())
            self.assertEqual(receipt["job_id"], "fake")
            self.assertIn("git_head", receipt)
            self.assertIn("git_status_short", receipt)
            self.assertEqual(marker["git_head"], receipt["git_head"])
            self.assertNotIn("job_password", receipt)
            self.assertEqual(job_config.call_args.kwargs["python_executable"],
                             "scripts/train/train.py --config run_recipe/train.yaml")
            submitter.return_value.prepare_submission.return_value.sdk_submit_config.command_impl.assert_called_once()

    def test_changed_prepared_recipe_cannot_be_submitted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, config, _ = fixture_source(root)
            destination = root / "operation"
            base = ["submit", "langfang", "--directory", str(destination), "--source-root", str(source),
                    "--config", str(config)]
            with patch.object(sys, "argv", base + ["--dry-run"]), contextlib.redirect_stdout(io.StringIO()):
                submit.main()
            frozen = destination / "source/run_recipe/train.yaml"
            value = yaml.safe_load(frozen.read_text())
            value["learning_rate"] = 0.0001
            frozen.write_text(yaml.safe_dump(value))
            with patch.object(sys, "argv", base + ["--reuse-prepared"]), \
                    self.assertRaisesRegex(ValueError, "changed since dry-run"):
                submit.main()
            self.assertFalse((destination / "submit_started.json").exists())


if __name__ == "__main__":
    unittest.main()
