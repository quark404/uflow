"""Locked recipe loading and launch configuration. Last modified: 2026-12-01."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import yaml

from juice.dataloader.trajectory.common.publication import robocasa_split_manifest
from juice.training.config import TrainConfig
from scripts.launch import train_recipe
from scripts.launch.cluster_profiles import cluster_profile, hardware_overrides
from scripts.launch.submission import archive_snapshot, prune_recipe_snapshots
from scripts.train import compile_recipe
from scripts.train.compile_recipe import LOCK, LOCK_SCHEMA
from scripts.train.index_artifacts import file_record, version_stamp


class LockedLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "bucket" / "recipes" / "v1"
        (self.root / "recipe").mkdir(parents=True)
        self.profile = cluster_profile("h20-4x8")
        self.profile["storage"].update(
            buckets="bucket", bucket_mount=str(self.base), recipe_root=str(self.root.parent))

    def test_single_gpu_h20_profile_and_external_cli(self):
        profile = cluster_profile("h20-1x1")
        self.assertEqual((profile["queue"], profile["nodes"], profile["gpus_per_node"]),
                         ("project-h20-robot-lab-acloud-langfang", 1, 1))
        self.assertEqual(hardware_overrides(profile), hardware_overrides(cluster_profile("h20-4x8")))
        from deployment.H20.submit import submit as h20_submit
        for gpus in (1, 2, 4, 8):
            with self.subTest(gpus=gpus), patch.object(h20_submit, "external_submission") as submit, \
                    patch("sys.argv", ["submit", "langfang", "--directory", str(self.base / "out"),
                                       "--config", "train.yaml", "--nodes", "1",
                                       "--gpus-per-node", str(gpus), "--dry-run"]):
                h20_submit.main()
                self.assertEqual(submit.call_args.args[0].gpus_per_node, gpus)

    def test_dirty_worktree_snapshot_includes_current_files_and_deletions(self):
        repo = self.base / "repo"
        repo.mkdir()
        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()

        git("init")
        git("config", "user.email", "test@example.invalid")
        git("config", "user.name", "Test")
        (repo / ".gitignore").write_text("ignored.txt\n")
        (repo / "modified").write_text("old")
        (repo / "deleted").write_text("old")
        for name in ("docs/references/file", "docs/.report/file", "examples/.vision/file",
                     "docs/references-extra/file", "examples/visible/file"):
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        git("add", ".")
        git("commit", "-m", "fixture")
        commit = git("rev-parse", "HEAD")
        (repo / "modified").write_text("new")
        (repo / "deleted").unlink()
        (repo / "new").write_text("untracked")
        (repo / "ignored.txt").write_text("ignored")
        os.chmod(repo / "new", 0o755)
        (repo / "link").symlink_to("new")
        snapshot = self.base / "snapshot"
        archive_snapshot(repo, commit, snapshot)
        self.assertEqual((snapshot / "modified").read_text(), "new")
        self.assertFalse((snapshot / "deleted").exists())
        self.assertEqual((snapshot / "new").read_text(), "untracked")
        self.assertTrue((snapshot / "new").stat().st_mode & 0o100)
        self.assertEqual(os.readlink(snapshot / "link"), "new")
        self.assertFalse((snapshot / "ignored.txt").exists())
        self.assertFalse((snapshot / ".git").exists())
        for name in ("docs/references", "docs/.report", "examples/.vision"):
            self.assertFalse((snapshot / name).exists())
        self.assertTrue((snapshot / "docs/references-extra/file").exists())
        self.assertTrue((snapshot / "examples/visible/file").exists())

    def test_snapshot_retention_protects_active_unknown_current_and_other_files(self):
        operations = self.base / "operations"
        operations.mkdir()
        for i in range(10):
            run = operations / f"recipe-{i}"
            (run / "snapshot").mkdir(parents=True)
            (run / "submission/source").mkdir(parents=True)
            (run / "submission/accepted_job.json").write_text(json.dumps({"job_id": str(i)}))
            (run / "keep.log").write_text("keep")
            os.utime(run, (100 + i, 100 + i))
        current = operations / "recipe-0"
        statuses = {"1": "Running", "2": "unknown", "3": "Succeeded", "4": "Failed"}
        (operations / "recipe-link").symlink_to(operations / "recipe-3", target_is_directory=True)
        prune_recipe_snapshots(operations, current, lambda job: statuses.get(job, "Succeeded"))
        for i in (0, 1, 2, 5, 6, 7, 8, 9):
            self.assertTrue((operations / f"recipe-{i}" / "snapshot").exists(), i)
        for i in (3, 4):
            run = operations / f"recipe-{i}"
            self.assertFalse((run / "snapshot").exists())
            self.assertFalse((run / "submission/source").exists())
            self.assertTrue((run / "keep.log").exists())
            self.assertTrue((run / "submission/accepted_job.json").exists())

    def test_snapshot_retention_skips_missing_receipt_and_symlinked_source(self):
        operations = self.base / "operations"
        operations.mkdir()
        target = self.base / "unrelated"
        target.mkdir()
        for i in range(7):
            run = operations / f"recipe-{i}"
            (run / "submission").mkdir(parents=True)
            (run / "snapshot").symlink_to(target, target_is_directory=True)
            if i:
                (run / "submission/accepted_job.json").write_text(json.dumps({"job_id": str(i)}))
            os.utime(run, (100 + i, 100 + i))
        prune_recipe_snapshots(operations, operations / "recipe-6", lambda job: "Succeeded", keep=0)
        self.assertTrue(target.is_dir())
        self.assertTrue((operations / "recipe-0/snapshot").is_symlink())
        self.assertTrue((operations / "recipe-1/snapshot").is_symlink())

    def test_snapshot_retention_preserves_source_if_status_query_fails(self):
        operations = self.base / "operations"
        run = operations / "recipe-old"
        (run / "submission").mkdir(parents=True)
        (run / "snapshot").mkdir()
        (run / "submission/accepted_job.json").write_text(json.dumps({"job_id": "job"}))
        def fail(_):
            raise RuntimeError("unavailable")

        with redirect_stderr(StringIO()) as output:
            prune_recipe_snapshots(operations, operations / "recipe-current", fail, keep=0)
        self.assertTrue((run / "snapshot").is_dir())
        self.assertIn("unable to verify", output.getvalue())

    def test_dirty_worktree_warns_but_submit_plan_is_allowed(self):
        lock = self.root / LOCK
        lock.write_text("{}")
        cfg = SimpleNamespace(run_name="dirty", batch_size=128, num_steps=100,
                              micro_batch_size=64, grad_accum_steps=2, output_dir="/job_data")
        with patch.object(train_recipe, "read_locked_config", return_value=("train.yaml", cfg, 1)), \
                patch.object(train_recipe, "git_head", return_value="head"), \
                patch.object(train_recipe.subprocess, "check_output", return_value=" M code.py\n"), \
                redirect_stderr(StringIO()) as output:
            plan = train_recipe.plan_submission(lock, self.profile, fk_wheels=False)
        self.assertTrue(plan["git_dirty"])
        self.assertIn("warning", output.getvalue().lower())

    def test_retired_checkpoint_field_is_only_ignored_in_stored_configs(self):
        for value in (0, 2, None, "legacy"):
            raw = {"run_name": "legacy", "trajectory_checkpoint_every": value}
            with self.subTest(value=value), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cfg = TrainConfig.from_document(raw, "legacy.yaml")
                self.assertEqual(caught, [])
                self.assertNotIn("trajectory_checkpoint_every", cfg.to_dict())
                self.assertEqual(raw["trajectory_checkpoint_every"], value)
        with self.assertRaisesRegex(ValueError, "unknown config keys"):
            TrainConfig.from_document({"run_name": "legacy"}, "legacy.yaml",
                                      trajectory_checkpoint_every=2)
        with self.assertRaisesRegex(ValueError, "unknown config keys"):
            TrainConfig.from_document({"run_name": "legacy", "misspelled_option": 1}, "legacy.yaml")

    def test_platform_profiles_reject_retired_checkpoint_override(self):
        for name in ("h20-4x8", "lf5090-4x8"):
            profile = cluster_profile(name)
            self.assertNotIn("trajectory_checkpoint_every", hardware_overrides(profile))
            profile["hardware"] = {**profile.get("hardware", {}), "trajectory_checkpoint_every": 2}
            with self.subTest(profile=name), self.assertRaisesRegex(ValueError, "typed hardware fields"):
                hardware_overrides(profile)

    def test_refresh_image_text_accepts_legacy_locked_checkpoint_option(self):
        source = self.base / "source.yaml"
        catalog = self.base / "catalog.json"
        catalog.write_text("{}")
        cfg = TrainConfig(run_name="legacy", action_dim=3, trajectory_config="tasks.yaml",
                          dataset_info_path=str(catalog))
        document = {**cfg.to_dict(), "trajectory_checkpoint_every": 2}
        source.write_text(yaml.safe_dump(document))
        (self.root / "recipe/train.yaml").write_text(yaml.safe_dump(document))
        (self.root / "recipe/runtime.json").write_text("{}")
        (self.root / "recipe/vqa.json").write_text("{}")
        files = {f"recipe/{name}": file_record(self.root / "recipe" / name)
                 for name in ("train.yaml", "runtime.json", "vqa.json")}
        lock = {"schema": LOCK_SCHEMA, "root": str(self.root), "config": "recipe/train.yaml",
                "files": files, "receipts": {}, "index_stamps": {},
                "summary": {"image_text_sources": 0}}
        locked = self.root / LOCK
        locked.write_text(yaml.safe_dump(lock))
        output, destination = self.base / "output", self.root.parent / "v2"

        def freeze(cfg, target):
            target.write_text("{}")
            return {}, {"members": []}

        with patch.object(compile_recipe, "BUCKET", self.root.parent), \
                patch.object(compile_recipe, "freeze_image_text_inputs", side_effect=freeze):
            result = compile_recipe.refresh_image_text(source, locked, output, destination)
        self.assertEqual(result, output / LOCK)
        refreshed = yaml.safe_load((output / "recipe/train.yaml").read_text())
        self.assertNotIn("trajectory_checkpoint_every", refreshed)
        self.assertEqual(refreshed["trajectory_config"], str(destination / "recipe/tasks.yaml"))

    def test_locked_h20_configuration_and_runtime_overrides(self):
        template = Path("deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml")
        config = yaml.safe_load(template.read_text())
        config.update(
            run_name="locked_fixture", batch_size=4096,
            trajectory_config=str(self.root / "recipe/tasks.yaml"),
            trajectory_task_cache_dir=str(self.root / "train"),
            trajectory_val_task_cache_dir=str(self.root / "val"),
            dataset_info_path=str(self.root / "recipe/vqa.json"),
            output_dir=self.profile["storage"]["output_dir"],
            tensorboard_dir=self.profile["storage"]["tensorboard_dir"],
            mixed_streaming_image_text=True, trajectory_source_weights={"source": 1.0},
            validation_trajectory_episodes=1,
            trajectory_checkpoint_every=2,
        )
        config["vla_tasks"].update(caption_joint=1.0, caption_t2i=1.0, caption_i2t=1.0)
        path = self.root / "recipe/train.yaml"
        path.write_text(yaml.safe_dump(config))
        lock = {"schema": LOCK_SCHEMA, "root": str(self.root), "config": "recipe/train.yaml",
                "files": {"recipe/train.yaml": {"size": 1, "sha256": "old"}},
                "receipts": {"source": {}}, "index_stamps": {}}
        lock_path = self.root / LOCK
        lock_path.write_text(yaml.safe_dump(lock))
        with redirect_stdout(StringIO()) as output:
            with patch.object(train_recipe, "cluster_profile", return_value=self.profile):
                train_recipe.main(["submit", "--recipe", str(lock_path), "--profile", "h20-4x8",
                                   "--no-fk-wheels", "--dry-run", "--set", "num_workers=4"])
        plan = json.loads(output.getvalue())
        self.assertEqual((plan["world_size"], plan["global_batch"], plan["micro_batch_size"],
                          plan["grad_accum_steps"]), (32, 4096, 64, 2))
        _, effective, _ = train_recipe.read_locked_config(lock_path, self.profile, lock,
                                                           overrides={"num_workers": 4})
        self.assertEqual(effective.num_workers, 4)
        self.assertEqual(effective.trajectory_source_weights, {"source": 1.0})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, legacy, _ = train_recipe.read_locked_config(lock_path, self.profile, lock)
        self.assertEqual(caught, [])
        self.assertNotIn("trajectory_checkpoint_every", legacy.to_dict())
        self.assertFalse(hasattr(legacy, "trajectory_checkpoint_every"))
        with self.assertRaisesRegex(ValueError, "forbidden"):
            train_recipe.read_locked_config(lock_path, self.profile, lock,
                                            overrides={"trajectory_checkpoint_every": 1})
        config["console_every"] = 37
        path.write_text(yaml.safe_dump(config))
        _, edited, _ = train_recipe.read_locked_config(lock_path, self.profile, lock)
        self.assertEqual(edited.console_every, 37)
        with self.assertRaisesRegex(ValueError, "forbidden"):
            train_recipe.read_locked_config(lock_path, self.profile, lock,
                                            overrides={"trajectory_source_weights": {}})

    def test_recipe_reads_changed_contents_but_requires_files(self):
        config_path = self.root / "recipe/train.yaml"
        config_path.write_text("{}")
        runtime = {"image_text": {"members": [], "buckets": [], "validation": [], "dedup": {}},
                   "validation": {}, "source_order": [], "sources": {}, "normalization": {},
                   "publication_stamps": {}, "tasks": {}, "smoke": {}}
        for name, value in (("runtime.json", runtime), ("vqa.json", {})):
            (self.root / "recipe" / name).write_text(json.dumps(value))
        tasks = self.root / "recipe/tasks.yaml"
        tasks.write_text("changed")
        files = {f"recipe/{name}": {"size": (self.root / "recipe" / name).stat().st_size, "sha256": "old"}
                 for name in ("train.yaml", "runtime.json", "vqa.json", "tasks.yaml")}
        lock = {"config": "recipe/train.yaml", "files": files, "receipts": {}, "index_stamps": {}}
        cfg = SimpleNamespace(train_datasets=[], validation_vqa_samples=0, validation_trajectory_episodes=0,
                              image_text_dedup_index=None, source_camera_layouts={})

        def locked_config(path, profile, lock, observed, **kwargs):
            observed[str(config_path)] = version_stamp(config_path)
            return config_path, cfg, 32

        with patch.object(train_recipe, "read_locked_config", side_effect=locked_config):
            _, _, world, _, verified = train_recipe.read_recipe(self.root / LOCK, self.profile, lock=lock)
            self.assertEqual(world, 32)
            self.assertEqual(verified.tasks, {})
            tasks.unlink()
            with self.assertRaisesRegex(ValueError, "missing or stale artifact"):
                train_recipe.read_recipe(self.root / LOCK, self.profile, lock=lock)

    def test_worker_accepts_updated_lock_digest(self):
        path = self.root / LOCK
        path.write_text("{}")
        with patch.object(train_recipe, "cluster_profile", return_value=self.profile), \
                patch.object(train_recipe, "read_recipe", return_value=("cfg", "config", 32, {}, "verified")):
            result = train_recipe.load_worker_recipe(path, "h20-4x8", "previous-digest")
        self.assertEqual(result, ("cfg", "config", 32, "verified"))

    def test_split_manifest_keeps_holdout_isolation_without_digest_comparison(self):
        manifest = {"schema": 1, "source": "fixture", "version": "v1", "target_source": "robocasa_target",
                    "target_task_keys": [f"task{index:02d}" for index in range(40)],
                    "excluded_target_episodes": {"episode": "task00"}, "holdout_uuids": ["held"]}
        receipt = {"source_name": "fixture", "version": "v1", "holdout_uuids": ["held"],
                   "split_manifest_sha256": "old"}
        stats = {"split_manifest_sha256": "different"}
        qa = {"holdout_uuids": ["held"], "excluded_target_episodes": 1, "split_manifest_sha256": "old"}
        path = self.root / "split_manifest.json"
        path.write_text(json.dumps(manifest))
        tasks, blocked = robocasa_split_manifest(self.root, receipt, stats, qa)
        self.assertEqual((len(tasks), blocked), (40, {"episode"}))
        manifest["excluded_target_episodes"] = {"held": "task00"}
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "split manifest"):
            robocasa_split_manifest(self.root, receipt, stats, qa)


if __name__ == "__main__":
    unittest.main()
