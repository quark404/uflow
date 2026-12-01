"""Locked recipe loading and launch configuration. Last modified: 2026-12-01."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from juice.dataloader.trajectory.common.publication import robocasa_split_manifest
from scripts.launch import train_recipe
from scripts.launch.cluster_profiles import cluster_profile
from scripts.train.compile_recipe import LOCK, LOCK_SCHEMA
from scripts.train.index_artifacts import version_stamp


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
