"""Published recipe pipeline checks. Last modified: 2026-12-01."""

from contextlib import closing, redirect_stdout
from dataclasses import replace
from importlib import import_module
from io import StringIO
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import yaml

from juice.dataloader.trajectory.loader import prepare_task_tokens
from juice.dataloader.trajectory.task_cache import bind_index_rows, read_index, write_index
from juice.dataloader.trajectory.tasks import TaskRule
from juice.dataloader.vqa import catalog as vqa_catalog
from juice.training.config import TrainConfig
from scripts.data.trajectory import prepare_filtered, publish_filtered
from scripts.data.trajectory.index_publication import build_source_index
from scripts.launch import train_recipe
from scripts.launch.cluster_profiles import cluster_profile, gpu5090_targets
from scripts.train.compile_recipe import (
    LOCK, compile_recipe, freeze_image_text_catalog, pretrain_sources, publish_artifacts, publish_recipe,
    refresh_image_text, require_source_receipt, validate_camera_layout,
)
from scripts.train.index_artifacts import (
    INDEX_RECEIPT, IndexSelection, atomic_create, check_record, deduplicate, file_record, freeze_index, write_json,
)
from tests.dataloader.trajectory import test_robocasa_osc_publication as osc_fixture
from tests.helpers.lmdb_vqa import LMDBVQAFixture
from tests.helpers.mixed_training import Tokenizer


def selection(name, *uuids):
    return IndexSelection({"name": name}, [(number, "/pack", f"{number:06}", uuid, 10)
                                         for number, uuid in enumerate(uuids)], None)


def save_index(path, split, rules):
    count = len(split)
    write_index(path, SimpleNamespace(
        episodes=split, rules=rules, blocks=[(number, 0, range(1, 7)) for number in range(count)],
        counts={"action_policy": count * 6}, filtered_counts={}, prepared_packs={split.config["name"]: {"/pack"}},
        source_counts={split.config["name"]: count}, episode_lengths=split.lengths,
        language_identities=[()] * count, episode_contexts=[None] * count,
    ))


class CompiledRecipeTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.rules = [TaskRule("action_policy", horizon=2)]
        self.inputs = {
            "first": {"train": selection("first", "shared", "unique"), "val": selection("first", "val-first")},
            "second": {"train": selection("second", "shared", "another"), "val": selection("second", "val-second")},
        }

    def test_isolation_is_checked_across_source_aliases(self):
        self.inputs["second"]["val"] = selection("second", "unique")
        with self.assertRaisesRegex(ValueError, "train/val overlap"):
            deduplicate(self.inputs)

    def test_pretrain_replaces_all_old_robotwin2_sources_with_published_clean2500(self):
        names = ["robotwin2_0", "horizon_pnp", "robotwin2_0_piper"]
        inventory = self.root / "inventory.json"
        write_json(inventory, {"sources": {name: {} for name in names}})
        collection = {"inventory": inventory.name, "source_bundles": {name: f"{name}.yaml" for name in names}}
        clean = {"name": "robotwin2_clean_2500", "camera_layout": "single_top"}
        policy = self.root / "policy.yaml"
        write_json(policy, {"replace_prefix": "robotwin2_0", "source": clean["name"],
                            "source_yaml": "clean.yaml", "inventory": "clean-inventory.json"})
        write_json(self.root / "clean-inventory.json", {"sources": {clean["name"]: {}}})
        with patch("scripts.train.compile_recipe.load_source_config", return_value=clean):
            tasks, collection, sources, inventory, removed = pretrain_sources(
                {}, collection, self.root / "episodes.yaml", [{"name": name} for name in names], policy)
        self.assertEqual(removed, {"robotwin2_0", "robotwin2_0_piper"})
        self.assertEqual(tasks["episode_sources"], ["horizon_pnp", clean["name"]])
        self.assertEqual(set(collection["source_bundles"]), {"horizon_pnp", clean["name"]})
        self.assertEqual(sources[-1], clean)
        self.assertIn(clean["name"], inventory["sources"])

    def test_pretrain_excludes_old_robotwin2_without_published_replacement(self):
        policy = self.root / "policy.yaml"
        write_json(policy, {"replace_prefix": "robotwin2_0"})
        write_json(self.root / "inventory.json", {"sources": {}})
        names = ["robotwin2_0", "horizon_pnp"]
        collection = {"inventory": "inventory.json", "source_bundles": {name: "" for name in names}}
        tasks, _, _, _, removed = pretrain_sources(
            {}, collection, self.root / "episodes.yaml", [{"name": name} for name in names], policy)
        self.assertEqual(tasks["episode_sources"], ["horizon_pnp"])
        self.assertEqual(removed, {"robotwin2_0"})

    def test_single_top_recipe_rejects_mosaic_or_non_top_sources(self):
        cfg = SimpleNamespace(camera_layout="single_top")
        tasks = {"cameras": ["top"]}
        top = {"name": "first", "camera_layout": "single_top", "primary_camera": "top", "cameras": ["top"]}
        validate_camera_layout(cfg, tasks, [top])
        for changes in ({"camera_layout": "t_mosaic_3view"}, {"primary_camera": "front"},
                        {"cameras": ["top", "left_wrist"]}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "first: single_top recipe"):
                validate_camera_layout(cfg, tasks, [{**top, **changes}])

    def test_bucket_atomic_create_preserves_staging_and_rejects_existing_file(self):
        marker = self.root / "READY.json"
        with (patch("scripts.train.index_artifacts.BUCKET_MOUNT", self.root),
              patch("scripts.train.index_artifacts.TemporaryDirectory", side_effect=PermissionError)):
            atomic_create(marker, b"complete")
            staged, = self.root.glob(".READY.json-*/READY.json")
            self.assertTrue(marker.samefile(staged))
            with self.assertRaises(FileExistsError):
                atomic_create(marker, b"replacement")
        self.assertEqual(marker.read_bytes(), b"complete")

    def test_clean2500_native_quality_uses_independent_state_and_excludes_first_label(self):
        name = "robotwin2_clean_2500"
        config = prepare_filtered.source_config(name)
        quality = prepare_filtered.native_quality(config)
        action = np.ones((24, 14), dtype=np.float32) * 0.1
        state = action * 2
        valid = np.ones_like(action, dtype=bool)
        valid[0] = False
        episode = SimpleNamespace(action_fields=tuple(quality.policy["action"]["fields"]),
                                  action_semantics=quality.policy["action"]["semantics"], action_targets=action,
                                  action_valid=valid, observations={"robot/state": state,
                                                                    "robot/state_valid": np.ones_like(valid)})
        values, error = prepare_filtered.native_values(
            SimpleNamespace(read_episode=lambda ref: episode), SimpleNamespace(source=name, uuid="fixture", length=24),
            "train", quality.policy["action"])
        self.assertIsNone(error)
        self.assertTrue(values.action_first_step_placeholder)
        self.assertTrue(np.isnan(values.action[0]).all())
        np.testing.assert_array_equal(values.state, state)
        self.assertEqual([issue["code"] for issue in quality.inspect(values)], ["action_first_step_placeholder"])

    def test_published_image_text_extension_resolves_in_the_code_snapshot(self):
        repository = self.root / "snapshot"
        registry = repository / "data/custom/registry.json"
        registry.parent.mkdir(parents=True)
        write_json(registry, {"version": 2, "datasets": {}})
        document = {"version": 1, "datasets": {},
                    "extensions": {"registry": "../data/custom/registry.json", "datasets": ["caption_set"]}}
        source = repository / "recipe/vqa.json"
        source.parent.mkdir()
        write_json(source, document)
        bucket = self.root / "bucket/v1"
        legacy = bucket / "recipe/vqa.json"
        legacy.parent.mkdir(parents=True)
        (bucket / LOCK).touch()
        write_json(legacy, document)
        frozen = legacy.with_name("frozen.json")
        spec = {"split": "train", "adapter": "lmdb_caption", "collection": "collection.json"}
        with (patch.object(vqa_catalog, "REPO_ROOT", repository),
              patch.object(vqa_catalog, "resolve_dataset_sources", return_value={"caption": spec}) as resolve):
            self.assertEqual(freeze_image_text_catalog(source, frozen),
                             {"repo://data/custom/registry.json": file_record(registry)})
            self.assertEqual(json.loads(frozen.read_text())["extensions"]["registry"],
                             "repo://data/custom/registry.json")
            self.assertEqual(vqa_catalog.load_catalog(frozen)["caption"]["caption_overflow"], "truncate")
            resolve.assert_called_with(registry, "caption_set")

    def test_registry_rejects_escape_and_binds_an_immutable_bucket_manifest(self):
        repository = self.root / "snapshot"
        repository.mkdir()
        bucket = self.root / "mount/robot_lab"
        bucket.mkdir(parents=True)
        registry = bucket / "registry.json"
        registry.write_text("{}")
        (repository / "escape.json").symlink_to(registry)
        for reference in ("repo://../registry.json", "repo:///registry.json", "repo://escape.json"):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                vqa_catalog.resolve_repo_reference(reference, repository)
        config, frozen = self.root / "catalog.json", self.root / "frozen.json"
        write_json(config, {"extensions": {"registry": str(registry), "datasets": []}})
        with patch.dict("scripts.train.compile_recipe.STORAGE", {"bucket_mount": str(bucket.parent)}):
            self.assertEqual(freeze_image_text_catalog(config, frozen), {str(registry): file_record(registry)})

    def test_source_receipt_rejects_stale_window_and_same_size_index_changes(self):
        publication = {"version": "locked", "inputs": {}}
        window = {"task_rules": ["original"]}
        records = {}
        for split, episodes in self.inputs["first"].items():
            path = self.root / split / "tasks.sqlite"
            save_index(path, episodes, self.rules)
            records[split] = {"index": file_record(path)}
        write_json(self.root / INDEX_RECEIPT, {"schema": 1, "source": "first", "publication": publication,
                                              "window": window, "splits": records})
        bound = require_source_receipt(self.root, publication, window, "first")
        with self.assertRaisesRegex(ValueError, "receipt is stale"):
            require_source_receipt(self.root, publication, {"task_rules": ["changed"]}, "first")
        with (self.root / "train/tasks.sqlite").open("r+b") as stream:
            stream.write(b"broken")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            episodes = self.inputs["first"]["train"]
            freeze_index(self.root / "train/tasks.sqlite", self.root / "destination/tasks.sqlite",
                         episodes, episodes, self.rules, expected=bound["train"]["index"])

    def test_unchanged_bound_index_is_read_once_and_referenced_in_place(self):
        episodes = self.inputs["first"]["train"]
        path, target = self.root / "original/tasks.sqlite", self.root / "new/tasks.sqlite"
        save_index(path, episodes, self.rules)
        with closing(sqlite3.connect(path)) as database, database:
            bind_index_rows(database, episodes.rows)
        payload = path.read_bytes()
        with patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as read:
            _, blocks, reused = freeze_index(path, target, episodes, episodes, self.rules,
                                             expected=file_record(path), reuse=True)
            read.assert_called_once_with(path)
        self.assertEqual(len(blocks), len(episodes))
        self.assertEqual(reused, path)
        self.assertFalse(target.exists())
        self.assertEqual(path.read_bytes(), payload)

    def test_compiler_projects_source_index_and_reweights_before_publication(self):
        recipe = self.root / "recipe.yaml"
        collection = self.root / "episodes.yaml"
        for filename in ("vqa.json", "inventory.json", "first.yaml", "second.yaml"):
            (self.root / filename).write_text("{}")
        cfg = TrainConfig(
            run_name="candidate", action_dim=16, trajectory_config="tasks.yaml", mixed_training=True,
            mixed_streaming_image_text=True,
            action_mode="padded", train_datasets=["sample"], dataset_info_path=str(self.root / "vqa.json"),
            output_dir="/job_data/juice_train", tensorboard_dir="/job_tboard",
            batch_size=4096, micro_batch_size=8, grad_accum_steps=16, validation_every=1000,
            vla_tasks={"action_policy": 1.0, "vqa_answer": 1.0, "caption_joint": 1.0,
                       "caption_t2i": 1.0, "caption_i2t": 1.0},
        )
        tasks = {"version": 1, "cameras": ["top"], "tasks": [{"name": "action_policy", "horizon": 2}]}
        collection_config = {"inventory": "inventory.json",
                             "source_bundles": {name: f"{name}.yaml" for name in self.inputs}}
        source_shards = self.root / "train"
        val_shards = self.root / "val"
        for name, split in self.inputs.items():
            save_index(source_shards / name / "tasks.sqlite", split["train"], self.rules)
            save_index(val_shards / name / "tasks.sqlite", split["val"], self.rules)
        bucket = self.root / "bucket"
        destination = bucket / "v1"
        staged = self.root / "staging"
        def fake_source(source, *_):
            return {"config": {**source, "catalog": str(self.root / f"{source['name']}.yaml"),
                               "camera_layout": "single_top"},
                    "report": {}, "packs": {}, "media": {"media_root": str(self.root)},
                    "bad_frames_sha256": None}

        with (patch("scripts.train.compile_recipe.recipe_inputs",
                    return_value=(cfg, tasks, collection_config, collection,
                                  [{"name": name, "camera_layout": "single_top", "primary_camera": "top",
                                    "cameras": ["top"]} for name in self.inputs])),
              patch("scripts.train.compile_recipe.window_contract", return_value={"tokenizer": {}}),
              patch("scripts.train.compile_recipe.publication_inputs",
                    side_effect=lambda source, publication: ({"version": "v1", "inputs": {
                        fake_source(source)["config"]["catalog"]: file_record(fake_source(source)["config"]["catalog"])
                    }}, self.inputs[source["name"]], ({}, {}))),
              patch("scripts.train.compile_recipe.freeze_source", side_effect=fake_source),
              patch("scripts.train.compile_recipe.freeze_image_text",
                    return_value={"members": {"sample": []}, "buckets": [], "validation": [{}] * cfg.validation_vqa_samples}),
              patch("scripts.train.compile_recipe.freeze_trajectory_windows",
                    return_value=({name: {} for name in self.inputs},
                                  {"first": [{}] * cfg.validation_trajectory_episodes}, {})),
              patch("scripts.train.compile_recipe.BUCKET", bucket)):
            lock_path = compile_recipe(recipe, staged, source_shards, val_shards, publish_to=destination,
                                       expected_train=3, adopt_legacy=True, workers=1)
            publish_recipe(staged, destination)
            with self.assertRaises(FileExistsError):
                publish_recipe(staged, destination)
        lock = yaml.safe_load(lock_path.read_text())
        self.assertEqual(lock["summary"]["train_episodes"], 3)
        alias = json.loads((staged / "overlap_ownership.jsonl").read_text())
        self.assertEqual((alias["uuid"], alias["kept"], alias["dropped"]), ("shared", "first", "second"))
        frozen = TrainConfig.from_yaml(staged / "recipe/train.yaml")
        self.assertAlmostEqual(frozen.trajectory_source_weights["first"], math.sqrt(2) / (1 + math.sqrt(2)))
        self.assertEqual(frozen.trajectory_val_task_cache_dir, str(destination / "val"))
        self.assertEqual((frozen.micro_batch_size, frozen.grad_accum_steps), (8, 16))
        h20 = cluster_profile("h20-4x8")
        h20["storage"].update(buckets=self.root.name, bucket_mount=str(self.root.parent), recipe_root=str(bucket))
        _, effective, world = train_recipe.read_locked_config(destination / LOCK, h20, lock)
        self.assertEqual((world, effective.micro_batch_size, effective.grad_accum_steps,
                          effective.batch_size, effective.trajectory_checkpoint_every), (32, 64, 2, 4096, 0))
        config_path = destination / "recipe/train.yaml"
        original_config = config_path.read_text()
        edited_config = yaml.safe_load(original_config)
        edited_config["console_every"] = 37
        config_path.write_text(yaml.safe_dump(edited_config))
        try:
            _, edited, _ = train_recipe.read_locked_config(destination / LOCK, h20, lock)
            self.assertEqual(edited.console_every, 37)
            self.assertEqual(edited.trajectory_source_weights, effective.trajectory_source_weights)
        finally:
            config_path.write_text(original_config)
        episodes, _ = deduplicate(self.inputs)
        task_path = destination / "train/second/tasks.sqlite"
        projected = read_index(task_path, episodes["second"]["train"], self.rules)
        self.assertEqual(projected["blocks"], [(0, 0, range(1, 7))])
        record = file_record(task_path)
        profile = cluster_profile("lf5090-4x8")
        profile["fk_wheels"] = None
        profile["storage"].update(buckets=self.root.name, bucket_mount=str(self.root.parent), recipe_root=str(bucket))
        task_path.unlink()
        with self.assertRaisesRegex(ValueError, "missing or stale artifact"):
            train_recipe.readiness(destination / LOCK, profile)
        with (patch.object(train_recipe, "cluster_profile", return_value=profile),
              patch.object(train_recipe, "git_head", return_value="clean-commit"),
              patch.object(train_recipe.subprocess, "check_output", return_value="") as status,
              patch.object(train_recipe, "submit") as submit,
              patch.object(train_recipe, "preflight") as preflight,
              patch.object(train_recipe, "read_recipe") as audit):
            command = ["submit", "--recipe", str(destination / LOCK), "--profile", "lf5090-4x8"]
            train_recipe.main(command)
            plan = submit.call_args.args[0]
            self.assertEqual((plan["world_size"], plan["global_batch"], plan["git_commit"]),
                             (32, 4096, "clean-commit"))
            (destination / "READY.lf5090-4x8.json").write_text("not a receipt")
            train_recipe.main(command)
            self.assertEqual(submit.call_count, 2)
            status.return_value = " M docs/unrelated.md\n"
            with self.assertRaisesRegex(ValueError, "clean Git worktree"):
                train_recipe.main(command)
            with redirect_stdout(StringIO()) as output:
                train_recipe.main([*command, "--dry-run"])
            self.assertTrue(json.loads(output.getvalue())["git_dirty"])
            self.assertEqual(submit.call_count, 2)
            preflight.assert_not_called()
            audit.assert_not_called()
        task_path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "missing or stale artifact"):
            check_record(task_path, record)

    def test_submit_selects_and_validates_fk_wheels_before_packaging(self):
        lock = self.root / LOCK
        lock.write_text("{}")
        bundle = self.root / "wheels"
        bundle.mkdir()
        wheel_name = "pytorch_kinematics-0.7.6-py3-none-any.whl"
        for wheel in (bundle / wheel_name, self.root / wheel_name):
            with ZipFile(wheel, "w") as archive:
                archive.writestr("pytorch_kinematics-0.7.6.dist-info/WHEEL", "Wheel-Version: 1.0\n")
        profile = cluster_profile("h20-4x8")
        self.assertTrue(profile["fk_wheels"])
        profile["fk_wheels"] = str(bundle)
        config = TrainConfig(run_name="wheel-fixture")
        command = ["submit", "--recipe", str(lock), "--profile", "h20-4x8"]
        with (patch.object(train_recipe, "cluster_profile", return_value=profile),
              patch.object(train_recipe, "git_head", return_value="clean-commit"),
              patch.object(train_recipe.subprocess, "check_output", return_value=""),
              patch.object(train_recipe, "read_locked_config", return_value=(lock, config, 32)),
              patch.object(train_recipe, "submit") as submit):
            for flags, expected in (([], str(bundle)), (["--fk-wheels", str(self.root / wheel_name)], str(self.root / wheel_name)),
                                    (["--no-fk-wheels"], None)):
                with self.subTest(flags=flags), redirect_stdout(StringIO()) as output:
                    train_recipe.main([*command, *flags, "--dry-run"])
                    self.assertEqual(json.loads(output.getvalue())["fk_wheels"], expected)
            submit.assert_not_called()
            missing = self.root / "missing"
            for flags in ([], ["--dry-run"]):
                with self.subTest(flags=flags), self.assertRaisesRegex(FileNotFoundError, "--fk-wheels"):
                    train_recipe.main([*command, "--fk-wheels", str(missing), *flags])
            (bundle / wheel_name).write_bytes(b"not a wheel")
            with self.assertRaisesRegex(ValueError, "wheel"):
                train_recipe.main(command)
            submit.assert_not_called()

    def test_profile_allowlists_and_val_cache_validation(self):
        full = cluster_profile("lf5090-4x8")
        single = cluster_profile("lf5090-1x8")
        h20 = cluster_profile("h20-2g")
        h20_full = cluster_profile("h20-4x8")
        self.assertEqual((full["nodes"], full["gpus_per_node"], full["nccl"]), (4, 8, "fabric"))
        self.assertEqual((single["nodes"], single["gpus_per_node"], single["nccl"]), (1, 8, "loopback"))
        self.assertEqual((h20["nodes"], h20["gpus_per_node"], h20["backend"]), (1, 2, "h20"))
        self.assertEqual((h20_full["nodes"], h20_full["gpus_per_node"]), (4, 8))
        for name in ("h20-2g", "h20-4x8", "lfh20-4x8", "lfh20-2g", "lfh20-2x1", "bjh20-2x8"):
            self.assertNotIn("nccl", cluster_profile(name))
        self.assertEqual(h20_full["queue"], "project-h20-robot-lab-acloud-langfang")
        self.assertEqual(h20_full["hardware"]["trajectory_checkpoint_every"], 0)
        for profile in (h20_full, cluster_profile("lfh20-4x8")):
            with self.subTest(profile=profile["name"]):
                hardware = profile["hardware"]
                self.assertEqual((hardware["micro_batch_size"], hardware["grad_accum_steps"]), (64, 2))
                self.assertEqual(profile["nodes"] * profile["gpus_per_node"] * hardware["micro_batch_size"]
                                 * hardware["grad_accum_steps"], 4096)
        self.assertEqual(gpu5090_targets()[full["queue"]], ((1, 4), full["cluster"]))
        with self.assertRaisesRegex(ValueError, "unknown cluster profile"):
            cluster_profile("user-provided-queue")
        with self.assertRaisesRegex(ValueError, "validation"):
            replace(TrainConfig(run_name="cache"), trajectory_val_task_cache_dir="/val")

    def test_versioned_ready_cli_preserves_existing_receipt(self):
        lock = self.root / LOCK
        lock.touch()
        original = lock.with_name("READY.lf5090-4x8.json")
        original.write_text("existing receipt")
        with (patch.object(train_recipe, "git_head", return_value="new-commit"),
              patch.object(train_recipe, "preflight", return_value={}) as preflight):
            train_recipe.main(["preflight", "--recipe", str(lock), "--profile", "lf5090-4x8", "--versioned-ready"])
        self.assertEqual(preflight.call_args.args[2], lock.with_name("READY.lf5090-4x8.new-commit.json"))
        self.assertEqual(original.read_text(), "existing receipt")

    def test_locked_5090_spec_does_not_read_legacy_template_or_contact_aidi(self):
        module = import_module("deployment.5090.submit.submit")
        profile = cluster_profile("lf5090-4x8")
        env = {"JUICE_RECIPE_LOCK": "/bucket/v1/recipe.lock.yaml", "JUICE_RECIPE_PROFILE": profile["name"],
               "JUICE_RECIPE_DIGEST": "fixture-digest", "JUICE_FROZEN_COMMIT": "fixture-commit"}
        with (patch.dict(os.environ, env), patch.object(module, "manager") as manager,
              patch.object(module, "verify_bucket_inputs") as legacy_audit):
            spec = module.locked_submission_spec(profile)
        self.assertEqual(spec["docker_image"], profile["image"])
        self.assertEqual(spec["input_bucket"], profile["storage"]["buckets"])
        self.assertEqual(spec["env"]["JUICE_RECIPE_DIGEST"], env["JUICE_RECIPE_DIGEST"])
        self.assertNotIn("submit_48gpu_40k.json", " ".join(spec["to_upload"]))
        manager.assert_not_called()
        legacy_audit.assert_not_called()

    def test_bucket_lock_preflight_and_worker_use_real_lmdb_without_full_audit(self):
        root = self.root / "bucket" / "robot_lab"
        root.mkdir(parents=True)
        media, owned = root / "media", root / "publications"
        name = osc_fixture.SOURCE
        catalog, target = self.root / "raw.sqlite", self.root / "target.sqlite"
        fixture = osc_fixture.RoboCasaOSCContractTests()
        fixture.make_catalog(catalog, media)
        with closing(sqlite3.connect(target)) as database, database:
            fixture.initialize(database, "robocasa_target")
            for number in range(40):
                fixture.insert(database, media, str(number), str(number), f"EvalTask{number}", "train")
        holdout = self.root / "holdout.json"
        holdout.write_text('["validation"]')
        staging, published = self.root / "qa", owned / name / "v1"
        vqa = LMDBVQAFixture(root)
        caption_root = root / "caption"
        caption_root.mkdir()
        caption = LMDBVQAFixture(caption_root)
        caption.write_marker(sample_kind="caption")
        vqa.catalog.write_text(json.dumps({"version": 1, "datasets": {
            "qa": vqa.spec, "caption": {**caption.spec, "adapter": "lmdb_caption", "caption_overflow": "truncate"}
        }, "extensions": {"registry": "repo://data/vqa/processing.json", "datasets": []}}))
        profile = cluster_profile("lf5090-4x8")
        models = root / "models"
        models.mkdir()
        (models / "config.json").write_text("{}")
        profile["storage"].update(t5=str(models), siglip2=str(models),
                                  bucket_mount=str(root.parent), recipe_root=str(root / "indexes"))
        recipe, tasks, collection, inventory = [self.root / filename for filename in
                                                ("train.yaml", "tasks.yaml", "episodes.yaml", "inventory.json")]
        cfg = replace(vqa.cfg, run_name="locked-fixture", batch_size=128, grad_accum_steps=2, mixed_training=True,
                      mixed_streaming_image_text=True, train_datasets=["qa", "caption"], train_dataset_samples=[0, 0],
                      trajectory_config=str(tasks), action_mode="padded", action_dim=16, state_dim=16, action_horizon=2,
                      action_normalization="hwm_affine", action_padding_mask_mode="eef8_slot_mask",
                      validation_every=10, validation_trajectory_episodes=1, validation_vqa_samples=1,
                      output_dir=profile["storage"]["output_dir"], tensorboard_dir=profile["storage"]["tensorboard_dir"],
                      vla_tasks={"action_policy": 1.0, "vqa_answer": 1.0, "caption_joint": 1.0,
                                 "caption_t2i": 1.0, "caption_i2t": 1.0})
        recipe.write_text(yaml.safe_dump(cfg.to_dict()))
        tasks.write_text(yaml.safe_dump({"version": 1, "episode_config": "episodes.yaml",
                                         "cameras": ["top"], "image_size": cfg.image_size,
                                         "tasks": [{"name": "action_policy", "horizon": 2}]}))
        collection.write_text(yaml.safe_dump({"version": 1, "kind": "collection", "inventory": "inventory.json",
                                             "source_bundles": {name: str(published / "source.yaml")}}))
        inventory.write_text(json.dumps({"sources": {name: {"dataset_type": "robocasa"}}}))
        snapshot = self.root / "snapshot"
        subprocess.run(["git", "clone", "-q", "--shared", str(train_recipe.ROOT), str(snapshot)], check=True)
        other_snapshot = self.root / "second-snapshot"
        subprocess.run(["git", "clone", "-q", "--shared", str(train_recipe.ROOT), str(other_snapshot)], check=True)
        index_root = root / "indexes"
        bundle = index_root / "locked-v1"
        compiled = self.root / "compiled"
        tokenizer = Tokenizer()
        with (patch("juice.dataloader.trajectory.common.publication.MEDIA_MOUNTS", (media,)),
              patch.object(publish_filtered, "MEDIA_MOUNTS", (media,)),
              patch.object(publish_filtered, "BUCKET_ROOT", owned),
              patch("scripts.train.compile_recipe.BUCKET", index_root),
              patch.dict("scripts.train.freeze_recipe.STORAGE", profile["storage"]),
              patch.object(train_recipe, "ROOT", snapshot),
              patch.dict(os.environ, {"JUICE_T5_DIR": str(models)}),
              patch("scripts.data.trajectory.index_publication.load_tokenizer", return_value=tokenizer),
              patch("scripts.train.freeze_recipe.load_tokenizer", return_value=tokenizer),
              patch("scripts.train.recipe_preflight.load_tokenizer", return_value=tokenizer)):
            prepare_filtered.prepare(name, catalog, staging, "v1", media_roots=(media,), workers=1,
                                     target_frames=osc_fixture.LENGTH, holdout_files=(holdout,), target_catalog=target)
            publish_filtered.publish(staging, published, None, "jpeg", media_roots=(media,))
            shard = build_source_index(recipe, name, self.root / "shards", workers=1)
            source_version = index_root / "source-v1"
            source_receipt = json.loads(shard.read_text())
            publish_artifacts(shard.parent, source_version, {
                f"{split}/tasks.sqlite": record["index"] for split, record in source_receipt["splits"].items()
            }, INDEX_RECEIPT)
            with (patch("juice.dataloader.trajectory.catalog.read_index_connection") as full_catalog,
                  patch("scripts.train.index_artifacts.verify_publication",
                        wraps=import_module("scripts.train.index_artifacts").verify_publication) as audit):
                compile_recipe(recipe, compiled, source_indexes={name: source_version}, publish_to=bundle, workers=1)
                full_catalog.assert_not_called()
                audit.assert_called_once()
            publish_recipe(compiled, bundle)
            lock, ready = bundle / LOCK, bundle / "READY.lf5090-4x8.json"
            self.assertFalse((bundle / "train").exists())
            with (patch("juice.dataloader.trajectory.catalog.read_index_connection") as catalog_scan,
                  patch("juice.dataloader.trajectory.catalog.verify_publication") as publication_scan,
                  patch("juice.dataloader.trajectory.collection.CollectionEpisodes.__init__") as collection_scan,
                  patch("juice.dataloader.vqa.streaming.collection_members") as shard_scan):
                started = time.monotonic()
                with patch.object(train_recipe, "load_bytes", wraps=train_recipe.load_bytes) as load:
                    verdict = train_recipe.preflight(lock, profile, ready)
                    self.assertEqual(sum(call.args[0] == lock for call in load.call_args_list), 1)
                seconds = time.monotonic() - started
                self.assertLess(seconds, 60)
                print(f"locked-preflight seconds={seconds:.3f} full_catalog=0 full_pack=0 shard_inventory=0")
                self.assertEqual(verdict["status"], "READY")
                self.assertEqual({batch["domain"] for batch in verdict["batches"]}, {"trajectory", "vqa"})
                self.assertTrue(all(batch["size"] == 2 for batch in verdict["batches"]))
                self.assertEqual(verdict["image_text_adapters_sampled"], ["lmdb_caption", "lmdb_vqa"])
                h20 = cluster_profile("h20-4x8")
                h20["storage"].update(profile["storage"])
                h20["hardware"].update(micro_batch_size=1, grad_accum_steps=4)
                h20_ready = lock.with_name("READY.h20-4x8.json")
                h20_verdict = train_recipe.preflight(lock, h20, h20_ready)
                self.assertTrue(all(batch["size"] == 1 for batch in h20_verdict["batches"]))
                h20_plan = train_recipe.plan_submission(lock, h20, fk_wheels=False)
                with patch.object(train_recipe, "cluster_profile", return_value=h20):
                    _, worker_cfg, world, h20_recipe = train_recipe.load_worker_recipe(
                        lock, "h20-4x8", h20_plan["recipe_digest"])
                    config_path = bundle / "recipe/train.yaml"
                    original_config = config_path.read_text()
                    original_stat = config_path.stat()
                    edited_config = yaml.safe_load(original_config)
                    edited_config["console_every"] = 37
                    config_path.write_text(yaml.safe_dump(edited_config))
                    try:
                        edited_plan = train_recipe.plan_submission(lock, h20, fk_wheels=False)
                        _, edited_worker, _, edited_recipe = train_recipe.load_worker_recipe(
                            lock, "h20-4x8", edited_plan["recipe_digest"])
                        self.assertEqual(edited_worker.console_every, 37)
                        self.assertEqual(edited_recipe.normalization, h20_recipe.normalization)
                        self.assertEqual(edited_recipe.validation, h20_recipe.validation)
                        self.assertEqual(edited_recipe.index_paths, h20_recipe.index_paths)
                    finally:
                        config_path.write_text(original_config)
                        os.utime(config_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
                self.assertEqual((world, worker_cfg.micro_batch_size, worker_cfg.grad_accum_steps), (32, 1, 4))
                for field in ("num_steps", "batch_size", "learning_rate", "lr_schedule", "train_datasets"):
                    self.assertEqual(getattr(worker_cfg, field), getattr(cfg, field))
                self.assertEqual(set(h20_recipe.sources), {name})
                dual = cluster_profile("lfh20-2g")
                self.assertEqual(dual["queue"], h20["queue"])
                self.assertEqual((dual["nodes"], dual["gpus_per_node"]), (1, 2))
                self.assertEqual((dual["image"], dual["fk_wheels"]), (h20["image"], h20["fk_wheels"]))
                cross = cluster_profile("lfh20-2x1")
                self.assertEqual((cross["nodes"], cross["gpus_per_node"]), (2, 1))
                for key in ("image", "fk_wheels", "queue", "hardware"):
                    self.assertEqual(cross[key], dual[key])
                cross["storage"].update(profile["storage"])
                with patch.object(train_recipe, "cluster_profile", return_value=cross), \
                        patch.object(train_recipe, "submit") as submit, redirect_stdout(StringIO()) as output:
                    train_recipe.main(["submit", "--recipe", str(lock), "--profile", "lfh20-2x1",
                                       "--no-fk-wheels", "--dry-run", "--max-steps", "2", "--set",
                                       "batch_size=256", "data_preparation_ranks=2", "gc_after_first_step=freeze"])
                submit.assert_not_called()
                cross_plan = json.loads(output.getvalue())
                self.assertEqual((cross_plan["global_batch"], cross_plan["world_size"],
                                  cross_plan["micro_batch_size"], cross_plan["grad_accum_steps"]), (256, 2, 64, 2))
                self.assertEqual(cross_plan["runtime"]["overrides"]["gc_after_first_step"], "freeze")
                dual["storage"].update(profile["storage"])
                dual["hardware"].update(micro_batch_size=1, grad_accum_steps=4)
                overrides = {"batch_size": 8, "data_preparation_ranks": 2, "run_name": "bench",
                             "validation_every": 0, "num_workers": 4, "trajectory_io_threads": 0,
                             "save_checkpoints": False}
                with patch.object(train_recipe, "cluster_profile", return_value=dual):
                    with redirect_stdout(StringIO()) as output:
                        train_recipe.main(["submit", "--recipe", str(lock), "--profile", "lfh20-2g",
                                           "--no-fk-wheels", "--dry-run", "--max-steps", "2", "--set",
                                           *(f"{key}={json.dumps(value)}" for key, value in overrides.items())])
                    dual_plan = json.loads(output.getvalue())
                    self.assertEqual((dual_plan["global_batch"], dual_plan["world_size"], dual_plan["steps"]),
                                     (8, 2, 2))
                    with patch.dict(os.environ, {"JUICE_RECIPE_RUNTIME": json.dumps(dual_plan["runtime"])}):
                        _, dual_cfg, _, dual_recipe = train_recipe.load_worker_recipe(
                            lock, "lfh20-2g", dual_plan["recipe_digest"])
                        with (patch.dict(os.environ, WORLD_SIZE="2", JUICE_RECIPE_LOCK=str(lock),
                                         JUICE_RECIPE_PROFILE="lfh20-2g", JUICE_RECIPE_DIGEST=dual_plan["recipe_digest"]),
                              patch.object(sys, "argv", ["train", "--config", dual_plan["config"]]),
                              patch("scripts.train.train.train") as train):
                            import_module("scripts.train.train").main()
                        self.assertEqual(train.call_args.args[0], dual_cfg)
                        self.assertEqual(train.call_args.kwargs["max_steps"], 2)
                        self.assertEqual(train.call_args.kwargs["verified"], dual_recipe)
                    self.assertEqual({key: getattr(dual_cfg, key) for key in overrides}, overrides)
                    for field in ("num_steps", "learning_rate", "lr_schedule", "train_datasets", "vla_tasks",
                                  "vqa_source_weights", "trajectory_val_task_cache_dir"):
                        self.assertEqual(getattr(dual_cfg, field), getattr(worker_cfg, field))
                    for field in ("index_paths", "normalization", "image_text", "validation"):
                        self.assertEqual(getattr(dual_recipe, field), getattr(h20_recipe, field))
                    from juice.dataloader.mixed import make_mixed_loader

                    with closing(make_mixed_loader(replace(dual_cfg, num_workers=0), 0, 2, tokenizer,
                                                   verified=dual_recipe)) as loader:
                        self.assertIsNone(loader.validation)
                        self.assertIsNone(loader.loaders["trajectory"].dataset.validation)
                        self.assertEqual(loader.loaders["vqa"].dataset.held_images,
                                         {tuple(entry) for entry in h20_recipe.image_text["held_images"]})
                    for extra, message in (({"trajectory_config": "elsewhere"}, "forbidden"),
                                           ({"vla_tasks": {}}, "forbidden"),
                                           ({"num_steps": 1}, "forbidden"),
                                           ({"run_name": "../escape"}, "invalid run name"),
                                           ({"batch_size": 4}, "batch_size"),
                                           ({"data_preparation_ranks": 3}, "preparation ranks")):
                        with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                            train_recipe.plan_submission(lock, dual, fk_wheels=False,
                                                         overrides=overrides | extra)
                    with self.assertRaisesRegex(ValueError, "batch_size"):
                        train_recipe.plan_submission(lock, dual, fk_wheels=False)
                for bad, message in (({"micro_batch_size": 2}, "batch_size"),
                                     ({"batch_size": 256}, "only typed hardware fields"),
                                     ({"learning_rate": 0.1}, "only typed hardware fields"),
                                     ({"num_steps": 1}, "only typed hardware fields")):
                    with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                        train_recipe.read_recipe(lock, {**h20, "hardware": h20["hardware"] | bad}, worker=True)
                with patch.object(train_recipe, "ROOT", other_snapshot):
                    plan = train_recipe.plan_submission(lock, profile, fk_wheels=False)
                    _, _, _, identity, _ = train_recipe.readiness(lock, profile)
                record = json.loads(ready.read_text())
                self.assertTrue(train_recipe.readiness_matches(record, identity))
                registry_ref = "repo://data/vqa/processing.json"
                registry_digest = record["files"].pop(registry_ref)
                record["files"][str(snapshot / registry_ref.removeprefix("repo://"))] = [registry_digest["size"], 10]
                record["profile"]["storage"].pop("bucket_mount")
                record["profile"]["storage"].pop("recipe_root")
                self.assertTrue(train_recipe.readiness_matches(record, identity))
                with patch.object(train_recipe, "ROOT", other_snapshot):
                    copied_registry = other_snapshot / "data/vqa/processing.json"
                    payload = copied_registry.read_bytes()
                    copied_registry.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        train_recipe.readiness(lock, profile)
                self.assertEqual(plan["world_size"], 32)
                with patch.object(train_recipe, "cluster_profile", return_value=profile):
                    _, _, _, verified = train_recipe.load_worker_recipe(lock, "lf5090-4x8", plan["recipe_digest"])
                    with self.assertRaisesRegex(ValueError, "differs from"):
                        train_recipe.load_worker_recipe(lock, "lf5090-4x8", "incorrect")
                with closing(verified.trajectory("train")) as dataset:
                    self.assertEqual(dataset[0]["source"], name)
                    self.assertNotIn("camera", dataset[0]["condition"])
                with closing(verified.trajectory("train", camera_lookup=lambda ref, camera, anchor: {"view": camera},
                                                 camera_prompt=lambda camera: f"Camera view: {camera['view']}")) as dataset:
                    item = dataset[0]
                    self.assertEqual(item["condition"]["camera"], {"view": "top"})
                    prompts = []

                    def tokenize(texts, **options):
                        prompts.extend(texts)
                        return tokenizer(texts, **options)

                    prepare_task_tokens([item], cfg, tokenize)
                    self.assertTrue(prompts[0].endswith("\nCamera view: top"))
                self.assertEqual([probe.call_count for probe in (catalog_scan, publication_scan, collection_scan, shard_scan)],
                                 [0, 0, 0, 0])
            refreshed = self.root / "refreshed"
            new_version = index_root / "locked-v2"
            updated = replace(cfg, run_name="refreshed", vqa_source_weights=[1, 3],
                              vla_tasks=cfg.vla_tasks | {"action_policy": 6},
                              eef8_diagnostics="action", trajectory_checkpoint_every=0)
            recipe.write_text(yaml.safe_dump(replace(updated, vla_tasks=updated.vla_tasks | {"goal_prediction": 1}).to_dict()))
            with self.assertRaisesRegex(ValueError, "cannot change active tasks"):
                refresh_image_text(recipe, lock, refreshed, new_version)
            recipe.write_text(yaml.safe_dump(updated.to_dict()))
            with patch.object(sqlite3, "connect", side_effect=AssertionError("refresh opened SQLite")):
                refresh_image_text(recipe, lock, refreshed, new_version)
                publish_recipe(refreshed, new_version)
            _, refreshed_cfg, _, _, refreshed_runtime = train_recipe.read_recipe(new_version / LOCK, profile)
            self.assertEqual(refreshed_cfg.vqa_source_weights, [1, 3])
            self.assertEqual(refreshed_cfg.vla_tasks, updated.vla_tasks)
            self.assertEqual(refreshed_cfg.eef8_diagnostics, "action")
            self.assertEqual(refreshed_cfg.trajectory_checkpoint_every, 0)
            self.assertEqual(refreshed_cfg.run_name, "refreshed")
            self.assertEqual(refreshed_runtime.index_paths, verified.index_paths)
            self.assertEqual(refreshed_runtime.validation, verified.validation)
            train_index = source_version / "train/tasks.sqlite"
            with train_index.open("r+b") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "stale publication or changed artifact"):
                train_recipe.readiness(lock, profile)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verified.trajectory("train")


if __name__ == "__main__":
    unittest.main()
