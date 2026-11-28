"""Published recipe pipeline checks. Last modified: 2026-11-28."""

from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from juice.dataloader.trajectory.task_cache import read_index, write_index
from juice.dataloader.trajectory.tasks import TaskRule
from juice.dataloader.vqa import catalog as vqa_catalog
from juice.training.config import TrainConfig
from scripts.launch import train_recipe
from scripts.launch.cluster_profiles import cluster_profile, gpu5090_targets
from scripts.train.compile_recipe import LOCK, compile_recipe, freeze_image_text_catalog, publish_recipe, require_source_receipt
from scripts.train.index_artifacts import INDEX_RECEIPT, IndexSelection, check_record, deduplicate, file_record, write_json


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

    def test_published_image_text_extension_resolves_in_the_code_snapshot(self):
        repository = self.root / "snapshot"
        registry = repository / "data/vqa/datasets.json"
        registry.parent.mkdir(parents=True)
        write_json(registry, {"version": 2, "datasets": {}})
        document = {"version": 1, "datasets": {},
                    "extensions": {"registry": "../data/vqa/datasets.json", "datasets": ["caption_set"]}}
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
                             {"data/vqa/datasets.json": file_record(registry)})
            self.assertEqual(json.loads(frozen.read_text())["extensions"]["registry"],
                             "repo://data/vqa/datasets.json")
            for catalog_path in (legacy, frozen):
                self.assertEqual(vqa_catalog.repo_registry_input(catalog_path, json.loads(catalog_path.read_text())),
                                 registry)
                self.assertEqual(vqa_catalog.load_catalog(catalog_path)["caption"]["caption_overflow"], "truncate")
                resolve.assert_called_with(registry, "caption_set")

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
        require_source_receipt(self.root, publication, window, "first")
        with self.assertRaisesRegex(ValueError, "receipt is stale"):
            require_source_receipt(self.root, publication, {"task_rules": ["changed"]}, "first")
        with (self.root / "train/tasks.sqlite").open("r+b") as stream:
            stream.write(b"broken")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            require_source_receipt(self.root, publication, window, "first")

    def test_compiler_projects_source_index_and_reweights_before_publication(self):
        recipe = self.root / "recipe.yaml"
        collection = self.root / "episodes.yaml"
        for filename in ("vqa.json", "inventory.json", "first.yaml", "second.yaml"):
            (self.root / filename).write_text("{}")
        cfg = TrainConfig(
            run_name="candidate", action_dim=16, trajectory_config="tasks.yaml", mixed_training=True,
            action_mode="padded", train_datasets=["sample"], dataset_info_path=str(self.root / "vqa.json"),
            output_dir="/job_data/juice_train", tensorboard_dir="/job_tboard",
            batch_size=4096, micro_batch_size=8, grad_accum_steps=16, validation_every=1000,
            vla_tasks={"action_policy": 1.0, "vqa_answer": 1.0},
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
        with (patch("scripts.train.compile_recipe.recipe_inputs",
                    return_value=(cfg, tasks, collection_config, collection,
                                  [{"name": name} for name in self.inputs])),
              patch("scripts.train.compile_recipe.window_contract", return_value={"tokenizer": {}}),
              patch("scripts.train.compile_recipe.publication_inputs",
                    side_effect=lambda source: ({"version": "v1", "inputs": {}}, self.inputs[source["name"]])),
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
        episodes, _ = deduplicate(self.inputs)
        task_path = destination / "train/second/tasks.sqlite"
        projected = read_index(task_path, episodes["second"]["train"], self.rules)
        self.assertEqual(projected["blocks"], [(0, 0, range(1, 7))])
        record = file_record(task_path)
        profile = cluster_profile("lf5090-4x8")
        with patch.object(train_recipe, "BUCKET", bucket):
            plan = train_recipe.plan_submission(destination / LOCK, profile, destination / "READY.json",
                                                require_ready=False)
            self.assertEqual((plan["world_size"], plan["global_batch"], plan["ready"]), (32, 4096, False))
            with self.assertRaisesRegex(ValueError, "no READY"):
                train_recipe.plan_submission(destination / LOCK, profile, destination / "READY.json",
                                             require_ready=True)
            task_path.unlink()
            with patch.object(train_recipe, "submit") as submit:
                with self.assertRaisesRegex(ValueError, "missing or stale artifact"):
                    train_recipe.main(["submit", "--dry-run", "--recipe", str(destination / LOCK),
                                       "--profile", "lf5090-4x8"])
                submit.assert_not_called()
        task_path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "missing or stale artifact"):
            check_record(task_path, record)

    def test_profile_allowlists_and_val_cache_validation(self):
        full = cluster_profile("lf5090-4x8")
        single = cluster_profile("lf5090-1x8")
        h20 = cluster_profile("h20-2g")
        self.assertEqual((full["nodes"], full["gpus_per_node"], full["nccl"]), (4, 8, "fabric"))
        self.assertEqual((single["nodes"], single["gpus_per_node"], single["nccl"]), (1, 8, "loopback"))
        self.assertEqual((h20["nodes"], h20["gpus_per_node"], h20["backend"]), (1, 2, "h20"))
        self.assertEqual(gpu5090_targets()[full["queue"]], ((1, 4), full["cluster"]))
        with self.assertRaisesRegex(ValueError, "unknown cluster profile"):
            cluster_profile("user-provided-queue")
        with self.assertRaisesRegex(ValueError, "validation"):
            replace(TrainConfig(run_name="cache"), trajectory_val_task_cache_dir="/val")


if __name__ == "__main__":
    unittest.main()
