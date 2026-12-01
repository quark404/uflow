"""VQA source registration contracts. Last modified: 2026-12-01."""

import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from juice.dataloader.vqa.catalog import load_catalog, resolve_dataset_sources


class VQASourceInterfaceTests(unittest.TestCase):
    def test_registry_order_and_raw_reader_policies(self):
        from juice.dataloader.vqa.datasets import SOURCES, get_source

        self.assertEqual(tuple(SOURCES), (
            "sat", "infovqa", "vqav2", "gqa", "textvqa", "aokvqa", "refcoco", "nlvr2",
            "robo2vlm", "robovqa", "robospatial", "whatsup", "visualwebinstruct", "docmatix",
            "robopoint", "coco2014", "blip3o_short_caption", "blip3o_long_caption", "journeydb",
            "pixelprose", "blip3o_60k", "dalle3", "allava", "cambrian10m", "coco_internvl",
            "coco_karpathy", "cocorem", "cocotextv2", "cocotextv2_gpt4o", "okvqa", "tallyqa",
        ))
        self.assertEqual(get_source("gqa").source, "gqa_balanced")
        self.assertEqual(get_source("blip3o_60k").raw_sources, ("blip3o_60k_media",))
        self.assertEqual(get_source("blip3o_long_caption").raw_reader, "tar_caption")
        self.assertEqual(get_source("pixelprose").raw_reader, "pixelprose")
        self.assertEqual(get_source("cambrian10m").kinds, ("vqa", "caption"))

    def test_robopoint_is_an_explicit_single_image_train_source(self):
        selected = resolve_dataset_sources("data/vqa/datasets.json", "robopoint")
        self.assertEqual(list(selected), ["bucket_robopoint_vqa_images_01_train"])
        spec = next(iter(selected.values()))
        self.assertEqual((spec["source"], spec["adapter"], spec["collection"]), ("robopoint", "lmdb_vqa", "collection.json"))
        self.assertEqual((spec["media_group"], spec["split"], spec["usage"]), ("images_01", "train", "train"))
        self.assertIs(spec["training_approved"], True)
        self.assertEqual(resolve_dataset_sources("data/vqa/datasets.json", "robopoint", media_group="images_02"), {})

    def test_dataset_owned_lmdb_registration_and_upstream_vqav2_reuse(self):
        registry = json.loads(Path("data/vqa/datasets.json").read_text())
        resolved = load_catalog("data/vqa/datasets.json")
        names = ("coco_internvl", "coco_karpathy", "cocorem", "cocotextv2",
                 "cocotextv2_gpt4o", "okvqa", "tallyqa", "allava")
        for name in names:
            dataset = registry["datasets"][name]
            self.assertIn(dataset["reader"]["adapter"], ("lmdb_vqa", "lmdb_caption"))
            self.assertTrue(dataset["locations"]["jfs"].startswith("/jfs-public/"))
            self.assertTrue(dataset["locations"]["bucket"].startswith("/horizon-bucket/"))
            for partition in dataset["partitions"].values():
                self.assertIn(resolved[partition["names"]["bucket"]]["adapter"], ("lmdb_vqa", "lmdb_caption"))
        self.assertEqual(registry["datasets"]["vqav2"]["upstream_alternatives"]["internvl"]["usage"],
                         "reuse_existing_lmdb")

    def test_extension_readers_have_no_special_language_or_resize_defaults(self):
        from juice.dataloader.vqa.datasets import get_source

        for name in ("sat", "infovqa", "docmatix", "pixelprose", "robopoint", "visualwebinstruct", "allava"):
            spec = get_source(name).reader_spec({})
            self.assertFalse({"text_canvas", "qa_answer_window", "image_resize"} & spec.keys())

    def test_registered_datasets_have_source_owned_modules(self):
        from juice.dataloader.vqa.datasets import SOURCE_MODULES, SOURCES, get_source

        catalog = json.loads(Path("data/vqa/datasets.json").read_text())
        self.assertTrue((set(catalog["datasets"]) - {"abc130k"}) <= set(SOURCES))
        for name in SOURCES:
            module = importlib.import_module(SOURCE_MODULES[name])
            if module.__name__ == "juice.dataloader.vqa.registry":
                self.assertIs(get_source(name), SOURCES[name])
            else:
                self.assertIs(get_source(name), module.SOURCE)
            self.assertNotIn(".datasets.", module.__name__)
        with self.assertRaises(KeyError):
            get_source("unregistered")

    def test_named_readers_fill_source_defaults_without_selecting_other_datasets(self):
        value = {
            "version": 2, "datasets": {
                name: {
                    "reader": {},
                    "locations": {"bucket": f"/horizon-bucket/{name}"},
                    "partitions": {"train": {
                        "names": {"bucket": name}, "reader": {"split": "train", "usage": "train"}}},
                }
                for name in ("sat", "infovqa", "blip3o_long_caption")
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "datasets.json"
            path.write_text(json.dumps(value))
            selected = load_catalog(path)
            self.assertEqual(list(selected), ["sat", "infovqa", "blip3o_long_caption"])
            self.assertEqual(selected["sat"]["adapter"], "lmdb_vqa")
            self.assertEqual(selected["infovqa"]["source"], "infovqa")
            self.assertEqual(selected["blip3o_long_caption"]["adapter"], "lmdb_caption")
            value["datasets"]["sat"]["reader"] = {"source": "infovqa"}
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "source"):
                load_catalog(path)

    def test_caption_and_vqa_are_distinct_supervision_not_distinct_media_copies(self):
        from juice.dataloader.vqa.datasets import get_source

        profile = get_source("coco2014")
        caption = profile.reader_spec({"adapter": "lmdb_caption"})
        vqa = profile.reader_spec({"adapter": "lmdb_vqa"})
        self.assertEqual(caption["source"], vqa["source"])
        self.assertNotIn("root", caption)
        self.assertEqual(caption["adapter"], "lmdb_caption")
        with self.assertRaisesRegex(ValueError, "supervision"):
            get_source("infovqa").reader_spec({"adapter": "lmdb_caption"})

    def test_published_v1_aliases_use_the_named_reader_without_changing_options(self):
        from juice.dataloader.vqa.datasets import BY_SOURCE

        path = Path("deployment/5090/configs/v0_bucket_dataset_info.json")
        value = json.loads(path.read_text())
        published = value["datasets"]
        self.assertTrue(all(spec["source"] in BY_SOURCE for spec in published.values()))
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Path(temporary) / "datasets.json"
            fixture.write_text(json.dumps({"version": 1, "datasets": published}))
            self.assertEqual(load_catalog(fixture), published)
            fixture.write_text(json.dumps({
                "version": 1, "datasets": {"bucket_sat_train": {
                    "adapter": "lmdb_vqa", "source": "sat", "root": "/horizon-bucket/sat",
                    "split": "train", "usage": "train"}}}))
            self.assertEqual(load_catalog(fixture)["bucket_sat_train"]["format"], "grouped_image_vqa_v2")

    def test_extensions_select_only_train_and_reject_repeated_aliases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "train").mkdir()
            (root / "train/COMPLETED.json").write_text(json.dumps({"image_key_layout": "uuid_v1"}))
            sources = {
                "train": {"adapter": "lmdb_caption", "source": "allava", "root": temporary,
                          "split": "train", "usage": "not_selected"},
                "review": {"adapter": "lmdb_caption", "source": "allava", "root": temporary,
                           "split": "review", "usage": "review_only"}}
            path = Path(temporary) / "recipe.json"
            path.write_text(json.dumps({"version": 1, "datasets": {}, "extensions": {
                "registry": "registry.json", "datasets": ["allava"]}}))
            with patch("juice.dataloader.vqa.catalog.resolve_dataset_sources", return_value=sources):
                selected = load_catalog(path)
                self.assertEqual(list(selected), ["train"])
                self.assertTrue(selected["train"]["training_approved"])
                self.assertEqual(selected["train"]["usage"], "train")
                path.write_text(json.dumps({"version": 1, "datasets": selected, "extensions": {
                    "registry": "registry.json", "datasets": ["allava"]}}))
                with self.assertRaisesRegex(ValueError, "repeats"):
                    load_catalog(path)

    def test_parquet_normalization_is_owned_by_each_dataset(self):
        from juice.dataloader.vqa.datasets import RAW_SOURCES

        row = {"images": [b"image"], "question": "Where?", "answers": ["left", "right"],
               "correct_answer": "left", "question_type": "spatial"}
        profile = RAW_SOURCES["sat_spatial_train"]
        identity, images, pairs, metadata = profile.normalize_row(row, 12)
        self.assertEqual(identity, "12")
        self.assertEqual(images, [b"image"])
        self.assertEqual(pairs, [("Where?\nOptions:\nleft\nright", "left")])
        self.assertNotIn("images", metadata)
        profile = RAW_SOURCES["infovqa"]
        self.assertEqual(profile.normalize_row(
            {"image": b"image", "questionId": 42, "question": "What?", "answers": ["one", "1"]}, 0)[:3],
            ("42", b"image", [("What?", "one")]))

    def test_collection_resolution_preserves_media_supervision_and_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            members = []
            for kind, group, split in (("caption", "images_01", "train"),
                                       ("vqa", "images_02", "train"), ("caption", "images_01", "review")):
                members.append({"kind": kind, "spec": {
                    "adapter": f"lmdb_{kind}", "source": "coco2014", "format": "grouped_image_vqa_v2",
                    "root": str(root / group / kind / "shard"), "split": split,
                    "usage": "review_only" if split == "review" else "not_selected"}})
            (root / "collection.json").write_text(json.dumps({
                "format": "canonical_image_text_lmdb_v1", "families": {"coco2014": {"members": members}}}))
            catalog = root / "datasets.json"
            catalog.write_text(json.dumps({"version": 2, "datasets": {"coco2014": {
                "locations": {"bucket": str(root)}, "collection": str(root / "collection.json"),
                "usage": "not_selected"}}}))
            sources = resolve_dataset_sources(catalog, "coco2014")
            self.assertEqual(len(sources), 2)
            self.assertEqual({spec["split"] for spec in sources.values()}, {"train", "review"})
            self.assertTrue(all(spec["adapter"] == "lmdb_caption" for spec in sources.values()))
            self.assertEqual(next(spec["usage"] for spec in sources.values() if spec["split"] == "review"), "review_only")
            self.assertTrue(all(not spec.get("training_approved") for spec in sources.values()))
            multi = resolve_dataset_sources(catalog, "coco2014", media_group="images_02")
            self.assertEqual(next(iter(multi.values()))["adapter"], "lmdb_vqa")
            self.assertEqual(next(iter(multi.values()))["image_policy"], "reference_grid")

    def test_resolving_one_dataset_does_not_add_it_to_the_default_training_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            published = {"version": 1, "datasets": {"published_cambrian_train": {
                "adapter": "lmdb_vqa", "source": "cambrian10m", "root": str(root),
                "format": "grouped_image_vqa_v2", "split": "train", "usage": "not_selected",
                "collection": "collection.json"}}}
            (root / "train.json").write_text(json.dumps(published))
            catalog = root / "datasets.json"
            catalog.write_text(json.dumps({"version": 2, "datasets": {"cambrian10m": {
                "locations": {"bucket": str(root)}, "train_catalogs": {"bucket": str(root / "train.json")},
                "usage": "not_selected"}}}))
            self.assertEqual(load_catalog(catalog), {})
            self.assertEqual(list(resolve_dataset_sources(catalog, "cambrian10m")), ["published_cambrian_train"])
            published["datasets"]["published_cambrian_train"]["source"] = "sat"
            (root / "train.json").write_text(json.dumps(published))
            with self.assertRaisesRegex(ValueError, "another dataset"):
                resolve_dataset_sources(catalog, "cambrian10m")

    def test_lmdb_acceptance_checks_all_markers_but_bounds_media_reads(self):
        from scripts.data.vqa.check_dataset import audit

        spec = {"adapter": "lmdb_vqa", "source": "sat", "split": "train", "usage": "not_selected"}
        members = [(Path(f"/horizon-bucket/sat/shard_{index}"), spec, {}) for index in range(12)]
        with patch("scripts.data.vqa.check_dataset.resolve_dataset_sources", return_value={"sat": spec}), \
                patch("scripts.data.vqa.check_dataset.checked_sources",
                      return_value=(Path("/horizon-bucket/sat"), {"images": 12, "questions": 12}, members)) as check, \
                patch("scripts.data.vqa.check_dataset.ImageReader") as reader, \
                patch("scripts.data.vqa.check_dataset.read_episode",
                      return_value=({"uuid": "test"}, [(0, ("where?", "left"))], object(), [])) as read:
            reader.return_value.__enter__.return_value.environment.return_value.stat.return_value = {"entries": 1}
            report = audit("registry.json", ["sat"])
            check.assert_called_once_with(spec, training=False)
            result = report["datasets"]["sat"]["sources"]["sat"]
            self.assertEqual(result["members"], 12)
            self.assertEqual(result["checked_members"], 8)
            self.assertEqual(read.call_count, 8)
            self.assertEqual(report["status"], "passed")
            read.reset_mock()
            report = audit("registry.json", ["sat"], members_per_source=0)
            self.assertEqual(read.call_count, 12)
            self.assertEqual(report["datasets"]["sat"]["sources"]["sat"]["checked_members"], 12)


if __name__ == "__main__":
    unittest.main()
