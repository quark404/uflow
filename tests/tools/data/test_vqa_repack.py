"""Physical image-count stores, merging and preservation. Last modified: 2026-11-18."""

import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.data.vqa.repack import Package, validate_package
from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source, read_episode
from juice.dataloader.vqa.catalog import load_image_captions
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.training.config import TrainConfig
from juice.dataloader.mixed import VQAStream
from tests.helpers.vqa_lmdb import ImageTextFixture
from tests.helpers.lmdb_vqa import Tokenizer


class VQARepackTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.fixture = ImageTextFixture(Path(temporary.name).resolve())
        allowed = patch("scripts.data.vqa.plan.ALLOWED_ROOT", self.fixture.root)
        allowed.start()
        self.addCleanup(allowed.stop)

    def test_sat_is_physically_separated_and_static_duplicate_is_merged(self):
        rows = [{"question": "Color?", "answers": ["red", "blue", "red"], "correct_answer": "red"}]
        members = [self.fixture.shard("single", "sat", rows, subset="train_static"),
                   self.fixture.shard("duplicate", "sat", rows),
                   self.fixture.shard("pair", "sat", rows, colors=("red", "blue"))]
        package = Package(self.fixture.root / "physical", metadata_scratch=self.fixture.root)
        self.addCleanup(package.metadata_scratch.cleanup)
        for member in members:
            package.add_member(member, "sat")
        report = package.finish()
        self.assertEqual(len(report["partitions"]), 2)
        self.assertEqual(sum(part["questions"] for part in report["partitions"]), 2)
        for part in report["partitions"]:
            self.assertIn(f"images_{part['spec']['image_count']:02d}", part["spec"]["root"])
            self.assertTrue((Path(part["spec"]["root"]) / "train/image/data.mdb").is_file())
            self.assertEqual(part["spec"]["usage"], "not_selected")
        self.assertEqual(validate_package(package.root)["status"], "complete")
        with ImageReader() as reader:
            paired = next(part for part in report["partitions"] if part["spec"]["image_count"] == 2)
            directory = Path(paired["spec"]["root"]) / "train"
            entry, pairs, image, frames = read_episode(reader, directory, 0, paired["spec"])
            self.assertEqual(len(image.keys), 2)
            self.assertNotIn("Image 1 is on the left", pairs[0][1][0])
            self.assertEqual(pairs[0][1][1], "red")

    def test_infovqa_conflicts_are_preserved_only_in_review(self):
        first = self.fixture.shard("first", "infovqa", [
            {"question": "Font?", "answers": ["serif", "serif fonts"]},
            {"question": "Color?", "answers": ["red"]}])
        second = self.fixture.shard("second", "infovqa", [{"question": "Font?", "answers": ["sans serif"]}])
        source_before = {str(path): path.stat().st_mtime_ns for path in self.fixture.root.rglob("data.mdb")}
        package = Package(self.fixture.root / "physical")
        package.add_member(first, "infovqa")
        package.add_member(second, "infovqa")
        report = package.finish()
        counts = {part["spec"]["split"]: part["questions"] for part in report["partitions"]}
        self.assertEqual(counts, {"review": 2, "train": 1})
        self.assertEqual(validate_package(package.root)["status"], "complete")
        self.assertTrue(all(Path(path).stat().st_mtime_ns == before for path, before in source_before.items()))

    def test_input_subsources_do_not_become_output_directories(self):
        member = self.fixture.shard("upstream", "infovqa", [{"question": "Color?", "answers": ["red"]}])
        package = Package(self.fixture.root / "physical")
        package.add_member(member, "cambrian10m")
        report = package.finish()
        self.assertEqual(report["partitions"][0]["spec"]["source"], "cambrian10m")
        self.assertFalse(any(path.name == "upstream" for path in package.root.rglob("*")))
        self.assertEqual(validate_package(package.root)["status"], "complete")

    def sharded_cambrian(self):
        package = Package(self.fixture.root / "physical", shard_count=8,
                          metadata_scratch=self.fixture.root)
        self.addCleanup(package.metadata_scratch.cleanup)
        for index, color in enumerate(("red", "blue", "green", "yellow", "black", "white", "red")):
            member = self.fixture.shard(f"upstream-{index}", "infovqa", [
                {"question": "Color?", "answers": [color]}], colors=(color,))
            package.add_member(member, "cambrian10m")
        report = package.finish()
        catalog = json.loads((package.root / "dataset_info.json").read_text())
        name, spec = next(iter(catalog["datasets"].items()))
        return package, report, name, spec

    def test_hash_shards_are_one_dataset_and_deduplicate_across_sources(self):
        package, report, name, spec = self.sharded_cambrian()
        self.assertGreater(len(report["partitions"]), 1)
        self.assertEqual(sum(part["images"] for part in report["partitions"]), 6)
        self.assertEqual(sum(part["questions"] for part in report["partitions"]), 6)
        self.assertEqual(sum(part["counts"].get("duplicate_pairs", 0) for part in report["partitions"]), 1)
        self.assertEqual(spec["storage_layout"], "sharded_v1")
        self.assertFalse((Path(spec["root"]) / "train/image/data.mdb").exists())
        self.assertEqual(len(json.loads((package.root / "dataset_info.json").read_text())["datasets"]), 1)
        self.assertEqual(validate_package(package.root)["status"], "complete")
        catalog = self.fixture.root / "selected.json"
        catalog.write_text(json.dumps({"version": 1, "datasets": {name: dict(spec, usage="train")}}))
        cfg = TrainConfig(run_name="sharded-load", dataset_info_path=str(catalog),
                          train_datasets=[name], train_dataset_samples=[0], num_workers=0,
                          image_size=24, text_canvas=128, qa_answer_window=32)
        records, summaries = load_image_captions(cfg, Tokenizer())
        self.assertEqual(len(records), 6)
        self.assertEqual(len({record.source_id for record in records}), 6)
        self.assertEqual({record.dataset for record in records}, {name})
        self.assertGreater(len({record.image.directory for record in records}), 1)
        self.assertEqual(summaries[0]["physical_shards"], len(report["partitions"]))
        with ImageReader() as reader:
            for record in records:
                with reader.read(record.image) as image:
                    self.assertEqual(image.size, (48, 16))
        cfg.train_dataset_samples = [3]
        selected, summaries = load_image_captions(cfg, Tokenizer())
        self.assertEqual(len(selected), 3)

    def test_sharded_source_rejects_duplicate_manifest_members(self):
        package, report, name, spec = self.sharded_cambrian()
        path = Path(spec["root"]) / "train/COMPLETED.json"
        marker = json.loads(path.read_text())
        marker["shards"].append(marker["shards"][0])
        path.write_text(json.dumps(marker))
        with self.assertRaisesRegex(ValueError, "duplicate physical shard"):
            checked_source(spec, training=False)

    def test_sharded_vqa_stream_keeps_one_source_and_disjoint_rank_slots(self):
        package, report, name, spec = self.sharded_cambrian()
        catalog = self.fixture.root / "selected.json"
        catalog.write_text(json.dumps({"version": 1, "datasets": {name: dict(spec, usage="train")}}))
        cfg = TrainConfig(run_name="sharded-mixed", dataset_info_path=str(catalog),
                          train_datasets=[name], train_dataset_samples=[0], num_workers=0,
                          image_size=24, text_canvas=128, qa_answer_window=32, micro_batch_size=1,
                          mixed_training=True, trajectory_config="unused.yaml", action_mode="padded",
                          action_dim=32, grad_accum_steps=2, vla_tasks={"vqa_answer": 1., "action_policy": 1.})
        streams = [VQAStream(cfg, rank, 2, Tokenizer()) for rank in range(2)]
        slots = [set(stream.indices_for_slot(0, 1)[name]) for stream in streams]
        self.assertFalse(slots[0] & slots[1])
        self.assertEqual(slots[0] | slots[1], set(range(6)))
        for stream in streams:
            iterator = iter(stream)
            try:
                row = next(iterator)
            finally:
                iterator.close()
            self.assertEqual(row["source"], name)
            self.assertEqual(tuple(row["condition"]["vision"].shape), (1, 3, 24, 24))

    def test_sharded_source_rejects_changed_aggregate_counts(self):
        package, report, name, spec = self.sharded_cambrian()
        path = Path(spec["root"]) / "train/COMPLETED.json"
        marker = json.loads(path.read_text())
        marker["images"] += 1
        path.write_text(json.dumps(marker))
        with self.assertRaisesRegex(ValueError, "aggregate shard counts"):
            checked_source(spec, training=False)

    def test_sharded_source_rejects_changed_physical_completion(self):
        package, report, name, spec = self.sharded_cambrian()
        part = report["partitions"][0]
        path = Path(part["spec"]["root"]) / "train/COMPLETED.json"
        marker = json.loads(path.read_text())
        marker["shard_id"] = spec["shard_count"]
        path.write_text(json.dumps(marker))
        with self.assertRaisesRegex(ValueError, "physical shard identity"):
            checked_source(spec, training=False)

    def test_standard_loader_reads_single_image_answers_and_aliases(self):
        member = self.fixture.shard("input", "infovqa", [
            {"question": "Font?", "answers": ["serif", "serif fonts"]},
            {"question": "Color?", "answers": ["red"]}])
        package = Package(self.fixture.root / "physical")
        package.add_member(member, "infovqa")
        report = package.finish()
        spec = dict(report["partitions"][0]["spec"], usage="train")
        catalog = self.fixture.root / "selected.json"
        catalog.write_text(json.dumps({"version": 1, "datasets": {"single": spec}}))
        cfg = TrainConfig(run_name="physical-load", dataset_info_path=str(catalog),
                          train_datasets=["single"], train_dataset_samples=[0], num_workers=0,
                          image_size=24, text_canvas=128, qa_answer_window=32)
        records, _ = load_image_captions(cfg, Tokenizer())
        font = next(record for record in records if record.metadata["question"] == "Font?")
        self.assertEqual(font.metadata["acceptable_answers"], ["serif", "serif fonts"])
        self.assertTrue(font.metadata["provenance"])

    def test_mixed_loader_accepts_only_the_single_image_partition(self):
        row = {"question": "Color?", "answers": ["red", "blue"], "correct_answer": "red"}
        package = Package(self.fixture.root / "physical")
        package.add_member(self.fixture.shard("single", "sat", [row]), "sat")
        package.add_member(self.fixture.shard("pair", "sat", [row], colors=("red", "blue")), "sat")
        report = package.finish()
        specs = {str(part["spec"]["image_count"]): dict(part["spec"], usage="train") for part in report["partitions"]}
        catalog = self.fixture.root / "selected.json"
        catalog.write_text(json.dumps({"version": 1, "datasets": specs}))
        cfg = TrainConfig(run_name="physical-mixed", dataset_info_path=str(catalog),
                          train_datasets=["1"], train_dataset_samples=[0], num_workers=0,
                          image_size=24, text_canvas=128, qa_answer_window=32, micro_batch_size=1,
                          mixed_training=True, trajectory_config="unused.yaml", action_mode="padded",
                          action_dim=32, grad_accum_steps=2, vla_tasks={"vqa_answer": 1., "action_policy": 1.})
        stream = VQAStream(cfg, 0, 1, Tokenizer())
        iterator = iter(stream)
        try:
            row = next(iterator)
        finally:
            iterator.close()
        self.assertEqual(tuple(row["condition"]["vision"].shape), (1, 3, 24, 24))
        cfg.train_datasets = ["2"]
        with self.assertRaisesRegex(ValueError, "single-image"):
            VQAStream(cfg, 0, 1, Tokenizer())

    def test_validation_rejects_a_protected_native_image_in_train(self):
        member = self.fixture.shard("input", "infovqa", [{"question": "Color?", "answers": ["red"]}])
        package = Package(self.fixture.root / "physical")
        package.add_member(member, "cambrian10m")
        partition = package.partitions["cambrian10m", 1, "vqa", "train"]
        entry = partition.writer.get("index", "0")
        metadata = partition.writer.get("meta", f'{entry["uuid"]}/source_metadata')
        protected = "dvqa/images/probe.png"
        metadata["native_assets"] = [hashlib.sha256(json.dumps([protected], ensure_ascii=False).encode()).hexdigest()]
        partition.writer.put("meta", f'{entry["uuid"]}/source_metadata', metadata, overwrite=True)
        package.finish()
        (package.root / "probe_protection.json").write_text(json.dumps({"images": [protected]}))
        with self.assertRaisesRegex(ValueError, "protected"):
            validate_package(package.root)
        self.assertEqual(json.loads((package.root / "validation.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
