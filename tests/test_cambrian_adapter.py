"""Offline tests for source gating, shared scans, QA semantics and direct loading."""

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

from PIL import Image
import torch

from data.juice_pretrain_vqa.check_loading import check_sample
from juice.data.adapters import cambrian_vqa
from juice.data.catalog import load_image_captions
from juice.train.config import TrainConfig
from juice.train.data import make_loader
from juice.train.raw_data import ImageCaptionStream
from scripts.data.make_cambrian_mmu_jsonl import convert_line


class Tokenizer:
    def __call__(self, text, add_special_tokens=True, max_length=128, return_tensors=None, **kwargs):
        tokens = [sum(word.encode()) % 1000 + 2 for word in text.split()]
        if not add_special_tokens:
            return {"input_ids": tokens}
        tokens = tokens[:max_length - 1] + [1]
        mask = [1] * len(tokens) + [0] * (max_length - len(tokens))
        tokens += [0] * (max_length - len(tokens))
        return {"input_ids": torch.tensor([tokens]), "attention_mask": torch.tensor([mask])}


class CambrianAdapterTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.annotation = self.root / "original.jsonl"
        self.catalog = self.root / "catalog.json"
        self.rows = [
            {"id": "science-0", "image": "scienceqa/images/a.png", "conversations": [
                {"from": "human", "value": "<image>\nWhat color? Answer the question using a single word or phrase."},
                {"from": "gpt", "value": "red"},
                {"from": "human", "value": "How many?"}, {"from": "gpt", "value": "two"}]},
            {"id": "duplicate", "image": "scienceqa/images/a.png", "conversations": [
                {"from": "human", "value": "What color?"}, {"from": "gpt", "value": "red"}]},
            {"id": "chart-0", "image": "chartqa/train/png/b.png", "conversations": [
                {"from": "human", "value": "Height?\n<image>"}, {"from": "gpt", "value": "five"}]},
            {"conversations": [{"from": "human", "value": "text only"}]},
            {"image": "dvqa/missing.png", "conversations": []},
        ]
        self.specs = {}
        for source, image in [("scienceqa", "images/a.png"), ("chartqa", "train/png/b.png")]:
            directory = self.root / "extracted" / source
            path = directory / image
            path.parent.mkdir(parents=True)
            Image.new("RGB", (40, 32), (100, 20, 30)).save(path)
            (directory / cambrian_vqa.MARKER).write_text(json.dumps({"revision": "fixture", "sha256": "a" * 64}))
            self.specs[source] = {"adapter": "cambrian_vqa", "root": str(self.root),
                                  "annotation": self.annotation.name, "image_root": "extracted", "source": source,
                                  "revision": "fixture", "extraction_sha256": "a" * 64}
        self.save()
        self.cfg = TrainConfig(run_name="test", dataset_info_path=str(self.catalog),
                               train_datasets=["scienceqa", "chartqa"], train_dataset_samples=[0, 0],
                               image_size=24, micro_batch_size=1, num_workers=0)
        self.tokenizer = Tokenizer()

    def save(self):
        self.annotation.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows))
        self.catalog.write_text(json.dumps({"version": 1, "datasets": self.specs}))

    def test_shared_scan_and_question_level_deduplication(self):
        with mock.patch.object(cambrian_vqa, "iter_annotations", wraps=cambrian_vqa.iter_annotations) as read:
            records, summaries = load_image_captions(self.cfg, self.tokenizer)
            read.assert_called_once_with(self.annotation)
        self.assertEqual(len(records), 3)
        science = [record for record in records if record.dataset == "scienceqa"]
        self.assertEqual(len({record.image for record in science}), 1)
        self.assertEqual({record.metadata["answer"] for record in science}, {"red", "two"})
        self.assertEqual(len({record.source_id for record in science}), 2)
        self.assertTrue(all("<image>" not in record.caption and "single word" not in record.caption for record in records))
        self.assertEqual(summaries[0]["duplicate_pairs"], 1)
        self.assertEqual(summaries[0]["eligible"], 2)

    def test_reservoir_independent_of_other_selected_sources(self):
        cfg = replace(self.cfg, train_dataset_samples=[1, 1])
        records, _ = load_image_captions(cfg, self.tokenizer)
        repeated, _ = load_image_captions(cfg, self.tokenizer)
        single, _ = load_image_captions(replace(cfg, train_datasets=["scienceqa"], train_dataset_samples=[1]), self.tokenizer)
        self.assertEqual(records, repeated)
        self.assertEqual(records[:1], single)

    def test_incomplete_and_wrong_revision_fail_before_scan(self):
        marker = self.root / "extracted/scienceqa" / cambrian_vqa.MARKER
        marker.unlink()
        with mock.patch.object(cambrian_vqa, "iter_annotations") as read:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_image_captions(self.cfg, self.tokenizer)
            read.assert_not_called()
        marker.write_text(json.dumps({"revision": "different", "sha256": "a" * 64}))
        with self.assertRaisesRegex(ValueError, "differs"):
            load_image_captions(self.cfg, self.tokenizer)

    def test_probe_hash_matches_original_conversion_without_writing_annotations(self):
        self.rows[0]["conversations"][0]["value"] += " 中文"
        self.save()
        original = json.dumps(self.rows[0], ensure_ascii=False)
        normalized = convert_line(original).encode()
        hashes = self.root / "excluded.hashes"
        hashes.write_text(hashlib.sha1(normalized).hexdigest() + "\n")
        with mock.patch.object(cambrian_vqa, "PROBE_HASHES", hashes):
            records, summaries = load_image_captions(self.cfg, self.tokenizer)
        self.assertEqual(summaries[0]["probe_excluded_rows"], 1)
        self.assertFalse(any(record.metadata["original_id"] == "science-0" for record in records))
        self.assertFalse((self.root / "cambrian7m_mmu.jsonl").exists())

    def test_long_answers_and_malformed_conversations_are_filtered(self):
        self.rows.extend([
            {"image": "scienceqa/images/a.png", "conversations": [
                {"from": "human", "value": "Explain?"},
                {"from": "gpt", "value": "one two three four five six seven eight nine"}]},
            {"image": "scienceqa/images/a.png", "conversations": [{"from": "gpt", "value": None}]},
            {"image": "scienceqa/images/a.png", "conversations": [
                {"from": "human", "value": "word " * 128}, {"from": "gpt", "value": "yes"}]},
        ])
        self.save()
        records, summaries = load_image_captions(self.cfg, self.tokenizer)
        self.assertEqual(len(records), 3)
        self.assertEqual(summaries[0]["filtered_pairs"], 2)
        self.assertEqual(summaries[0]["invalid_rows"], 1)

    def test_unsafe_image_path_rejected(self):
        self.rows[0]["image"] = "scienceqa/../../escape.png"
        self.save()
        with self.assertRaisesRegex(ValueError, "unsafe"):
            load_image_captions(self.cfg, self.tokenizer)

    def test_qa_metadata_reaches_processor_and_batch(self):
        loader = make_loader(self.cfg, 0, 1, self.tokenizer)
        for record in loader.dataset.records:
            sample = check_sample(record, loader.dataset.processor)
            self.assertGreater(sample["answer_tok_start"], 0)
            self.assertEqual(sample["qa_window"], 12)
        batch = next(iter(loader))
        self.assertTrue((batch["answer_tok_start"] >= 1).all())
        self.assertTrue((batch["qa_window"] == 12).all())

    def test_caption_and_qa_can_share_direct_stream(self):
        captions = self.root / "captions.json"
        captions.write_text(json.dumps([{"image": "scienceqa/images/a.png", "caption": "a diagram"}]))
        self.specs["caption"] = {"adapter": "image_caption", "root": str(self.root),
                                 "annotation": captions.name, "image_root": "extracted"}
        self.save()
        cfg = replace(self.cfg, train_datasets=["caption", "scienceqa"], train_dataset_samples=[0, 0], micro_batch_size=3)
        batch = next(iter(make_loader(cfg, 0, 1, self.tokenizer)))
        self.assertEqual(int((batch["answer_tok_start"] >= 1).sum()), 2)
        self.assertEqual(int((batch["answer_tok_start"] == -1).sum()), 1)
        self.assertEqual(int((batch["qa_window"] == 12).sum()), 2)

    def test_qa_direct_and_webdataset_tensors_match(self):
        cfg = replace(self.cfg, train_datasets=["chartqa"], train_dataset_samples=[1])
        records, _ = load_image_captions(cfg, self.tokenizer)
        record = records[0]
        archive_path = self.root / "fixture.tar"
        with tarfile.open(archive_path, "w") as archive:
            for suffix, payload in [("png", record.image.read_bytes()), ("txt", record.caption.encode()),
                                    ("json", json.dumps(record.metadata).encode())]:
                member = tarfile.TarInfo("sample." + suffix)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
        manifest = self.root / "manifest.txt"
        manifest.write_text(str(archive_path) + "\n")
        packed_cfg = replace(cfg, train_datasets=[], train_dataset_samples=[], train_manifests=[str(manifest)],
                             train_manifest_counts=[1])
        direct = next(iter(make_loader(cfg, 0, 1, self.tokenizer)))
        packed = next(iter(make_loader(packed_cfg, 0, 1, self.tokenizer)))
        self.assertEqual(set(direct), set(packed))
        for key in direct:
            torch.testing.assert_close(direct[key], packed[key])

    def test_read_only_iteration_and_worker_partition(self):
        def snapshot():
            return {str(path): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                    for path in self.root.rglob("*") if path.is_file()}

        before = snapshot()
        cfg = replace(self.cfg, num_workers=1)
        streams = [ImageCaptionStream(cfg, rank, 2, self.tokenizer) for rank in range(2)]
        partitions = [set(stream.indices_for_slot(0, 1)) for stream in streams]
        self.assertFalse(partitions[0] & partitions[1])
        self.assertEqual(partitions[0] | partitions[1], set(range(3)))
        loader = make_loader(replace(cfg, num_workers=2), 0, 1, self.tokenizer)
        iterator = iter(loader)
        try:
            for _ in range(4):
                self.assertTrue((next(iterator)["answer_tok_start"] >= 1).all())
        finally:
            iterator._shutdown_workers()
        self.assertEqual(before, snapshot())

    def test_invalid_budget_and_answer_window(self):
        with self.assertRaisesRegex(ValueError, "requested"):
            load_image_captions(replace(self.cfg, train_dataset_samples=[10, 1]), self.tokenizer)
        with self.assertRaisesRegex(ValueError, "window"):
            load_image_captions(replace(self.cfg, qa_answer_window=8), self.tokenizer)

    def test_coco_requires_explicit_split_policy(self):
        with self.assertRaisesRegex(ValueError, "exclusion policy"):
            cambrian_vqa.checked_source(dict(self.specs["scienceqa"], source="coco"))

    def test_invalid_registry_hash_is_rejected(self):
        for digest in [None, 123, "not-a-hash"]:
            with self.subTest(digest=digest), self.assertRaisesRegex(ValueError, "pin revision"):
                cambrian_vqa.checked_source(dict(self.specs["scienceqa"], extraction_sha256=digest))


if __name__ == "__main__":
    unittest.main()
