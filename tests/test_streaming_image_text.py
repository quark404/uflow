"""Small synthetic checks for the experimental mixed image-text stream."""

from collections import Counter
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import random
from unittest import mock

import torch

from juice.data.lmdb_reader import ImageReader
from juice.data.shard_catalog import collection_members, verify_member
from juice.train.mixed_data import make_mixed_loader, prepare_mixed_window
from juice.train.streaming_image_text import StreamingImageText, slot_members
from juice.train.trajectory_data import collate_tasks, encode_prepared_trajectory_batch, prepare_trajectory_batch
from juice.train.trainer import build_model
from juice.train.vla import vla_flow_loss
from tests.helpers.lmdb_vqa import LMDBVQAFixture
from tests.helpers.mixed_training import MixedDataTestCase


class StreamingImageTextTest(MixedDataTestCase):
    def setUp(self):
        super().setUp()
        caption_root = self.root / "caption"
        caption_root.mkdir()
        caption = LMDBVQAFixture(caption_root)
        caption.write_marker(sample_kind="caption")
        caption_spec = dict(caption.spec, adapter="lmdb_caption", caption_overflow="truncate")
        catalog = self.root / "stream_catalog.json"
        catalog.write_text(json.dumps({"version": 1, "datasets": {
            "qa": self.vqa_fixture.spec, "caption": caption_spec,
        }}))
        tasks = dict(self.cfg.vla_tasks)
        tasks.update(caption_joint=1., caption_t2i=1., caption_i2t=1.)
        self.cfg = replace(self.cfg, dataset_info_path=str(catalog),
                           train_datasets=["qa", "caption"], train_dataset_samples=[0, 0],
                           mixed_streaming_image_text=True, shuffle_buffer=2, vla_tasks=tasks)
        self.caption = caption

    def stream(self, cfg=None, rank=0, world=1, resume_key=0):
        return StreamingImageText(cfg or self.cfg, rank, world, self.text_encoder.tokenizer, resume_key)

    def test_slot_assignment_covers_shards_and_split_images_once(self):
        for shard_count, slots in ((1, 4), (3, 5), (7, 4)):
            members = [(Path(f"/shard/{index}"), None, 12, 12, None)
                       for index in range(shard_count)]
            partitions = []
            for slot in range(slots):
                assignments = slot_members(members, slot, slots, 42)
                partitions.append({(member[0], index) for member, part, parts in assignments
                                   for index in range(part, member[2], parts)})
            self.assertEqual(len(set.union(*partitions)), shard_count * 12)
            self.assertEqual(sum(map(len, partitions)), shard_count * 12)

    def test_full_fixture_coverage_nonoverlap_and_deterministic_resume(self):
        cfg = replace(self.cfg, train_datasets=["qa"], train_dataset_samples=[0])
        seen = []
        for rank in range(2):
            stream = self.stream(cfg, rank, 2)
            with ImageReader() as reader:
                records = stream.records("qa", stream.sources["qa"], rank, 2, reader, random.Random(123))
                seen.append([record.source_id for record in itertools.islice(records, 12)])
        self.assertEqual(len(set(seen[0]) | set(seen[1])), 24)
        self.assertFalse(set(seen[0]) & set(seen[1]))
        sequences = []
        for resume_key in (0, 0, 1):
            iterator = iter(self.stream(cfg, resume_key=resume_key))
            try:
                sequences.append([next(iterator)["sample_id"] for _ in range(12)])
            finally:
                iterator.close()
        self.assertEqual(sequences[0], sequences[1])
        self.assertNotEqual(sequences[0], sequences[2])

    def test_multiworker_source_weights(self):
        cfg = replace(self.cfg, num_workers=2, vqa_source_weights=[3., 1.])
        loader = torch.utils.data.DataLoader(self.stream(cfg), batch_size=2, num_workers=2,
                                             collate_fn=collate_tasks)
        iterator = iter(loader)
        try:
            counts = Counter(item["source"] for _ in range(200) for item in next(iterator))
        finally:
            iterator._shutdown_workers()
        self.assertEqual(sum(counts.values()), 400)
        self.assertGreater(counts["qa"], 260)
        self.assertLess(counts["qa"], 340)

    def test_collection_hash_and_lazy_member_validation(self):
        spec = dict(self.caption.spec, adapter="lmdb_caption")
        marker = self.caption.directory / "COMPLETED.json"
        collection = {"format": "canonical_image_text_lmdb_v1", "families": {"fixture": {
            "members": [{"kind": "caption", "spec": spec, "images": 12, "pairs": 24,
                         "marker_sha256": hashlib.sha256(marker.read_bytes()).hexdigest()}],
        }}}
        path = self.root / "collection.json"
        path.write_text(json.dumps(collection))
        parent = dict(spec, root=str(self.root), collection=path.name,
                      collection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      training_approved=True)
        members = collection_members(parent)
        self.assertEqual(verify_member(members[0]), self.caption.directory)
        marker.write_text(marker.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "completion marker differs"):
            verify_member(members[0])
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            collection_members(parent)

    def test_collection_family_can_contain_a_different_physical_source(self):
        spec = dict(self.caption.spec, adapter="lmdb_caption")
        marker = self.caption.directory / "COMPLETED.json"
        collection = {"format": "canonical_image_text_lmdb_v1", "families": {"combined": {
            "members": [{"kind": "caption", "spec": spec, "images": 12, "pairs": 24,
                         "marker_sha256": hashlib.sha256(marker.read_bytes()).hexdigest()}],
        }}}
        path = self.root / "combined.json"
        path.write_text(json.dumps(collection))
        parent = dict(spec, root=str(self.root), source="combined", collection=path.name,
                      collection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      training_approved=True)
        members = collection_members(parent)
        self.assertEqual(members[0][1]["source"], "fixture")
        self.assertEqual(verify_member(members[0]), self.caption.directory)

    def test_caption_objectives_masks_loss_and_backward(self):
        for index, name in enumerate(("caption_joint", "caption_t2i", "caption_i2t")):
            mixture = [float(position == index) for position in range(3)]
            cfg = replace(self.cfg, train_datasets=["caption"], train_dataset_samples=[0],
                          task_mixture=mixture)
            iterator = iter(self.stream(cfg))
            try:
                item = next(iterator)
            finally:
                iterator.close()
            self.assertEqual(item["task"], name)
            prepared = prepare_trajectory_batch([item], cfg, self.text_encoder.tokenizer)
            encoded = encode_prepared_trajectory_batch(prepared, "cpu", self.image_encoder, self.text_encoder)
            self.assertEqual(bool(encoded["current_vision_mask"].any()), name == "caption_i2t")
            model = build_model(cfg)
            with mock.patch.object(model, "forward", wraps=model.forward) as forward:
                loss, metrics = vla_flow_loss(model, encoded, cfg)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                    for parameter in model.parameters()))
                kwargs = forward.call_args.kwargs
                self.assertEqual(bool(kwargs["image_condition_mask"].any()), name == "caption_i2t")
                self.assertFalse(bool(kwargs["language_condition_mask"].any()))
                self.assertEqual(bool(metrics["active_V"]), name != "caption_i2t")
                self.assertEqual(bool(metrics["active_L"]), name != "caption_t2i")
                self.assertFalse(bool(metrics["active_A"]))
                if name == "caption_t2i":
                    self.assertTrue(bool(kwargs["txt_key_mask"].any()))

    def test_multiworker_mixed_batches_train_with_vqa_caption_and_trajectory(self):
        cfg = replace(self.cfg, num_workers=2, prefetch=2, mixed_worker_tokenize=True)
        iterator = iter(make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer))
        observed, image_batch, trajectory_batch = set(), None, None
        try:
            for _ in range(12):
                image, trajectory = next(iterator), next(iterator)
                self.assertEqual((image["domain"], trajectory["domain"]), ("vqa", "trajectory"))
                self.assertIn("tokens", image)
                self.assertIn("tokens", trajectory)
                observed.update(item["source"] for item in image["items"])
                if any(item["source"] == "caption" for item in image["items"]):
                    image_batch, trajectory_batch = image, trajectory
            self.assertEqual(observed, {"qa", "caption"})
            window = prepare_mixed_window([image_batch, trajectory_batch], cfg, self.text_encoder.tokenizer, "cpu")
            model = build_model(cfg)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            for prepared, normalization in window:
                encoded = encode_prepared_trajectory_batch(prepared, "cpu", self.image_encoder, self.text_encoder)
                loss, _ = vla_flow_loss(model, encoded, cfg, loss_normalization=normalization)
                self.assertTrue(torch.isfinite(loss))
                (loss / cfg.grad_accum_steps).backward()
            self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                for parameter in model.parameters()))
            optimizer.step()
            self.assertTrue(optimizer.state)
        finally:
            iterator.close()
