"""Small synthetic checks for the mixed image-text stream. Last modified: 2026-11-23."""

from collections import Counter
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import random
import sqlite3
from unittest import mock

import torch

from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.common.shard_catalog import collection_members, verify_member
from juice.dataloader.mixed import VQAStream, make_mixed_loader, prepare_mixed_window
from juice.dataloader.vqa.streaming import StreamingImageText, slot_members
from juice.dataloader.trajectory.loader import collate_tasks, encode_prepared_trajectory_batch, prepare_trajectory_batch
from juice.training.engine import build_model, train
from juice.training.objectives.vla import vla_flow_loss
from tests.helpers import trajectories as trajectory_fixtures
from tests.helpers.lmdb_vqa import LMDBVQAFixture
from tests.helpers.mixed_training import MixedDataTestCase, cpu_training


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

    def test_vqa_only_posttraining_preserves_checkpoint_and_image_holdout(self):
        from juice.training.objectives.vla import TASKS

        cfg = replace(
            self.cfg, language_protocol="pre", text_canvas=32, qa_answer_window=12,
            trajectory_config=None, image_text_only_training=True, mixed_domain_cycle=["vqa"],
            train_datasets=["qa"], train_dataset_samples=[0], vla_tasks={"vqa_answer": 1.},
            validation_every=1, validation_vqa_samples=3, num_steps=2, num_workers=0,
            compile_model=False, log_every=1, save_checkpoints=True, ckpt_every=1, save_keep=3,
            output_dir=str(self.root / "runs"), use_objective_embedding=True, num_objectives=17)
        source = build_model(cfg)
        contract = {"abc": {"mode": "hwm_affine", "fields": ["joint"], "scale": [1.], "shift": [0.]}}
        checkpoint = {
            "model": source.state_dict(), "ema": {}, "architecture": source.cfg.to_dict(),
            "config": cfg.to_dict(), "objective_names": list(TASKS), "trajectory_normalization": contract,
        }
        source_path = self.root / "pretrained.pt"
        torch.save(checkpoint, source_path)
        cfg = replace(cfg, posttrain_from=str(source_path), use_objective_embedding=False, num_objectives=None)
        loader = make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer)
        self.addCleanup(loader.validation.close)
        self.assertEqual(set(loader.loaders), {"vqa"})
        self.assertEqual(loader.validation.manifest["vqa_isolation"],
                         "physical_image_within_configured_lmdb_directories")
        self.assertEqual(loader.validation.manifest["trajectory_episodes"], 0)
        self.assertEqual(set(loader.validation.datasets), {"vqa"})
        with cpu_training(self.image_encoder, self.text_encoder):
            train(cfg)
        directory = Path(cfg.output_dir) / cfg.run_name
        validations = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
        self.assertEqual([entry["step"] for entry in validations], [1, 2])
        self.assertTrue(all(set(entry["domains"]) == {"vqa"} for entry in validations))
        saved_path = directory / "checkpoints/checkpoint_000002.pt"
        saved = torch.load(saved_path, weights_only=True)
        self.assertEqual(saved["trajectory_normalization"], contract)
        self.assertTrue(saved["architecture"]["use_objective_embedding"])
        self.assertEqual(saved["architecture"]["num_objectives"], 17)
        with cpu_training(self.image_encoder, self.text_encoder):
            train(replace(cfg, num_steps=3), resume=str(saved_path))
        resumed = torch.load(directory / "checkpoints/checkpoint_000003.pt", weights_only=True)
        self.assertEqual(resumed["trajectory_normalization"], contract)

    def test_training_readers_keep_all_environments(self):
        cfg = replace(self.cfg, train_datasets=["qa"], train_dataset_samples=[0])
        streams = (
            (self.stream(cfg), "juice.dataloader.vqa.streaming.ImageReader"),
            (VQAStream(cfg, 0, 1, self.text_encoder.tokenizer), "juice.dataloader.mixed.ImageReader"),
        )
        for stream, reader_path in streams:
            with self.subTest(stream=type(stream).__name__), mock.patch(reader_path, wraps=ImageReader) as reader:
                iterator = iter(stream)
                try:
                    self.assertEqual(next(iterator)["source"], "qa")
                    reader.assert_called_once_with(max_open=None)
                finally:
                    iterator.close()

    def test_new_training_sources_must_be_lmdb(self):
        source = dict(self.vqa_fixture.spec, adapter="allava_caption")
        path = self.root / "raw_recipe.json"
        path.write_text(json.dumps({"version": 1, "datasets": {"qa": source}}))
        cfg = replace(self.cfg, dataset_info_path=str(path), train_datasets=["qa"],
                      train_dataset_samples=[0], vqa_source_weights=[1.0])
        with self.assertRaisesRegex(ValueError, "converted to LMDB"):
            self.stream(cfg)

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

    def test_slot_assignment_checks_retained_images_without_truncating_native_indices(self):
        from juice.dataloader.vqa.deduplication import MemberSelection

        member = (Path("/shard"), None, 10, 20, None)
        selection = MemberSelection("/shard", set(), {}, set(range(8)))
        partitions = []
        for slot in range(2):
            assignments = slot_members([member], slot, 2, 42, image_counts=[2])
            partitions.append([index for native, part, parts in assignments
                               for index in selection.image_indices(native[2], part, parts)])
        self.assertEqual(partitions, [[8], [9]])
        with self.assertRaisesRegex(ValueError, "fewer image episodes"):
            slot_members([member], 0, 3, 42, image_counts=[2])

    def test_small_sources_reserve_training_capacity_and_partition_after_holdout(self):
        from juice.dataloader.vqa.deduplication import MemberSelection
        from juice.dataloader.vqa.streaming import holdout_counts

        self.assertEqual(holdout_counts([2, 100, 0], 9), [2, 7, 0])
        with self.assertRaisesRegex(ValueError, "eligible capacity"):
            holdout_counts([2, 1], 4)
        selection = MemberSelection("/shard", set(), {}, {0, 1})
        partitions = [list(selection.image_indices(8, part, 2, excluded_indices={2, 3}))
                      for part in range(2)]
        self.assertEqual(partitions, [[4, 6], [5, 7]])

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

    def test_fixed_validation_excludes_entire_images_for_all_ranks_and_resume(self):
        cfg = replace(self.cfg, validation_every=10, validation_vqa_samples=6)
        first = self.stream(cfg, rank=0, world=2)
        resumed = self.stream(cfg, rank=1, world=2, resume_key=100)
        self.assertEqual(first.validation.selected, resumed.validation.selected)
        self.assertEqual(first.held_images, resumed.held_images)
        self.assertEqual(len(first.validation), 6)
        self.assertEqual({record.dataset for record in first.validation.records}, {"qa", "caption"})
        self.assertTrue(any(task.startswith("caption_") for _, _, task in first.validation.selected))
        for rank, stream in enumerate((first, resumed)):
            for name in stream.sources:
                with ImageReader() as reader:
                    records = stream.records(name, stream.sources[name], rank, 2, reader, random.Random(123))
                    sampled = list(itertools.islice(records, 30))
                self.assertFalse(any((str(record.image.directory.parent), record.metadata["index"])
                                     in stream.held_images for record in sampled))

    def test_frozen_index_excludes_duplicate_pairs_and_cross_source_validation_images(self):
        import io
        from PIL import Image
        from scripts.data.vqa.deduplicate import build_index, cached_native_records, native_records
        from juice.dataloader.vqa.deduplication import DedupIndex

        duplicate_root = self.root / "duplicate"
        duplicate_root.mkdir()
        duplicate = LMDBVQAFixture(duplicate_root)
        for fixture in (self.vqa_fixture, self.caption, duplicate):
            for index in range(12):
                uuid = f"fixture:train:{index}"
                buffer = io.BytesIO()
                Image.new("RGB", (8, 8), (index * 10, 30, 40)).save(buffer, "PNG")
                fixture.put("image", f"{uuid}/image/0", buffer.getvalue())
                if fixture is self.caption:
                    fixture.put("labels", f"{uuid}/question_answer", [
                        (0, [(f"Color {index}?", "red"), (f"Location {index}?", "left")])])
            fixture.write_marker()
        catalog = {"qa": self.vqa_fixture.spec, "copy": self.caption.spec, "duplicate": duplicate.spec}
        path = self.root / "dedup_catalog.json"
        path.write_text(json.dumps({"version": 1, "datasets": catalog}))
        index_path = self.root / "dedup.sqlite"
        report = build_index(index_path, cached_native_records(catalog, self.root / "dataset-cache"), catalog)
        self.assertEqual(report["duplicate_pairs"], 36)
        parallel_path = self.root / "dedup-parallel.sqlite"
        parallel_report = build_index(
            parallel_path, native_records(catalog, workers=2, chunk_size=4), catalog)
        for key in ("images_seen", "pairs_seen", "duplicate_pairs", "unique_pairs"):
            self.assertEqual(report[key], parallel_report[key])
        with sqlite3.connect(index_path) as serial, sqlite3.connect(parallel_path) as parallel:
            for table in ("excluded", "discarded_images", "members", "shared_images"):
                self.assertEqual(
                    serial.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall(),
                    parallel.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall())
        cfg = replace(self.cfg, dataset_info_path=str(path), train_datasets=list(catalog),
                      train_dataset_samples=[0, 0, 0], vqa_source_weights=[1., 2., 3.],
                      image_text_dedup_index=str(index_path), validation_every=10,
                      validation_vqa_samples=1)
        stream = self.stream(cfg)
        self.assertEqual(list(stream.sources), ["qa", "copy"])
        self.assertEqual(stream.weights, [1., 2.])
        self.assertEqual(len(stream.held_content), 1)
        with DedupIndex(index_path) as dedup:
            for name in stream.sources:
                with ImageReader() as reader:
                    records = stream.records(name, stream.sources[name], 0, 1, reader, random.Random(42))
                    sampled = list(itertools.islice(records, 33))
                selection = dedup.member(name, str(stream.sources[name][0][0]))
                self.assertTrue(all(selection.image_key(record.metadata["index"]) not in stream.held_content
                                    for record in sampled))
                if name == "copy":
                    self.assertTrue(all(record.metadata["question_index"] == 1 for record in sampled))

    def test_parallel_index_matches_vqa_and_caption_serial_index(self):
        from scripts.data.vqa.deduplicate import build_index, native_records

        catalog = {
            "qa": self.vqa_fixture.spec,
            "caption": {**self.caption.spec, "adapter": "lmdb_caption"},
        }
        serial_path = self.root / "serial.sqlite"
        parallel_path = self.root / "parallel.sqlite"
        serial_report = build_index(serial_path, native_records(catalog), catalog)
        parallel_report = build_index(
            parallel_path, native_records(catalog, workers=2, chunk_size=4), catalog)
        for key in ("images_seen", "pairs_seen", "duplicate_pairs", "unique_pairs"):
            self.assertEqual(serial_report[key], parallel_report[key])
        with sqlite3.connect(serial_path) as serial, sqlite3.connect(parallel_path) as parallel:
            for table in ("excluded", "discarded_images", "members", "shared_images"):
                self.assertEqual(
                    serial.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall(),
                    parallel.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall())

    def test_streaming_validation_and_checkpoint_training(self):
        paths = list(self.source["paths"])
        for number in range(1, 4):
            path = self.root / f"trajectory/train/task/chunk_{number:03}"
            trajectory_fixtures.write_pack(path, identity=f"episode-{number + 1}")
            paths.append(str(path))
        source = {**self.source, "paths": paths, "episode_ids": [f"episode-{number}" for number in range(1, 5)],
                  "max_episodes": 4}
        trajectory_fixtures.write_config(self.path, source)
        cfg = replace(self.cfg, validation_every=1, validation_vqa_samples=6,
                      validation_trajectory_episodes=1, num_steps=2, num_workers=0,
                      compile_model=False, log_every=1, save_checkpoints=True,
                      ckpt_every=1, save_keep=2, output_dir=str(self.root))
        with cpu_training(self.image_encoder, self.text_encoder):
            train(cfg)
        directory = self.root / cfg.run_name
        records = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
        manifest = json.loads((directory / "validation_split.json").read_text())
        self.assertEqual([record["step"] for record in records], [1, 2])
        self.assertEqual(manifest["vqa_samples"], 6)
        self.assertTrue(all(record["split_sha256"] == manifest["split_sha256"] for record in records))
        self.assertEqual(manifest["vqa_isolation"], "physical_image_within_configured_lmdb_directories")
        for step in (1, 2):
            checkpoint = torch.load(directory / "checkpoints" / f"checkpoint_{step:06}.pt",
                                    map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["step"], step)
            self.assertEqual(checkpoint["validation_split_sha256"], manifest["split_sha256"])
        checkpoint_path = directory / "checkpoints/checkpoint_000002.pt"
        with cpu_training(self.image_encoder, self.text_encoder):
            with self.assertRaisesRegex(ValueError, "validation split differs"):
                train(replace(cfg, num_steps=3, validation_seed=123), resume=str(checkpoint_path))
            train(replace(cfg, num_steps=3), resume=str(checkpoint_path))
        resumed = torch.load(directory / "checkpoints/checkpoint_000003.pt", map_location="cpu", weights_only=True)
        self.assertEqual(resumed["step"], 3)
        self.assertEqual(resumed["validation_split_sha256"], manifest["split_sha256"])

    def test_collection_and_marker_hashes_are_not_verified(self):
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
        self.assertEqual(verify_member(members[0]), self.caption.directory)
        path.write_text(path.read_text() + " ")
        self.assertEqual(verify_member(collection_members(parent)[0]), self.caption.directory)

    def test_bucket_members_reject_symlink_escape_on_first_use(self):
        directory = Path("/horizon-bucket/robot_lab/images/train")
        marker = {"images": 12, "questions": 24}
        member = (directory, {}, 12, 24, None)
        with mock.patch.object(Path, "resolve", autospec=True, side_effect=lambda path: path), \
                mock.patch("juice.dataloader.common.shard_catalog.checked_sources",
                           return_value=(directory, marker, [None])):
            self.assertEqual(verify_member(member), directory)
        for escaped in (directory, directory / "image/data.mdb"):
            def resolve(path):
                return Path("/jfs-public/escaped") if path == escaped else path

            with mock.patch.object(Path, "resolve", autospec=True, side_effect=resolve), \
                    mock.patch("juice.dataloader.common.shard_catalog.checked_sources",
                               return_value=(resolve(directory), marker, [None])):
                with self.assertRaisesRegex(ValueError, "escapes its input bucket"):
                    verify_member(member)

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
