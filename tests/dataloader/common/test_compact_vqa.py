"""Small-data equivalence checks for the optional compact VQA index."""

from dataclasses import replace
import itertools
import json
import os
import pickle
import socket
from unittest import mock

import torch
import torch.multiprocessing as multiprocessing
from torch.utils.data import DataLoader

from juice.dataloader.vqa.catalog import load_image_captions
from juice.dataloader.common.lmdb_reader import LMDBImage
from juice.dataloader.common.preparation import DataPreparation, collective_preparation
from juice.training.config import TrainConfig
from juice.dataloader.mixed import CompactVQARecords, VQAStream, make_mixed_loader
from juice.training.engine import train
from juice.dataloader.trajectory.loader import collate_tasks
from tests.helpers import trajectories as trajectory_fixtures
from tests.helpers.mixed_training import MixedDataTestCase, cpu_training


def distributed_compact_worker(rank, port, cfg):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE="3")
    from tests.helpers.mixed_training import Tokenizer

    with collective_preparation(rank, 3) as preparation:
        stream = VQAStream(cfg, min(rank, 1), 2, Tokenizer(), preparation=preparation)
        assert isinstance(stream.records, list) == (rank == 2)
        with mock.patch("juice.dataloader.mixed.CompactVQARecords",
                        side_effect=ValueError("injected conversion failure") if rank == 1
                        else lambda records: records):
            try:
                VQAStream(cfg, min(rank, 1), 2, Tokenizer(), preparation=preparation)
            except RuntimeError as error:
                assert "rank 1: ValueError: injected conversion failure" in str(error)
            else:
                raise AssertionError("all ranks must observe conversion failure")


class CompactVQATest(MixedDataTestCase):
    def samples(self, cfg, rank=0, world=1, resume_key=0, context=None):
        stream = VQAStream(cfg, rank, world, self.text_encoder.tokenizer, resume_key)
        loader = DataLoader(stream, batch_size=2, num_workers=cfg.num_workers, collate_fn=collate_tasks,
                            multiprocessing_context=context)
        iterator = iter(loader)
        try:
            samples = list(itertools.chain.from_iterable(next(iterator) for unused in range(4)))
        finally:
            if hasattr(iterator, "_shutdown_workers"):
                iterator._shutdown_workers()
            elif hasattr(iterator, "close"):
                iterator.close()
        return stream, samples

    def assert_samples_equal(self, original, compact):
        self.assertEqual(len(original), len(compact))
        for expected, actual in zip(original, compact):
            self.assertEqual(expected["task"], actual["task"])
            self.assertEqual(expected["source"], actual["source"])
            self.assertEqual(expected["sample_id"], actual["sample_id"])
            self.assertEqual(expected["condition"]["instruction"], actual["condition"]["instruction"])
            self.assertEqual(expected["target"], actual["target"])
            self.assertEqual(expected["action_fields"], actual["action_fields"])
            self.assertTrue(torch.equal(expected["condition"]["vision"], actual["condition"]["vision"]))

    def test_stream_equivalence_with_workers_ranks_and_resume(self):
        for workers, context in ((0, None), (2, None), (2, "spawn")):
            for rank, resume_key in ((0, 0), (1, 7)):
                with self.subTest(workers=workers, context=context, rank=rank, resume=resume_key):
                    cfg = replace(self.cfg, train_dataset_samples=[12], num_workers=workers)
                    original, before = self.samples(cfg, rank, 2, resume_key, context)
                    compact, after = self.samples(replace(cfg, vqa_compact_index=True), rank, 2,
                                                  resume_key, context)
                    self.assertEqual(original.groups, compact.groups)
                    self.assert_samples_equal(before, after)
                    restored = pickle.loads(pickle.dumps(compact.records))
                    self.assertEqual(len(restored), len(original.records))
                    for index, record in enumerate(original.records):
                        actual = restored[index]
                        self.assertEqual((record.dataset, record.source_id, record.image),
                                         (actual.dataset, actual.source_id, actual.image))
                        self.assertEqual(record.metadata["model_question"], actual.metadata["model_question"])
                        self.assertEqual(record.metadata["answer"], actual.metadata["answer"])

    def test_multiple_source_weights_keep_the_same_samples(self):
        records, summaries = load_image_captions(self.cfg, self.text_encoder.tokenizer)
        selected = [replace(record, dataset="small") for record in records[:4]]
        selected += [replace(record, dataset="large") for record in records]
        cfg = replace(self.cfg, train_datasets=["small", "large"], train_dataset_samples=[4, 8],
                      vqa_source_weights=[3., 1.])
        with mock.patch("juice.dataloader.mixed.validate_vqa_sources"), \
                mock.patch("juice.dataloader.mixed.load_image_captions", return_value=(selected, summaries)):
            original, before = self.samples(cfg)
            compact, after = self.samples(replace(cfg, vqa_compact_index=True))
        self.assertEqual(original.groups, compact.groups)
        self.assert_samples_equal(before, after)

    def test_exact_unicode_and_unsupported_image_failure(self):
        records, unused = load_image_captions(self.cfg, self.text_encoder.tokenizer)
        original = replace(records[0], dataset="来源", source_id="标识\ud800",
                           image=LMDBImage(records[0].image.directory, ("图像🔑",)),
                           metadata={"model_question": "问题\ud800", "answer": "答案"})
        compact = CompactVQARecords([original])
        actual = compact[-1]
        self.assertEqual((actual.dataset, actual.source_id, actual.image),
                         (original.dataset, original.source_id, original.image))
        self.assertEqual(actual.metadata, original.metadata)
        with self.assertRaises(IndexError):
            compact[1]
        with self.assertRaisesRegex(ValueError, "one LMDB image key"):
            CompactVQARecords([replace(original, image=LMDBImage(original.image.directory, ("a", "b")))])

    def test_holdout_fingerprint_and_duplicate_identity_exclusion(self):
        for number in range(1, 3):
            path = self.root / f"trajectory/train/task/chunk_{number:03}"
            trajectory_fixtures.write_pack(path, identity=f"episode-{number + 1}")
        source = {**self.source, "paths": [*self.source["paths"], *[
            str(self.root / f"trajectory/train/task/chunk_{number:03}") for number in range(1, 3)]],
            "episode_ids": ["episode-1", "episode-2", "episode-3"], "max_episodes": 3}
        trajectory_fixtures.write_config(self.path, source)
        cfg = replace(self.cfg, train_dataset_samples=[12], validation_every=10,
                      validation_vqa_samples=3, validation_trajectory_episodes=1)
        original = make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer)
        compact = make_mixed_loader(replace(cfg, vqa_compact_index=True), 0, 1, self.text_encoder.tokenizer)
        try:
            self.assertEqual(original.validation.fingerprint, compact.validation.fingerprint)
            self.assertEqual(original.validation.manifest, compact.validation.manifest)
            self.assertEqual([record.source_id for record in original.loaders["vqa"].dataset.records],
                             [record.source_id for record in compact.loaders["vqa"].dataset.records])
        finally:
            original.validation.close()
            compact.validation.close()

        records, summaries = load_image_captions(cfg, self.text_encoder.tokenizer)
        records.append(records[0])
        cfg = replace(cfg, validation_vqa_samples=1)
        for seed in range(100):
            from juice.training.validation import split_vqa_holdout
            candidate = replace(cfg, validation_seed=seed)
            training, held = split_vqa_holdout(records, candidate)
            if held.records[0].source_id == records[0].source_id:
                break
        else:
            self.fail("duplicate identity was not selected")
        with mock.patch("juice.dataloader.mixed.load_image_captions", return_value=(records, summaries)):
            stream = VQAStream(replace(candidate, vqa_compact_index=True), 0, 1, self.text_encoder.tokenizer)
        self.assertEqual([record.source_id for record in training], [record.source_id for record in stream.records])
        self.assertNotIn(held.records[0].source_id, [record.source_id for record in stream.records])

    def test_opt_in_and_preparation_helper_ranks(self):
        self.assertFalse(TrainConfig(run_name="legacy").vqa_compact_index)
        with self.assertRaisesRegex(ValueError, "vqa_compact_index"):
            replace(self.cfg, vqa_compact_index="yes")
        with self.assertRaisesRegex(ValueError, "vqa_compact_index"):
            replace(self.cfg, vqa_compact_index=True, mixed_training=False)
        cfg = replace(self.cfg, vqa_compact_index=True, train_dataset_samples=[12])
        preparation = DataPreparation(rank=0, world=1)
        stream = VQAStream(cfg, 0, 1, self.text_encoder.tokenizer, preparation=preparation)
        self.assertNotIsInstance(stream.records, list)
        self.assertGreater(len(stream.records), 0)

    def test_distributed_helpers_and_conversion_error_propagation(self):
        cfg = replace(self.cfg, vqa_compact_index=True, train_dataset_samples=[12])
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        multiprocessing.spawn(distributed_compact_worker, args=(port, cfg), nprocs=3, join=True)

    def test_two_step_cpu_training_validation_and_resume_equivalence(self):
        extra = self.root / "trajectory/train/task/chunk_001"
        trajectory_fixtures.write_pack(extra, identity="episode-2")
        source = {**self.source, "paths": [*self.source["paths"], str(extra)],
                  "episode_ids": ["episode-1", "episode-2"], "max_episodes": 2}
        trajectory_fixtures.write_config(self.path, source)
        cfg = replace(self.cfg, train_dataset_samples=[12], validation_every=1,
                      validation_vqa_samples=3, validation_trajectory_episodes=1, num_steps=2,
                      compile_model=False, log_every=1, ckpt_every=1, save_checkpoints=True,
                      output_dir=str(self.root))
        outputs = []
        for enabled in (False, True):
            current = replace(cfg, run_name=f"compact-{enabled}", vqa_compact_index=enabled)
            directory = self.root / current.run_name
            with cpu_training(self.image_encoder, self.text_encoder):
                train(current, max_steps=1)
                train(current, resume=str(directory / "checkpoints/checkpoint_000001.pt"), max_steps=1)
            checkpoint = torch.load(directory / "checkpoints/checkpoint_000002.pt",
                                    map_location="cpu", weights_only=True)
            validation = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
            outputs.append((checkpoint, validation))
        original, compact = outputs
        self.assertEqual(original[0]["step"], compact[0]["step"])
        for section in ("model", "ema", "ema_fast"):
            self.assertEqual(original[0][section].keys(), compact[0][section].keys())
            for name in original[0][section]:
                torch.testing.assert_close(original[0][section][name], compact[0][section][name], rtol=0, atol=0)
        torch.testing.assert_close(original[0]["optimizer"], compact[0]["optimizer"], rtol=0, atol=0)
        for before, after in zip(original[1], compact[1]):
            self.assertEqual(before["split_sha256"], after["split_sha256"])
            self.assertEqual(before["loss"], after["loss"])
            self.assertEqual(before["domains"], after["domains"])
