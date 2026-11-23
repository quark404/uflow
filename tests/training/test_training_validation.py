"""Fixed run-local holdouts, loss aggregation and training-state isolation.

Last modified: 2026-11-23.
"""

import copy
from dataclasses import replace
from datetime import timedelta
import json
import random
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from juice.dataloader.mixed import make_mixed_loader
from juice.training.engine import build_model, train
from juice.training.objectives.pre_vl import prepare_batch
from juice.training.validation import validation_metric_keys, validation_random_state
from tests.helpers import trajectories as trajectory_fixtures
from tests.helpers.mixed_training import MixedDataTestCase, TextEncoder, cpu_training


def distributed_validation_worker(rank, world, cfg, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous, timeout=timedelta(seconds=90))
    validation = None
    try:
        text_encoder = TextEncoder()
        loader = make_mixed_loader(cfg, rank, world, text_encoder.tokenizer)
        validation = loader.validation
        validation.start()
        torch.manual_seed(51)
        result = validation.run(build_model(cfg), trajectory_fixtures.FakeImageEncoder(), text_encoder, "cpu", 10)
        (Path(output) / f"validation-rank-{rank}.json").write_text(json.dumps(result))
    finally:
        if validation is not None:
            validation.close()
        dist.destroy_process_group()


class TrainingValidationTests(MixedDataTestCase):
    def setUp(self):
        super().setUp()
        paths = list(self.source["paths"])
        for number in range(1, 5):
            path = self.root / f"trajectory/train/task/chunk_{number:03}"
            trajectory_fixtures.write_pack(path, identity=f"episode-{number + 1}")
            paths.append(str(path))
        source = {**self.source, "paths": paths, "episode_ids": [f"episode-{number}" for number in range(1, 6)],
                  "max_episodes": 5}
        trajectory_fixtures.write_config(self.path, source)
        self.cfg = replace(self.cfg, train_dataset_samples=[0], validation_every=10,
                           validation_vqa_samples=3, validation_trajectory_episodes=2, seed=98)

    def loader(self, cfg=None, rank=0, world=1, resume_key=0):
        loader = make_mixed_loader(cfg or self.cfg, rank, world, self.text_encoder.tokenizer, resume_key)
        self.addCleanup(loader.validation.close)
        return loader

    def test_exact_fixed_disjoint_holdouts_across_ranks_and_resume(self):
        snapshot = self.vqa_fixture.snapshot()
        loader = self.loader()
        held = loader.validation
        self.assertEqual(len(held.datasets["vqa"]), 3)
        self.assertEqual(len(held.datasets["trajectory"].identities), 2)
        self.assertEqual(len(held.datasets["trajectory"]), 6)
        train_vqa = loader.loaders["vqa"].dataset.records
        identities = {(record.dataset, record.source_id) for record in held.datasets["vqa"].records}
        self.assertEqual(len(train_vqa), 21)
        self.assertFalse(identities & {(record.dataset, record.source_id) for record in train_vqa})
        train_traj = loader.loaders["trajectory"].dataset.dataset
        numbers = {item["episode_number"] for item in held.datasets["trajectory"].identities}
        self.assertFalse(numbers & {block[0] for block in train_traj.blocks})
        self.assertEqual(train_traj.summary()["episodes"], 3)
        self.assertEqual(held.datasets["trajectory"].dataset.summary()["episodes"], 2)
        original_count = 5 * (5 + 6 + 5)
        self.assertEqual(len(train_traj) + sum(held.manifest["excluded_training_tasks"].values()), original_count)
        self.assertEqual(held.fingerprint, self.loader(rank=1, world=2, resume_key=100).validation.fingerprint)
        self.assertNotEqual(held.fingerprint, self.loader(replace(self.cfg, validation_seed=123)).validation.fingerprint)
        self.assertEqual(snapshot, self.vqa_fixture.snapshot())
        json.dumps(held.manifest)

    def test_validation_is_complete_repeatable_and_does_not_mutate_training(self):
        loader = self.loader()
        validation = loader.validation
        validation.start()
        model = build_model(self.cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        weights = copy.deepcopy(model.state_dict())
        gradients = [parameter.grad.clone() for parameter in model.parameters()]
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        torch_state = torch.get_rng_state().clone()
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        seen_modes = []
        handle = model.register_forward_pre_hook(lambda module, args: seen_modes.append(module.training))
        self.addCleanup(handle.remove)
        first = validation.run(model, self.image_encoder, self.text_encoder, "cpu", 10)
        second = validation.run(model, self.image_encoder, self.text_encoder, "cpu", 20)
        self.assertEqual(first["domains"], second["domains"])
        self.assertEqual(first["loss"], second["loss"])
        self.assertEqual(first["domains"]["vqa"]["examples"], 3)
        self.assertEqual(first["domains"]["trajectory"]["examples"], 6)
        self.assertEqual(first["trajectory_episodes"], 2)
        self.assertFalse(any(seen_modes))
        self.assertTrue(model.training)
        torch.testing.assert_close(torch_state, torch.get_rng_state(), rtol=0, atol=0)
        self.assertEqual(python_state, random.getstate())
        np.testing.assert_equal(numpy_state, np.random.get_state())
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
        for parameter, gradient in zip(model.parameters(), gradients):
            torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
        for position, state in optimizer.state_dict()["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(value, optimizer_state["state"][position][name], rtol=0, atol=0)
        self.assertAlmostEqual(first["loss"], sum(result["loss"] for result in first["domains"].values()) / 2)

    def test_prepared_training_tasks_leave_validation_unchanged(self):
        model = build_model(self.cfg)
        results = []
        for cfg in (self.cfg, replace(self.cfg, mixed_prepare_tasks=True)):
            validation = self.loader(cfg).validation
            validation.start()
            results.append(validation.run(model, self.image_encoder, self.text_encoder, "cpu", 10))
        self.assertEqual(results[0]["split_sha256"], results[1]["split_sha256"])
        self.assertEqual(results[0]["loss"], results[1]["loss"])
        self.assertEqual(results[0]["domains"], results[1]["domains"])

    def test_color_jitter_changes_only_training_trajectory_pixels(self):
        cfg = replace(self.cfg, language_protocol="pre", num_workers=0)
        enabled_cfg = replace(cfg, trajectory_color_jitter={"prob": 1.0})
        enabled = self.loader(enabled_cfg)
        disabled = self.loader(replace(cfg, trajectory_color_jitter={"prob": 0.0}))
        baseline = self.loader(cfg)

        def training_items(loader, domain):
            batch = next(iter(loader.loaders[domain]))
            return batch["items"] if isinstance(batch, dict) else batch

        def vqa_pixels(loader, config):
            return prepare_batch(training_items(loader, "vqa"), config, self.text_encoder.tokenizer)["pixel_values"]

        self.assertTrue(torch.equal(vqa_pixels(enabled, enabled_cfg), vqa_pixels(baseline, cfg)))
        model = build_model(cfg)
        validation_records = []
        for loader in (baseline, enabled):
            validation = loader.validation
            validation.start()
            validation_records.append(validation.run(model, self.image_encoder, self.text_encoder, "cpu", 10))
            validation.close()
        for key in ("split_sha256", "loss", "domains"):
            self.assertEqual(validation_records[0][key], validation_records[1][key])

        trajectory = training_items(baseline, "trajectory")
        not_jittered = training_items(disabled, "trajectory")
        jittered = training_items(enabled, "trajectory")
        changed = False
        for expected, unchanged, actual in zip(trajectory, not_jittered, jittered):
            for key in ("task", "episode_id", "anchor_step", "target_step"):
                self.assertEqual((unchanged[key], actual[key]), (expected[key], expected[key]))
            for group, key in (("condition", "vision"), ("target", "future_vision")):
                if key in expected[group]:
                    self.assertTrue(torch.equal(unchanged[group][key], expected[group][key]))
                    changed |= not torch.equal(actual[group][key], expected[group][key])
        self.assertTrue(changed)

    def test_failure_restores_rng_and_model_mode(self):
        validation = self.loader().validation
        validation.start()
        model = build_model(self.cfg).eval()
        state = torch.get_rng_state().clone()
        with mock.patch("juice.training.validation.encode_batch", side_effect=ValueError("broken media")):
            with self.assertRaisesRegex(ValueError, "broken media"):
                validation.run(model, self.image_encoder, self.text_encoder, "cpu", 10)
        self.assertFalse(model.training)
        torch.testing.assert_close(torch.get_rng_state(), state)

    def test_persistent_cpu_workers_repeat_and_close_cleanly(self):
        validation = self.loader(replace(self.cfg, num_workers=2)).validation
        validation.start()
        workers = [worker for loader in validation.loaders.values() for worker in loader._iterator._workers]
        model = build_model(self.cfg)
        first = validation.run(model, self.image_encoder, self.text_encoder, "cpu", 10)
        second = validation.run(model, self.image_encoder, self.text_encoder, "cpu", 20)
        self.assertEqual(first["domains"], second["domains"])
        validation.close()
        self.assertFalse(any(worker.is_alive() for worker in workers))

    def test_insufficient_data_fails_instead_of_silently_shrinking(self):
        with self.assertRaisesRegex(ValueError, "held-out QA"):
            self.loader(replace(self.cfg, validation_vqa_samples=24))
        with self.assertRaisesRegex(ValueError, "eligible episodes"):
            self.loader(replace(self.cfg, validation_trajectory_episodes=5))

    def test_no_drop_no_padding_when_world_exceeds_validation_samples(self):
        loader = self.loader(world=4)
        validation = loader.validation
        validation.start()
        global_indices = []
        for rank in range(4):
            current = self.loader(rank=rank, world=4).validation
            current.start()
            local = list(current.loaders["vqa"].dataset.indices)
            global_indices.extend(local)
        self.assertEqual(sorted(global_indices), [0, 1, 2])
        self.assertEqual(len(global_indices), len(set(global_indices)))

    def test_additive_target_aggregation_not_microbatch_mean(self):
        validation = self.loader().validation
        validation.start()

        def loss(model, encoded, cfg, **kwargs):
            self.assertFalse(kwargs["reduce_metrics"])
            count = encoded["A"].shape[0]
            keys = validation_metric_keys(cfg)
            metrics = {key: torch.tensor(0.) for key in keys if key != "examples"}
            metrics["diag_sum_loss_target_L"] = torch.tensor(float(count * count))
            metrics["diag_count_loss_target_L"] = torch.tensor(float(count))
            return torch.tensor(0.), metrics

        with mock.patch("juice.training.validation.vla_flow_loss", side_effect=loss):
            result = validation.run(build_model(self.cfg), self.image_encoder, self.text_encoder, "cpu", 10)
        self.assertAlmostEqual(result["domains"]["vqa"]["loss_target_L"], 5 / 3)
        self.assertEqual(result["domains"]["trajectory"]["loss_target_L"], 2.)

    def test_configuration_rejects_invalid_validation_options(self):
        for options in ({"validation_every": -1}, {"validation_every": True}, {"validation_every": 1.5},
                        {"validation_vqa_samples": 0}, {"validation_trajectory_episodes": 0},
                        {"validation_seed": True}, {"validation_seed": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(self.cfg, **options)

    def test_explicit_train_only_saves_and_resumes_without_validation(self):
        cfg = replace(self.cfg, output_dir=str(self.root), run_name="train-only",
                      trajectory_only_training=True, mixed_domain_cycle=["trajectory"],
                      train_datasets=[], train_dataset_samples=[], vqa_source_weights=[],
                      vla_tasks={name: weight for name, weight in self.cfg.vla_tasks.items()
                                 if name != "vqa_answer"},
                      validation_every=0, validation_trajectory_episodes=0,
                      num_steps=2, compile_model=False, ckpt_every=1, save_checkpoints=True)
        cfg.validate_training_monitoring()
        for declared in ({}, {"validation_episodes": [{"source": "abc_fixture", "episode_id": "episode-1"}]}):
            with self.subTest(declared=declared):
                trajectory_fixtures.write_config(self.path, {**self.source, **declared})
                with self.assertRaisesRegex(ValueError, r"validation_episodes: \[\]"):
                    make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer)
        trajectory_fixtures.write_config(self.path, {**self.source, "validation_episodes": []})
        directory = self.root / cfg.run_name
        first = directory / "checkpoints/checkpoint_000001.pt"
        with cpu_training(self.image_encoder, self.text_encoder):
            train(cfg, max_steps=1)
            train(cfg, resume=str(first))
        saved = torch.load(directory / "checkpoints/checkpoint_000002.pt", weights_only=True)
        self.assertEqual(saved["step"], 2)
        self.assertTrue(saved["optimizer"]["state"])
        self.assertNotIn("validation_split_sha256", saved)
        self.assertFalse(list(directory.glob("validation*")))
        torch.save({**saved, "validation_split_sha256": "previous-holdout"}, first)
        with cpu_training(self.image_encoder, self.text_encoder):
            with self.assertRaisesRegex(ValueError, "cannot resume a checkpoint with a validation split"):
                train(cfg, resume=str(first))

    def test_distributed_validation_handles_empty_shards_without_forward_collectives(self):
        rendezvous = (self.root / "rendezvous").as_uri()
        multiprocessing.spawn(distributed_validation_worker, args=(4, self.cfg, rendezvous, str(self.root)),
                              nprocs=4, join=True)
        results = [json.loads((self.root / f"validation-rank-{rank}.json").read_text()) for rank in range(4)]
        for result in results:
            self.assertEqual(result["domains"], results[0]["domains"])
            self.assertEqual(result["domains"]["vqa"]["examples"], 3)
            self.assertEqual(result["domains"]["trajectory"]["examples"], 6)

    def test_trainer_writes_validation_at_completed_optimizer_step_cadence(self):
        cfg = replace(self.cfg, output_dir=str(self.root), run_name="cadence",
                      validation_every=2, num_steps=5, compile_model=False, log_every=1, save_checkpoints=False)
        with cpu_training(self.image_encoder, self.text_encoder):
            train(cfg)
        directory = self.root / "cadence"
        records = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
        self.assertEqual([record["step"] for record in records], [2, 4])
        self.assertEqual(len({record["split_sha256"] for record in records}), 1)
        self.assertEqual(len((directory / "log.jsonl").read_text().splitlines()), 5)
        manifest = json.loads((directory / "validation_split.json").read_text())
        self.assertEqual(manifest["vqa_samples"], 3)
        self.assertEqual(manifest["trajectory_episodes"], 2)

    def test_rng_context_restores_on_exception(self):
        state = torch.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "stop"):
            with validation_random_state(5, torch.device("cpu")):
                torch.rand(10)
                raise ValueError("stop")
        torch.testing.assert_close(torch.get_rng_state(), state)
