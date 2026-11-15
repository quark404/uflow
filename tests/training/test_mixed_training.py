"""Mixed loaders, encoding, checkpoint contracts and pre-training filtering."""

import copy
from dataclasses import replace
import itertools
import json
import os
from pathlib import Path
import unittest
from unittest import mock

import torch

from juice.model.action_schema import check_action_checkpoint
from juice.model.backbone import MMRiT
from juice.training.config import TrainConfig
from juice.dataloader.mixed import MixedLoader, VQAStream, make_mixed_loader, mixed_metrics, prepare_mixed_window, summarize_mixed_metrics
from juice.dataloader.trajectory.loader import TrajectoryStream, encode_prepared_trajectory_batch, encode_trajectory_batch, validate_dataset, validate_episode
from juice.training.checkpoint import check_loss_reduction, checkpoint_payload, load_backbone_weights
from juice.training.engine import build_model, train
from juice.training.objectives.vla import TASKS, vla_flow_loss
from juice.dataloader.vla import make_vla_loader, prepare_record
from juice.model.vla_sampling import sample_vla
from tests.helpers import trajectories as trajectory_fixtures
from tests.helpers.mixed_training import MixedDataTestCase, Tokenizer
from juice.dataloader.vqa.catalog import load_image_captions
from juice.dataloader.trajectory import build_task_dataset
from juice.dataloader.trajectory.tasks import TaskRule


class FilteringTokenizer(Tokenizer):
    def __call__(self, texts, **kwargs):
        if not isinstance(texts, str):
            return super().__call__(texts, **kwargs)
        special = kwargs.pop("add_special_tokens", True)
        result = super().__call__(texts, add_special_tokens=False, **kwargs)
        if "´" in texts:
            result["input_ids"].append(self.unk_token_id)
        if special:
            result["input_ids"].append(1)
        return result


class MixedTrainingTest(MixedDataTestCase):
    def test_image_read_experiments_preserve_worker_samples_pixels_and_holdout(self):
        import yaml
        from juice.dataloader.trajectory.catalog import scan_catalog

        for number in (1, 2):
            trajectory_fixtures.write_pack(
                self.root / f"trajectory/train/task/chunk_{number:03}", identity=f"image-mode-{number}")
        source = self.root / "source.yaml"
        catalog = self.root / "trajectory_catalog.sqlite"
        source.write_text(yaml.safe_dump({
            "version": 1, "name": self.source["name"], "adapter": "abc130k_lmdb",
            "primary_camera": "top", "catalog": str(catalog),
            "splits": {"train": str(self.root / "trajectory/train")},
            "normalization": self.source["normalization"],
        }))
        scan_catalog(source, self.root / "scan")
        tasks = yaml.safe_load(self.path.read_text())
        tasks.pop("sources")
        tasks["episode_config"] = source.name
        self.path.write_text(yaml.safe_dump(tasks))
        observed, fingerprints = [], []
        original_catalog, original_vqa = catalog.read_bytes(), self.vqa_fixture.snapshot()
        for mode, diagnostics in (("parallel", False), ("parallel", True), ("serial", True), ("batched", True)):
            cfg = replace(self.cfg, num_workers=2, prefetch=4, train_dataset_samples=[0],
                          validation_every=5000, validation_vqa_samples=3, validation_trajectory_episodes=1,
                          trajectory_image_read_mode=mode, profile_image_io=diagnostics,
                          profile_steps=16, data_profile_every=8)
            loader = make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer)
            fingerprints.append(loader.validation.fingerprint)
            iterator = iter(loader)
            try:
                samples = [item for unused in range(8) for item in next(iterator)["items"]]
            finally:
                iterator.close()
                loader.validation.close()
            observed.append(samples)
            if diagnostics:
                profiled = [item["_data_profile"] for item in samples if "_data_profile" in item]
                self.assertTrue(profiled)
                self.assertTrue(all("produced_unix" in row and row.get("image_reads") for row in profiled))
        self.assertEqual(len(set(fingerprints)), 1)
        for candidate in observed[1:]:
            for baseline, actual in zip(observed[0], candidate):
                for key in ("task", "source", "sample_id", "episode_id", "anchor_step", "target_step"):
                    self.assertEqual(baseline.get(key), actual.get(key))
                for section in ("condition", "target"):
                    for key, value in baseline[section].items():
                        if isinstance(value, torch.Tensor):
                            torch.testing.assert_close(value, actual[section][key], rtol=0, atol=0)
                        else:
                            self.assertEqual(value, actual[section][key])
        self.assertEqual(catalog.read_bytes(), original_catalog)
        self.assertEqual(self.vqa_fixture.snapshot(), original_vqa)

    def test_data_profiling_and_prefetch_preserve_worker_samples(self):
        observed = []
        for every, prefetch in ((0, 2), (1, 2), (1, 4)):
            cfg = replace(self.cfg, num_workers=2, data_profile_every=every, prefetch=prefetch,
                          train_dataset_samples=[0])
            iterator = iter(make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer))
            try:
                batches = [next(iterator) for unused in range(8)]
            finally:
                iterator.close()
            samples = [item for batch in batches for item in batch["items"]]
            for item in samples:
                self.assertEqual("_data_profile" in item, bool(every))
                if every:
                    self.assertIn("sample_total_seconds", item["_data_profile"])
                    self.assertTrue(all(value >= 0 for value in item["_data_profile"].values()))
                    if item["task"] == "vqa_answer":
                        self.assertIn("lmdb_get_seconds", item["_data_profile"])
                        self.assertIn("image_decode_seconds", item["_data_profile"])
                    else:
                        self.assertIn("trajectory_window_seconds", item["_data_profile"])
            observed.append(samples)
        for candidate in observed[1:]:
            for baseline, item in zip(observed[0], candidate):
                for key in ("task", "source", "sample_id", "episode_id", "anchor_step", "target_step"):
                    self.assertEqual(baseline.get(key), item.get(key))
                self.assertTrue(torch.equal(baseline["condition"]["vision"], item["condition"]["vision"]))
            baseline_prepared = prepare_mixed_window(
                [{"domain": "vqa", "items": [observed[0][0]]},
                 {"domain": "trajectory", "items": [observed[0][2]]}], self.cfg,
                self.text_encoder.tokenizer, "cpu")
            candidate_prepared = prepare_mixed_window(
                [{"domain": "vqa", "items": [candidate[0]]},
                 {"domain": "trajectory", "items": [candidate[2]]}], self.cfg,
                self.text_encoder.tokenizer, "cpu")
            for (baseline_batch, baseline_norm), (candidate_batch, candidate_norm) in zip(baseline_prepared, candidate_prepared):
                torch.testing.assert_close(baseline_norm, candidate_norm, rtol=0, atol=0)
                for key, value in baseline_batch["encoded"].items():
                    torch.testing.assert_close(value, candidate_batch["encoded"][key], rtol=0, atol=0)

    def test_mixed_window_rejects_invalid_domains_and_tasks(self):
        for domain, task in (("caption", "vqa_answer"), ("trajectory", "vqa_answer"),
                             ("vqa", "action_policy"), ("vqa", None)):
            batch = {"domain": domain, "items": [{"task": task}] if task else []}
            with self.subTest(domain=domain, task=task), self.assertRaises(ValueError):
                prepare_mixed_window([batch], self.cfg, self.text_encoder.tokenizer, "cpu")

    def test_configuration_is_explicit_and_legacy_is_unchanged(self):
        self.assertFalse(TrainConfig(run_name="legacy").mixed_training)
        self.assertEqual(build_model(replace(self.cfg, mixed_training=False, train_datasets=[],
            train_dataset_samples=[], vla_tasks={"action_policy": 1.})).cfg.num_objectives, 12)
        for changes in ({"mixed_training": False}, {"trajectory_config": None}, {"action_mode": "fixed"},
                        {"grad_accum_steps": 1}, {"mixed_domain_cycle": ["vqa"]},
                        {"vqa_source_weights": [-1.]}, {"vqa_source_weights": [1., 2.]},
                        {"vla_tasks": {"vqa_answer": 1.}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.cfg, **changes)

    def test_debug_and_full_recipes(self):
        for name in ("debug", "h20_32gpu"):
            cfg = TrainConfig.from_yaml(f"configs/vla/mixed_vqa_abc130k_{name}.yaml")
            self.assertTrue(cfg.mixed_training)
            self.assertEqual(cfg.action_dim, 32)
            self.assertEqual((cfg.t_shift, cfg.text_t_mu, cfg.action_t_shift), (8.485, -1.5, 1.))
            self.assertEqual(cfg.language_protocol, "pre")
            self.assertEqual((cfg.qa_window_tail_weight, cfg.token_t_span_prob, cfg.token_t_indep_prob), (.1, .15, .1))
            world = 32 if name == "h20_32gpu" else 1
            self.assertEqual(cfg.batch_size, cfg.micro_batch_size * cfg.grad_accum_steps * world)
            self.assertEqual(cfg.save_keep, 1)
            self.assertEqual(cfg.ckpt_milestones, [])
            if world == 32:
                self.assertEqual(len(cfg.vla_tasks), 8)
                self.assertEqual(cfg.train_dataset_samples, [0] * 5)
                self.assertEqual(cfg.train_datasets[-1], "bucket_robo2vlm_train")

    def test_real_lmdb_mixed_loader_encode_backward_and_resume_weights(self):
        loader = make_vla_loader(self.cfg, 0, 1, tokenizer=self.text_encoder.tokenizer)
        iterator = iter(loader)
        self.addCleanup(iterator.close)
        model = build_model(self.cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            batches = [next(iterator) for _ in range(self.cfg.grad_accum_steps)]
            window = prepare_mixed_window(batches, self.cfg, self.text_encoder.tokenizer, "cpu")
            for domain, batch, (prepared, normalization) in zip(("vqa", "trajectory"), batches, window):
                self.assertEqual(batch["domain"], domain)
                with mock.patch.object(self.text_encoder, "tokenizer", side_effect=AssertionError("repeated tokenizer")):
                    encoded = encode_prepared_trajectory_batch(prepared, "cpu", self.image_encoder, self.text_encoder)
                self.assertEqual(encoded["A"].shape, (2, 2, 32))
                loss, metrics = vla_flow_loss(model, encoded, self.cfg, loss_normalization=normalization)
                self.assertTrue(torch.isfinite(loss))
                if domain == "vqa":
                    self.assertEqual(float(metrics["active_A"]), 0)
                    self.assertEqual(float(metrics["active_V"]), 0)
                    self.assertEqual(float(metrics["loss_A"]), 0)
                    self.assertEqual(encoded["action_native_dims"].tolist(), [0, 0])
                (loss / 2).backward()
            self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                for parameter in model.parameters()))
            optimizer.step()
        payload = checkpoint_payload(self.cfg, model, model, model, optimizer, step + 1)
        checkpoint = self.root / "checkpoint.pt"
        torch.save(payload, checkpoint)
        restored = torch.load(checkpoint, weights_only=True)
        clone = build_model(self.cfg)
        check_action_checkpoint(clone.cfg, restored["architecture"])
        clone.load_state_dict(restored["model"], strict=True)
        optimizer.load_state_dict(restored["optimizer"])
        self.assertEqual(restored["objective_names"][-1], "vqa_answer")
        self.assertEqual(restored["loss_reduction"], "domain_window_v1")
        check_loss_reduction(self.cfg, restored)
        with self.assertRaisesRegex(ValueError, "loss reduction mismatch"):
            check_loss_reduction(self.cfg, {key: value for key, value in restored.items() if key != "loss_reduction"})
        self.assertEqual(list(TASKS).index("joint_lva"), 11)
        self.assertEqual(list(TASKS).index("vqa_answer"), 12)
        older = replace(clone.cfg, num_objectives=12)
        with self.assertRaisesRegex(ValueError, "num_objectives"):
            check_action_checkpoint(older, restored["architecture"])
        load_backbone_weights(clone, MMRiT(older).state_dict())

    def test_sat_infovqa_and_legacy_vqa_share_loader_and_adamw(self):
        from scripts.data.vqa.repack import Package
        from tests.helpers.vqa_lmdb import ImageTextFixture

        fixture = ImageTextFixture(self.root)
        with mock.patch("scripts.data.vqa.plan.ALLOWED_ROOT", self.root):
            package = Package(self.root / "physical")
            package.add_member(fixture.shard("sat-input", "sat", [
                {"question": "Color?", "answers": ["red", "blue"], "correct_answer": "red"}]), "sat")
            package.add_member(fixture.shard("info-input", "infovqa", [
                {"question": "Color?", "answers": ["red", "scarlet"]}]), "infovqa")
            report = package.finish()
        sources = {"fixture": self.vqa_fixture.spec}
        sources.update({part["spec"]["source"]: dict(part["spec"], usage="train")
                        for part in report["partitions"]})
        catalog = self.root / "combined.json"
        catalog.write_text(json.dumps({"version": 1, "datasets": sources}))
        cfg = replace(self.cfg, dataset_info_path=str(catalog), train_datasets=list(sources),
                      train_dataset_samples=[4, 1, 1], vqa_source_weights=[1., 1., 1.])
        model = build_model(cfg)
        initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        iterator = iter(make_vla_loader(cfg, 0, 1, tokenizer=self.text_encoder.tokenizer))
        self.addCleanup(iterator.close)
        seen = set()
        for step in range(8):
            batches = [next(iterator) for _ in range(cfg.grad_accum_steps)]
            self.assertEqual([batch["domain"] for batch in batches], ["vqa", "trajectory"])
            seen.update(item["source"] for item in batches[0]["items"])
            optimizer.zero_grad(set_to_none=True)
            window = prepare_mixed_window(batches, cfg, self.text_encoder.tokenizer, "cpu")
            for batch, (prepared, normalization) in zip(batches, window):
                encoded = encode_prepared_trajectory_batch(
                    prepared, "cpu", self.image_encoder, self.text_encoder)
                loss, metrics = vla_flow_loss(model, encoded, cfg, loss_normalization=normalization)
                self.assertTrue(torch.isfinite(loss))
                if batch["domain"] == "vqa":
                    self.assertEqual(float(metrics["active_A"]), 0)
                    self.assertEqual(float(metrics["active_V"]), 0)
                    self.assertEqual(encoded["action_native_dims"].tolist(), [0, 0])
                (loss / cfg.grad_accum_steps).backward()
            self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                for parameter in model.parameters()))
            optimizer.step()
        self.assertEqual(seen, set(sources))
        self.assertTrue(optimizer.state)
        self.assertTrue(any(not torch.equal(initial[name], parameter)
                            for name, parameter in model.named_parameters()))

    def test_vqa_candidate_filter_matches_runtime_text_policy(self):
        from juice.dataloader.vqa.catalog import load_image_captions

        class UnknownTokenizer(Tokenizer):
            def __call__(self, text, **kwargs):
                result = super().__call__(text, **kwargs)
                if isinstance(text, str) and not kwargs.get("add_special_tokens", True):
                    for position, word in enumerate(text.split()):
                        if "´" in word:
                            result["input_ids"][position] = self.unk_token_id
                return result

        pairs = [("what´s the name?", "red"), ("What name?", "unknown´"),
                 ("中文?", "red"), ("What count?", "?"), ("How many?", "1"), ("How much?", "1/2")]
        self.vqa_fixture.put("labels", "fixture:train:0/question_answer", [(0, pairs)])
        self.vqa_fixture.write_marker()
        tokenizer = UnknownTokenizer()
        records, summaries = load_image_captions(replace(self.cfg, train_dataset_samples=[24]), tokenizer)
        self.assertEqual(len(records), 24)
        self.assertEqual({record.metadata["answer"] for record in records if record.metadata["uuid"] == "fixture:train:0"}, {"1", "1/2"})
        for field in ("question", "answer"):
            for reason in ("language", "unknown"):
                self.assertEqual(summaries[0][f"mixed_{field}_{reason}_filtered"], 1)
        self.assertIn("mixed_text_policy", summaries[0])
        with self.assertRaisesRegex(ValueError, "only 24 eligible"):
            load_image_captions(replace(self.cfg, train_dataset_samples=[25]), tokenizer)
        legacy, legacy_summaries = load_image_captions(replace(self.vqa_fixture.cfg, train_dataset_samples=[0]), tokenizer)
        self.assertEqual(len(legacy), 28)
        self.assertNotIn("mixed_text_policy", legacy_summaries[0])

    def test_vqa_candidate_filter_checks_separate_canvas_and_numeric_targets(self):
        from juice.dataloader.vqa.adapters.lmdb_vqa import mixed_text_rejection_reason

        tokenizer = self.text_encoder.tokenizer
        self.assertEqual(mixed_text_rejection_reason(tokenizer, "word " * 16, "yes", 16), "mixed_question_canvas_filtered")
        self.assertEqual(mixed_text_rejection_reason(tokenizer, "What?", "word " * 16, 16), "mixed_answer_canvas_filtered")
        for answer in ("0", "0.5", "1/2", "10:30"):
            self.assertIsNone(mixed_text_rejection_reason(tokenizer, "How many?", answer, 16))

    def test_question_condition_is_independent_and_no_fake_actions(self):
        item = {"task": "vqa_answer", "source": "fixture", "action_fields": (),
                "condition": {"instruction": "What color?", "vision": torch.zeros(1, 3, 8, 8, dtype=torch.uint8)},
                "target": {"language_plan": "red"}}
        def encode():
            return encode_trajectory_batch([item], self.cfg, "cpu", self.image_encoder, self.text_encoder)
        first = encode()
        item["target"]["language_plan"] = "blue"
        second = encode()
        torch.testing.assert_close(first["instruction"], second["instruction"], atol=0, rtol=0)
        self.assertFalse(torch.equal(first["L"], second["L"]))
        self.assertEqual(self.text_encoder.tokenizer.calls, [["What color?"], ["red"], ["What color?"], ["blue"]])
        self.assertEqual(first["valid"]["L"].sum(), 2)
        model = build_model(self.cfg)
        torch.manual_seed(12)
        baseline = vla_flow_loss(model, first, self.cfg)[0]
        first["A"].fill_(123)
        first["V"].fill_(123)
        torch.manual_seed(12)
        torch.testing.assert_close(baseline, vla_flow_loss(model, first, self.cfg)[0], atol=0, rtol=0)
        result = sample_vla(model, second, task="vqa_answer", steps=1)
        self.assertNotIn("A_native", result)
        item["target"]["language_plan"] = "中文"
        with self.assertRaises(ValueError):
            encode()
        item["target"]["language_plan"] = "word " * 20
        with self.assertRaisesRegex(ValueError, "text_canvas"):
            encode()

    def test_numeric_vqa_answers_are_valid_but_not_trajectory_labels(self):
        from juice.dataloader.trajectory.common.language import require_english_text

        item = {"task": "vqa_answer", "source": "fixture", "action_fields": (),
                "condition": {"instruction": "How many?", "vision": torch.zeros(1, 3, 8, 8, dtype=torch.uint8)},
                "target": {"language_plan": "2"}}
        for answer in ("2", "0.5", "1/2", "10:30"):
            item["target"]["language_plan"] = answer
            encoded = encode_trajectory_batch([item], self.cfg, "cpu", self.image_encoder, self.text_encoder)
            self.assertTrue(encoded["present"]["L"].all())
            self.assertFalse(encoded["present"]["A"].any())
            with self.assertRaises(ValueError):
                require_english_text(answer, "trajectory language_plan")
        for answer in ("", "  ", "2个", "两个"):
            item["target"]["language_plan"] = answer
            with self.assertRaises(ValueError):
                encode_trajectory_batch([item], self.cfg, "cpu", self.image_encoder, self.text_encoder)

    def test_padding_normalizes_native_fields_then_supervises_zero_tail(self):
        dataset = build_task_dataset(self.path)
        self.addCleanup(dataset.close)
        item = dataset[0]
        item["normalization"] = self.source["normalization"]
        encoded = encode_trajectory_batch([item], self.cfg, "cpu", self.image_encoder, self.text_encoder)
        torch.testing.assert_close(encoded["A"][0, :, :14], item["target"]["action"] / 4)
        self.assertEqual(encoded["A"][..., 14:].abs().sum(), 0)
        self.assertEqual(encoded["action_native_dims"].tolist(), [14])
        model = build_model(self.cfg)
        captured = {}
        def capture(module, args, kwargs):
            captured.update(kwargs)
        handle = model.register_forward_pre_hook(capture, with_kwargs=True)
        self.addCleanup(handle.remove)
        loss, _ = vla_flow_loss(model, encoded, self.cfg)
        loss.backward()
        self.assertGreater(captured["action"][..., 14:].abs().sum(), 0)
        self.assertGreater(model.action.decoder.weight.grad[14:].abs().sum(), 0)
        result = sample_vla(model, encoded, steps=1)
        self.assertEqual(result["A_native"][0].shape, (2, 14))
        with self.assertRaisesRegex(ValueError, "native width"):
            prepare_record({"action_native_dim": 0, "action": torch.zeros(2, 14)}, self.cfg)

    def test_deferred_full_fails_before_scanning_or_cuda(self):
        self.source["normalization"] = {"mode": "deferred"}
        trajectory_fixtures.write_config(self.path, self.source)
        with mock.patch("juice.dataloader.trajectory.loader.build_task_dataset") as build:
            with self.assertRaisesRegex(ValueError, "deferred"):
                make_vla_loader(self.cfg, 0, 1, tokenizer=self.text_encoder.tokenizer)
            build.assert_not_called()
        from juice.training.engine import train
        with mock.patch("torch.cuda.set_device") as cuda:
            with self.assertRaisesRegex(ValueError, "deferred"):
                train(self.cfg)
            cuda.assert_not_called()

    def test_old_loss_checkpoint_fails_before_data_or_cuda(self):
        with mock.patch("juice.training.engine.torch.load", return_value={"step": 100}), \
             mock.patch("juice.dataloader.mixed.make_mixed_loader") as loader, \
             mock.patch("torch.cuda.set_device") as cuda:
            with self.assertRaisesRegex(ValueError, "loss reduction mismatch"):
                train(self.cfg, resume="old-checkpoint.pt")
            loader.assert_not_called()
            cuda.assert_not_called()

    def test_hwm_affine_mixed_training_and_checkpoint_contract(self):
        from juice.dataloader.trajectory.common.normalization import HWM_ABC130K_MIN_MAX

        self.source["normalization"] = {"mode": "hwm_affine", "profile": "abc130k_hwm_min_max"}
        trajectory_fixtures.write_config(self.path, self.source)
        cfg = replace(self.cfg, action_normalization="hwm_affine")
        loader = make_vla_loader(cfg, 0, 1, tokenizer=self.text_encoder.tokenizer)
        model = build_model(cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        iterator = iter(loader)
        self.addCleanup(iterator.close)
        for domain in ("vqa", "trajectory"):
            batch = next(iterator)
            self.assertEqual(batch["domain"], domain)
            encoded = encode_trajectory_batch(batch["items"], cfg, "cpu", self.image_encoder, self.text_encoder)
            if domain == "trajectory":
                self.assertGreater(float(encoded["A"].abs().max()), 1.)
                self.assertEqual(float(encoded["A"][..., 14:].abs().sum()), 0.)
            loss, _ = vla_flow_loss(model, encoded, cfg)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        optimizer.step()
        payload = checkpoint_payload(cfg, model, model, model, optimizer, 1)
        self.assertEqual(payload["architecture"]["action_normalization"], "hwm_affine")
        self.assertEqual(payload["trajectory_normalization"][self.source["name"]], HWM_ABC130K_MIN_MAX)

    def test_cycle_agrees_across_ranks_and_resume_position(self):
        def create(start=0):
            return MixedLoader({"vqa": itertools.repeat("qa"), "trajectory": itertools.repeat("abc")},
                               ["vqa", "trajectory", "trajectory"], start)
        first = list(itertools.islice(create(), 12))
        self.assertEqual(first, list(itertools.islice(create(), 12)))
        self.assertEqual(first[5:], list(itertools.islice(create(5), 7)))
        self.assertEqual(sum(batch["domain"] == "vqa" for batch in first), 4)

    def test_prefetch_starts_both_domains_without_consuming_or_changing_resume_order(self):
        events = []

        class Source:
            def __init__(self, name):
                self.name = name

            def __iter__(self):
                events.append(("start", self.name))
                return self

            def __next__(self):
                events.append(("read", self.name))
                return self.name

            def close(self):
                events.append(("close", self.name))

        sources = {name: Source(name) for name in ("vqa", "trajectory")}
        iterator = iter(MixedLoader(sources, ["vqa", "trajectory", "trajectory"], 1))
        self.assertEqual(events, [("start", "trajectory"), ("start", "vqa")])
        self.assertEqual([next(iterator)["domain"] for _ in range(3)], ["trajectory", "trajectory", "vqa"])
        iterator.close()
        self.assertEqual(events[-2:], [("close", "trajectory"), ("close", "vqa")])
        iterator.close()
        with self.assertRaises(StopIteration):
            next(iterator)

    def test_prefetch_failure_closes_previously_started_domain(self):
        first, failing = mock.MagicMock(), mock.MagicMock()
        iterator = mock.MagicMock()
        first.__iter__.side_effect = lambda: iterator
        failing.__iter__.side_effect = RuntimeError("worker start failed")
        with self.assertRaisesRegex(RuntimeError, "worker start failed"):
            iter(MixedLoader({"vqa": first, "trajectory": failing}, ["vqa", "trajectory"]))
        iterator.close.assert_called_once_with()

    def test_training_prefetch_precedes_cuda_and_closes_on_initialization_failure(self):
        events = []
        iterator = mock.MagicMock()
        iterator.close.side_effect = lambda: events.append("close")
        loader = mock.MagicMock()
        loader.__iter__.side_effect = lambda: (events.append("prefetch") or iterator)

        def fail_cuda(*args):
            events.append("cuda")
            raise RuntimeError("unavailable GPU")

        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("juice.model.representations.load_tokenizer", return_value=FilteringTokenizer()), \
                mock.patch("juice.dataloader.mixed.make_mixed_loader", return_value=loader), \
                mock.patch("torch.cuda.set_device", side_effect=fail_cuda):
            with self.assertRaisesRegex(RuntimeError, "unavailable GPU"):
                train(self.cfg)
        self.assertEqual(events, ["prefetch", "cuda", "close"])

    def test_two_worker_loader_and_disjoint_source_partitions(self):
        cfg = replace(self.cfg, num_workers=2, train_dataset_samples=[0])
        first = VQAStream(cfg, 0, 2, self.text_encoder.tokenizer)
        second = VQAStream(cfg, 1, 2, self.text_encoder.tokenizer)
        partitions = [set(stream.indices_for_slot(worker, 2)["fixture"])
                      for stream in (first, second) for worker in range(2)]
        self.assertEqual(sum(map(len, partitions)), len(set.union(*partitions)))
        self.assertEqual(len(set.union(*partitions)), 24)
        iterator = iter(make_vla_loader(cfg, 0, 1, tokenizer=self.text_encoder.tokenizer))
        try:
            self.assertEqual([next(iterator)["domain"] for _ in range(4)], ["vqa", "trajectory"] * 2)
        finally:
            iterator.close()

    def test_close_before_first_batch_releases_all_prefetch_workers(self):
        cfg = replace(self.cfg, num_workers=2, train_dataset_samples=[0])
        iterator = iter(make_vla_loader(cfg, 0, 1, tokenizer=self.text_encoder.tokenizer))
        workers = [worker for domain in iterator.iterators.values() for worker in domain._workers]
        self.assertEqual(len(workers), 4)
        self.assertTrue(all(worker.is_alive() for worker in workers))
        iterator.close()
        self.assertTrue(all(not worker.is_alive() for worker in workers))

    def test_reject_video_caption_and_validation_sources(self):
        path = Path(self.cfg.dataset_info_path)
        original = json.loads(path.read_text())
        for changes in ({"adapter": "caption"}, {"split": "val"}, {"image_policy": "tile"}):
            modified = copy.deepcopy(original)
            modified["datasets"]["fixture"].update(changes)
            path.write_text(json.dumps(modified))
            with self.assertRaisesRegex(ValueError, "single-image"):
                VQAStream(self.cfg, 0, 1, self.text_encoder.tokenizer)

    def test_fixed_metric_keys_and_global_exposure_counts(self):
        base = {"loss": torch.tensor(3.), "active_A": torch.tensor(0.), "rows_vqa_answer": torch.tensor(2.)}
        vqa = mixed_metrics(base, {"domain": "vqa", "items": [{"source": "fixture"}] * 2}, self.cfg)
        trajectory = mixed_metrics(base, {"domain": "trajectory", "items": [{"source": "abc"}] * 2}, self.cfg)
        self.assertEqual(vqa.keys(), trajectory.keys())
        averaged = {key: float((value + trajectory[key]) / 2) for key, value in vqa.items()}
        summary = summarize_mixed_metrics(averaged, self.cfg, world=32)
        self.assertEqual(summary["loss_vqa"], 3)
        self.assertEqual(summary["rows_source_fixture"], 64)

    def test_padded_sources_can_differ_but_each_source_has_stable_layout(self):
        episodes = [trajectory_fixtures.toy_episode(width=7, source="single"),
                    trajectory_fixtures.toy_episode(width=14, source="dual", identity="other")]
        dataset = trajectory_fixtures.toy_dataset([TaskRule("action_policy", horizon=2)], episodes)
        self.addCleanup(dataset.close)
        for episode in episodes:
            dataset.sources[episode.ref.source]["normalization"] = {
                "lower": [-100] * len(episode.action_fields), "upper": [100] * len(episode.action_fields), "provenance": "synthetic"}
        cfg = replace(self.cfg, vla_tasks={"vqa_answer": 1., "action_policy": 1.})
        validate_dataset(dataset, cfg)
        episodes[1].ref = replace(episodes[1].ref, source="single")
        with self.assertRaisesRegex(ValueError, "layouts/semantics"):
            validate_dataset(dataset, cfg)

    def test_all_seven_abc_tasks_encode_and_backward_with_padding(self):
        from juice.dataloader.trajectory.common.schema import LanguageSegment

        episode = trajectory_fixtures.toy_episode(width=14)
        episode.language_segments = (LanguageSegment(0, 6, "Move the object.", origin="synthetic"),)
        names = ("action_policy", "goal_prediction", "world_model", "joint_va", "joint_la", "joint_lv", "joint_lva")
        rules = [TaskRule(name, horizon=2) for name in names]
        dataset = trajectory_fixtures.toy_dataset(rules, [episode])
        self.addCleanup(dataset.close)
        bounds = {"lower": [-100] * 14, "upper": [100] * 14, "provenance": "synthetic"}
        dataset.sources[episode.ref.source]["normalization"] = bounds
        cfg = replace(self.cfg, vla_tasks={name: 1. for name in (*names, "vqa_answer")})
        validate_dataset(dataset, cfg)
        items = [dataset[index] for index in [0, *dataset.ends[:-1]]]
        for item in items:
            item["normalization"] = bounds
        encoded = encode_trajectory_batch(items, cfg, "cpu", self.image_encoder, self.text_encoder)
        self.assertEqual(encoded["A"].shape, (7, 2, 32))
        model = build_model(cfg)
        loss, metrics = vla_flow_loss(model, encoded, cfg)
        loss.backward()
        for name in names:
            self.assertEqual(int(metrics[f"rows_{name}"]), 1)
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))

    def test_vqa_source_sampling_is_weighted_not_proportional_to_size(self):
        records, _ = load_image_captions(self.cfg, self.text_encoder.tokenizer)
        cfg = replace(self.cfg, train_datasets=["small", "large"], train_dataset_samples=[0, 0],
                      vqa_source_weights=[3., 1.])
        selected = [replace(record, dataset="small") for record in records[:2]]
        selected += [replace(record, dataset="large") for record in records]
        with mock.patch("juice.dataloader.mixed.validate_vqa_sources"), \
                mock.patch("juice.dataloader.mixed.load_image_captions", return_value=(selected, [])):
            iterator = iter(VQAStream(cfg, 0, 1, self.text_encoder.tokenizer))
            try:
                small = sum(next(iterator)["source"] == "small" for _ in range(400))
            finally:
                iterator.close()
        self.assertTrue(260 < small < 340, small)


class MixedStartupTest(MixedDataTestCase):
    def test_every_loader_creation_reloads_filters_and_validates_without_writing_files(self):
        from juice.dataloader.vqa.catalog import load_image_captions

        before = set(self.root.rglob("*"))
        with mock.patch("juice.dataloader.mixed.load_image_captions", wraps=load_image_captions) as scan, \
                mock.patch("juice.dataloader.trajectory.loader.validate_episode", wraps=validate_episode) as validate:
            for resume_step in (0, 3):
                loader = make_mixed_loader(self.cfg, 0, 1, FilteringTokenizer(), resume_key=resume_step)
                loader.loaders["trajectory"].dataset.dataset.close()
            self.assertEqual(scan.call_count, 2)
            self.assertEqual(validate.call_count, 2)
        self.assertEqual(before, set(self.root.rglob("*")))

    def test_cpu_filtering_precedes_cuda_and_nccl(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("juice.model.representations.load_tokenizer", return_value=FilteringTokenizer()), \
                mock.patch("juice.dataloader.mixed.make_mixed_loader", side_effect=ValueError("invalid data")), \
                mock.patch("torch.cuda.set_device") as cuda, \
                mock.patch("torch.distributed.init_process_group") as distributed:
            with self.assertRaisesRegex(ValueError, "invalid data"):
                train(self.cfg)
            cuda.assert_not_called()
            distributed.assert_not_called()

    def test_vqa_unknown_text_is_filtered_again_after_source_changes(self):
        fixture = self.vqa_fixture
        cfg = replace(self.cfg, train_dataset_samples=[0])
        fixture.put("labels", "fixture:train:0/question_answer", [(0, [("What´s here?", "red"), ("How many?", "2")])])
        fixture.write_marker()
        first = VQAStream(cfg, 0, 1, FilteringTokenizer())
        self.assertEqual(len(first.records), 23)
        self.assertTrue(any(record.metadata["answer"] == "2" for record in first.records))
        fixture.put("labels", "fixture:train:0/question_answer", [(0, [("What is here?", "red"), ("How many?", "2")])])
        fixture.write_marker()
        second = VQAStream(cfg, 0, 1, FilteringTokenizer())
        self.assertEqual(len(second.records), 24)

    def test_unknown_subtask_text_filters_only_language_windows_on_every_load(self):
        import yaml
        from juice.dataloader.trajectory.tasks import build_task_dataset
        from juice.dataloader.trajectory.common.schema import LanguageSegment

        document = yaml.safe_load(self.path.read_text())
        for name in ("joint_la", "joint_lv", "joint_lva"):
            document["tasks"].append({"name": name, "horizon": 2})
        self.path.write_text(yaml.safe_dump(document))
        cfg = replace(self.cfg, vla_tasks={**self.cfg.vla_tasks, "joint_la": 1., "joint_lv": 1., "joint_lva": 1.})
        texts = ["What´s here?", "pick up towel"]

        def with_segments(config_path, dataset_factory):
            def factory(episodes, *args):
                for episode in episodes:
                    episode.language_segments = (LanguageSegment(0, 4, texts[0], origin="test"),
                                                 LanguageSegment(4, 7, "place towel", origin="test"))
                return dataset_factory(episodes, *args)
            return build_task_dataset(config_path, dataset_factory=factory)

        with mock.patch("juice.dataloader.trajectory.loader.build_task_dataset", side_effect=with_segments):
            first = TrajectoryStream(cfg, 0, 1, 0, tokenizer=FilteringTokenizer())
            self.addCleanup(first.dataset.close)
            self.assertEqual(first.dataset.counts["action_policy"], 5)
            self.assertEqual(first.dataset.counts["joint_la"], 1)
            self.assertEqual(first.dataset.filtered_counts["unknown_token"], 6)
            texts[0] = texts[1]
            second = TrajectoryStream(cfg, 0, 1, 0, tokenizer=FilteringTokenizer())
            self.addCleanup(second.dataset.close)
            self.assertEqual(second.dataset.counts["joint_la"], 3)
            self.assertFalse(second.dataset.filtered_counts)


if __name__ == "__main__":
    unittest.main()
