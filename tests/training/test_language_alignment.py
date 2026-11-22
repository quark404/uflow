"""The action extension preserves the original JUICE image/text contract. Last modified: 2026-11-20."""

from dataclasses import replace
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.training.checkpoint import check_loss_reduction
from juice.training.config import TrainConfig
from juice.model.representations import TextBatch
from juice.training.objectives.loss import joint_flow_loss
from juice.training.objectives.vla import TASKS, summarize_vla_metrics, vla_flow_loss
from juice.model.sampling import sample_joint
from juice.tasks.planning import answer_span
from tests.helpers.mixed_training import MixedDataTestCase, TextEncoder, Tokenizer, cpu_training
from tests.helpers import vla as action_fixtures
from tests.helpers.trajectories import FakeImageEncoder, write_config, write_pack


def aligned_ddp_worker(rank, rendezvous, final_image_text):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        torch.manual_seed(42)
        model = action_fixtures.model()
        reference = copy.deepcopy(model)
        distributed = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True,
                                                                gradient_as_bucket_view=True)
        config = TrainConfig(run_name="ddp", action_dim=3, vla_tasks={"vqa_answer": 1., "action_policy": 1.})
        torch.manual_seed(100 + rank)
        text = TextBatch.from_ids(torch.tensor([[3, 4, 5, 6, 1, 0, 0, 0]]).repeat(2, 1),
                                  torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]]).repeat(2, 1))
        question = {"image_text": True, "img": torch.randn(2, 4, 8), "txt": torch.randn(2, 8, 8),
                    "text": text, "spans": torch.full((2,), 3), "qa_cond": torch.randn(2, 8, 8)}
        action = action_fixtures.batch()
        action["task_ids"] = torch.full((2,), list(TASKS).index("action_policy"))
        optimizer = torch.optim.AdamW(distributed.parameters(), lr=1e-4)
        expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-4)
        batches = ((question, question) if final_image_text == "only"
                   else (action, question) if final_image_text else (question, action))
        for iteration in range(3):
            optimizer.zero_grad(set_to_none=False)
            expected_optimizer.zero_grad(set_to_none=False)
            for position, batch in enumerate(batches):
                import contextlib

                with distributed.no_sync() if position == 0 else contextlib.nullcontext():
                    torch.manual_seed(1000 + rank + iteration + position)
                    loss, _ = vla_flow_loss(distributed, batch, config)
                    (loss / 2).backward()
                torch.manual_seed(1000 + rank + iteration + position)
                expected, _ = vla_flow_loss(reference, batch, config)
                (expected / 2).backward()
            for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
                if expected_parameter.grad is None:
                    assert parameter.grad is None
                    continue
                assert parameter.grad is not None
                dist.all_reduce(expected_parameter.grad)
                expected_parameter.grad /= 2
                torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=2e-5, atol=2e-5)
            optimizer.step()
            expected_optimizer.step()
            for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter, expected_parameter, rtol=2e-5, atol=2e-5)
    finally:
        dist.destroy_process_group()


class LanguageAlignmentTest(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_training_and_inference_share_the_question_answer_template(self):
        from juice.model.pipeline import QA_TEMPLATE, JuicePipeline
        from juice.tasks.planning import caption

        tokenizer = Tokenizer()
        pipeline = JuicePipeline.__new__(JuicePipeline)
        pipeline.text = mock.Mock(tokenizer=tokenizer)
        question = "What color is it?"
        prefix = QA_TEMPLATE.format(question=question)
        self.assertEqual(prefix, "Question: What color is it? Answer:")
        self.assertEqual(caption(question, "red"), prefix + " red")
        span = answer_span(tokenizer, question, "red")
        self.assertEqual(pipeline.question_ids(question),
                         tokenizer(span["caption"], add_special_tokens=False)["input_ids"][:span["answer_tok_start"]])

    def test_action_model_image_text_forward_matches_original_outputs_and_gradients(self):
        torch.manual_seed(42)
        architecture = MMRiTConfig(
            image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
            hidden_size=16, depth=1, text_preamble_depth=1, num_heads=2,
            head_dim=8, time_tokens=1)
        original = MMRiT(architecture)
        extended = MMRiT(replace(architecture, action_dim=3))
        extended.load_state_dict(original.state_dict(), strict=False)
        image, text = torch.randn(2, 4, 8), torch.randn(2, 128, 8)
        image_time, text_time = torch.rand(2, 4), torch.rand(2, 128)
        mask = torch.arange(128)[None].expand(2, -1) < 40
        expected = original(image, image_time, text, text_time, txt_key_mask=mask)
        actual = extended(image, image_time, text, text_time, txt_key_mask=mask, image_text=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        sum(value.square().mean() for value in expected).backward()
        sum(value.square().mean() for value in actual).backward()
        for name, parameter in original.named_parameters():
            torch.testing.assert_close(dict(extended.named_parameters())[name].grad, parameter.grad,
                                       rtol=0, atol=0)

    def test_old_language_checkpoint_cannot_silently_resume_with_new_contract(self):
        config = TrainConfig(run_name="aligned")
        with self.assertRaisesRegex(ValueError, "language"):
            check_loss_reduction(config, {"config": {"action_dim": 32}, "loss_reduction": "micro_v1"})

    def test_encoder_options_are_explicit_and_preserve_both_routes(self):
        from juice.training.objectives.pre_vl import encode_batch

        with mock.patch("juice.training.objectives.pre_vl.encode_prepared_trajectory_batch") as encode:
            prepared = {"encoded": {}}
            actual = encode_batch(prepared, "cpu", None, None,
                                  non_blocking=True, merge_vision=True, merge_text=True)
            self.assertIs(actual, encode.return_value)
            encode.assert_called_once_with(
                prepared, "cpu", None, None, non_blocking=True, merge_vision=True, merge_text=True)
        config = TrainConfig(run_name="qa", action_dim=32, text_canvas=32)
        items = [{"task": "vqa_answer",
                  "condition": {"vision": torch.zeros(1, 3, 8, 8), "instruction": "What color?"},
                  "target": {"language_plan": "red"}}]
        from juice.training.objectives.pre_vl import prepare_batch

        prepared = prepare_batch(items, config, Tokenizer())
        expected = encode_batch(prepared, "cpu", FakeImageEncoder(), TextEncoder())
        actual = encode_batch(prepared, "cpu", FakeImageEncoder(), TextEncoder(),
                              non_blocking=True, merge_vision=True, merge_text=True)
        for key in ("img", "txt", "qa_cond", "spans"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_image_text_uses_one_canvas_and_window_without_source_exceptions(self):
        from juice.training.objectives.pre_vl import image_text_tokens

        config = TrainConfig(run_name="lengths", text_canvas=128)
        caption = {"task": "caption_i2t", "target": {"language_plan": " ".join(["red"] * 200)}}
        qa = {"task": "vqa_answer", "condition": {"instruction": "What color?"},
              "target": {"language_plan": "red"}, "text_canvas": 512, "qa_window": 384}
        tokens = image_text_tokens([caption, qa], config, Tokenizer())
        self.assertEqual(tuple(tokens["text_batch"].ids.shape), (2, 128))
        self.assertEqual(set(tokens), {"text_batch", "spans"})

    def test_qa_training_encodes_joint_answer_and_question_only_condition(self):
        from juice.training.objectives.pre_vl import ImageTextCollator, prepare_batch, encode_batch

        config = TrainConfig(run_name="qa", action_dim=32, action_mode="padded",
                             text_canvas=32, vla_tasks={"vqa_answer": 1.})
        items = [{"task": "vqa_answer", "action_fields": (),
                  "condition": {"vision": torch.zeros(1, 3, 8, 8, dtype=torch.uint8),
                                "instruction": "What color is it?"},
                  "target": {"language_plan": answer}} for answer in ("red", "blue")]
        tokenizer = Tokenizer()
        prepared = prepare_batch(items, config, tokenizer)
        encoded = encode_batch(prepared, "cpu", FakeImageEncoder(), TextEncoder())
        collated = ImageTextCollator(config, tokenizer)(items)
        self.assertEqual(set(collated["tokens"]), {"text_batch", "spans"})
        worker_prepared = prepare_batch(collated["items"], config, tokenizer, tokens=collated["tokens"])
        worker_encoded = encode_batch(worker_prepared, "cpu", FakeImageEncoder(), TextEncoder())
        for key in ("img", "txt", "qa_cond", "spans"):
            torch.testing.assert_close(worker_encoded[key], encoded[key], rtol=0, atol=0)
        span = answer_span(tokenizer, "What color is it?", "red")
        start = span["answer_tok_start"]
        expected = tokenizer([span["caption"]], max_length=32)["input_ids"][0]
        self.assertTrue(torch.equal(encoded["text"].ids[0], expected))
        self.assertEqual(encoded["spans"].tolist(), [start, start])
        torch.testing.assert_close(encoded["qa_cond"][0], encoded["qa_cond"][1], rtol=0, atol=0)
        self.assertFalse(torch.equal(encoded["txt"][0], encoded["txt"][1]))
        self.assertEqual(float(encoded["img"].max()), -1.)

    def test_qa_and_caption_loss_match_original_and_only_supervise_answer_window(self):
        from juice.training.objectives.pre_vl import prepare_batch, encode_batch

        config = TrainConfig(
            run_name="qa", action_dim=32, action_mode="padded", text_canvas=32,
            vla_tasks=dict.fromkeys(("vqa_answer", "caption_joint", "caption_t2i", "caption_i2t"), 1.))
        architecture = MMRiTConfig(
            hidden_size=16, depth=1, text_preamble_depth=1, num_heads=2, head_dim=8, time_tokens=1)
        original = MMRiT(architecture)
        extended = MMRiT(replace(architecture, action_dim=32))
        extended.load_state_dict(original.state_dict(), strict=False)
        tokenizer, text_encoder = Tokenizer(), TextEncoder()
        for task in ("vqa_answer", "caption_joint"):
            items = [{"task": task, "action_fields": (),
                      "condition": {"vision": torch.zeros(1, 3, 8, 8, dtype=torch.uint8),
                                    "instruction": "What color is it?" if task == "vqa_answer" else ""},
                      "target": {"language_plan": answer}} for answer in ("red", "blue")]
            prepared = prepare_batch(items, config, tokenizer)
            encoded = encode_batch(prepared, "cpu", FakeImageEncoder(), text_encoder)
            outputs = []
            def capture(module, inputs, kwargs, result):
                result[1].retain_grad()
                outputs.append((inputs, kwargs, result))
            hook = extended.register_forward_hook(capture, with_kwargs=True)
            try:
                torch.manual_seed(27)
                expected, expected_metrics = joint_flow_loss(
                    original, encoded["img"], encoded["txt"], encoded["text"], config,
                    encoded["spans"], encoded["qa_cond"])
                torch.manual_seed(27)
                actual, metrics = vla_flow_loss(extended, encoded, config)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(metrics["loss_L"], expected_metrics["loss_txt"], rtol=0, atol=0)
                actual.backward()
                expected.backward()
                for name, parameter in original.named_parameters():
                    torch.testing.assert_close(dict(extended.named_parameters())[name].grad, parameter.grad,
                                               rtol=0, atol=0)
                original.zero_grad()
                extended.zero_grad()
                if task == "vqa_answer":
                    inputs, kwargs, result = outputs[-1]
                    start = int(encoded["spans"][0])
                    self.assertTrue(torch.equal(inputs[2][:, :start], encoded["qa_cond"][:, :start]))
                    self.assertFalse(kwargs["txt_key_mask"][:, start + 12:].any())
                    self.assertEqual(float(result[1].grad[:, :start].abs().sum()), 0.)
                    self.assertEqual(float(result[1].grad[:, start + 12:].abs().sum()), 0.)
                    tail = encoded["text"].pad & kwargs["txt_key_mask"]
                    self.assertGreater(float(result[1].grad[tail].abs().sum()), 0.)
                    summary = summarize_vla_metrics({key: float(value) for key, value in metrics.items()}, config)
                    self.assertAlmostEqual(summary["loss_target_L"], float(metrics["loss_L"]), places=3)
            finally:
                hook.remove()

    def test_sixteen_step_cfg_sampling_matches_original(self):
        torch.manual_seed(42)
        architecture = MMRiTConfig(
            image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
            hidden_size=16, depth=1, text_preamble_depth=1, num_heads=2,
            head_dim=8, time_tokens=1)
        original = MMRiT(architecture)
        extended = MMRiT(replace(architecture, action_dim=3))
        extended.load_state_dict(original.state_dict(), strict=False)
        image, condition = torch.randn(2, 4, 8), torch.randn(2, 128, 8)
        positions = torch.arange(128)[None]
        known = (positions < 8) | (positions >= 20)
        kwargs = dict(img_known=torch.ones(2, 4, dtype=torch.bool),
                      txt_known=known.expand(2, -1), txt_key_mask=(positions < 20).expand(2, -1),
                      steps=16, cfg_scale=3., t_shift=8.485)
        expected = sample_joint(original, image, condition, generator=torch.Generator().manual_seed(7), **kwargs)
        actual = sample_joint(extended, image, condition, generator=torch.Generator().manual_seed(7),
                              model_kwargs={"image_text": True}, **kwargs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual.txt[known.expand(2, -1)], condition[known.expand(2, -1)], rtol=0, atol=0)


class AlignedTrainingTest(MixedDataTestCase):
    def test_adapter_records_use_the_original_image_transform(self):
        from juice.dataloader.vqa.catalog import load_image_captions

        config = replace(self.cfg, language_protocol="pre", qa_answer_window=12)
        records, summaries = load_image_captions(config, self.text_encoder.tokenizer)
        self.assertTrue(all(record.metadata["image_resize"] == "short_side_center_crop"
                            for record in records))
        self.assertIn("joint QA canvas", summaries[0]["mixed_text_policy"])

    def test_two_rank_accumulation_supports_either_domain_last(self):
        import torch.multiprocessing as multiprocessing

        with tempfile.TemporaryDirectory() as directory:
            for final_image_text in (False, True, "only"):
                multiprocessing.spawn(
                    aligned_ddp_worker, args=(str(Path(directory) / str(final_image_text)), final_image_text),
                    nprocs=2, join=True)

    def test_training_validation_and_checkpoint_use_the_new_contract(self):
        from juice.training.engine import train
        from tests.helpers.lmdb_vqa import LMDBVQAFixture

        additional = self.root / "trajectory/train/task/chunk_001"
        write_pack(additional, identity="held-out-episode")
        source = {**self.source, "paths": [*self.source["paths"], str(additional)], "max_episodes": 2}
        source.pop("episode_ids")
        write_config(self.path, source)
        caption_root = self.root / "caption"
        caption_root.mkdir()
        caption = LMDBVQAFixture(caption_root)
        caption.write_marker(sample_kind="caption")
        catalog = self.root / "image_text.json"
        catalog.write_text(json.dumps({"version": 1, "datasets": {
            "qa": self.vqa_fixture.spec,
            "caption": dict(caption.spec, adapter="lmdb_caption", caption_overflow="truncate"),
        }}))
        config = replace(
            self.cfg, language_protocol="pre", text_canvas=32, qa_answer_window=12,
            dataset_info_path=str(catalog), train_datasets=["qa", "caption"],
            train_dataset_samples=[0, 0], mixed_streaming_image_text=True,
            vla_tasks={**self.cfg.vla_tasks, **dict.fromkeys(("caption_joint", "caption_t2i", "caption_i2t"), 1.)},
            output_dir=str(self.root / "runs"), num_steps=2, ckpt_every=2, log_every=1,
            compile_model=False, validation_every=1, validation_vqa_samples=3,
            validation_trajectory_episodes=1, mixed_worker_tokenize=True, mixed_merge_text=True)
        with cpu_training(self.image_encoder, self.text_encoder):
            train(config)
        directory = Path(config.output_dir) / config.run_name
        checkpoint = torch.load(directory / "checkpoints/checkpoint_000002.pt", weights_only=True)
        self.assertEqual(checkpoint["config"]["language_protocol"], "pre")
        validations = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
        self.assertEqual([record["step"] for record in validations], [1, 2])
        self.assertEqual(len({record["split_sha256"] for record in validations}), 1)
        self.assertGreater(validations[-1]["domains"]["vqa"]["loss_txt_qa_tail"], 0.)
        manifest = json.loads((directory / "validation_split.json").read_text())
        self.assertEqual(manifest["vqa_isolation"], "physical_image_within_configured_lmdb_directories")
        self.assertEqual({record["source"] for record in manifest["vqa"]}, {"qa", "caption"})


if __name__ == "__main__":
    unittest.main()
