"""CPU regression for the non-trajectory VQA data and loss path. Last modified: 2026-12-01."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import T5Config, T5EncoderModel

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.representations import T5TextEncoder, TextBatch
from juice.dataloader.vqa.webdataset import make_loader
from juice.training.objectives.loss import joint_flow_loss
from juice.training.engine import encode_micro_batch
from tests.helpers.lmdb_vqa import LMDBVQAFixture, lmdb


@unittest.skipIf(lmdb is None, "install juice[train] for native LMDB tests")
class BaseVQARouteTest(unittest.TestCase):
    def test_synthetic_batch_reaches_qa_objective_without_trajectory(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = LMDBVQAFixture(Path(temporary))
            before = fixture.snapshot()
            cfg = fixture.cfg
            self.assertFalse(cfg.mixed_training)
            self.assertIsNone(cfg.trajectory_config)
            self.assertTrue(cfg.qa_rows_force_i2t)
            loader = make_loader(cfg, 0, 1, fixture.tokenizer)
            iterator = iter(loader)
            try:
                batch = next(iterator)
            finally:
                iterator._dataset_fetcher.dataset_iter.close()
            self.assertTrue(bool((batch["answer_tok_start"] > 0).all()))
            self.assertTrue(bool((batch["qa_window"] == cfg.qa_answer_window).all()))
            text = TextBatch.from_ids(batch["input_ids"], batch["attention_mask"])
            model = MMRiT(MMRiTConfig(image_latent_dim=24, image_grid=4, text_dim=32,
                                      text_bottleneck_dim=8, hidden_size=64, depth=2,
                                      text_preamble_depth=1, num_heads=2, head_dim=32,
                                      time_tokens=4))
            model.init_weights()
            batch_size, text_length = batch["input_ids"].shape
            torch.manual_seed(0)
            loss, metrics = joint_flow_loss(
                model, torch.randn(batch_size, 16, 24), torch.randn(batch_size, text_length, 32),
                text, cfg, batch["answer_tok_start"], torch.randn(batch_size, text_length, 32),
                qa_window_row=batch["qa_window"],
            )
            loss.backward()
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertEqual(int(metrics["rows_i2t"]), batch_size)
            self.assertEqual(int(metrics["rows_qa"]), batch_size)
            self.assertEqual(int(metrics["img_active_tokens"]), 0)
            self.assertGreater(int(metrics["txt_flow_tokens"]), 0)
            self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
            self.assertEqual(fixture.snapshot(), before)

    def test_synthetic_long_qa_reaches_loss_without_answer_leaking_into_condition(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = LMDBVQAFixture(Path(temporary))
            question = " ".join(["where"] * 90) + "?"
            answer = "[" + ", ".join(["(0.123, 0.456)"] * 25) + "]"
            for index in range(12):
                uuid = f"fixture:train:{index}"
                fixture.put("labels", f"{uuid}/question_answer", [(0, [(question, answer)])])
            fixture.write_marker(questions=12)
            before = fixture.snapshot()
            short = replace(fixture.cfg, text_canvas=128, qa_answer_window=32)
            with self.assertRaisesRegex(ValueError, "only 0 eligible"):
                make_loader(short, 0, 1, fixture.tokenizer)
            cfg = replace(fixture.cfg, text_canvas=256, qa_answer_window=64)
            loader = make_loader(cfg, 0, 1, fixture.tokenizer)
            iterator = iter(loader)
            try:
                batch = next(iterator)
            finally:
                iterator._dataset_fetcher.dataset_iter.close()
            self.assertEqual(tuple(batch["input_ids"].shape), (2, 256))
            self.assertTrue(bool((batch["attention_mask"].sum(dim=1) > 128).all()))
            self.assertTrue(bool((batch["qa_window"] == 64).all()))
            torch.manual_seed(42)
            encoder = T5TextEncoder.__new__(T5TextEncoder)
            torch.nn.Module.__init__(encoder)
            encoder._prepared_attention_mask = False
            encoder.canvas = 128
            encoder.model = T5EncoderModel(T5Config(vocab_size=1024, d_model=32, d_ff=64, d_kv=16,
                                                   num_layers=1, num_heads=2, dropout_rate=0.0)).eval()

            def image_encoder(images):
                return torch.zeros(images.shape[0], 16, 24)

            altered = {key: value.clone() for key, value in batch.items()}
            for row, start in enumerate(batch["answer_tok_start"].tolist()):
                altered["input_ids"][row, start] = (int(altered["input_ids"][row, start]) % 1021) + 2
            with patch("torch.autocast", return_value=nullcontext()):
                encoded = encode_micro_batch(batch, torch.device("cpu"), image_encoder, encoder, False)
                changed = encode_micro_batch(altered, torch.device("cpu"), image_encoder, encoder, False)
            self.assertEqual(tuple(encoded["txt"].shape), (2, 256, 32))
            self.assertTrue(torch.equal(encoded["qa_cond"], changed["qa_cond"]))
            self.assertFalse(torch.equal(encoded["txt"], changed["txt"]))
            model = MMRiT(MMRiTConfig(image_latent_dim=24, image_grid=4, text_dim=32,
                                      text_bottleneck_dim=8, hidden_size=64, depth=1,
                                      text_preamble_depth=1, num_heads=2, head_dim=32))
            model.init_weights()
            with torch.no_grad():
                loss, metrics = joint_flow_loss(model, encoded["img"], encoded["txt"].float(), encoded["text"],
                                                cfg, encoded["spans"], encoded["qa_cond"].float(),
                                                qa_window_row=encoded["qa_window"])
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertEqual(int(metrics["rows_i2t"]), 2)
            self.assertEqual(int(metrics["rows_qa"]), 2)
            self.assertEqual(fixture.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
