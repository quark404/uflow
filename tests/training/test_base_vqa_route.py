"""CPU regression for the non-trajectory VQA data and loss path."""

from pathlib import Path
import tempfile
import unittest

import torch

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.representations import TextBatch
from juice.dataloader.vqa.webdataset import make_loader
from juice.training.objectives.loss import joint_flow_loss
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


if __name__ == "__main__":
    unittest.main()
