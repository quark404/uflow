import unittest

import numpy as np
import torch

from juice.dataloader.common.preparation import DataPreparation
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import encode_prepared_trajectory_batch, prepare_trajectory_batch
from juice.training.objectives.vla import vla_flow_loss
from juice.model.vla_sampling import sample_vla
from tests.helpers.trajectories import FakeImageEncoder, FakeTextEncoder, toy_dataset, toy_episode
from tests.helpers.vla import batch, config, model


TASK_NAME = "world_model_no_language"


class EmptyInstructionTokenizer:
    unk_token_id = 2

    def __call__(self, texts, max_length, **kwargs):
        if any(texts):
            raise AssertionError("V+A->V must not tokenize source instructions")
        input_ids = torch.zeros(len(texts), max_length, dtype=torch.long)
        input_ids[:, 0] = 1
        return {"input_ids": input_ids, "attention_mask": input_ids != 0}


class TrajectoryVA2VTest(unittest.TestCase):
    def test_raw_sample_has_only_current_vision_and_destination_actions_as_conditions(self):
        dataset = toy_dataset([TaskRule(TASK_NAME, horizon=2)])
        self.addCleanup(dataset.close)
        self.assertEqual(dataset.counts, {TASK_NAME: 4})
        item = dataset[0]
        self.assertEqual(set(item["condition"]), {"vision", "action", "action_mask"})
        self.assertEqual(set(item["target"]), {"future_vision"})
        self.assertEqual(item["action_steps"], (1, 2))
        self.assertEqual(item["target_step"], 2)
        torch.testing.assert_close(item["condition"]["action"], torch.tensor([[2., 3.], [4., 5.]]))
        torch.testing.assert_close(item["target"]["future_vision"], dataset.vision(0, 2))

    def test_unused_source_language_is_not_filtered_in_serial_or_cooperative_construction(self):
        episode = toy_episode()
        episode.instruction = "不应使用的文字"

        def reject_text(text):
            raise AssertionError("V+A->V must not inspect source language")

        for preparation in (None, DataPreparation(io_threads=2)):
            with self.subTest(cooperative=preparation is not None):
                dataset = TrajectoryTaskDataset(
                    [episode], {"toy": {"adapter": "trajectory_test_toy"}},
                    [TaskRule(TASK_NAME, horizon=2)], ["top"], 8,
                    text_filter=reject_text, preparation=preparation,
                )
                self.addCleanup(dataset.close)
                self.assertEqual(len(dataset), 4)
                self.assertNotIn("instruction", dataset[0]["condition"])
        dataset = toy_dataset([TaskRule(TASK_NAME, horizon=2)], [episode])
        self.addCleanup(dataset.close)
        self.assertEqual(len(dataset), 4)

    def test_language_filter_does_not_remove_language_free_task_in_a_mixed_pool(self):
        dataset = TrajectoryTaskDataset(
            [toy_episode()], {"toy": {"adapter": "trajectory_test_toy"}},
            [TaskRule("world_model", horizon=2), TaskRule(TASK_NAME, horizon=2)], ["top"], 8,
            text_filter=lambda text: "unknown_token",
        )
        self.addCleanup(dataset.close)
        self.assertEqual(dataset.counts, {TASK_NAME: 4})
        self.assertEqual(dataset.filtered_counts, {"unknown_token": 4})

    def test_known_action_window_and_future_frame_must_be_valid(self):
        episode = toy_episode()
        episode.action_targets[2, 0] = np.nan
        episode.action_valid[2, 0] = False
        episode.frame_valid[-1] = False
        dataset = toy_dataset([TaskRule(TASK_NAME, horizon=2)], [episode])
        self.addCleanup(dataset.close)
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset[0]["anchor_step"], 2)
        self.assertEqual(dataset[0]["action_steps"], (3, 4))

    def test_short_tail_is_padded_and_masked_without_repeating_actions(self):
        dataset = toy_dataset([TaskRule(TASK_NAME, horizon=4, tail="pad")])
        self.addCleanup(dataset.close)
        item = dataset[len(dataset) - 1]
        self.assertEqual(item["action_steps"], (5, -1, -1, -1))
        self.assertEqual(item["target_step"], 5)
        self.assertTrue(item["condition"]["action_mask"][0].all())
        self.assertFalse(item["condition"]["action_mask"][1:].any())
        self.assertEqual(int(item["condition"]["action"][1:].count_nonzero()), 0)

    def test_training_bridge_normalizes_and_pads_known_actions_without_source_text(self):
        dataset = toy_dataset([TaskRule(TASK_NAME, horizon=2)])
        self.addCleanup(dataset.close)
        item = dataset[0]
        item["condition"]["instruction"] = "不应编码" * 1000
        item["normalization"] = {"lower": [-20, -20], "upper": [20, 20], "provenance": "synthetic"}
        cfg = TrainConfig(
            run_name="va2v-test", image_size=8, action_dim=32, action_mode="padded",
            action_horizon=2, text_canvas=8, vla_tasks={TASK_NAME: 1.},
        )
        prepared = prepare_trajectory_batch([item], cfg, EmptyInstructionTokenizer())
        encoded = encode_prepared_trajectory_batch(
            prepared, "cpu", FakeImageEncoder(), FakeTextEncoder(),
        )
        self.assertTrue(encoded["present"]["A"].all())
        self.assertTrue(encoded["present"]["V"].all())
        self.assertFalse(encoded["present"]["L"].any())
        self.assertEqual(encoded["A"].shape, (1, 2, 32))
        torch.testing.assert_close(encoded["A"][0, :, :2], torch.tensor([[.1, .15], [.2, .25]]))
        self.assertEqual(int(encoded["A"][..., 2:].count_nonzero()), 0)

    def test_loss_uses_clean_actions_and_only_visual_targets(self):
        network, encoded, cfg = model(), batch(), config(TASK_NAME)
        captured = {}

        def capture(module, arguments, keywords):
            captured.update(keywords)

        handle = network.register_forward_pre_hook(capture, with_kwargs=True)
        self.addCleanup(handle.remove)
        loss, metrics = vla_flow_loss(network, encoded, cfg)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(int(metrics["active_V"]), 8)
        self.assertEqual(int(metrics["active_L"]), 0)
        self.assertEqual(int(metrics["active_A"]), 0)
        self.assertFalse(captured["language_condition_mask"].any())
        self.assertFalse(captured["txt_key_mask"].any())
        self.assertTrue((captured["t_action"] == 1).all())
        torch.testing.assert_close(captured["action"], encoded["A"], rtol=0, atol=0)

    def test_visual_loss_is_language_invariant_but_action_conditioned(self):
        network, encoded, cfg = model(), batch(), config(TASK_NAME)
        torch.manual_seed(42)
        original, _ = vla_flow_loss(network, encoded, cfg)
        encoded["instruction"] += 1000
        encoded["L"] -= 1000
        torch.manual_seed(42)
        changed_language, _ = vla_flow_loss(network, encoded, cfg)
        torch.testing.assert_close(original, changed_language, rtol=0, atol=0)
        encoded["A"] += .5
        torch.manual_seed(42)
        changed_action, _ = vla_flow_loss(network, encoded, cfg)
        self.assertNotEqual(float(original), float(changed_action))

    def test_sampling_cannot_see_language_or_the_ground_truth_future(self):
        network, encoded = model(), batch()
        first = sample_vla(network, encoded, task=TASK_NAME, steps=3, generator=torch.Generator().manual_seed(7))
        encoded["instruction"] += 1000
        encoded["L"] -= 1000
        encoded["V"] += 1000
        second = sample_vla(network, encoded, task=TASK_NAME, steps=3, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(first["V"], second["V"], rtol=0, atol=0)
        torch.testing.assert_close(first["A"], encoded["A"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
