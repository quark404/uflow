import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from juice.model.action import ActionNormalizer
from juice.dataloader.vla import prepare_record, make_vla_loader
from tests.helpers.vla import record


def config():
    return SimpleNamespace(image_space="siglip2", text_canvas=8, action_dim=3, action_horizon=4,
        seed=1, micro_batch_size=1, num_workers=0, prefetch=2)


class VLADataTest(unittest.TestCase):
    def test_bounds_clip_constant_and_inverse(self):
        n = ActionNormalizer([-2, 0, 5], [2, 1, 5])
        x = torch.tensor([[1., .7, 5.]])
        z = n.normalize(x)
        torch.testing.assert_close(z, torch.tensor([[.5, .4, 0.]]))
        torch.testing.assert_close(n.denormalize(z), x)
        self.assertEqual(float(n.normalize(torch.tensor([[9., 0., 5.]]))[0, 0]), 1.)
        with self.assertRaises(ValueError):
            ActionNormalizer([2], [1])

    def test_record_validation(self):
        out = prepare_record(record(), config())
        self.assertTrue(out["present"]["A"])
        self.assertFalse(out["present"]["V"])
        self.assertFalse(out["goal_present"])
        for bad in (torch.zeros(5, 3), torch.full((4, 3), float("nan")), torch.full((4, 3), 2.)):
            with self.assertRaises(ValueError):
                prepare_record({**record(), "action": bad}, config())
        with self.assertRaises(KeyError):
            prepare_record({k: v for k, v in record().items() if k != "instruction_mask"}, config())

    def test_absent_targets_are_zero_without_rechecking_generated_tensors(self):
        finite = torch.isfinite
        checked = []

        def capture(value):
            checked.append(value)
            return finite(value)

        with patch("juice.dataloader.vla.torch.isfinite", side_effect=capture):
            result = prepare_record(record(), config())
        self.assertFalse(bool(result["present"]["V"]))
        self.assertFalse(bool(result["present"]["L"]))
        self.assertFalse(bool(result["goal_present"]))
        for value in (result["V"], result["L"], result["goal_vision"]):
            self.assertTrue(torch.equal(value, torch.zeros_like(value)))
            self.assertFalse(any(value is tensor for tensor in checked))
        self.assertTrue(any(result["A"] is tensor for tensor in checked))

    def test_present_visual_and_language_targets_still_reject_nonfinite(self):
        for key, shape in (("current_vision", (256, 1152)), ("instruction", (8, 512)),
                           ("future_vision", (256, 1152)), ("language_plan", (8, 512)),
                           ("goal_vision", (256, 1152))):
            for invalid in (float("nan"), float("inf")):
                value = torch.zeros(shape)
                value.flatten()[0] = invalid
                sample = {**record(), key: value}
                if key == "language_plan":
                    sample["language_plan_mask"] = torch.ones(8, dtype=torch.bool)
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                    prepare_record(sample, config())
        future = torch.zeros(256, 1152)
        future[0, 0] = float("nan")
        mask = torch.ones(256, dtype=torch.bool)
        mask[0] = False
        with self.assertRaises(ValueError):
            prepare_record({**record(), "future_vision": future, "future_vision_mask": mask}, config())

    def test_internal_zero_placeholders_skip_repeated_finite_scans(self):
        image, text = torch.zeros(256, 1152), torch.zeros(8, 512)
        sample = {**record(), "current_vision": image, "instruction": text, "future_vision": image,
                  "language_plan": text, "language_plan_mask": torch.ones(8, dtype=torch.bool),
                  "goal_vision": image}
        expected = prepare_record(sample, config())
        checked = []
        finite = torch.isfinite

        def capture(value):
            checked.append(value)
            return finite(value)

        with patch("juice.dataloader.vla.torch.isfinite", side_effect=capture):
            try:
                actual = prepare_record(sample, config(), _known_finite=(image, text))
            except TypeError as error:
                self.fail(f"internal placeholder optimization is unavailable: {error}")
        self.assertFalse(any(value is image or value is text for value in checked))
        self.assertTrue(any(value is sample["action"] for value in checked))
        for key in ("current_vision", "instruction", "V", "L", "A", "goal_vision"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_internal_placeholders_do_not_trust_external_values(self):
        image, text = torch.zeros(256, 1152), torch.zeros(8, 512)
        sample = {**record(), "current_vision": image, "instruction": text}
        for key, shape in (("current_vision", (256, 1152)), ("instruction", (8, 512)),
                           ("future_vision", (256, 1152)), ("language_plan", (8, 512)),
                           ("goal_vision", (256, 1152)), ("action", (4, 3))):
            for invalid in (float("nan"), float("inf")):
                value = torch.zeros(shape)
                value.flatten()[0] = invalid
                modified = {**sample, key: value}
                if key == "language_plan":
                    modified["language_plan_mask"] = torch.ones(8, dtype=torch.bool)
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                    prepare_record(modified, config(), _known_finite=(image, text))
        with self.assertRaises(ValueError):
            prepare_record({**sample, "instruction_mask": torch.zeros(8, dtype=torch.bool)},
                           config(), _known_finite=(image, text))
        invalid_future = torch.zeros(256, 1152)
        invalid_future[0, 0] = float("nan")
        future_mask = torch.ones(256, dtype=torch.bool)
        future_mask[0] = False
        with self.assertRaises(ValueError):
            prepare_record({**sample, "future_vision": invalid_future, "future_vision_mask": future_mask},
                           config(), _known_finite=(image, text))
        wrong_shape = torch.zeros(1, 1)
        with self.assertRaises(ValueError):
            prepare_record({**sample, "current_vision": wrong_shape}, config(), _known_finite=(wrong_shape, text))

    def test_manifest_loader_roundtrip(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            torch.save(record(), path / "window.pt")
            (path / "train.txt").write_text("window.pt\n")
            cfg.train_manifests, cfg.train_manifest_counts = [str(path / "train.txt")], [1]
            batch = next(iter(make_vla_loader(cfg, 0, 1)))
            self.assertEqual(batch["A"].shape, (1, 4, 3))
            self.assertEqual(batch["current_vision"].shape, (1, 256, 1152))
            self.assertEqual(batch["instruction_mask"].sum(), 2)


if __name__ == "__main__":
    unittest.main()
