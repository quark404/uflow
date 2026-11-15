"""Checkpoint formats, resume compatibility and failure-safe retention."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from juice.training.checkpoint import check_loss_reduction, load_weights, prune_checkpoints, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_only_latest_atomic_checkpoint_remains(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for step in (1, 2, 3):
                save_checkpoint({"step": step}, directory / f"checkpoint_{step:06d}.pt")
                prune_checkpoints(directory, 1, [])
            self.assertEqual([path.name for path in directory.iterdir()], ["checkpoint_000003.pt"])


    def test_milestones_preserve_existing_behavior(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for step in (1, 2, 3):
                save_checkpoint({"step": step}, directory / f"checkpoint_{step:06d}.pt")
            prune_checkpoints(directory, 1, [1])
            self.assertEqual(sorted(path.name for path in directory.iterdir()),
                             ["checkpoint_000001.pt", "checkpoint_000003.pt"])


    def test_failed_save_keeps_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            previous = directory / "checkpoint_000001.pt"
            save_checkpoint({"step": 1}, previous)
            with patch("juice.training.checkpoint.torch.save", side_effect=OSError("disk failure")):
                with self.assertRaises(OSError):
                    save_checkpoint({"step": 2}, directory / "checkpoint_000002.pt")
            self.assertEqual(torch.load(previous, weights_only=True), {"step": 1})


    def test_partial_write_is_removed_and_previous_checkpoint_survives(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint_000001.pt"
            save_checkpoint({"step": 1}, path)

            def fail_after_write(payload, destination):
                destination.write_bytes(b"partial checkpoint")
                raise OSError("disk full")

            with patch("juice.training.checkpoint.torch.save", side_effect=fail_after_write):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_checkpoint({"step": 2}, path)
            self.assertEqual(torch.load(path, weights_only=True), {"step": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failed_replace_does_not_overwrite_or_leave_temporary_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint_000001.pt"
            save_checkpoint({"step": 1}, path)
            with patch("juice.training.checkpoint.os.replace", side_effect=OSError("rename failed")):
                with self.assertRaisesRegex(OSError, "rename failed"):
                    save_checkpoint({"step": 2}, path)
            self.assertEqual(torch.load(path, weights_only=True), {"step": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_load_weights_accepts_all_existing_formats(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            weights = {"weight": torch.arange(6).reshape(2, 3).float()}
            exported = directory / "model.safetensors"
            checkpoint = directory / "checkpoint_000001.pt"
            save_file(weights, exported)
            save_checkpoint({"model": weights, "step": 1}, checkpoint)
            for source in (directory, exported, checkpoint):
                with self.subTest(source=source):
                    torch.testing.assert_close(load_weights(source), weights)

    def test_loss_reduction_guard_preserves_legacy_and_mixed_contracts(self):
        for mixed in (False, True):
            cfg = SimpleNamespace(mixed_training=mixed, language_protocol="separate_v1")
            expected = "domain_window_v1" if mixed else "micro_v1"
            check_loss_reduction(cfg, {"loss_reduction": expected})
            for marker in (None, "micro_v1", "domain_window_v1", "unknown"):
                payload = {} if marker is None else {"loss_reduction": marker}
                with self.subTest(mixed=mixed, marker=marker):
                    if (marker or "micro_v1") == expected:
                        check_loss_reduction(cfg, payload)
                    else:
                        with self.assertRaisesRegex(ValueError, "loss reduction mismatch"):
                            check_loss_reduction(cfg, payload)


if __name__ == "__main__":
    unittest.main()
