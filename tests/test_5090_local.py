"""Local 24-hour launch guards and end-of-run assessment."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("local_5090_report", ROOT / "training_submit/5090/local_report.py")
REPORT = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", [str(ROOT / "training_submit/5090"), *sys.path]):
    SPEC.loader.exec_module(REPORT)


class LocalTrainingTests(unittest.TestCase):
    def test_launcher_is_timed_four_gpu_and_requires_local_output_read_only_inputs(self):
        script = (ROOT / "training_submit/5090/run_local_24h.sh").read_text()
        for expected in ("[[ -e /jfs-public ]]", "mountpoint -q /job_data", "grep -qx ro",
                         "for bucket in robot_lab robot_lab2", "--nproc-per-node=4", "--local-4gpu-24h",
                         "87000s", "cluster_storage.sh", "process_exit.json", "local_report.py"):
            self.assertIn(expected, script)
        self.assertNotIn("--small-data", script)

    def test_report_running_failure_and_time_budget_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            self.assertEqual(REPORT.assess(run_dir)["status"], "running_or_not_started")
            (run_dir / "config.json").write_text(json.dumps({"warmup_steps": 100, "max_runtime_seconds": 86400}))
            records = [{"step": step * 100, "loss": 1.0 / step, "samples_seen": step * 3200}
                       for step in range(1, 302)]
            (run_dir / "log.jsonl").write_text("\n".join(json.dumps(record) for record in records))
            (run_dir / "result.json").write_text(json.dumps({"step": 30100, "reason": "time_budget"}))
            (run_dir / "process_exit.json").write_text(json.dumps({"exit_code": 0}))
            checkpoint_dir = run_dir / "checkpoints"
            checkpoint_dir.mkdir()
            checkpoint = checkpoint_dir / "checkpoint_030100.pt"
            payload = {"step": 30100, "model": {"weight": torch.ones(2)}, "ema": {"weight": torch.ones(2)},
                       "ema_fast": {"weight": torch.ones(2)}, "optimizer": {"state": {1: {}}}}
            torch.save(payload, checkpoint)
            report = REPORT.assess(run_dir)
            self.assertEqual(report["status"], "completed_time_budget")
            self.assertTrue(report["checkpoint_readback"])
            self.assertEqual(report["loss_comparisons"]["loss"]["status"], "decreasing")
            payload["model"]["weight"][0] = float("nan")
            torch.save(payload, checkpoint)
            self.assertEqual(REPORT.assess(run_dir)["status"], "checkpoint_readback_failed")
            checkpoint.unlink()
            self.assertEqual(REPORT.assess(run_dir)["status"], "checkpoint_readback_failed")
            (run_dir / "process_exit.json").write_text(json.dumps({"exit_code": 124}))
            self.assertEqual(REPORT.assess(run_dir)["status"], "failed")

    def test_report_flags_nonfinite_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "log.jsonl").write_text(json.dumps({"step": 1, "loss": float("nan")}))
            self.assertEqual(REPORT.assess(run_dir)["status"], "nonfinite_metrics")


if __name__ == "__main__":
    unittest.main()
