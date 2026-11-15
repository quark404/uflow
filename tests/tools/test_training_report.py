import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / ".codex/skills/results-analysis/scripts/report.py"
SPEC = importlib.util.spec_from_file_location("training_report_skill", SCRIPT)
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


class TrainingReportTests(unittest.TestCase):
    def test_window_means_use_original_values_and_exclusive_lower_boundary(self):
        rows = [{"step": step, "loss": value}
                for step, value in ((0, 100), (1000, 4), (2000, 2), (3000, 1), (4000, 1))]
        summary = REPORT.compare_windows(rows, 4000, 2000)
        self.assertEqual((summary["before_points"], summary["after_points"]), (2, 2))
        self.assertEqual((summary["before_mean"], summary["after_mean"]), (3, 1))
        self.assertAlmostEqual(summary["drop_percent"], 200 / 3)

    def test_step_smoothing_is_trailing_and_does_not_invent_missing_observations(self):
        rows = [{"step": step, "loss": value}
                for step, value in ((20, 6), (40, 2), (1200, 9))]
        self.assertEqual(REPORT.trailing_mean(rows, steps=1000), [6, 4, 9])
        self.assertEqual(REPORT.trailing_mean(rows, points=2), [6, 4, 5.5])

    def test_insufficient_windows_are_not_reported_as_zero_improvement(self):
        self.assertIsNone(REPORT.compare_windows([{"step": 30000, "loss": 1}], 30000, 3000))

    def test_one_run_keeps_original_config_and_logs_without_csv_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output = Path(directory) / "run", Path(directory) / "report"
            run.mkdir()
            config = {"action_dim": 16, "state_dim": 0, "action_horizon": 16,
                      "micro_batch_size": 32, "grad_accum_steps": 2, "batch_size": 128,
                      "warmup_steps": 2000, "learning_rate": 0.0001, "seed": 4242}
            (run / "config.json").write_text(json.dumps(config, indent=2))
            (run / "log.jsonl").write_text('{"step": 30000, "loss": 0.02}\n')
            (run / "result.json").write_text('{"step": 30000, "reason": "num_steps"}\n')
            with mock.patch.object(REPORT, "plot_trend"):
                REPORT.generate(run, output)
                REPORT.generate(run, output)
            for name in ("config.json", "log.jsonl", "result.json"):
                self.assertEqual((run / name).read_bytes(), (output / name).read_bytes())
            self.assertEqual(list(output.rglob("*.csv")), [])
            self.assertEqual(len(list(output.glob("report.md"))), 1)

    def test_actual_logged_mae_is_reported_without_substituting_flow_mse(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output = Path(directory) / "run", Path(directory) / "report"
            run.mkdir()
            config = {"action_dim": 16, "state_dim": 0, "action_horizon": 16,
                      "micro_batch_size": 32, "grad_accum_steps": 2, "batch_size": 128,
                      "warmup_steps": 2000, "learning_rate": 0.0001, "seed": 4242}
            (run / "config.json").write_text(json.dumps(config))
            rows = []
            for step in (25000, 27000, 28000, 30000):
                rows.append({
                    "step": step, "loss": 0.02, "domains": {"trajectory": {
                        "eef8_xyz_prediction_mae": 0.012,
                        "eef8_quat_prediction_mae": 0.025,
                        "eef8_gripper_prediction_mae": 0.022,
                        "eef8_xyz_flow_mse": 9.0,
                    }},
                })
            text = "".join(json.dumps(row) + "\n" for row in rows)
            (run / "log.jsonl").write_text(text)
            (run / "validation.jsonl").write_text(text)
            with mock.patch.object(REPORT, "plot_trend"):
                summary = REPORT.generate(run, output)
            self.assertEqual(summary["logged_mae"]["xyz"]["last_value"], 0.012)
            self.assertEqual(summary["logged_mae"]["gripper"]["3000"]["drop_percent"], 0)
            report = (output / "report.md").read_text()
            self.assertIn("XYZ", report)
            self.assertIn("0.012000", report)
            self.assertIn("归一化坐标", report)
            self.assertNotIn("历史日志未记录XYZ/四元数MAE", report)

    def test_mae_checkpoint_from_another_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output = Path(directory) / "run", Path(directory) / "report"
            run.mkdir()
            output.mkdir()
            config = {"action_dim": 16, "state_dim": 0, "action_horizon": 16,
                      "micro_batch_size": 32, "grad_accum_steps": 2, "batch_size": 128,
                      "warmup_steps": 2000, "learning_rate": 0.0001, "seed": 4242}
            (run / "config.json").write_text(json.dumps(config))
            (run / "log.jsonl").write_text('{"step": 30000, "loss": 0.02}\n')
            (output / "mae.json").write_text(json.dumps({
                "checkpoints": [{"step": 30000, "checkpoint": str(run.parent / "other/checkpoints/checkpoint_030000.pt")}],
            }))
            with mock.patch.object(REPORT, "plot_trend"), self.assertRaisesRegex(ValueError, "different training run"):
                REPORT.generate(run, output)


if __name__ == "__main__":
    unittest.main()
