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

    def test_full_run_phases_include_zero_and_do_not_fill_missing_windows(self):
        rows = [{"step": step, "loss": value}
                for step, value in ((0, 10), (5000, 8), (10000, 6), (60000, 2))]
        phases = REPORT.phase_means(rows, 60000)
        self.assertEqual(len(phases), 12)
        self.assertEqual((phases[0]["mean"], phases[0]["points"]), (9, 2))
        self.assertEqual((phases[1]["mean"], phases[1]["points"]), (6, 1))
        self.assertEqual((phases[2]["mean"], phases[2]["points"]), (None, 0))
        self.assertEqual((phases[-1]["mean"], phases[-1]["points"]), (2, 1))

    def test_report_contains_full_run_phases_and_separate_modality_conclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output = Path(directory) / "run", Path(directory) / "report"
            run.mkdir()
            (run / "config.json").write_text('{"warmup_steps": 5000}')
            train = [{"step": step, "loss": 1, "loss_A": 61 - step / 1000}
                     for step in range(1000, 60001, 1000)]
            validation = [{"step": step, "loss": 1, "domains": {
                "trajectory": {"loss_A": 61 - step / 1000},
                "vqa": {"loss_A": 122 - step / 500}}}
                for step in range(1000, 60001, 1000)]
            for name, rows in (("log.jsonl", train), ("validation.jsonl", validation)):
                (run / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
            with mock.patch.object(REPORT, "plot_trend"):
                summary = REPORT.generate(run, output)
            text = (output / "report.md").read_text()
            self.assertIn("全程趋势", text)
            self.assertIn("分阶段", text)
            self.assertIn("0–5000", text)
            self.assertIn("25000–30000", text)
            self.assertIn("55000–60000", text)
            self.assertIn("validation/trajectory/loss_A", text)
            self.assertIn("validation/vqa/loss_A", text)
            self.assertIn("末5k", text)
            self.assertEqual(summary["trends"]["train/loss_A"]["phases"][0]["mean"], 58)
            self.assertEqual(summary["trends"]["validation/vqa/loss_A"]["phases"][-1]["mean"], 6)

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

    def test_logged_mae_is_retained_in_summary_but_not_in_report(self):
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
            self.assertNotIn("MAE", report)
            self.assertNotIn("0.012000", report)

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

    def test_all_recorded_metrics_are_plotted_but_report_only_covers_modality_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output = Path(directory) / "run", Path(directory) / "report"
            run.mkdir()
            config = {"action_dim": 16, "state_dim": 0, "action_horizon": 16,
                      "micro_batch_size": 32, "grad_accum_steps": 2, "batch_size": 128,
                      "warmup_steps": 2, "learning_rate": 0.0001, "seed": 4242}
            (run / "config.json").write_text(json.dumps(config))
            train = [{"step": step, "loss": value, "loss_A": value / 2, "lr": 0.0001}
                     for step, value in ((1000, 4), (2000, 3), (3000, 2), (4000, 1))]
            validation = [{"step": step, "loss": value,
                           "domains": {"trajectory": {"loss_task_action_policy": value / 2,
                                                       "eef8_xyz_prediction_mae": value / 4}}}
                          for step, value in ((1000, 4), (2000, 3), (3000, 2), (4000, 1))]
            for name, rows in (("log.jsonl", train), ("validation.jsonl", validation)):
                (run / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
            summary = REPORT.generate(run, output)
            for name in ("train/loss", "train/loss_A", "optim/lr",
                         "validation/loss", "validation/trajectory/loss_task_action_policy",
                         "validation/trajectory/eef8_xyz_prediction_mae"):
                self.assertIn(name, summary["trends"])
                self.assertTrue((output / summary["trends"][name]["plot"]).is_file(), name)
            text = (output / "report.md").read_text()
            self.assertIn(summary["trends"]["train/loss_A"]["plot"], text)
            for name in ("train/loss", "optim/lr", "validation/loss",
                         "validation/trajectory/loss_task_action_policy",
                         "validation/trajectory/eef8_xyz_prediction_mae"):
                self.assertNotIn(summary["trends"][name]["plot"], text)
            self.assertEqual(summary["trends"]["train/loss_A"]["source"], "log.jsonl")
            self.assertEqual(summary["trends"]["validation/loss"]["source"], "validation.jsonl")
            self.assertFalse((output / "trend.png").exists())

    def test_report_includes_real_modality_tags_and_marks_missing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output, events = (Path(directory) / name for name in ("run", "report", "events"))
            run.mkdir()
            config = {"warmup_steps": 1}
            (run / "config.json").write_text(json.dumps(config))
            train = [{"step": step, "loss": 1, "loss_A": 0.5, "loss_L": 0.4, "loss_V": 0.3}
                     for step in range(1000, 12001, 1000)]
            (run / "log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in train))
            from torch.utils.tensorboard import SummaryWriter
            with SummaryWriter(str(events)) as writer:
                for step in range(1000, 12001, 1000):
                    writer.add_scalar("validation/loss_A", 0.5, step)
                    writer.add_scalar("validation/loss_V", 0.3, step)
                    writer.add_scalar("validation/image_text/loss_L", 0.4, step)
                    writer.add_scalar("validation/image_text/loss_V", 0.2, step)
                    writer.add_scalar("other/scalar", 1, step)
            with mock.patch.object(REPORT, "plot_trend") as plot:
                summary = REPORT.generate(run, output, event_dir=events)
            text = (output / "report.md").read_text()
            for tag in ("train/loss_A", "train/loss_L", "train/loss_V", "validation/loss_A",
                        "validation/loss_V", "validation/image_text/loss_L",
                        "validation/image_text/loss_V"):
                self.assertIn(tag, text)
                self.assertIn(summary["trends"][tag]["plot"], text)
            self.assertIn("other/scalar", summary["trends"])
            self.assertNotIn("other/scalar", text)
            self.assertEqual(plot.call_count, len(summary["trends"]))

    def test_validation_log_fallback_uses_original_domain_tags(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output = Path(directory) / "run", Path(directory) / "report"
            run.mkdir()
            (run / "config.json").write_text('{"warmup_steps": 1}')
            (run / "log.jsonl").write_text('{"step": 1000, "loss": 1, "loss_A": 0.3}\n')
            validation = {"step": 1000, "loss": 1, "domains": {
                "trajectory": {"loss_target_A": 0.2, "loss_target_V": 0.3},
                "vqa": {"loss_target_L": 0.4},
            }}
            (run / "validation.jsonl").write_text(json.dumps(validation) + "\n")
            with mock.patch.object(REPORT, "plot_trend"):
                REPORT.generate(run, output)
            text = (output / "report.md").read_text()
            for tag in ("validation/trajectory/loss_target_A", "validation/trajectory/loss_target_V",
                        "validation/vqa/loss_target_L"):
                self.assertIn(tag, text)
            self.assertIn("未记录", text)

    def test_domain_loss_does_not_duplicate_its_log_fallback(self):
        names = ("validation/trajectory/loss_V", "validation/trajectory/loss_target_V",
                 "validation/vqa/loss_V", "validation/vqa/loss_target_V")
        rows = [{"domains": {"vqa": {"rows_caption_joint": 1}}}]
        selected = [tag for _, tag in REPORT.report_tags(dict.fromkeys(names), rows)]
        self.assertIn("validation/trajectory/loss_V", selected)
        self.assertIn("validation/vqa/loss_V", selected)
        self.assertNotIn("validation/trajectory/loss_target_V", selected)
        self.assertNotIn("validation/vqa/loss_target_V", selected)

    def test_events_are_preferred_and_missing_tags_fall_back_to_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output, events = (Path(directory) / name for name in ("run", "report", "events"))
            run.mkdir()
            config = {"action_dim": 16, "state_dim": 0, "action_horizon": 16,
                      "micro_batch_size": 32, "grad_accum_steps": 2, "batch_size": 128,
                      "warmup_steps": 2, "learning_rate": 0.0001, "seed": 4242}
            (run / "config.json").write_text(json.dumps(config))
            (run / "log.jsonl").write_text('{"step": 1000, "loss": 9, "loss_A": 3}\n')
            (run / "validation.jsonl").write_text('{"step": 1000, "loss": 5}\n')
            from torch.utils.tensorboard import SummaryWriter
            with SummaryWriter(str(events)) as writer:
                writer.add_scalar("train/loss", 2, 1000)
                writer.add_scalar("validation/loss", 4, 1000)
                writer.add_scalar("train/tensor_metric", 7, 1000, new_style=True)
            with mock.patch.object(REPORT, "plot_trend"):
                summary = REPORT.generate(run, output, event_dir=events)
            self.assertEqual(summary["trends"]["train/loss"]["last_value"], 2)
            self.assertEqual(summary["trends"]["train/loss"]["source"], "tensorboard")
            self.assertEqual(summary["trends"]["train/loss_A"]["source"], "log.jsonl")
            self.assertEqual(summary["trends"]["validation/loss"]["last_value"], 4)
            self.assertEqual(summary["trends"]["train/tensor_metric"]["last_value"], 7)

    def test_identical_event_duplicates_are_collapsed_but_conflicts_fail(self):
        from torch.utils.tensorboard import SummaryWriter
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory)
            with SummaryWriter(str(events)) as writer:
                writer.add_scalar("startup/ready", 1, 0)
                writer.add_scalar("startup/ready", 1, 0)
            self.assertEqual(REPORT.event_trends(events)["startup/ready"]["rows"], [{"step": 0, "loss": 1.0}])
            with SummaryWriter(str(events)) as writer:
                writer.add_scalar("startup/ready", 2, 0)
            with self.assertRaisesRegex(ValueError, "duplicate/resumed"):
                REPORT.event_trends(events)

    def test_event_directory_is_resolved_when_container_path_is_not_mounted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, output, events = root / "smoke", root / "report", root / "tensorboard/smoke"
            run.mkdir()
            config = {"action_dim": 16, "state_dim": 0, "action_horizon": 16,
                      "micro_batch_size": 32, "grad_accum_steps": 2, "batch_size": 128,
                      "warmup_steps": 2, "learning_rate": 0.0001, "seed": 4242,
                      "run_name": "smoke", "tensorboard_dir": "/unmounted/container/path"}
            (run / "config.json").write_text(json.dumps(config))
            from torch.utils.tensorboard import SummaryWriter
            with SummaryWriter(str(events)) as writer:
                writer.add_scalar("train/loss", 2, 1000)
            with mock.patch.object(REPORT, "plot_trend"):
                summary = REPORT.generate(run, output)
            self.assertEqual(summary["event_directory"], str(events))
            self.assertEqual(summary["trends"]["train/loss"]["source"], "tensorboard")

    def test_zero_baseline_and_missing_validation_do_not_claim_improvement(self):
        rows = [{"step": step, "loss": 0} for step in (1000, 2000, 3000, 4000)]
        result = REPORT.compare_windows(rows, 4000, 2000)
        self.assertIsNone(result["drop_percent"])

    def test_regeneration_removes_only_previous_generated_stale_trends(self):
        with tempfile.TemporaryDirectory() as directory:
            run, output = Path(directory) / "run", Path(directory) / "report"
            run.mkdir()
            (output / "trends/train").mkdir(parents=True)
            (output / "trends/train/stale.png").write_bytes(b"old")
            (output / "trends/train/unrelated.png").write_bytes(b"keep")
            (output / "summary.json").write_text(json.dumps({
                "trends": {"train/stale": {"plot": "trends/train/stale.png"}},
            }))
            config = {"action_dim": 16, "state_dim": 0, "action_horizon": 16,
                      "micro_batch_size": 32, "grad_accum_steps": 2, "batch_size": 128,
                      "warmup_steps": 2, "learning_rate": 0.0001, "seed": 4242}
            (run / "config.json").write_text(json.dumps(config))
            (run / "log.jsonl").write_text('{"step": 1000, "loss": 1}\n')
            with mock.patch.object(REPORT, "plot_trend"):
                REPORT.generate(run, output)
            self.assertFalse((output / "trends/train/stale.png").exists())
            self.assertTrue((output / "trends/train/unrelated.png").exists())

    def test_discontinuous_steps_are_separate_segments(self):
        rows = [{"step": step, "loss": 1.0} for step in (20, 40, 60, 1200, 1220)]
        self.assertEqual([[row["step"] for row in segment] for segment in REPORT.segments(rows)],
                         [[20, 40, 60], [1200, 1220]])


if __name__ == "__main__":
    unittest.main()
