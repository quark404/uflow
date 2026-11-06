"""Behavioral tests for sparse log analysis and evidence-preserving failure modes."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from summarize_logs import load_records, summarize, window_comparison


class SummaryTests(unittest.TestCase):
    def test_sparse_observations_are_not_relabelled_as_optimizer_steps(self):
        records = [{"step": index * 100, "loss": 1 / index} for index in range(1, 51)]
        report = summarize(records, ("loss",), 20, 100)
        self.assertEqual(report["early_late"]["early"]["step_range"], [100, 2000])
        self.assertEqual(report["early_late"]["late"]["step_range"], [3100, 5000])
        self.assertEqual(report["post_warmup_early_late"]["early"]["step_range"], [200, 2100])

    def test_overlapping_windows_have_no_reduction_claim(self):
        records = [{"step": index, "loss": 1.0} for index in range(30)]
        result = window_comparison(records, ("loss",), 20)
        self.assertFalse(result["disjoint_full_windows"])
        self.assertEqual(result["reductions_percent"], {})

    def test_nonfinite_values_are_visible_and_block_window_reductions(self):
        records = [{"step": index, "loss": 1.0} for index in range(40)]
        records[0]["loss"] = float("nan")
        report = summarize(records, ("loss",), 20, 0)
        self.assertEqual(report["nonfinite_metrics"], [{"step": 0, "metric": "loss"}])
        self.assertNotIn("loss", report["early_late"]["reductions_percent"])
        json.dumps(report, allow_nan=False)

    def test_duplicate_and_reset_steps_fail_instead_of_silently_merging_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "log.jsonl"
            for steps in ((1, 1), (100, 2)):
                path.write_text("\n".join(json.dumps({"step": step, "loss": 1}) for step in steps))
                with self.assertRaisesRegex(ValueError, "Duplicate or decreasing"):
                    load_records(path)

    def test_prefix_events_and_truncated_tail_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "console.log"
            path.write_text('startup\n{"event":"checkpoint_saved","step":100}\n'
                            'rank0: {"step":100,"loss":0.5} trailing text\n{"step":200,"loss":')
            records, evidence = load_records(path)
            self.assertEqual(records, [{"step": 100, "loss": 0.5}])
            self.assertEqual(evidence["malformed_json_line_numbers"], [4])

    def test_validation_events_are_not_mixed_into_training_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "console.log"
            training = [{"step": 100, "loss": 0.5}, {"step": 200, "loss": 0.4}]
            events = [training[0], {"event": "validation", "step": 100, "loss": 0.7},
                      training[1], {"event": "validation", "step": 200, "loss": 0.6}]
            for content in (json.dumps(events), "\n".join(json.dumps(record) for record in events)):
                path.write_text(content)
                records, evidence = load_records(path)
                self.assertEqual(records, training)
                self.assertEqual(evidence["ignored_validation_records"], 2)
            path.write_text(json.dumps(events[1]))
            with self.assertRaisesRegex(ValueError, "No step-indexed loss"):
                load_records(path)

    def test_cli_filters_exact_steps_and_excludes_secrets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log, config, output = root / "metrics.json", root / "config.json", root / "summary.json"
            log.write_text(json.dumps([{"step": index * 100, "loss": index, "samples_seen": index * 3200,
                                        "elapsed_seconds": index * 200} for index in range(1, 51)]))
            config.write_text(json.dumps({"batch_size": 32, "warmup_steps": 100, "api_key": "do-not-export"}))
            command = [sys.executable, str(Path(__file__).with_name("summarize_logs.py")),
                       "--log", str(log), "--config", str(config), "--metrics", "loss",
                       "--step-min", "1000", "--step-max", "4900", "--output", str(output)]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output.read_text())
            self.assertEqual(report["selection"]["step_range"], [1000, 4900])
            self.assertEqual(report["selection"]["observations"], 40)
            self.assertEqual(report["config"], {"batch_size": 32, "warmup_steps": 100})
            self.assertNotIn("do-not-export", output.read_text())
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)

    def test_cli_suppresses_throughput_across_clock_reset_and_handles_nonfinite_exposure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log, output = root / "metrics.json", root / "summary.json"
            log.write_text(json.dumps([{"step": 1, "loss": 1, "elapsed_seconds": 200},
                                       {"step": 2, "loss": 0.5, "elapsed_seconds": 100},
                                       {"step": 3, "loss": 0.4, "elapsed_seconds": 500,
                                        "samples_seen": float("inf")}]))
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("summarize_logs.py")),
                 "--log", str(log), "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output.read_text())
            self.assertIn("elapsed_warning", report)
            self.assertNotIn("recent_elapsed_seconds_per_step", report)
            self.assertNotIn("last_samples_seen", report)
            self.assertEqual(report["nonfinite_metrics"], [{"step": 3, "metric": "samples_seen"}])


if __name__ == "__main__":
    unittest.main()
