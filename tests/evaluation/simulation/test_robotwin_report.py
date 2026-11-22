"""RoboTwin campaign Markdown reporting. Last modified: 2026-11-22."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation.simulation.core.report import render_report


class RobotwinReportTests(unittest.TestCase):
    def test_campaign_cli_reports_both_denominators_without_extrapolation(self):
        report = {
            "success": 1, "completed": 2, "total": 4, "env_error": 1, "execution_error": 0,
            "success_over_completed": 0.5, "completed_over_total": 0.5, "status": "incomplete",
            "official_success_rate": None,
            "groups": {
                "demo_clean/bottle": {"success": 1, "completed": 2, "total": 4, "env_error": 1,
                                      "success_over_completed": 0.5, "completed_over_total": 0.5},
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "summary.json"
            path.write_text(json.dumps(report))
            subprocess.run([sys.executable, "-m", "evaluation.simulation", "report", str(path)], check=True)
            rendered = path.with_suffix(".md").read_text()
        self.assertIn("成功 / 已完成：1 / 2", rendered)
        self.assertIn("已完成 / 总数：2 / 4", rendered)
        self.assertIn("正式成功率：未完成", rendered)
        self.assertIn("env_error：1", rendered)
        self.assertIn("| demo_clean | bottle | 1 / 2 | 2 / 4 |", rendered)

    def test_incomplete_groups_do_not_produce_success_rates(self):
        report = {
            "planned": 4, "completed": 3, "successes": 2, "success_rate": None,
            "groups": {
                "demo_clean/bottle": {"target": 2, "completed": 2, "successes": 2, "success_rate": 1.0},
                "demo_randomized/bottle": {"target": 2, "completed": 1, "successes": 0, "success_rate": None},
            },
        }
        rendered = render_report(report)
        self.assertIn("2 / 3 / 4", rendered)
        self.assertIn("| bottle | 2 / 3 / 4 | 未完成 |", rendered)
        self.assertIn("| demo_clean | bottle | 2 / 2 / 2 | 100.00% |", rendered)
        self.assertIn("| demo_randomized | bottle | 0 / 1 / 2 | 未完成 |", rendered)

    def test_cli_writes_complete_rates_from_summary_json(self):
        report = {
            "planned": 4, "completed": 4, "successes": 3, "success_rate": 0.75,
            "groups": {
                "demo_clean/bottle": {"target": 2, "completed": 2, "successes": 2, "success_rate": 1.0},
                "demo_randomized/bottle": {"target": 2, "completed": 2, "successes": 1, "success_rate": 0.5},
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "summary.json"
            path.write_text(json.dumps(report))
            subprocess.run([sys.executable, "-m", "evaluation.simulation.core.report", str(path)],
                           check=True)
            rendered = path.with_suffix(".md").read_text()
        self.assertIn("| bottle | 3 / 4 / 4 | 75.00% |", rendered)
        self.assertIn("整体成功率：75.00%", rendered)

    def test_historical_summary_is_supported(self):
        report = {
            "planned": 2, "completed": 2, "successes": 1, "overall_success_rate": 0.5,
            "tasks": {"demo_clean/bottle": {"planned": 2, "completed": 2, "successes": 1, "success_rate": 0.5}},
        }
        self.assertIn("| bottle | 1 / 2 / 2 | 50.00% |", render_report(report))


if __name__ == "__main__":
    unittest.main()
