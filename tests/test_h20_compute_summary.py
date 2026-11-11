import json
import tempfile
import unittest
from pathlib import Path

from training_submit.H20.optimization.summarize_compute_matrix import summarize


class H20ComputeSummaryTest(unittest.TestCase):
    def test_wall_time_and_throughput_include_between_step_overhead(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            rows = [
                {"step": step, "last_step_seconds": 4.0, "elapsed_seconds": step * 5.0,
                 "samples_seen": step * 512, "loss": 1.0, "grad_norm": 2.0}
                for step in range(1, 201)
            ]
            (run / "log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = summarize(run)
            window = result["windows"]["11-200"]
            self.assertEqual(window["step_seconds"]["mean"], 4.0)
            self.assertEqual(window["wall_seconds_per_step"], 5.0)
            self.assertEqual(window["wall_samples_per_second"], 102.4)
            self.assertTrue(result["loss_and_grad_finite"])

    def test_partial_window_has_no_wall_result(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "log.jsonl").write_text(json.dumps({
                "step": 11, "last_step_seconds": 4.0, "elapsed_seconds": 55.0,
                "samples_seen": 5632, "loss": 1.0, "grad_norm": 2.0,
            }) + "\n")
            window = summarize(run)["windows"]["11-200"]
            self.assertNotIn("wall_seconds_per_step", window)
            self.assertNotIn("wall_samples_per_second", window)


if __name__ == "__main__":
    unittest.main()
