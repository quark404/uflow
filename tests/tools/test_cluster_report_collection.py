import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / ".codex/skills/results-analysis/scripts/collect_cluster.py"
SPEC = importlib.util.spec_from_file_location("cluster_report_collection", SCRIPT)
COLLECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COLLECT)


class ClusterReportCollectionTests(unittest.TestCase):
    def test_collection_copies_only_selected_analysis_files_and_records_hashes(self):
        root = "http://example.test/job/"
        responses = {
            root: b'<a href="../">parent</a><a href="output/">output</a><a href="tboardlog/">events</a>',
            root + "output/": b'<a href="../">parent</a><a href="juice_train/">train</a>',
            root + "output/juice_train/": b'<a href="../">parent</a><a href="run/">run</a>',
            root + "output/juice_train/run/": (
                b'<a href="../">parent</a><a href="config.json">config</a>'
                b'<a href="log.jsonl">log</a><a href="checkpoints/">checkpoints</a>'
                b'<a href="https://elsewhere.test/secret">external</a>'
            ),
            root + "tboardlog/": b'<a href="../">parent</a><a href="run/">run</a>',
            root + "tboardlog/run/": b'<a href="../">parent</a><a href="events.out.tfevents.1">event</a>',
            root + "output/juice_train/run/config.json": b'{"num_steps": 1}',
            root + "output/juice_train/run/log.jsonl": b'{"step": 1, "loss": 1}\n',
            root + "tboardlog/run/events.out.tfevents.1": b"event",
        }
        job = SimpleNamespace(job_id="job", job_name="job-name", cluster="cluster", queue_name="queue",
                              status="Succeeded", created_at="a", start_time="b", finish_time="c",
                              resource_summary={"gpu": 2})
        api = SimpleNamespace(get_job=lambda job_id: job,
                              rest_fallback=SimpleNamespace(get_job_log_payload=lambda job_id: {
                                  "output": root + "output"}))
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "snapshot"
            with mock.patch.object(COLLECT, "urlopen", side_effect=lambda url, timeout: io.BytesIO(responses[url])):
                result = COLLECT.collect(api, "job", snapshot)
            self.assertEqual((snapshot / "tensorboard/events.out.tfevents.1").read_bytes(), b"event")
            self.assertEqual(result["files"]["config.json"]["sha256"],
                             hashlib.sha256(responses[root + "output/juice_train/run/config.json"]).hexdigest())
            self.assertEqual(result["tensorboard_event_count"], 1)
            self.assertIn("validation.jsonl", result["missing_files"])
            self.assertFalse((snapshot / "checkpoints").exists())
            with self.assertRaises(FileExistsError):
                COLLECT.collect(api, "job", snapshot)

    def test_multiple_runs_require_explicit_selection(self):
        entries = {"first": ("http://example.test/first/", True),
                   "second": ("http://example.test/second/", True)}
        with self.assertRaisesRegex(ValueError, "--run-name"):
            COLLECT.select_run(entries)
        self.assertEqual(COLLECT.select_run(entries, "second")[0], "second")
        with self.assertRaisesRegex(ValueError, "not present"):
            COLLECT.select_run(entries, "missing")


if __name__ == "__main__":
    unittest.main()
