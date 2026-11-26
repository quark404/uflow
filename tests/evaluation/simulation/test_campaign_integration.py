"""Multi-process campaign integration without GPU or SAPIEN. Last modified: 2026-11-25."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from evaluation.simulation.runners.process import _descendants, _identity, stop_process_tree


class CampaignIntegrationTest(unittest.TestCase):
    def test_startup_failure_includes_tail_of_server_log(self):
        from evaluation.simulation.runners.campaign import _ready

        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "server.log"
            log_path.write_text("early debug line\n" + "x" * 9000 + "\nModel initialization failed\n")
            process = SimpleNamespace(poll=lambda: 1, returncode=1)
            with self.assertRaisesRegex(RuntimeError, "Model initialization failed") as error:
                _ready(process, 41237, time.monotonic() + 30, log_path)
            self.assertIn(str(log_path), str(error.exception))
            self.assertNotIn("early debug line", str(error.exception))

    def command(self, root, *extra):
        return [sys.executable, "-u", "-m", "tests.evaluation.simulation.mock_campaign",
                "--root", str(root), *extra]

    @contextmanager
    def campaign(self, root, *extra):
        process = subprocess.Popen(self.command(root, *extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, start_new_session=True)
        try:
            yield process
        finally:
            stop_process_tree(process)
            process.stdout.close()

    def run_campaign(self, root, *extra, timeout):
        with self.campaign(root, *extra) as process:
            output, _ = process.communicate(timeout=timeout)
            return subprocess.CompletedProcess(process.args, process.returncode, output, "")

    def test_incomplete_campaign_exits_nonzero_and_preserves_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            (Path(directory) / "release").touch()
            result = self.run_campaign(root, timeout=60)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual((summary["completed"], summary["total"], summary["env_error"]), (7, 8, 1))
            self.assertEqual(summary["status"], "incomplete")

    def test_interruption_resume_and_process_reaping(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "run"
            with self.campaign(root) as process:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    receipts = list(root.glob("receipts/*/*.json"))
                    statuses = {json.loads(path.read_text())["status"] for path in receipts}
                    if {"success", "policy_fail", "env_error"} <= statuses and (parent / "pids").exists():
                        children = _descendants(process.pid)
                        break
                    if process.poll() is not None:
                        self.fail(process.stdout.read())
                    time.sleep(0.1)
                else:
                    self.fail("mock campaign did not reach mixed statuses")
                duplicate = self.run_campaign(root, "--resume", timeout=30)
                self.assertNotEqual(duplicate.returncode, 0)
                self.assertIn("another controller is running", duplicate.stdout)
                process.send_signal(signal.SIGTERM)
                output, _ = process.communicate(timeout=30)
                self.assertNotEqual(process.returncode, 0, output)
                for pid, identity in children.items():
                    self.assertNotEqual(_identity(pid), identity, f"process {pid} survived")
                for pid in (parent / "pids").read_text().splitlines():
                    self.assertIsNone(_identity(int(pid)), f"server descendant {pid} survived")
                interrupted = json.loads((root / "summary.json").read_text())
                self.assertEqual((interrupted["success"], interrupted["completed"], interrupted["env_error"]),
                                 (1, 2, 1))
                self.assertEqual(len((parent / "pids").read_text().splitlines()), 4)
                (parent / "release").touch()
                result = self.run_campaign(root, "--resume", timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                summary = json.loads((root / "summary.json").read_text())
                self.assertEqual((summary["success"], summary["completed"], summary["total"]), (7, 8, 8))
                self.assertEqual(summary["env_error"], 0)
                self.assertIsNone(summary["official_success_rate"])
                attempts = [int(value) for value in (parent / "attempts").read_text().splitlines()]
                self.assertEqual(attempts.count(0), 1)
                self.assertEqual(attempts.count(1), 1)
                self.assertEqual(attempts.count(2), 2)
                self.assertTrue(all(attempts.count(seed) in (1, 2) for seed in range(3, 8)))
                receipt_paths = list(root.glob("receipts/*/*.json"))
                self.assertEqual(len(receipt_paths), 9)
                self.assertGreaterEqual(len({path.parent.name for path in receipt_paths}), 2)

    def test_timeout_and_exception_reap_detached_campaign_processes(self):
        for failure in ("timeout", "exception"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "run"
                children = {}
                exception = subprocess.TimeoutExpired if failure == "timeout" else RuntimeError
                with self.assertRaises(exception):
                    with self.campaign(root) as process:
                        deadline = time.monotonic() + 60
                        while time.monotonic() < deadline:
                            receipts = list(root.glob("receipts/*/*.json"))
                            statuses = {json.loads(path.read_text())["status"] for path in receipts}
                            if {"success", "policy_fail", "env_error"} <= statuses:
                                children = _descendants(process.pid)
                                if len(children) >= 8:
                                    break
                            if process.poll() is not None:
                                self.fail(process.stdout.read())
                            time.sleep(0.1)
                        else:
                            self.fail("mock campaign did not start its detached workers and servers")
                        if failure == "timeout":
                            process.communicate(timeout=0.01)
                        else:
                            raise RuntimeError("forced test failure")
                self.assertIsNotNone(process.poll())
                for pid, identity in children.items():
                    self.assertNotEqual(_identity(pid), identity, f"process {pid} survived {failure}")

    def test_cached_retries_then_expert_checked_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            result = self.run_campaign(root, "--mode", "hwm_fallback", timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual((summary["success"], summary["completed"], summary["total"]), (2, 2, 2))
            receipts = [json.loads(path.read_text()) for path in root.glob("receipts/*/*.json")]
            self.assertEqual({row["actual_seed"] for row in receipts}, {13, 100000})
            self.assertTrue(all(row["planned_seed"] == row["seed"]
                                and row["model_seed"] == row["actual_seed"] for row in receipts))
            inference_seeds = [int(value) for value in (Path(directory) / "inference_seeds").read_text().splitlines()]
            self.assertEqual(set(inference_seeds), {row["model_seed"] for row in receipts})
            attempts = [int(value) for value in (Path(directory) / "attempts").read_text().splitlines()]
            self.assertEqual(attempts.count(12), 4)
            self.assertEqual(attempts.count(13), 1)
            self.assertEqual(attempts.count(100000), 1)

    def test_random_stream_is_identical_on_two_server_processes(self):
        from deployment.model_server.protocol import PolicyConnection
        from evaluation.simulation.runners.campaign import _ports, _ready
        with tempfile.TemporaryDirectory() as directory:
            ports = _ports(2)
            servers, logs = [], []
            try:
                for port in ports:
                    log_path = Path(directory) / f"server-{port}.log"
                    with log_path.open("w") as log:
                        servers.append(subprocess.Popen(
                            [sys.executable, "-u", "-m", "tests.evaluation.simulation.mock_server",
                             "--host", "127.0.0.1", "--port", str(port)],
                            env={**os.environ, "UFLOW_MOCK_ROOT": directory},
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
                    logs.append(log_path)
                for server, port, log_path in zip(servers, ports, logs):
                    _ready(server, port, time.monotonic() + 30, log_path)
                values = []
                for port in reversed(ports):
                    connection = PolicyConnection("127.0.0.1", port)
                    try:
                        values.append(connection.predict_action(
                            {"examples": [{}], "episode_seed": 1234, "replan_idx": 7})["data"]["value"])
                    finally:
                        connection.close()
                self.assertEqual(*values)
            finally:
                for server in servers:
                    stop_process_tree(server)


if __name__ == "__main__":
    unittest.main()
