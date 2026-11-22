"""Cleanup of owned simulator process groups. Last modified: 2026-11-22."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from evaluation.simulation.runners.process import _identity, stop_process_tree


def running(pid):
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"


class ProcessCleanupTest(unittest.TestCase):
    def test_exited_process_during_proc_read(self):
        with mock.patch.object(Path, "read_text", side_effect=ProcessLookupError(3, "No such process")):
            self.assertIsNone(_identity(123))

    @unittest.skipUnless(sys.platform == "linux", "process-tree cleanup uses Linux procfs")
    def test_refuses_to_signal_a_shared_process_group(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            with self.assertRaisesRegex(ValueError, "separately owned session"):
                stop_process_tree(process)
            self.assertIsNone(process.poll())
        finally:
            process.terminate()
            process.wait()

    @unittest.skipUnless(sys.platform == "linux", "process-tree cleanup uses Linux procfs")
    def test_terminates_detached_grandchild_as_well_as_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / "child.pid"
            program = (
                "import subprocess,sys,time; "
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
                "start_new_session=True); "
                "open(sys.argv[1],'w').write(str(child.pid)); time.sleep(60)"
            )
            parent = subprocess.Popen([sys.executable, "-c", program, str(pidfile)],
                                      start_new_session=True)
            child = None
            try:
                deadline = time.monotonic() + 5
                while not pidfile.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                child = int(pidfile.read_text())
                stop_process_tree(parent, timeout=1)
                deadline = time.monotonic() + 5
                while running(child) and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertIsNotNone(parent.poll())
                self.assertFalse(running(child))
            finally:
                stop_process_tree(parent, timeout=1)
                if child and running(child):
                    os.kill(child, 9)


if __name__ == "__main__":
    unittest.main()
