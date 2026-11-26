import subprocess
import sys
import unittest


class EvaluationImportsTest(unittest.TestCase):
    def test_policy_imports_without_lmdb(self):
        program = """
import sys

class NoLmdb:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "lmdb" or fullname.startswith("lmdb."):
            raise ModuleNotFoundError("No module named 'lmdb'", name=fullname)

sys.meta_path.insert(0, NoLmdb())
assert "lmdb" not in sys.modules
from juice.dataloader.trajectory.common import publication
from juice.model import inference
from evaluation.simulation.server import server_policy
assert "lmdb" not in sys.modules
"""
        result = subprocess.run([sys.executable, "-B", "-c", program],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
