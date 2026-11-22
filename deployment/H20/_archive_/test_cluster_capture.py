"""Tests for incremental, append-only H20 evaluation receipts. Last modified: 2026-11-16."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).parent))
from capture_cluster_full import append_receipts


class CaptureTest(unittest.TestCase):
    def test_only_complete_new_lines_are_appended_without_rewriting(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'attempts.jsonl'
            append_receipts(path, b'{"seed":1}\n{"seed":2')
            self.assertEqual(path.read_bytes(), b'{"seed":1}\n')
            append_receipts(path, b'{"seed":1}\n{"seed":2}\n')
            self.assertEqual(path.read_bytes(), b'{"seed":1}\n{"seed":2}\n')
            append_receipts(path, b'{"seed":1}\n{"seed":2}\n')
            self.assertEqual(path.read_bytes(), b'{"seed":1}\n{"seed":2}\n')
            with self.assertRaises(ValueError):
                append_receipts(path, b'{"seed":3}\n')
            self.assertEqual(path.read_bytes(), b'{"seed":1}\n{"seed":2}\n')


if __name__ == '__main__':
    unittest.main()
