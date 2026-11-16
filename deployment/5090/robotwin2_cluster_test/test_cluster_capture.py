"""Tests for incremental, append-only H20 evaluation receipts. Last modified: 2026-11-16."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).parent))
from capture_cluster_full import append_receipts
from resume_cluster_full import audit_error_attempts, reconcile


class CaptureTest(unittest.TestCase):
    def test_error_audit_rejects_unrecorded_completion_and_missing_started_log(self):
        error = dict(mode='demo_clean', task='x', offset=0, seed=10,
                     status='execution_error', success=None)
        snapshots = [dict(gpu_shard=0, worker=0, after={'attempts': [error]})]
        self.assertEqual(audit_error_attempts(snapshots, lambda *args: (200, 'step: 1 / 400')), 1)
        with self.assertRaises(ValueError):
            audit_error_attempts(snapshots, lambda *args: (200, '[EPISODE_DONE] episode=1/1'))
        with self.assertRaises(ValueError):
            audit_error_attempts(snapshots, lambda *args: (404, '') if args[-1] == 'native'
                                 else (200, '[1/1] demo_clean/x'))
        self.assertEqual(audit_error_attempts(snapshots, lambda *args: (404, '') if args[-1] == 'native'
                                             else (200, 'handshake timeout')), 1)

    def test_resume_reconciles_old_receipts_and_rejects_unrecorded_done(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': [10, 11]}]
        completed = dict(mode='demo_clean', task='x', offset=0, seed=10,
                         status='complete', success=True)
        current = dict(mode='demo_clean', task='x', offset=1, seed=11)
        snapshots = [
            dict(gpu_shard=0, worker=0, before={'attempts': [completed]},
                 after={'attempts': [completed], 'status': {'status': 'complete'}}),
            dict(gpu_shard=0, worker=1, before={'attempts': []},
                 after={'attempts': [], 'status': {'status': 'running_episode', 'current': current},
                        'native_http': 200, 'native_markers': ['step: 1 / 400']}),
        ]
        result = reconcile(plan, snapshots)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['seed'], 10)
        snapshots[1]['after']['native_markers'].append('[EPISODE_DONE] episode=1/1')
        with self.assertRaises(ValueError):
            reconcile(plan, snapshots)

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
