"""Tests for incomplete-safe RoboTwin suite aggregation. Last modified: 2026-11-16."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from summarize_cluster_full import summarize


class SummaryTest(unittest.TestCase):
    def test_incomplete_or_error_never_becomes_a_full_score(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(10))}]
        rows = [dict(mode='demo_clean', task='x', offset=i, seed=i, status='complete', success=True,
                     gpu_shard=i // 4, worker=i % 4) for i in range(9)]
        report = summarize(plan, rows)
        self.assertEqual(report['completed'], 9)
        self.assertEqual(report['missing'], 1)
        self.assertIsNone(report['overall_success_rate'])
        rows.append(dict(mode='demo_clean', task='x', offset=9, seed=9, status='execution_error', success=None,
                         gpu_shard=2, worker=1))
        report = summarize(plan, rows)
        self.assertEqual(report['execution_errors'], 1)
        self.assertEqual(report['missing'], 0)
        self.assertIsNone(report['overall_success_rate'])
        rows[-1].update(status='complete', success=False)
        self.assertEqual(summarize(plan, rows)['overall_success_rate'], .9)

    def test_duplicate_and_wrong_shard_are_rejected(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(10))}]
        row = dict(mode='demo_clean', task='x', offset=0, seed=0, status='complete', success=True,
                   gpu_shard=0, worker=0)
        with self.assertRaises(ValueError):
            summarize(plan, [row, row])
        with self.assertRaises(ValueError):
            summarize(plan, [{**row, 'worker': 1}])

    def test_assignment_uses_global_index_not_per_task_offset(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(10))},
                {'mode': 'demo_clean', 'task': 'y', 'seeds': list(range(10))}]
        row = dict(mode='demo_clean', task='y', offset=0, seed=0, status='complete', success=True,
                   gpu_shard=2, worker=2)
        self.assertEqual(summarize(plan, [row])['completed'], 1)
        with self.assertRaises(ValueError):
            summarize(plan, [{**row, 'gpu_shard': 0}])

    def test_historical_five_worker_receipts_can_still_be_checked(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(10))}]
        row = dict(mode='demo_clean', task='x', offset=9, seed=9, status='complete', success=True,
                   gpu_shard=1, worker=4)
        self.assertEqual(summarize(plan, [row], workers_per_gpu=5)['completed'], 1)
        with self.assertRaises(ValueError):
            summarize(plan, [row], workers_per_gpu=4)

    def test_resume_combines_old_complete_results_without_duplicates(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(2))}]
        old = [dict(mode='demo_clean', task='x', offset=0, seed=0, status='complete', success=True,
                    gpu_shard=0, worker=0)]
        new = [dict(mode='demo_clean', task='x', offset=1, seed=1, status='complete', success=False,
                    gpu_shard=0, worker=1)]
        report = summarize(plan, new, previous_completed=old)
        self.assertEqual(report['completed'], 2)
        self.assertEqual(report['overall_success_rate'], .5)
        with self.assertRaises(ValueError):
            summarize(plan, new + old, previous_completed=old)


if __name__ == '__main__':
    unittest.main()
