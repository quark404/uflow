"""Tests for fixed 50x100x2 H20 sharding. Last modified: 2026-11-16."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_cluster_full as full


class FullShardTest(unittest.TestCase):
    def test_ten_workers_are_disjoint_and_cover_every_seed(self):
        plan = [{'mode': mode, 'task': f'task{task}', 'seeds': list(range(100))}
                for mode in ('demo_clean', 'demo_randomized') for task in range(50)]
        partitions = [full.partition(plan, gpu, worker) for gpu in range(2) for worker in range(5)]
        self.assertEqual([len(part) for part in partitions], [1000] * 10)
        assigned = [(j['mode'], j['task'], j['offset'], j['seed']) for part in partitions for j in part]
        expected = [(j['mode'], j['task'], i, seed) for j in plan for i, seed in enumerate(j['seeds'])]
        self.assertEqual(len(set(assigned)), 10000)
        self.assertEqual(set(assigned), set(expected))

    def test_commands_use_100_episode_cache_offsets_and_no_fixed_bottle_instruction(self):
        job = {'mode': 'demo_randomized', 'task': 'stack_blocks_two', 'offset': 23, 'seed': 100000}
        command = full.client_command('/hwm', '/out', 17660, job)
        self.assertEqual(command[command.index('--seed-offset') + 1], '23')
        self.assertEqual(command[command.index('--episodes') + 1], '1')
        self.assertEqual(command[command.index('--instruction-type') + 1], 'auto')
        self.assertNotIn('--instruction', command)
        self.assertIn('--experimental-short-path-fallback', command)
        self.assertNotIn('--save-video', command)
        self.assertNotIn('--trace-actions', command)

    def test_completion_and_error_do_not_create_a_fake_success_rate(self):
        report = full.worker_counts([{'status': 'complete', 'success': True},
                                     {'status': 'complete', 'success': False},
                                     {'status': 'execution_error', 'success': None}])
        self.assertEqual(report, {'attempted': 3, 'completed': 2, 'successes': 1, 'execution_errors': 1})


if __name__ == '__main__':
    unittest.main()
