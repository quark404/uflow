"""Tests for fixed RoboTwin suite sharding. Last modified: 2026-11-16."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import run_cluster_full as full


class FullShardTest(unittest.TestCase):
    def test_thirty_two_workers_are_disjoint_and_cover_every_seed(self):
        plan = [{'mode': mode, 'task': f'task{task}', 'seeds': list(range(10))}
                for mode in ('demo_clean', 'demo_randomized') for task in range(50)]
        partitions = [full.partition(plan, gpu, worker) for gpu in range(8) for worker in range(4)]
        self.assertEqual([len(part) for part in partitions], [32] * 8 + [31] * 24)
        assigned = [(j['mode'], j['task'], j['offset'], j['seed']) for part in partitions for j in part]
        expected = [(j['mode'], j['task'], i, seed) for j in plan for i, seed in enumerate(j['seeds'])]
        self.assertEqual(len(set(assigned)), 1000)
        self.assertEqual(len({(mode, task, seed) for mode, task, _, seed in assigned}), 1000)
        self.assertEqual(set(assigned), set(expected))
        full.validate_plan(plan)
        plan[0]['seeds'][1] = plan[0]['seeds'][0]
        with self.assertRaises(ValueError):
            full.validate_plan(plan)

    def test_commands_use_cached_offsets_and_no_fixed_bottle_instruction(self):
        job = {'mode': 'demo_randomized', 'task': 'stack_blocks_two', 'offset': 23, 'seed': 100000}
        command = full.client_command('/hwm', '/out', 17660, job)
        self.assertEqual(command[command.index('--seed-offset') + 1], '23')
        self.assertEqual(command[command.index('--episodes') + 1], '1')
        self.assertEqual(command[command.index('--instruction-type') + 1], 'auto')
        self.assertNotIn('--instruction', command)
        self.assertIn('--experimental-short-path-fallback', command)
        self.assertNotIn('--save-video', command)
        self.assertNotIn('--trace-actions', command)

    def test_resume_only_excludes_completed_not_execution_errors(self):
        plan = [{'mode': mode, 'task': f'task{task}', 'seeds': list(range(10))}
                for mode in ('demo_clean', 'demo_randomized') for task in range(50)]
        completed = [{'mode': 'demo_clean', 'task': 'task0', 'offset': 0, 'seed': 0,
                      'status': 'complete', 'success': False, 'gpu_shard': 0, 'worker': 0}]
        selected = [j for gpu in range(8) for worker in range(4)
                    for j in full.partition(plan, gpu, worker, completed)]
        self.assertEqual(len(selected), 999)
        self.assertNotIn(full.flatten_plan(plan)[0], selected)
        self.assertIn(full.flatten_plan(plan)[1], selected)

    def test_completion_and_error_do_not_create_a_fake_success_rate(self):
        report = full.worker_counts([{'status': 'complete', 'success': True},
                                     {'status': 'complete', 'success': False},
                                     {'status': 'execution_error', 'success': None}])
        self.assertEqual(report, {'attempted': 3, 'completed': 2, 'successes': 1, 'execution_errors': 1})

    def test_worker_monitor_samples_allocated_gpu_and_finishes(self):
        class Future:
            def __init__(self, first):
                self.first = first

            def done(self):
                if self.first:
                    self.first = False
                    return False
                return True

            def result(self):
                return {'status': 'complete'}

        class Pool:
            def __enter__(self):
                self.count = 0
                return self

            def __exit__(self, *args):
                pass

            def submit(self, *args):
                self.count += 1
                return Future(self.count == 1)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            sample = {'used_mib': 123, 'total_mib': 321, 'utilization_percent': 5}
            with patch.object(full, 'ThreadPoolExecutor', return_value=Pool()), \
                 patch.object(full, 'sample_gpu', return_value=sample) as sample_gpu, \
                 patch.object(full.time, 'sleep'):
                result = full.run_workers([[] for _ in range(4)], root, root, root, root,
                                          None, root / 'gpu_status.json', 0, 'sha', 'gpu-uuid')
            sample_gpu.assert_called_once_with('gpu-uuid')
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['gpu_peak_used_mib'], 123)
            self.assertEqual(len(result['workers']), 4)


if __name__ == '__main__':
    unittest.main()
