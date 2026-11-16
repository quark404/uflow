"""Deterministic H20 concurrency smoke tests. Last modified: 2026-11-16."""

import importlib.util
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('robotwin_parallel5', HERE / 'run_parallel5.py')
parallel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parallel)


class ParallelSmokeTest(unittest.TestCase):
    def test_plan_has_five_distinct_cached_seeds_and_ports(self):
        seeds = [100001, 100002, 100005, 100006, 100008]
        plan = parallel.make_plan(seeds)
        self.assertEqual([row['seed'] for row in plan], seeds)
        self.assertEqual([row['offset'] for row in plan], list(range(5)))
        self.assertEqual(len({row['port'] for row in plan}), 5)
        for row in plan:
            command = parallel.client_command('/hwm', '/out', row['port'], row['offset'])
            self.assertEqual(command[command.index('--seed-offset') + 1], str(row['offset']))
            self.assertEqual(command[command.index('--episodes') + 1], '1')
            self.assertIn('--experimental-short-path-fallback', command)
        with self.assertRaises(ValueError):
            parallel.make_plan([1, 1, 2, 3, 4])

    def test_completion_and_error_are_not_mixed(self):
        rows = [dict(offset=i, status='complete', success=bool(i % 2),
                     client_start=10, client_end=20) for i in range(4)]
        rows.append(dict(offset=4, status='execution_error', success=None,
                         client_start=10, client_end=20))
        report = parallel.summarize(rows)
        self.assertEqual(report['completed'], 4)
        self.assertEqual(report['execution_errors'], 1)
        self.assertEqual(report['successes'], 2)
        self.assertEqual(report['peak_parallel_clients'], 5)
        self.assertFalse(report['five_parallel_passed'])
        rows[-1].update(status='complete', success=False)
        report = parallel.summarize(rows)
        self.assertTrue(report['five_parallel_passed'])
        self.assertEqual(report['successes'], 2)
        rows[-1].update(client_start=20, client_end=30)
        self.assertFalse(parallel.summarize(rows)['five_parallel_passed'])

    def test_render_device_must_match_allocated_cuda_pci(self):
        self.assertTrue(parallel.render_matches({'cuda_pci': '0000:01:00.0', 'render_pci': '0000:01:00.0'}))
        self.assertFalse(parallel.render_matches({'cuda_pci': '0000:01:00.0', 'render_pci': '0000:02:00.0'}))
        self.assertFalse(parallel.render_matches({'cuda_pci': None, 'render_pci': None}))

    def test_smi_uuid_format_for_render_check_and_sampling(self):
        bare = 'bc808fd1-1d2e-3b87-e51d-92ae40d62f1b'
        calls = []

        def fake_output(command, **kwargs):
            calls.append(command)
            if command[0] != 'nvidia-smi':
                return '{"cuda_pci":"0000:01:00.0","render_pci":"0000:01:00.0"}\n'
            self.assertEqual(command[2], 'GPU-' + bare)
            if '--query-gpu=pci.bus_id' in command:
                return '00000000:01:00.0\n'
            return '100, 1000, 10\n'

        with patch.object(parallel.subprocess, 'check_output', side_effect=fake_output):
            result = parallel.check_render_device(Path('/vulkan'), bare)
            self.assertEqual(result['allocated_pci'], '00000000:01:00.0')
            self.assertEqual(parallel.sample_gpu('GPU-' + bare)['used_mib'], 100)
        self.assertEqual(len(calls), 3)

    def test_render_check_rejects_wrong_allocated_pci(self):
        with patch.object(parallel.subprocess, 'check_output', side_effect=[
                '{"cuda_pci":"0000:01:00.0","render_pci":"0000:01:00.0"}\n',
                '00000000:02:00.0\n']):
            with self.assertRaises(RuntimeError):
                parallel.check_render_device(Path('/vulkan'), 'bc808fd1-1d2e-3b87-e51d-92ae40d62f1b')

    def test_worker_starts_five_clients_and_keeps_receipts_isolated(self):
        client_barrier = threading.Barrier(5)
        seeds = [100001, 100002, 100005, 100006, 100008]

        class FakeProcess:
            def __init__(self, command, **kwargs):
                self.service = 'deployment.model_server.serve' in command
                self.returncode = None
                self.pid = 9999

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                if not self.service:
                    client_barrier.wait(timeout=5)
                self.returncode = 0
                return 0

        class FakeSocket:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def settimeout(self, value):
                pass

            def connect_ex(self, address):
                return 0

        def fake_receipt(path):
            offset = int(path.parents[1].name.split('_')[-1])
            if path.name == 'status.json':
                return {'status': 'complete', 'episodes': 1}
            if path.name == 'metrics.json':
                return {'overall': {'episodes': 1, 'successes': offset % 2}}
            if path.name == 'manifest.json':
                return {'plan': [{'task': 'adjust_bottle', 'mode': 'demo_clean', 'seeds': [seeds[offset]]}],
                        'seed_offset': offset}
            return {'checkpoint': '/checkpoint', 'weight_variant': 'model',
                    'action_num_inference_steps': 20, 'default_unnorm_key': 'robotwin2_0'}

        with TemporaryDirectory() as temp:
            root = Path(temp)
            barrier = threading.Barrier(5)
            with patch.object(parallel.subprocess, 'Popen', FakeProcess), \
                 patch.object(parallel.socket, 'socket', FakeSocket), \
                 patch.object(parallel.os, 'killpg'), \
                 patch.object(parallel, 'read_json', fake_receipt):
                with ThreadPoolExecutor(max_workers=5) as pool:
                    rows = list(pool.map(lambda item: parallel.worker(
                        item, root, root, Path('/checkpoint'), barrier, root), parallel.make_plan(seeds)))
            self.assertTrue(parallel.summarize(rows)['five_parallel_passed'])
            self.assertEqual(len(list(root.glob('worker_*/worker_summary.json'))), 5)
            self.assertEqual([row['success'] for row in rows], [False, True, False, True, False])

    def test_smoke_gate_requires_matching_seed_checkpoint_and_metadata(self):
        summary = {'status': 'complete', 'episodes': 1, 'checkpoint_sha256': 'abc'}
        status = {'status': 'complete', 'episodes': 1}
        metrics = {'overall': {'episodes': 1, 'successes': 0}}
        manifest = {'plan': [{'task': 'adjust_bottle', 'mode': 'demo_clean', 'seeds': [100001]}]}
        metadata = {'checkpoint': '/bucket/checkpoint', 'weight_variant': 'model',
                    'action_num_inference_steps': 20, 'default_unnorm_key': 'robotwin2_0'}
        receipt = {'checkpoint_sha256': 'abc', 'checkpoint': '/bucket/checkpoint'}
        self.assertTrue(parallel.smoke_ok(summary, status, metrics, manifest, metadata, receipt))
        self.assertFalse(parallel.smoke_ok(summary, status, metrics, manifest, {**metadata, 'weight_variant': 'ema'}, receipt))
        self.assertFalse(parallel.smoke_ok(summary, status, metrics, manifest, metadata, {**receipt, 'checkpoint_sha256': 'other'}))
        self.assertFalse(parallel.smoke_ok(summary, {'status': 'failed'}, metrics, manifest, metadata, receipt))


if __name__ == '__main__':
    unittest.main()
