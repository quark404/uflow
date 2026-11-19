"""Submission reconciliation and runtime isolation. Last modified: 2026-11-18."""
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import threading
c = importlib.import_module('deployment.5090.robotwin2_cluster_test.cluster')
m = importlib.import_module('deployment.5090.robotwin2_cluster_test.campaign')
r = importlib.import_module('deployment.5090.robotwin2_cluster_test.runtime')
w = importlib.import_module('deployment.5090.robotwin2_cluster_test.worker')
h = importlib.import_module('deployment.5090.robotwin2_cluster_test.history')
entry = importlib.import_module('deployment.5090.robotwin2_cluster_test.__main__')

class ClusterTest(unittest.TestCase):

    def test_pre_rollout_wrong_key_error_is_not_an_episode(self):
        row = dict(status='execution_error')
        log = ('File "/code/evaluation/simulation/benchmark/robotwin2.py", line 22, in __init__\n'
               'ValueError: select an explicit RoboTwin unnorm_key from server metadata\n')
        self.assertTrue(c.known_pre_rollout_key_error(row, log))
        self.assertFalse(c.known_pre_rollout_key_error(row, log + '[EPISODE_START]'))
        self.assertFalse(c.known_pre_rollout_key_error(row, log.replace('unnorm_key', 'other')))

    def test_terminal_blocked_worker_proves_its_suffix_was_not_started(self):
        state = SimpleNamespace(json=lambda: dict(status='blocked', planned=2, attempted=1))
        plan = {'source_hashes': {'robotwin2_cluster_test/worker.py':
                                   c.digest(Path(w.__file__))}}
        rows = [dict(status='execution_error')]
        with patch.object(c.history, 'get', return_value=state), \
                patch.object(c, 'audit_suffix') as audit:
            c.audit_worker_suffix('remote', 0, [{}, {}], rows, plan)
            audit.assert_not_called()
            c.audit_worker_suffix('remote', 0, [{}, {}], rows, {'source_hashes': {}})
            audit.assert_called_once()

    def test_checkpoint_selected_key_is_used_for_readiness_and_result_validation(self):
        connection = SimpleNamespace(metadata=dict(checkpoint='/checkpoint', weight_variant='model',
            action_num_inference_steps=20, default_unnorm_key='robotwin2_clean_2500'),
            close=lambda: None)
        with patch('deployment.model_server.protocol.PolicyConnection', return_value=connection):
            self.assertEqual(w.policy_ready(17660, Path('/checkpoint'), None), 'robotwin2_clean_2500')
            with self.assertRaisesRegex(ValueError, 'contract'):
                w.policy_ready(17660, Path('/checkpoint'), 'robotwin2_0')

    def test_new_checkpoint_plan_lets_policy_choose_its_single_key(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(c.config, 'UNNORM_KEY', None, create=True):
            directory = Path(tmp)
            bundle = directory / 'inputs/cache'
            bundle.mkdir(parents=True)
            (bundle / 'cache.json').write_text('{}')
            job = dict(mode='clean', task='a', seed=1, cache='cache', offset=0, instruction='x')
            _, plan = c.freeze(directory, [job], 1)
            self.assertIsNone(plan['unnorm_key'])

    def test_h20_frozen_plan_records_ten_clients_and_gpu_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bundle = directory / 'inputs/cache'
            bundle.mkdir(parents=True)
            (bundle / 'cache.json').write_text('{}')
            jobs = [dict(mode='clean', task='a', seed=i, cache='cache', offset=i, instruction='x')
                    for i in range(10)]
            _, plan = c.freeze(directory, jobs, 1, 10, 'H20')
            self.assertEqual(plan['workers_per_gpu'], 10)
            self.assertEqual(plan['gpu_family'], 'H20')
            self.assertEqual([shard[0]['seed'] for shard in plan['shards']], list(range(10)))

    def test_completed_generic_campaign_is_audited_without_a_model_profile(self):
        job = SimpleNamespace(queue_name='project-5090-horizon-labs-aidc',
                              job_name=c.config.JOB_PREFIX+'old', job_id='old', status='Succeeded')
        api = SimpleNamespace(rest_fallback=SimpleNamespace(get_current_user=lambda: 'user',
                              list_jobs=lambda **kw: {'total': 1, 'list': [job]}))
        normalizer = SimpleNamespace(normalize_job_summary=lambda row, **kw: row)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slot = root / 'robotwin2-campaigns/other/round-1/gpu0'
            slot.mkdir(parents=True)
            (slot / 'accepted_job.json').write_text(json.dumps({'job_id': 'old'}))
            (slot / 'audited.json').write_text(json.dumps({'job_id': 'old', 'terminal': True}))
            with patch.object(c.config, 'DATA', root), patch.object(c.config, 'MODELS', {}), \
                    patch.dict('sys.modules', {'robo_orchard_jobs.job_manager.aidi.models': normalizer}):
                c.check_jobs(api, root / 'robotwin2-campaigns/new')

    def test_other_checkpoint_campaign_is_not_a_duplicate(self):
        job = SimpleNamespace(queue_name='project-5090-horizon-labs-aidc',
                              job_name=c.config.JOB_PREFIX+'other', job_id='other', status='Running')
        api = SimpleNamespace(rest_fallback=SimpleNamespace(get_current_user=lambda: 'user',
                              list_jobs=lambda **kw: {'total': 1, 'list': [job]}))
        normalizer = SimpleNamespace(normalize_job_summary=lambda row, **kw: row)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            round_dir = root / 'robotwin2-campaigns/other/round-1'
            slot, source = round_dir / 'gpu0', round_dir / 'source/robotwin2_cluster_test'
            slot.mkdir(parents=True)
            source.mkdir(parents=True)
            plan = source / 'plan.json'
            plan.write_text(json.dumps({'checkpoint': '/different.pt', 'gpus': 1}))
            (slot / 'accepted_job.json').write_text(json.dumps({
                'job_id': 'other', 'job_name': job.job_name, 'gpu_shard': 0,
                'plan_sha256': m.digest(plan)}))
            with patch.object(c.config, 'DATA', root), patch.object(c.config, 'MODELS', {}), \
                    patch.object(c.config, 'CHECKPOINT', '/current.pt'), \
                    patch.dict('sys.modules', {'robo_orchard_jobs.job_manager.aidi.models': normalizer}):
                c.check_jobs(api, root / 'robotwin2-campaigns/new')
                job.status = 'Succeeded'
                c.check_jobs(api, root / 'robotwin2-campaigns/new')
                plan.write_text(json.dumps({'checkpoint': '/current.pt', 'gpus': 1}))
                (slot / 'accepted_job.json').write_text(json.dumps({
                    'job_id': 'other', 'job_name': job.job_name, 'gpu_shard': 0,
                    'plan_sha256': m.digest(plan)}))
                with self.assertRaisesRegex(RuntimeError, 'unowned'):
                    c.check_jobs(api, root / 'robotwin2-campaigns/new')

    def test_worker_verifies_plan_not_whole_checkpoint_or_source_on_each_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = root / 'robotwin2_cluster_test/plan.json'
            plan.parent.mkdir()
            plan.write_text(json.dumps({'checkpoint': '/large/checkpoint.pt', 'shards': [[1], [], [], []]}))
            expected = m.digest(plan)
            with patch.object(w, 'digest', wraps=m.digest) as digest:
                self.assertEqual(w.load_plan(root, expected)['checkpoint'], '/large/checkpoint.pt')
                digest.assert_called_once_with(plan)
            with self.assertRaisesRegex(RuntimeError, 'plan checksum'):
                w.load_plan(root, 'wrong')

    def test_completed_audited_other_checkpoint_job_does_not_block_new_campaign(self):
        job = SimpleNamespace(queue_name='project-5090-horizon-labs-aidc',
                              job_name=c.config.JOB_PREFIX+'old', job_id='old', status='Succeeded')
        api = SimpleNamespace(rest_fallback=SimpleNamespace(get_current_user=lambda: 'user',
                              list_jobs=lambda **kw: {'total': 1, 'list': [job]}))
        normalizer = SimpleNamespace(normalize_job_summary=lambda row, **kw: row)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slot = root / 'old/round-1/gpu0'
            slot.mkdir(parents=True)
            (slot / 'accepted_job.json').write_text(json.dumps({'job_id': 'old'}))
            (slot / 'audited.json').write_text(json.dumps({'job_id': 'old', 'terminal': True}))
            with patch.object(c.config, 'DATA', root), \
                    patch.object(c.config, 'MODELS', {'old': {'directory': root / 'old'}}), \
                    patch.dict('sys.modules', {'robo_orchard_jobs.job_manager.aidi.models': normalizer}):
                c.check_jobs(api, root / 'new')
                job.status = 'Running'
                with self.assertRaisesRegex(RuntimeError, 'unowned'):
                    c.check_jobs(api, root / 'new')

    def test_sdk_job_name_suffix_does_not_change_application_output_path(self):
        api = SimpleNamespace(rest_fallback=SimpleNamespace(get_job_log_payload=lambda _: {'output': 'https://example.invalid/logs/'}))
        receipt = dict(job_id='job', job_name='run_sdk_uuid', output='/job_data/uflow/run')
        self.assertEqual(c.remote_root(api, receipt), 'https://example.invalid/logs/uflow/run')

    def test_append_receipts_never_truncates_or_changes_recorded_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'receipts'
            c.append_receipts(p, b'{"a":1}\n{"a":2')
            self.assertEqual(p.read_bytes(), b'{"a":1}\n')
            c.append_receipts(p, b'{"a":1}\n{"a":2}\n')
            c.append_receipts(p, b'{"a":1}\n')
            self.assertEqual(p.read_bytes(), b'{"a":1}\n{"a":2}\n')
            with self.assertRaises(ValueError):
                c.append_receipts(p, b'{"a":9}\n')

    def test_no_application_evidence_is_required_before_suffix_release(self):
        job = dict(mode='clean', task='a', seed=1)
        with patch.object(c.history, 'get', return_value=None):
            c.audit_suffix('remote', 0, [job])
        with patch.object(c.history, 'get', return_value=object()), self.assertRaises(RuntimeError):
            c.audit_suffix('remote', 0, [job])

    def test_pagination_cannot_ignore_an_unknown_job(self):
        unknown = SimpleNamespace(queue_name='project-5090-horizon-labs-aidc', job_name=c.config.JOB_PREFIX + 'lost', job_id='lost', status='Succeeded')
        api = SimpleNamespace(rest_fallback=SimpleNamespace(get_current_user=lambda: 'user', list_jobs=lambda **kw: {'total': 1, 'list': [unknown]}))
        normalizer = SimpleNamespace(normalize_job_summary=lambda row, **kw: row)
        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules', {'robo_orchard_jobs.job_manager.aidi.models': normalizer}):
            with self.assertRaisesRegex(RuntimeError, 'unowned'):
                c.check_jobs(api, Path(tmp))

    def test_each_scene_uses_its_own_frozen_cache_and_original_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, seed in (('one', 5), ('two', 9)):
                p = root / 'screen_inputs' / key
                p.mkdir(parents=True)
                (p / 'cache.json').write_text(json.dumps({'metadata': {'run_seed': seed}}))
                job = dict(mode='clean', task='a', seed=123, offset=3, cache=key)
                command = w.client_command(root, root / 'out', 2, job)
                self.assertEqual(command[command.index('--seed') + 1], str(seed))
                self.assertEqual(command[command.index('--seed-offset') + 1], '3')
                self.assertEqual(command[command.index('--port') + 1], str(c.config.BASE_PORT + 2))
                self.assertIn('--experimental-short-path-fallback', command)
                self.assertNotIn('--hwm-root', command)

    def test_only_proven_unstable_setup_can_be_automatically_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'clean/a/client.log'
            path.parent.mkdir(parents=True)
            path.write_text('[EPISODE_START]\nsetup_demo\nUnStableError: Objects is unstable in seed(1)')
            self.assertTrue(w.invalid_setup(root, dict(mode='clean', task='a')))
            for extra in ('\nstep: 1 / 400', '\n[EPISODE_DONE]'):
                with path.open('a') as out:
                    out.write(extra)
                self.assertFalse(w.invalid_setup(root, dict(mode='clean', task='a')))

    def test_source_bundle_freeze_preserves_actual_screening_implementation(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bundle = directory / 'inputs/cache'
            bundle.mkdir(parents=True)
            (bundle / 'marker').write_text('expert-screened implementation')
            jobs = [dict(mode='clean', task='a', seed=1, cache='cache', offset=0, instruction='x')]
            round_dir, plan = c.freeze(directory, jobs, 1)
            source = round_dir / 'source'
            self.assertEqual((source / 'screen_inputs/cache/marker').read_text(), 'expert-screened implementation')
            self.assertEqual(len(plan['shards']), 4)
            self.assertIn('deployment/model_server/policy.py', plan['source_hashes'])
            self.assertNotIn('robotwin2_cluster_test/plan.json', plan['source_hashes'])
            for name, value in plan['source_hashes'].items():
                self.assertEqual(m.digest(source / name), value)

class SyncTest(unittest.TestCase):

    def test_controller_submits_unblocked_groups_without_retrying_errors(self):
        pending = [dict(mode='clean', task='other', seed=9)]
        report = dict(completed=1, planned=3, blocked=1, needs_screening=0, groups={})
        ledger = SimpleNamespace(report=lambda: report, pending=lambda: pending, close=lambda: None)
        argv = ['robotwin2', '--directory', str(self.root), '--result-root', str(self.root / 'results'),
                '--cluster', 'project-h20-robot-lab-acloud-langfang', '--once']
        with patch.object(entry.sys, 'argv', argv), patch.object(entry.config, 'DATA', self.root), \
                patch.object(entry.cluster, 'manager', return_value=self.api), \
                patch.object(entry.cluster, 'check_jobs'), patch.object(entry, 'bootstrap', return_value=ledger), \
                patch.object(entry, 'load_inputs'), patch.object(entry.cluster, 'sync', return_value=0), \
                patch.object(entry.cluster, 'submit') as submit, patch.object(entry, 'write_results'), \
                patch('builtins.print'):
            self.assertEqual(entry.main(), 0)
            submit.assert_called_once_with(self.api, self.root, ledger,
                                           'project-h20-robot-lab-acloud-langfang', 1, pending)

    def test_controller_exports_completed_results_before_exit_without_resubmission(self):
        jobs = self.shards[0]
        self.ledger.record('round-1/gpu0', 0,
                           [dict(job, status='complete', success=bool(index))
                            for index, job in enumerate(jobs)])
        result = self.root / 'results'
        argv = ['robotwin2', '--directory', str(self.root), '--result-root', str(result)]
        with patch.object(entry.sys, 'argv', argv), patch.object(entry.config, 'DATA', self.root), \
                patch.object(entry.cluster, 'manager', return_value=self.api), \
                patch.object(entry.cluster, 'check_jobs'), \
                patch.object(entry, 'bootstrap', return_value=self.ledger), \
                patch.object(entry, 'load_inputs'), patch.object(entry.cluster, 'sync', return_value=0), \
                patch.object(entry.cluster, 'submit') as submit, patch('builtins.print'):
            self.assertEqual(entry.main(), 0)
            submit.assert_not_called()
        report = json.loads((result / 'summary.json').read_text())
        self.assertEqual((report['completed'], report['success_rate']), (2, .5))

    def test_compiler_cache_error_requires_exact_pre_motion_pch_deletion_trace(self):
        row = dict(task='dump_bin_bigbin', seed=200005, status='execution_error')
        native = self.compiler_cache_log(row['seed'])
        self.assertTrue(c.known_compiler_cache_error(row, native))
        for changed in (
                native.replace('.pch', '.cu'),
                native.replace('No such file or directory', 'Permission denied'),
                native.replace('seed=200005', 'seed=9'),
                native.replace('in load_robot', 'in take_action'),
                native.replace('NVRTC_ERROR_COMPILATION', 'NVRTC_ERROR_INVALID_OPTION'),
                native + '\nstep: 1 / 400', native + '\n[EPISODE_DONE]'):
            self.assertFalse(c.known_compiler_cache_error(row, changed))
        self.assertFalse(c.known_compiler_cache_error(dict(row, status='complete'), native))

    @staticmethod
    def compiler_cache_log(seed):
        return (
            f'[EPISODE_START] episode=1/1 seed={seed} source=cached cache_index=0 attempt=1/1\n'
            'Warp NVRTC compilation error 6: NVRTC_ERROR_COMPILATION\n'
            'catastrophic error: error while deleting file "/home/user/.cache/warp/kernel.pch": '
            'No such file or directory\n'
            '  File "/opt/RoboTwin/envs/dump_bin_bigbin.py", line 10, in setup_demo\n'
            '  File "/opt/RoboTwin/envs/_base_task.py", line 391, in load_robot\n'
            '  File "/opt/RoboTwin/envs/robot/robot.py", line 268, in set_planner\n'
            'Exception: CUDA kernel build failed with error code 6\n')

    def test_compiler_cache_fix_retires_old_error_but_not_recurrence_in_fixed_worker(self):
        self.job.status = 'Failed'
        self.rows[0].update(status='execution_error', success=None)
        self.files['worker_0/episodes/clean__a__10/clean/a/client.log'] = SimpleNamespace(
            text=self.compiler_cache_log(10))
        payload = json.loads(self.plan.read_text())
        worker_path = 'robotwin2_cluster_test/worker.py'
        payload['source_hashes'] = {worker_path: 'a' * 64}
        payload['compiler_cache_protocol'] = 'isolated-compiler-cache-v1'
        self.plan.write_text(json.dumps(payload))
        self.receipt['plan_sha256'] = c.digest(self.plan)
        self.runtime['plan_sha256'] = self.receipt['plan_sha256']
        (self.slot / 'accepted_job.json').write_text(json.dumps(self.receipt))
        c.sync(self.api, self.root, self.ledger)
        self.assertEqual(self.ledger.report()['blocked'], 1)
        payload.pop('compiler_cache_protocol')
        payload['source_hashes'][worker_path] = c.digest(Path(w.__file__))
        self.plan.write_text(json.dumps(payload))
        self.receipt['plan_sha256'] = c.digest(self.plan)
        (self.slot / 'accepted_job.json').write_text(json.dumps(self.receipt))
        c.sync(self.api, self.root, self.ledger)
        self.assertEqual(self.ledger.report()['blocked'], 1)
        payload['source_hashes'][worker_path] = 'a' * 64
        self.plan.write_text(json.dumps(payload))
        self.receipt['plan_sha256'] = c.digest(self.plan)
        (self.slot / 'accepted_job.json').write_text(json.dumps(self.receipt))
        c.sync(self.api, self.root, self.ledger)
        self.assertEqual(self.ledger.report()['retired_errors'], 1)
        self.assertEqual(self.ledger.report()['blocked'], 0)
        resolution = self.ledger.db.execute('SELECT receipt,evidence FROM resolutions').fetchone()
        self.assertEqual(json.loads(resolution['receipt']), self.rows[0])
        self.assertEqual(json.loads(resolution['evidence'])['fix'], 'isolated-compiler-cache-v1')
        self.assertEqual([job['seed'] for job in self.ledger.pending()], [11])

    def test_known_initialization_bug_needs_exact_task_traceback_and_old_evaluator(self):
        task = 'put_object_cabinet'
        row = dict(task=task, seed=1100000, status='execution_error')
        native = '[EPISODE_START] episode=1/1 seed=1100000 source=cached cache_index=0 attempt=1/1\nstep: 1 / 700\n  File "/opt/RoboTwin/envs/put_object_cabinet.py", line 151, in check_success\nAttributeError: \'put_object_cabinet\' object has no attribute \'origin_z\'\n'
        self.assertEqual(c.known_success_state_error(row, native), 'origin_z')
        for changed in (native.replace('origin_z', 'unexpected'), native.replace(task, 'another_task'), native.replace('seed=1100000', 'seed=9'), native + '[EPISODE_DONE]', native.replace('in check_success', 'in play_once')):
            self.assertIsNone(c.known_success_state_error(row, changed))
        self.assertIsNone(c.known_success_state_error(dict(row, status='complete'), native))

    def test_only_audited_old_evaluator_error_is_retired_and_suffix_stays_reserved_elsewhere(self):
        self.job.status = 'Failed'
        self.rows[0].update(status='execution_error', success=None)
        c.sync(self.api, self.root, self.ledger)
        job = self.ledger.pending()
        self.assertEqual(job, [])
        with patch.object(c, 'known_success_state_error', return_value='origin_z'):
            payload = json.loads(self.plan.read_text())
            payload['source_hashes'] = {'screen_inputs/cache/evaluation/simulation/robotwin2/policy.py': 'a' * 64}
            self.plan.write_text(json.dumps(payload))
            self.receipt['plan_sha256'] = c.digest(self.plan)
            (self.slot / 'accepted_job.json').write_text(json.dumps(self.receipt))
            self.files['worker_0/episodes/clean__a__10/clean/a/client.log'] = SimpleNamespace(text='native error')
            c.sync(self.api, self.root, self.ledger)
        self.assertEqual(self.ledger.report()['retired_errors'], 1)
        self.assertEqual([j['seed'] for j in self.ledger.pending()], [11])
        self.ledger.reserve('r2', [[self.ledger.pending()[0]]])
        c.sync(self.api, self.root, self.ledger)
        self.assertEqual(self.ledger.report()['reserved'], 1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ledger = m.Ledger(self.root / 'state.sqlite3')
        self.addCleanup(self.ledger.close)
        self.ledger.import_history([dict(mode='clean', task='a', offset=i, seed=i, status='execution_error', success=None) for i in range(2)], 'legacy', target=2)
        jobs = [dict(mode='clean', task='a', offset=i, seed=i + 10, cache='cache', instruction='test') for i in range(2)]
        self.ledger.add_candidates(jobs)
        self.shards = [jobs, [], [], []]
        self.round = self.root / 'round-1'
        folder = self.round / 'source/robotwin2_cluster_test'
        folder.mkdir(parents=True)
        self.plan = folder / 'plan.json'
        self.plan.write_text(json.dumps(dict(gpus=1, shards=self.shards)))
        self.slot = self.round / 'gpu0'
        self.slot.mkdir()
        self.receipt = dict(plan_sha256=c.digest(self.plan), gpu_shard=0, checkpoint_sha256=c.config.CHECKPOINT_SHA256, image_digest=c.config.IMAGE_DIGEST, queue='project-5090-horizon-labs-aidc', job_id='id', job_name='name_uuid', output='/job_data/uflow/name')
        (self.slot / 'accepted_job.json').write_text(json.dumps(self.receipt))
        self.ledger.reserve('round-1/gpu0', self.shards)
        self.job = SimpleNamespace(status='Running', job_id='id', job_name='name_uuid', start_time='now')
        self.api = SimpleNamespace(get_job=lambda _: self.job, rest_fallback=SimpleNamespace(get_job_log_payload=lambda _: {'output': 'https://example.invalid'}))
        self.runtime = dict(plan_sha256=c.digest(self.plan), gpu_shard=0, shards=self.shards, checkpoint_sha256=c.config.CHECKPOINT_SHA256, expert_repeated=False)
        self.rows = [dict(jobs[0], status='complete', success=True)]
        self.files = {}
        self.get_patch = patch.object(c.history, 'get', side_effect=self.get)
        self.get_patch.start()
        self.addCleanup(self.get_patch.stop)

    def get(self, root, path, optional=False):
        if path == 'plan.json':
            return SimpleNamespace(json=lambda: self.runtime)
        if path == 'gpu_status.json':
            return SimpleNamespace(json=lambda: {'status': 'running'})
        if path == 'worker_0/attempts.jsonl':
            value = ''.join((json.dumps(row) + '\n' for row in self.rows))
            return SimpleNamespace(content=value.encode())
        return self.files.get(path)

    def test_running_prefix_is_retained_and_terminal_unstarted_suffix_is_released_once(self):
        self.assertEqual(c.sync(self.api, self.root, self.ledger), 1)
        report = self.ledger.report()
        self.assertEqual((report['completed'], report['reserved']), (1, 1))
        self.job.status = 'Failed'
        self.assertEqual(c.sync(self.api, self.root, self.ledger), 0)
        self.assertEqual(self.ledger.pending()[0]['seed'], 11)
        self.assertTrue((self.slot / 'audited.json').exists())
        self.assertEqual(c.sync(self.api, self.root, self.ledger), 0)

    def test_h20_reconciliation_reads_all_ten_workers(self):
        shards = self.shards + [[] for _ in range(6)]
        self.plan.write_text(json.dumps(dict(gpus=1, shards=shards, workers_per_gpu=10)))
        self.receipt['plan_sha256'] = c.digest(self.plan)
        (self.slot / 'accepted_job.json').write_text(json.dumps(self.receipt))
        self.runtime.update(plan_sha256=self.receipt['plan_sha256'], shards=shards)
        with patch.object(c.history, 'get', side_effect=self.get) as get:
            self.assertEqual(c.sync(self.api, self.root, self.ledger), 1)
            self.assertTrue(any(call.args[1] == 'worker_9/attempts.jsonl' for call in get.call_args_list))

    def test_interrupted_suffix_is_not_resubmitted(self):
        self.job.status = 'Failed'
        self.files['worker_0/clean__a__11.log'] = SimpleNamespace(text='started')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            c.sync(self.api, self.root, self.ledger)
        self.assertEqual(self.ledger.report()['reserved'], 1)
        self.assertEqual(self.ledger.pending(), [])

    def test_mismatched_runtime_or_ambiguous_submission_is_blocked(self):
        self.runtime['plan_sha256'] = 'wrong'
        with self.assertRaises(ValueError):
            c.sync(self.api, self.root, self.ledger)
        (self.slot / 'accepted_job.json').unlink()
        with self.assertRaisesRegex(RuntimeError, 'incomplete submission'):
            c.sync(self.api, self.root, self.ledger)
        self.assertEqual(self.ledger.report()['reserved'], 2)

    def test_explicit_error_never_becomes_a_failure_or_success(self):
        self.job.status = 'Failed'
        self.rows[0].update(status='execution_error', success=None)
        c.sync(self.api, self.root, self.ledger)
        report = self.ledger.report()
        self.assertEqual((report['completed'], report['successes'], report['blocked']), (0, 0, 1))
        self.assertIsNone(report['success_rate'])
        self.assertEqual(self.ledger.pending(), [])

    def test_invalid_seed_requires_specific_initialization_evidence(self):
        self.job.status = 'Failed'
        self.rows[0].update(status='invalid_seed', success=None)
        with self.assertRaisesRegex(RuntimeError, 'initialization evidence'):
            c.sync(self.api, self.root, self.ledger)

class RuntimeTest(unittest.TestCase):

    def test_readiness_uses_policy_metadata_and_always_closes_handshake(self):
        connection = SimpleNamespace(metadata=dict(checkpoint='/checkpoint', weight_variant='model', action_num_inference_steps=20, default_unnorm_key='robotwin2_0'), close=lambda: closed.append(True))
        closed = []
        with patch('deployment.model_server.protocol.PolicyConnection', return_value=connection):
            self.assertTrue(w.policy_ready(17660, Path('/checkpoint')))
            connection.metadata['weight_variant'] = 'ema'
            with self.assertRaises(ValueError):
                w.policy_ready(17660, Path('/checkpoint'))
        self.assertEqual(len(closed), 2)
        with patch('deployment.model_server.protocol.PolicyConnection', side_effect=ConnectionRefusedError):
            self.assertFalse(w.policy_ready(17660, Path('/checkpoint')))

    def test_render_device_must_match_allocated_cuda_gpu(self):
        self.assertTrue(r.render_matches(dict(cuda_pci='0000:01:00.0', render_pci='00000000:01:00.0')))
        self.assertFalse(r.render_matches(dict(cuda_pci='0000:01:00.0', render_pci='0000:02:00.0')))
        self.assertFalse(r.render_matches({}))
        with patch.object(r.subprocess, 'check_output', side_effect=['{"cuda_pci":"0000:01:00.0","render_pci":"0000:01:00.0"}\n', '00000000:02:00.0\n']):
            with self.assertRaises(RuntimeError):
                r.check_render_device(Path('/vulkan'), 'uuid')

    def test_uuid_prefix_for_nvidia_smi_and_sampling(self):

        def fake(command, **kw):
            self.assertEqual(command[2], 'GPU-uuid')
            return '100, 1000, 10\n'
        with patch.object(r.subprocess, 'check_output', side_effect=fake):
            self.assertEqual(r.sample_gpu('uuid')['used_mib'], 100)
            self.assertEqual(r.sample_gpu('GPU-uuid')['used_mib'], 100)

    def test_legacy_32_shards_remain_auditable(self):
        plan = [{'mode': mode, 'task': f't{n}', 'seeds': list(range(10))} for mode in ('clean', 'random') for n in range(50)]
        h.validate_plan(plan)
        shards = [h.partition(plan, gpu, worker) for gpu in range(8) for worker in range(4)]
        self.assertEqual(sum(map(len, shards)), 1000)
        self.assertEqual(len({(r['mode'], r['task'], r['seed']) for s in shards for r in s}), 1000)
        plan[0]['seeds'][0] = plan[0]['seeds'][1]
        with self.assertRaises(ValueError):
            h.validate_plan(plan)

    def test_four_clients_really_start_concurrently_and_receipts_are_isolated(self):
        client_barrier = threading.Barrier(4)
        commands = []

        class FakeProcess:
            pid = 123456
            returncode = None

            def __init__(self, command, **kw):
                commands.append((command, kw))

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                client_barrier.wait(timeout=5)
                self.returncode = 0
                return 0
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            bundle = work / 'screen_inputs/cache'
            bundle.mkdir(parents=True)
            (bundle / 'cache.json').write_text(json.dumps({'metadata': {'run_seed': 0}}))
            jobs = [dict(mode='clean', task='a', seed=i, offset=i, cache='cache', instruction='test') for i in range(4)]
            barrier = threading.Barrier(4)
            with patch.object(w.subprocess, 'Popen', FakeProcess), patch.object(r, 'stop_group'), patch.object(r, 'validate_result', side_effect=lambda path, job, ckpt, key: bool(job['seed'] % 2)):
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [pool.submit(w.evaluate_worker, i, [job], work, work, Path('/checkpoint'), barrier, work, SimpleNamespace(poll=lambda: None)) for i, job in enumerate(jobs)]
                    states = [f.result() for f in futures]
            self.assertTrue(all((s['status'] == 'complete' for s in states)))
            rows = [json.loads((work / f'worker_{i}/attempts.jsonl').read_text()) for i in range(4)]
            self.assertEqual([x['seed'] for x in rows], list(range(4)))
            self.assertEqual([x['success'] for x in rows], [False, True, False, True])
            self.assertEqual(len({args[0][args[0].index('--port') + 1] for args in commands}), 4)
            self.assertTrue(all((args[1]['cwd'] == work for args in commands)))
            self.assertTrue(all((args[1]['env']['PYTHONPATH'] == str(work) for args in commands)))
            self.assertTrue(all(('--screen-source' not in args[0] for args in commands)))
            for key, name in (('WARP_CACHE_PATH', 'warp'), ('TORCH_EXTENSIONS_DIR', 'torch'),
                              ('XDG_CACHE_HOME', 'cache')):
                paths = [Path(args[1]['env'][key]) for args in commands]
                self.assertEqual(len(set(paths)), 4)
                for path, (_, kwargs) in zip(paths, commands):
                    self.assertEqual(path, Path(kwargs['env']['XDG_RUNTIME_DIR']) / name)
                    self.assertFalse(path.parent.exists())  # cleaned after the worker exits

    def test_last_episode_error_is_not_reported_as_worker_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            bundle = work / 'screen_inputs/cache'
            bundle.mkdir(parents=True)
            (bundle / 'cache.json').write_text(json.dumps({'metadata': {'run_seed': 0}}))
            job = dict(mode='clean', task='a', seed=1, offset=0, cache='cache', instruction='test')
            process = SimpleNamespace(wait=lambda **kw: -11)
            with patch.object(w.subprocess, 'Popen', return_value=process), patch.object(r, 'stop_group'):
                state = w.evaluate_worker(0, [job], work, work, Path('/checkpoint'), threading.Barrier(1), work, SimpleNamespace(poll=lambda: None))
            self.assertEqual(state['status'], 'blocked')
            row = json.loads((work / 'worker_0/attempts.jsonl').read_text())
            self.assertEqual(row['status'], 'execution_error')
            self.assertIsNone(row['success'])
