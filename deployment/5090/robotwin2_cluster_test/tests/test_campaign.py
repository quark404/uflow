"""Campaign accounting, immutable seeds and historical receipts. Last modified: 2026-11-18."""
import importlib
from pathlib import Path
import tempfile
import unittest
import json
import csv
from unittest.mock import patch
from types import SimpleNamespace
import sys
c = importlib.import_module('deployment.5090.robotwin2_cluster_test.campaign')
history = importlib.import_module('deployment.5090.robotwin2_cluster_test.history')
entry = importlib.import_module('deployment.5090.robotwin2_cluster_test.__main__')

class CampaignTest(unittest.TestCase):

    def test_interrupted_terminal_reconciliation_can_release_suffix_again(self):
        self.ledger.set_target(3)
        jobs = self.ledger.pending()
        self.assertEqual(len(jobs), 2)
        self.ledger.reserve('interrupted', [jobs])
        row = dict(jobs[0], status='execution_error', success=None)
        self.ledger.release('interrupted', 0, [row])
        self.ledger.release('interrupted', 0, [row])
        self.assertEqual(self.ledger.report()['blocked'], 1)

    def test_fixed_pre_rollout_error_reuses_unstarted_seed_without_erasing_receipt(self):
        job = self.ledger.pending()[0]
        self.ledger.reserve('pre', [[job]])
        row = dict(job, status='execution_error', success=None)
        self.ledger.record('pre', 0, [row])
        self.ledger.resolve_error('pre', 0, 0,
            dict(fix='native-unnorm-key-v1', native_sha256='a'*64, config_sha256='b'*64))
        self.assertIn(job, self.ledger.pending())
        self.assertEqual(json.loads(self.ledger.assigned('pre', 0)[0]['receipt']), row)

    def test_h20_distributes_ten_clients_per_gpu_without_duplicate_seeds(self):
        queue = 'project-h20-robot-lab-acloud-langfang'
        self.assertEqual(entry.config.WORKERS_BY_QUEUE[queue], 10)
        jobs = [{'seed': i} for i in range(31)]
        shards = c.distribute(jobs, 2, workers_per_gpu=10)
        self.assertEqual(len(shards), 20)
        self.assertEqual(sorted(job['seed'] for shard in shards for job in shard), list(range(31)))
        self.assertTrue(all(shards))

    def test_new_checkpoint_is_selected_by_arguments_with_fixed_seed_defaults(self):
        argv = ['robotwin2', '--checkpoint',
                '/horizon-bucket/robot_lab/users/yaoting.huang-labs/models/new/checkpoint.pt',
                '--run-name', 'new-model', '--cluster', 'project-5090-robot-lab-debug-bcloud-bj',
                '--gpus', '10']
        with patch.object(sys, 'argv', argv):
            args = entry.parse_args()
        self.assertEqual(args.directory, entry.config.DATA / 'robotwin2-campaigns/new-model')
        self.assertEqual(args.result_root, (entry.config.RESULT_ROOT.parent / 'new-model').resolve())
        self.assertEqual(args.cache, entry.config.MODELS['vl2a-cosine15k']['cache'])
        self.assertEqual(args.screen_source, entry.config.MODELS['vl2a-cosine15k']['screen_source'])
        self.assertEqual(args.gpus, 10)

    def test_checkpoint_requires_safe_unique_run_name_and_own_bucket_path(self):
        for extra in ([], ['--run-name', '../other'], ['--run-name', 'new', '--model', 'cosine15k']):
            with self.subTest(extra=extra), patch.object(sys, 'argv',
                    ['robotwin2', '--checkpoint', '/horizon-bucket/robot_lab/users/yaoting.huang-labs/x.pt'] + extra), \
                    patch('sys.stderr'), self.assertRaises(SystemExit):
                entry.parse_args()
        with patch.object(sys, 'argv', ['robotwin2', '--checkpoint', '/tmp/model.pt', '--run-name', 'new']), \
                patch('sys.stderr'), self.assertRaises(SystemExit):
            entry.parse_args()
        with patch.object(sys, 'argv', ['robotwin2', '--checkpoint',
                '/horizon-bucket/robot_lab/users/yaoting.huang-labs/x.pt', '--run-name', 'new',
                '--directory', '/tmp/outside-campaigns']), patch('sys.stderr'), self.assertRaises(SystemExit):
            entry.parse_args()

    def test_vl2a_profile_defaults_to_fixed_historical_seed_cache(self):
        argv = ['robotwin2', '--model', 'vl2a-cosine15k']
        with patch.object(sys, 'argv', argv):
            args = entry.parse_args()
        profile = entry.config.MODELS['vl2a-cosine15k']
        self.assertEqual((args.directory, args.cache, args.screen_source),
                         (profile['directory'], profile['cache'], profile['screen_source']))

    def test_new_checkpoint_does_not_import_legacy_replacement_seeds(self):
        manifest = self.root / 'replacements.json'
        manifest.write_text(json.dumps({'replacements': [{'cache': 'other', 'screen_source': 'other'}],
                                        'cache_sha256': {'other': 'unused'}}))
        with patch.object(entry.config, 'IMPORT_HISTORY', False), \
                patch.object(entry.config, 'REPLACEMENTS', manifest), \
                patch.object(entry.campaign, 'import_cache') as imported:
            entry.load_inputs(self.root, self.ledger)
            imported.assert_not_called()

    def test_missing_candidates_never_start_automatic_seed_screening(self):
        ledger = c.Ledger(self.root / 'empty.sqlite3')
        ledger.initialize([('demo_clean', 'a')], 'checkpoint-a', target=10)
        argv = ['robotwin2', '--directory', str(self.root),
                '--result-root', str(self.root / 'no-seeds-result')]
        with patch.object(sys, 'argv', argv), patch.object(entry.config, 'DATA', self.root), \
                patch.object(entry.cluster, 'manager'), patch.object(entry.cluster, 'check_jobs'), \
                patch.object(entry, 'bootstrap', return_value=ledger), \
                patch.object(entry, 'load_inputs'), patch.object(entry.cluster, 'sync', return_value=0), \
                patch('subprocess.check_output', side_effect=AssertionError('screening started')), \
                patch('builtins.print'), self.assertRaisesRegex(RuntimeError, 'screening is disabled'):
            entry.main()

    def test_new_checkpoint_starts_empty_and_cannot_inherit_legacy_results(self):
        ledger = c.Ledger(self.root / 'new.sqlite3')
        self.addCleanup(ledger.close)
        groups = [('demo_clean', 'a'), ('demo_randomized', 'a')]
        ledger.initialize(groups, 'checkpoint-a', target=10)
        ledger.initialize(groups, 'checkpoint-a', target=10)
        report = ledger.report()
        self.assertEqual((report['planned'], report['completed'], report['needs_screening']), (20, 0, 20))
        ledger.add_candidates([dict(self.candidates[0], mode='demo_clean')])
        self.assertEqual(len(ledger.pending()), 1)
        with self.assertRaisesRegex(ValueError, 'identity'):
            ledger.initialize(groups, 'checkpoint-b', target=10)
        with self.assertRaisesRegex(ValueError, 'legacy'):
            ledger.import_history(self.legacy, 'old-history', target=10)
        with self.assertRaisesRegex(ValueError, 'legacy'):
            self.ledger.initialize(groups, 'checkpoint-a', target=10)

    def test_checkpoint_path_identifies_new_campaign_when_no_checksum_is_provided(self):
        checkpoint = '/horizon-bucket/robot_lab/users/yaoting.huang-labs/model/a.pt'
        (self.root / 'new').mkdir()
        with patch.object(entry.config, 'IMPORT_HISTORY', False), \
                patch.object(entry.config, 'CHECKPOINT', checkpoint), \
                patch.object(entry.config, 'CHECKPOINT_SHA256', None):
            ledger = entry.bootstrap(self.root / 'new', None)
            ledger.close()
            with patch.object(entry.config, 'CHECKPOINT', checkpoint + '.other'), \
                    self.assertRaisesRegex(ValueError, 'identity'):
                other = entry.bootstrap(self.root / 'new', None)
                other.close()

    def test_ten_gpu_shards_cover_one_thousand_unique_episodes(self):
        jobs = [dict(seed=i) for i in range(1000)]
        shards = c.distribute(jobs, 10)
        self.assertEqual(len(shards), 40)
        self.assertTrue(all(len(shard) == 25 for shard in shards))
        self.assertEqual(len({job['seed'] for shard in shards for job in shard}), 1000)

    def test_status_exports_partial_then_complete_rates_without_platform_access(self):
        result = self.root / 'results'
        argv = ['robotwin2', '--status', '--directory', str(self.root), '--result-root', str(result)]
        with patch.object(sys, 'argv', argv), patch.object(entry.cluster, 'manager') as manager, \
                patch('builtins.print'):
            self.assertEqual(entry.main(), 0)
            report = json.loads((result / 'summary.json').read_text())
            self.assertIsNone(report['success_rate'])
            self.assertIn('未完成', (result / 'summary.md').read_text())
            self.assertIsNone(report['modes']['clean']['success_rate'])
            self.assertEqual(report['completed'], 1)
            with (result / 'tasks.csv').open() as file:
                self.assertEqual(next(csv.DictReader(file))['success_rate'], '')
            job = self.ledger.pending()[0]
            self.ledger.reserve('complete', [[job]])
            self.ledger.record('complete', 0, [dict(job, status='complete', success=False)])
            self.assertEqual(entry.main(), 0)
            manager.assert_not_called()
        report = json.loads((result / 'summary.json').read_text())
        self.assertEqual((report['completed'], report['successes'], report['success_rate']), (2, 1, .5))
        self.assertIn('整体成功率：50.00%', (result / 'summary.md').read_text())
        self.assertEqual(report['modes']['clean']['success_rate'], .5)
        self.assertEqual(report['groups']['clean/a']['success_rate'], .5)
        manifest = json.loads((result / 'manifest.json').read_text())
        self.assertEqual(manifest['campaign'], str(self.root))
        self.assertEqual(manifest['checkpoint_sha256'], entry.config.CHECKPOINT_SHA256)
        with (result / 'tasks.csv').open() as file:
            row = next(csv.DictReader(file))
        self.assertEqual((row['mode'], row['task'], row['completed'], row['success_rate']),
                         ('clean', 'a', '2', '0.5'))

    def test_export_cannot_overwrite_other_campaign_or_historical_outputs(self):
        result = self.root / 'results'
        result.mkdir()
        artifact = result / 'summary.json'
        artifact.write_text('historical output')
        argv = ['robotwin2', '--status', '--directory', str(self.root), '--result-root', str(result)]
        with patch.object(sys, 'argv', argv), self.assertRaisesRegex(ValueError, 'result directory'):
            entry.main()
        self.assertEqual(artifact.read_text(), 'historical output')
        self.assertEqual({path.name for path in result.iterdir()}, {'summary.json'})
        (result / 'manifest.json').write_text(json.dumps({'campaign': '/another/campaign'}))
        with patch.object(sys, 'argv', argv), self.assertRaisesRegex(ValueError, 'result directory'):
            entry.main()
        self.assertEqual(artifact.read_text(), 'historical output')
        self.assertEqual({path.name for path in result.iterdir()}, {'summary.json', 'manifest.json'})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ledger = c.Ledger(self.root / 'state.sqlite3')
        self.addCleanup(self.ledger.close)
        self.legacy = [dict(mode='clean', task='a', offset=i, seed=10 + i, status='complete' if i == 0 else 'execution_error', success=True if i == 0 else None) for i in range(2)]
        self.ledger.import_history(self.legacy, 'history-hash', target=2)
        self.candidates = [dict(mode='clean', task='a', seed=s, offset=i, instruction=f'do {s}', cache='cache') for i, s in enumerate((10, 11, 12, 13, 14))]
        self.ledger.add_candidates(self.candidates)

    def test_only_missing_count_with_never_tested_seed_is_selected(self):
        self.assertEqual([r['seed'] for r in self.ledger.pending()], [12])
        self.ledger.reserve('round', [[self.ledger.pending()[0]]])
        self.assertEqual(self.ledger.pending(), [])
        self.assertEqual(self.ledger.report()['reserved'], 1)

    def test_policy_failure_counts_and_is_never_retested(self):
        job = self.ledger.pending()[0]
        self.ledger.reserve('round', [[job]])
        row = dict(job, status='complete', success=False)
        self.ledger.record('round', 0, [row])
        self.ledger.record('round', 0, [row])
        self.assertEqual(self.ledger.pending(), [])
        report = self.ledger.report()
        self.assertEqual((report['completed'], report['successes'], report['success_rate']), (2, 1, 0.5))
        with self.assertRaises(ValueError):
            self.ledger.record('round', 0, [dict(row, success=True)])

    def test_seed_rejection_selects_different_seed_but_unknown_error_blocks(self):
        job = self.ledger.pending()[0]
        self.ledger.reserve('r1', [[job]])
        self.ledger.record('r1', 0, [dict(job, status='invalid_seed', success=None)])
        self.assertEqual(self.ledger.pending()[0]['seed'], 13)
        job = self.ledger.pending()[0]
        self.ledger.reserve('r2', [[job]])
        self.ledger.record('r2', 0, [dict(job, status='execution_error', success=None)])
        self.assertEqual(self.ledger.pending(), [])
        report = self.ledger.report()
        self.assertEqual(report['blocked'], 1)
        self.assertIsNone(report['success_rate'])

    def test_terminal_unstarted_suffix_can_be_released_but_completed_prefix_cannot(self):
        jobs = self.ledger.pending()
        self.ledger.reserve('r', [jobs])
        self.ledger.release('r', 0, [])
        self.assertEqual(self.ledger.pending(), jobs)
        self.ledger.reserve('r2', [jobs])
        self.ledger.record('r2', 0, [dict(jobs[0], status='complete', success=False)])
        with self.assertRaises(ValueError):
            self.ledger.release('r2', 0, [])

    def test_history_cannot_be_reimported_with_changed_results(self):
        self.ledger.import_history(self.legacy, 'history-hash', target=2)
        with self.assertRaises(ValueError):
            self.ledger.import_history(self.legacy, 'different-hash', target=2)
        with self.assertRaises(ValueError):
            self.ledger.add_candidates([dict(self.candidates[-1], instruction='changed')])
        self.ledger.add_candidates([dict(self.candidates[-1], cache='another-cache', instruction='different')])
        self.assertEqual(self.ledger.pending()[0]['seed'], 12)

    def test_expanding_target_keeps_history_and_all_attempted_seeds(self):
        self.ledger.set_target(3)
        self.assertEqual([r['seed'] for r in self.ledger.pending()], [12, 13])
        with self.assertRaises(ValueError):
            self.ledger.set_target(1)

    def test_receipt_must_be_owned_by_exact_worker_and_follow_assignment(self):
        job = self.ledger.pending()[0]
        self.ledger.reserve('r', [[job], []])
        row = dict(job, status='complete', success=True)
        for worker, rows in ((1, [row]), (0, [dict(row, seed=99)]), (0, [row, row])):
            with self.subTest(worker=worker, rows=rows), self.assertRaises(ValueError):
                self.ledger.record('r', worker, rows)

    def test_no_candidates_does_not_invent_full_success_rate(self):
        self.ledger.set_target(100)
        report = self.ledger.report()
        self.assertEqual(report['planned'], 100)
        self.assertIsNone(report['success_rate'])
        self.assertEqual(len(self.ledger.pending()), 3)
        self.assertEqual(report['needs_screening'], 96)

    def test_distribution_balanced_and_disjoint(self):
        jobs = [dict(seed=i) for i in range(17)]
        shards = c.distribute(jobs, 2)
        self.assertEqual([sum(map(len, shards[i:i + 4])) for i in (0, 4)], [9, 8])
        self.assertEqual(len({j['seed'] for s in shards for j in s}), 17)
        self.assertEqual(shards[0], [jobs[0], jobs[8], jobs[16]])
        self.assertEqual(shards[4], [jobs[1], jobs[9]])

    def test_verified_fix_retires_error_without_rewriting_receipt_or_retesting_seed(self):
        job = self.ledger.pending()[0]
        self.ledger.reserve('r', [[job]])
        row = dict(job, status='execution_error', success=None)
        self.ledger.record('r', 0, [row])
        evidence = {'fix': 'prepared-success-state-v1', 'native_sha256': 'a' * 64, 'evaluator_sha256': 'b' * 64}
        with self.assertRaises(ValueError):
            self.ledger.resolve_error('r', 0, 0, {})
        self.ledger.resolve_error('r', 0, 0, evidence)
        self.ledger.resolve_error('r', 0, 0, evidence)
        self.ledger.record('r', 0, [row])
        self.assertEqual(self.ledger.assigned('r', 0)[0]['receipt'], c.encoded(row))
        self.assertEqual(self.ledger.pending()[0]['seed'], 13)
        self.assertEqual(self.ledger.report()['retired_errors'], 1)
        self.assertEqual(self.ledger.report()['blocked'], 0)
        self.assertEqual(self.ledger.report()['completed'], 1)
        with self.assertRaises(ValueError):
            self.ledger.resolve_error('r', 0, 0, dict(evidence, native_sha256='c' * 64))

class InputTest(unittest.TestCase):

    def test_existing_and_structured_screening_layouts_are_verified_without_rescreening(self):
        for layout in (None, 'simulation-relative-v1'):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / 'source'
                files = ('robotwin2_prepare_seeds.py', 'robotwin2_prepare_driver.py', 'robotwin2_prepared_seeds.py', 'robotwin2_smoke_driver.py', 'run_robotwin.py') if layout is None else ('robotwin2/prepare.py', 'robotwin2/expert.py', 'robotwin2/seeds.py', 'scripts/robotwin2_smoke_driver.py', 'scripts/run_robotwin.py')
                base = source / 'evaluation/simulation'
                if layout is None:
                    base /= 'scripts'
                for name in files:
                    path = base / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text('screened source')
                metadata = dict(image_id=c.IMAGE_ID, target=1, modes=['clean'], tasks=['a'], source_hashes={name: c.digest(base / name) for name in files})
                if layout:
                    metadata['source_layout'] = layout
                cache = dict(format='uflow_robotwin2_prepared_seeds_v1', metadata=metadata, tasks={'clean/a': [dict(seed=20, instruction='do it')]})
                p = root / 'cache.json'
                p.write_text(json.dumps(cache))
                state = root / 'campaign'
                state.mkdir()
                ledger = c.Ledger(state / 'state.sqlite3')
                self.addCleanup(ledger.close)
                ledger.import_history([dict(mode='clean', task='a', offset=0, seed=10, status='execution_error', success=None)], 'history', target=1)
                key = c.import_cache(ledger, state, p, source)
                c.import_cache(ledger, state, p, source)
                self.assertEqual(len(ledger.pending()), 1)
                self.assertEqual(ledger.pending()[0]['seed'], 20)
                self.assertEqual({item.name for item in (state / 'inputs' / key).iterdir()}, {'cache.json'})
                (base / files[0]).write_text('tampered source')
                c.import_cache(ledger, state, p, source)  # Already validated and frozen.
                new_state = root / 'another-campaign'
                new_state.mkdir()
                with self.assertRaisesRegex(ValueError, 'source hash'):
                    c.import_cache(ledger, new_state, p, source)
                (state / 'inputs' / key / 'cache.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'modified'):
                    c.import_cache(ledger, state, p, source)

class AutoResumeTest(unittest.TestCase):

    def setUp(self):
        self.plan = [{'mode': 'clean', 'task': 'x', 'seeds': [10, 11, 12]}]
        self.jobs = [{'mode': 'clean', 'task': 'x', 'offset': i, 'seed': 10 + i} for i in range(3)]
        self.initial = [{**j, 'status': 'complete' if i == 0 else 'execution_error', 'success': True if i == 0 else None} for i, j in enumerate(self.jobs)]

    def test_multiple_rounds_only_pending(self):
        rows = [{**self.jobs[1], 'status': 'complete', 'success': False}]
        result, pending = history.reconcile(self.plan, self.initial, [([[self.jobs[1]], [], [], []], [rows, [], [], []], [])])
        self.assertEqual((result['completed'], result['successes'], result['execution_errors']), (2, 1, 1))
        self.assertEqual(pending, [self.jobs[2]])

    def test_reject_duplicate_complete_wrong_owner_missing_and_wrong_seed(self):
        good = {**self.jobs[1], 'status': 'complete', 'success': True}
        cases = [([[self.jobs[0]], [], [], []], [[self.initial[0]], [], [], []]), ([[self.jobs[1]], [], [], []], [[], [good], [], []]), ([[self.jobs[1]], [], [], []], [[], [], [], []]), ([[self.jobs[1]], [], [], []], [[{**good, 'seed': 99}], [], [], []]), ([[self.jobs[1]], [], [], []], [[good, good], [], [], []])]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                history.reconcile(self.plan, self.initial, [(case[0], case[1], [])])

    def test_active_assignments_are_reserved_and_not_resubmitted(self):
        result, pending = history.reconcile(self.plan, self.initial, [([], [], [self.jobs[1]])])
        self.assertEqual(result['reserved'], 1)
        self.assertEqual(pending, [self.jobs[2]])
        for reserved in ([self.jobs[0]], [self.jobs[1], self.jobs[1]], [{**self.jobs[1], 'seed': 999}]):
            with self.assertRaises(ValueError):
                history.reconcile(self.plan, self.initial, [([], [], reserved)])

    def test_initial_receipts_reject_missing_duplicate_wrong_seed_and_invalid_result(self):
        cases = (self.initial[:-1], self.initial + [self.initial[0]],
                 [self.initial[0], dict(self.initial[1], seed=99), self.initial[2]],
                 [dict(self.initial[0], success=None), *self.initial[1:]])
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                history.reconcile(self.plan, rows, [])

    def test_only_provably_unstarted_suffix_can_be_rescheduled(self):
        state = SimpleNamespace(json=lambda: {'planned': 2, 'attempted': 1})
        attempts = SimpleNamespace(text=json.dumps(self.initial[1]))

        def fake_get(root, path, optional=False):
            if path.endswith('worker_status.json'):
                return state
            if path.endswith('attempts.jsonl'):
                return attempts
            return None
        with patch.object(history, 'get', side_effect=fake_get):
            self.assertEqual(history.recorded_worker('root', 0, self.jobs[1:]), [self.initial[1]])

        def interrupted(root, path, optional=False):
            if path.endswith('.log'):
                return SimpleNamespace(text='started')
            return fake_get(root, path, optional)
        with patch.object(history, 'get', side_effect=interrupted), self.assertRaises(RuntimeError):
            history.recorded_worker('root', 0, self.jobs[1:])

    def test_stopped_before_start_needs_no_application_evidence(self):
        stopped = SimpleNamespace(status='Stopped', start_time=None)
        with patch.object(history, 'get', return_value=None):
            self.assertTrue(history.never_started(stopped, 'root', [self.jobs[:1], [], [], []]))
        with patch.object(history, 'get', return_value=SimpleNamespace()), self.assertRaises(RuntimeError):
            history.never_started(stopped, 'root', [self.jobs[:1], [], [], []])
        started = SimpleNamespace(status='Stopped', start_time='10:00', job_id='example')
        with patch.object(history, 'get', return_value=None), self.assertRaises(RuntimeError):
            history.never_started(started, 'root', [self.jobs[:1], [], [], []])

class SummaryTest(unittest.TestCase):

    def test_incomplete_or_error_never_becomes_a_full_score(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(10))}]
        rows = [dict(mode='demo_clean', task='x', offset=i, seed=i, status='complete', success=True, gpu_shard=i // 4, worker=i % 4) for i in range(9)]
        report = history.summarize(plan, rows)
        self.assertEqual(report['completed'], 9)
        self.assertEqual(report['missing'], 1)
        self.assertIsNone(report['overall_success_rate'])
        rows.append(dict(mode='demo_clean', task='x', offset=9, seed=9, status='execution_error', success=None, gpu_shard=2, worker=1))
        report = history.summarize(plan, rows)
        self.assertEqual(report['execution_errors'], 1)
        self.assertEqual(report['missing'], 0)
        self.assertIsNone(report['overall_success_rate'])
        rows[-1].update(status='complete', success=False)
        self.assertEqual(history.summarize(plan, rows)['overall_success_rate'], 0.9)

    def test_duplicate_and_wrong_shard_are_rejected(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(10))}]
        row = dict(mode='demo_clean', task='x', offset=0, seed=0, status='complete', success=True, gpu_shard=0, worker=0)
        with self.assertRaises(ValueError):
            history.summarize(plan, [row, row])
        with self.assertRaises(ValueError):
            history.summarize(plan, [{**row, 'worker': 1}])

    def test_assignment_uses_global_index_not_per_task_offset(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(10))}, {'mode': 'demo_clean', 'task': 'y', 'seeds': list(range(10))}]
        row = dict(mode='demo_clean', task='y', offset=0, seed=0, status='complete', success=True, gpu_shard=2, worker=2)
        self.assertEqual(history.summarize(plan, [row])['completed'], 1)
        with self.assertRaises(ValueError):
            history.summarize(plan, [{**row, 'gpu_shard': 0}])

    def test_historical_five_worker_receipts_can_still_be_checked(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(10))}]
        row = dict(mode='demo_clean', task='x', offset=9, seed=9, status='complete', success=True, gpu_shard=1, worker=4)
        self.assertEqual(history.summarize(plan, [row], workers_per_gpu=5)['completed'], 1)
        with self.assertRaises(ValueError):
            history.summarize(plan, [row], workers_per_gpu=4)

    def test_resume_combines_old_complete_results_without_duplicates(self):
        plan = [{'mode': 'demo_clean', 'task': 'x', 'seeds': list(range(2))}]
        old = [dict(mode='demo_clean', task='x', offset=0, seed=0, status='complete', success=True, gpu_shard=0, worker=0)]
        new = [dict(mode='demo_clean', task='x', offset=1, seed=1, status='complete', success=False, gpu_shard=0, worker=1)]
        report = history.summarize(plan, new, previous_completed=old)
        self.assertEqual(report['completed'], 2)
        self.assertEqual(report['overall_success_rate'], 0.5)
        with self.assertRaises(ValueError):
            history.summarize(plan, new + old, previous_completed=old)
