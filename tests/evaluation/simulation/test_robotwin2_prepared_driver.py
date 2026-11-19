"""One-time screening, fixed seed scheduling and expert-free policy initialization. Last modified: 2026-11-19."""
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from evaluation.simulation.benchmarks.robotwin2.seeds import SeedJournal, screen, make_cache, plan_shards
import subprocess
import threading
from evaluation.simulation.benchmarks.robotwin2.prepare import screen_groups

class Unstable(Exception):
    pass

class FakeTask:

    def __init__(self):
        self.calls = []
        self.test_num = self.suc = 0
        self.eval_success = False
        self.take_action_cnt = 0
        self.step_lim = 1

    def setup_demo(self, *, now_ep_num, seed, is_test, **args):
        self.calls.append(('setup', seed, now_ep_num, args['render_freq']))
        self.seed, self.take_action_cnt, self.eval_success = (seed, 0, False)
        if seed == 100001 and args['render_freq'] == 5:
            raise Unstable('policy setup')

    def play_once(self):
        self.calls.append(('expert', self.seed))
        self.plan_success = self.seed != 100000
        return {'info': {'object': 'bottle'}}

    def check_success(self):
        return True

    def close_env(self, clear_cache=False):
        self.calls.append(('close', self.seed))

    def set_instruction(self, instruction):
        self.calls.append(('instruction', instruction))

    def get_obs(self):
        return {}

def load_drivers():
    upstream = types.ModuleType('eval_policy')

    def evaluate(task, model, observation):
        task.take_action_cnt += 1
        task.eval_success = True
        print('step: 1 / 1')
    upstream.eval_function_decorator = lambda policy, name: evaluate if name == 'eval' else lambda model: None
    upstream.generate_episode_descriptions = lambda *args: [{'seen': ['hello'], 'unseen': ['other']}]
    actor = types.ModuleType('envs.utils.create_actor')
    actor.UnStableError = Unstable
    base = types.ModuleType('envs._base_task')

    class BaseTask:

        def get_cluttered_table(self, cluttered_numbers=10, xlim=[-0.59, 0.59], ylim=[-0.34, 0.34], zlim=[0.741]):
            xlim[0] += 0.3
            return xlim[:]
    base.Base_Task = BaseTask
    smoke = types.ModuleType('evaluation.simulation.benchmarks.robotwin2.embodiment')
    smoke.local_embodiment = lambda args, root: None
    modules = {'eval_policy': upstream, 'envs': types.ModuleType('envs'), 'envs.utils': types.ModuleType('envs.utils'), 'envs.utils.create_actor': actor, 'envs._base_task': base, 'evaluation.simulation.benchmarks.robotwin2.embodiment': smoke}
    modules['envs.utils'].ArmTag = str
    modules['envs.utils'].get_face_prod = lambda q, a, b: q[0]
    for name in ('evaluation.simulation.benchmarks.robotwin2.expert', 'evaluation.simulation.benchmarks.robotwin2.policy'):
        sys.modules.pop(name, None)
    with patch.dict(sys.modules, modules):
        prepare = importlib.import_module('evaluation.simulation.benchmarks.robotwin2.expert')
        modules[prepare.__name__] = prepare
        policy = importlib.import_module('evaluation.simulation.benchmarks.robotwin2.policy')
    return (prepare, policy, modules)

class PreparedDriverTest(unittest.TestCase):

    def test_skip_wrist_rgb_skips_wrist_capture_and_restores_camera_setting(self):
        _, policy, _ = load_drivers()

        class Camera:
            collect_wrist_camera = True

            def __init__(self):
                self.captured = []

            def update_picture(self):
                self.captured.extend(['left', 'right'] if self.collect_wrist_camera else [])
                self.captured.append('head')

            def get_rgba(self):
                return {'head': 'head image', **(
                    {'left': 'left image', 'right': 'right image'} if self.collect_wrist_camera else {})}

            def get_config(self):
                return self.collect_wrist_camera

        camera = Camera()
        policy.skip_wrist_rgb(camera)
        camera.update_picture()
        self.assertEqual(camera.captured, ['head'])
        self.assertEqual(camera.get_rgba(), {'head': 'head image'})
        self.assertTrue(camera.get_config())
        self.assertTrue(camera.collect_wrist_camera)

        class BrokenCamera(Camera):
            def get_rgba(self):
                raise RuntimeError('capture failed')

        broken = BrokenCamera()
        policy.skip_wrist_rgb(broken)
        with self.assertRaisesRegex(RuntimeError, 'capture failed'):
            broken.get_rgba()
        self.assertTrue(broken.collect_wrist_camera)

    def test_skip_wrist_rgb_applied_after_each_scene_setup(self):
        _, policy, modules = load_drivers()
        task = FakeTask()
        original_setup = task.setup_demo

        def setup(**kwargs):
            original_setup(**kwargs)
            task.cameras = object()

        task.setup_demo = setup
        args = {'render_freq': 5, 'clear_cache_freq': 5, 'policy_name': 'uflow',
                'eval_video_log': False, 'left_robot_file': '/tmp/robot',
                'right_robot_file': '/tmp/robot', 'data_type': {'rgb': True, 'qpos': True}}
        episodes = [{'seed': 100002, 'offset': 0, 'instruction': 'one'},
                    {'seed': 100003, 'offset': 1, 'instruction': 'two'}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules), \
                patch.dict(os.environ, {'ROBOTWIN_EVAL_RESULT_ROOT': directory,
                                        'UFLOW_ROBOTWIN_PREPARED_EPISODES': json.dumps(episodes),
                                        'UFLOW_ROBOTWIN_SKIP_WRIST_RGB': '1'}), \
                patch.object(policy, 'skip_wrist_rgb') as optimize:
            policy.evaluate('adjust_bottle', task, args, None, 100000, test_num=2)
        self.assertEqual(optimize.call_count, 2)
        self.assertIsNot(optimize.call_args_list[0].args[0], optimize.call_args_list[1].args[0])

    def test_skip_wrist_rgb_rejects_other_image_modalities(self):
        _, policy, modules = load_drivers()
        args = {'render_freq': 5, 'clear_cache_freq': 5, 'policy_name': 'uflow',
                'eval_video_log': False, 'left_robot_file': '/tmp/robot',
                'right_robot_file': '/tmp/robot', 'data_type': {'rgb': True, 'depth': True}}
        episodes = [{'seed': 100002, 'offset': 0, 'instruction': 'one'}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules), \
                patch.dict(os.environ, {'ROBOTWIN_EVAL_RESULT_ROOT': directory,
                                        'UFLOW_ROBOTWIN_PREPARED_EPISODES': json.dumps(episodes),
                                        'UFLOW_ROBOTWIN_SKIP_WRIST_RGB': '1'}):
            with self.assertRaisesRegex(ValueError, 'skip-wrist RGB'):
                policy.evaluate('adjust_bottle', FakeTask(), args, None, 100000, test_num=1)

    def test_success_state_is_initialized_from_each_new_scene_without_expert(self):
        _, policy, modules = load_drivers()
        for name in ('put_object_cabinet', 'place_object_scale', 'open_laptop'):
            with self.subTest(task=name), patch.dict(sys.modules, modules):
                task = FakeTask()
                for side, height in ((-1, 0.73), (1, 0.82)):
                    actor = types.SimpleNamespace(get_pose=lambda: types.SimpleNamespace(p=[side, 0, height], q=[side, 0, 0, 0]))
                    task.object = task.laptop = actor
                    policy.initialize_success_state(name, task)
                    expected = ('left' if side > 0 else 'right') if name == 'open_laptop' else 'right' if side > 0 else 'left'
                    self.assertEqual(task.arm_tag, expected)
                    if name == 'put_object_cabinet':
                        self.assertEqual(task.origin_z, height)
                self.assertFalse(task.calls)

    def test_policy_initializes_success_state_before_first_action(self):
        _, policy, modules = load_drivers()
        task = FakeTask()

        def initialize(name, environment):
            self.assertIn(('setup', 100002, 0, 5), environment.calls)
            self.assertEqual(environment.take_action_cnt, 0)
            environment.calls.append(('initialized', name))
        args = {'render_freq': 5, 'clear_cache_freq': 5, 'policy_name': 'uflow', 'eval_video_log': False, 'left_robot_file': '/tmp/robot', 'right_robot_file': '/tmp/robot'}
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules), patch.dict(os.environ, {'ROBOTWIN_EVAL_RESULT_ROOT': directory, 'UFLOW_ROBOTWIN_PREPARED_EPISODES': json.dumps([{'seed': 100002, 'offset': 0, 'instruction': 'hello'}])}), patch.object(policy, 'initialize_success_state', side_effect=initialize):
            policy.evaluate('put_object_cabinet', task, args, None, 100000, test_num=1)
        self.assertIn(('initialized', 'put_object_cabinet'), task.calls)
        self.assertNotIn('expert', [call[0] for call in task.calls])

    def test_missing_grasp_pose_is_rejected_but_unrelated_assertion_is_not(self):
        for action_origin in (True, False):
            with self.subTest(action_origin=action_origin):
                prepare, _, modules = load_drivers()
                contract = {'task': 'put_object_cabinet', 'mode': 'demo_randomized', 'run_seed': 0, 'target': 1, 'instruction_type': 'unseen', 'metadata_sha256': 'x'}
                namespace = {}
                filename = '/opt/RoboTwin/envs/utils/action.py' if action_origin else '/other.py'
                exec(compile('def __init__():\n    raise AssertionError("target_pose cannot be None for move action.")', filename, 'exec'), namespace)

                class BrokenExpert(FakeTask):

                    def play_once(self):
                        if self.seed == 100000:
                            namespace['__init__']()
                        return super().play_once()
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'ledger.sqlite3'
                    args = {'render_freq': 5, 'task_config': 'demo_randomized', 'left_robot_file': '/tmp/robot', 'right_robot_file': '/tmp/robot'}
                    env = {'ROBOTWIN_EVAL_RESULT_ROOT': directory, 'UFLOW_ROBOTWIN_SCREEN_JOURNAL': str(path), 'UFLOW_ROBOTWIN_SCREEN_CONTRACT': json.dumps(contract), 'UFLOW_ROBOTWIN_MAX_CANDIDATES': '5'}
                    with patch.dict(sys.modules, modules), patch.dict(os.environ, env):
                        if action_origin:
                            prepare.screen_task('put_object_cabinet', BrokenExpert(), args, None, 100000, test_num=1, instruction_type='unseen')
                        else:
                            with self.assertRaises(AssertionError):
                                prepare.screen_task('put_object_cabinet', BrokenExpert(), args, None, 100000, test_num=1, instruction_type='unseen')
                    with SeedJournal(path, contract) as journal:
                        rows = journal.rows()
                    self.assertEqual(rows[0]['status'], 'rejected_expert' if action_origin else 'error')
                    if action_origin:
                        self.assertEqual(rows[-1]['status'], 'valid')

    def test_index_error_after_failed_expert_plan_is_rejected_only(self):
        for plan_success in (False, True):
            with self.subTest(plan_success=plan_success):
                prepare, _, modules = load_drivers()
                contract = {'task': 'put_bottles_dustbin', 'mode': 'demo_randomized', 'run_seed': 0, 'target': 1, 'instruction_type': 'unseen', 'metadata_sha256': 'x'}

                class BrokenExpert(FakeTask):

                    def play_once(self):
                        if self.seed == 100000:
                            self.plan_success = plan_success
                            raise IndexError('list index out of range')
                        return super().play_once()
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'ledger.sqlite3'
                    args = {'render_freq': 5, 'task_config': 'demo_randomized', 'left_robot_file': '/tmp/robot', 'right_robot_file': '/tmp/robot'}
                    env = {'ROBOTWIN_EVAL_RESULT_ROOT': directory, 'UFLOW_ROBOTWIN_SCREEN_JOURNAL': str(path), 'UFLOW_ROBOTWIN_SCREEN_CONTRACT': json.dumps(contract), 'UFLOW_ROBOTWIN_MAX_CANDIDATES': '5'}
                    with patch.dict(sys.modules, modules), patch.dict(os.environ, env):
                        if plan_success:
                            with self.assertRaises(IndexError):
                                prepare.screen_task('put_bottles_dustbin', BrokenExpert(), args, None, 100000, test_num=1, instruction_type='unseen')
                        else:
                            prepare.screen_task('put_bottles_dustbin', BrokenExpert(), args, None, 100000, test_num=1, instruction_type='unseen')
                    with SeedJournal(path, contract) as journal:
                        rows = journal.rows()
                    self.assertEqual(rows[0]['status'], 'error' if plan_success else 'rejected_expert')
                    if not plan_success:
                        self.assertEqual(rows[-1]['status'], 'valid')

    def test_prepare_expert_once_then_policy_uses_instruction_without_expert(self):
        prepare, policy, modules = load_drivers()
        contract = {'task': 'adjust_bottle', 'mode': 'demo_clean', 'run_seed': 0, 'target': 1, 'instruction_type': 'seen', 'metadata_sha256': 'x'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ledger.sqlite3'
            args = {'render_freq': 5, 'clear_cache_freq': 5, 'task_config': 'demo_clean', 'policy_name': 'uflow', 'eval_video_log': False, 'left_robot_file': '/tmp/robot', 'right_robot_file': '/tmp/robot'}
            env = {'ROBOTWIN_EVAL_RESULT_ROOT': directory, 'UFLOW_ROBOTWIN_SCREEN_JOURNAL': str(path), 'UFLOW_ROBOTWIN_SCREEN_CONTRACT': json.dumps(contract), 'UFLOW_ROBOTWIN_MAX_CANDIDATES': '5'}
            screening = FakeTask()
            with patch.dict(sys.modules, modules), patch.dict(os.environ, env):
                prepare.screen_task('adjust_bottle', screening, args.copy(), None, 100000, test_num=1, instruction_type='seen')
            with SeedJournal(path, contract) as journal:
                rows = journal.rows()
            self.assertEqual([(r['seed'], r['status']) for r in rows], [(100000, 'rejected_expert'), (100001, 'rejected_setup'), (100002, 'valid')])
            self.assertEqual(rows[-1]['value'], 'hello')
            self.assertEqual([x[1] for x in screening.calls if x[0] == 'expert'], [100000, 100001, 100002])
            eval_task = FakeTask()
            modules['envs._base_task'].Base_Task.get_cluttered_table = lambda self, cluttered_numbers=10, xlim=[-0.59, 0.59], ylim=[-0.34, 0.34], zlim=[0.741]: None
            env['UFLOW_ROBOTWIN_PREPARED_EPISODES'] = json.dumps([{'seed': 100002, 'instruction': 'hello', 'offset': 0}])
            with patch.dict(sys.modules, modules), patch.dict(os.environ, env):
                policy.evaluate('adjust_bottle', eval_task, args.copy(), None, 100000, test_num=1, instruction_type='seen')
            self.assertNotIn('expert', [x[0] for x in eval_task.calls])
            self.assertEqual([x for x in eval_task.calls if x[0] == 'setup'], [('setup', 100002, 0, 5)])
            self.assertIn(('instruction', 'hello'), eval_task.calls)
            self.assertEqual((eval_task.test_num, eval_task.suc), (1, 1))

class PreparedSeedsTest(unittest.TestCase):

    def test_screen_once_and_resume(self):
        contract = {'task': 'adjust_bottle', 'mode': 'demo_clean', 'run_seed': 0, 'target': 2}
        calls = []

        def assess(seed):
            calls.append(seed)
            if seed == 100000:
                return ('rejected_expert', 'plan failed')
            if seed == 100001:
                return ('rejected_setup', 'unstable')
            return ('valid', f'instruction {seed}')
        with tempfile.TemporaryDirectory() as directory:
            with SeedJournal(Path(directory) / 'ledger.sqlite', contract) as journal:
                rows = screen(journal, assess, max_candidates=10)
                self.assertEqual([(r['seed'], r['status']) for r in rows], [(100000, 'rejected_expert'), (100001, 'rejected_setup'), (100002, 'valid'), (100003, 'valid')])
                self.assertEqual(rows[2]['value'], 'instruction 100002')
            with SeedJournal(Path(directory) / 'ledger.sqlite', contract) as journal:
                screen(journal, assess, max_candidates=10)
            self.assertEqual(calls, [100000, 100001, 100002, 100003])

    def test_failures_block_and_contract_cannot_change(self):
        contract = {'task': 'adjust_bottle', 'mode': 'demo_clean', 'run_seed': 0, 'target': 1}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ledger.sqlite'
            with SeedJournal(path, contract) as journal:
                with self.assertRaisesRegex(RuntimeError, 'broken'):
                    screen(journal, lambda _: (_ for _ in ()).throw(RuntimeError('broken')), max_candidates=2)
            with SeedJournal(path, contract) as journal:
                with self.assertRaisesRegex(RuntimeError, 'reconciliation'):
                    screen(journal, None, max_candidates=2)
            with self.assertRaisesRegex(ValueError, 'contract'):
                with SeedJournal(path, {**contract, 'run_seed': 1}):
                    pass

    def test_cache_and_shards_are_complete_unique_and_resume_excludes_completed(self):
        meta = {'run_seed': 0, 'target': 2, 'image_id': 'sha256:image', 'tasks': ['a', 'b'], 'modes': ['demo_clean', 'demo_randomized']}
        rows = {f'{mode}/{task}': [{'seed': 100000, 'status': 'valid', 'value': 'hello'}, {'seed': 100002, 'status': 'valid', 'value': 'world'}] for mode in meta['modes'] for task in meta['tasks']}
        cache = make_cache(meta, rows)
        shards = plan_shards(cache, gpus=2, workers=4, completed=[('demo_clean', 'a', 100000)])
        flat = [row for shard in shards for row in shard]
        self.assertEqual(len(shards), 8)
        self.assertEqual(len(flat), 7)
        self.assertEqual(len({(r['mode'], r['task'], r['seed']) for r in flat}), 7)
        self.assertNotIn(('demo_clean', 'a', 100000), [(r['mode'], r['task'], r['seed']) for r in flat])
        with self.assertRaisesRegex(ValueError, 'completed'):
            plan_shards(cache, gpus=2, workers=4, completed=[('demo_clean', 'a', 999)])
        self.assertEqual(sum(map(len, plan_shards(cache, gpus=2, workers=4, episodes=1))), 4)
        with self.assertRaisesRegex(ValueError, 'episodes'):
            plan_shards(cache, gpus=2, workers=4, episodes=3)
        rows['demo_clean/a'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            make_cache(meta, rows)

    def test_small_remainder_uses_each_gpu(self):
        cache = {'format': 'uflow_robotwin2_prepared_seeds_v1', 'metadata': {'target': 2, 'modes': ['demo_clean'], 'tasks': ['a']}, 'tasks': {'demo_clean/a': [{'seed': 100000, 'instruction': 'one'}, {'seed': 100001, 'instruction': 'two'}]}}
        shards = plan_shards(cache, gpus=2, workers=4)
        self.assertEqual([sum(map(len, shards[i:i + 4])) for i in (0, 4)], [1, 1])
        cache['tasks']['demo_clean/a'][0]['seed'] = -1
        with self.assertRaisesRegex(ValueError, 'invalid prepared cache'):
            plan_shards(cache, gpus=2, workers=4)

class PrepareTest(unittest.TestCase):

    def test_parallel_screening_uses_private_local_compiler_caches(self):
        prepare = importlib.import_module('evaluation.simulation.benchmarks.robotwin2.prepare')
        environments = []
        barrier = threading.Barrier(4)

        def run(command, *, env, **kwargs):
            environments.append(env)
            barrier.wait(timeout=5)
            contract = json.loads(env['UFLOW_ROBOTWIN_SCREEN_CONTRACT'])
            with SeedJournal(env['UFLOW_ROBOTWIN_SCREEN_JOURNAL'], contract) as journal:
                journal.start(100000)
                journal.finish(100000, 'valid', 'do the task')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'screen'
            args = ['prepare', '--cache-dir', str(root), '--tasks', 'adjust_bottle', 'dump_bin_bigbin',
                    '--episodes', '1', '--parallel', '4']
            with patch.object(sys, 'argv', args), patch.dict(os.environ, ROBOTWIN_CLIENT_IMAGE_ID='sha256:test'), \
                    patch.object(prepare.subprocess, 'run', side_effect=run):
                prepare.main()
            cache = json.loads((root / 'prepared_seeds.json').read_text())
            self.assertNotIn('runtime_hashes', cache['metadata'])
            self.assertNotIn('source_hashes', cache['metadata'])
            self.assertNotIn('metadata_sha256', json.loads(environments[0]['UFLOW_ROBOTWIN_SCREEN_CONTRACT']))
            self.assertEqual(len(environments), 4)
            for key, name in (('WARP_CACHE_PATH', 'warp'), ('TORCH_EXTENSIONS_DIR', 'torch'),
                              ('XDG_CACHE_HOME', 'cache')):
                paths = [Path(env[key]) for env in environments]
                self.assertEqual(len(set(paths)), 4)
                for path, env in zip(paths, environments):
                    self.assertEqual(path, Path(env['XDG_RUNTIME_DIR']) / name)
                    self.assertFalse(path.parent.exists())

    def test_existing_screening_journal_remains_reusable_without_hashing(self):
        prepare = importlib.import_module('evaluation.simulation.benchmarks.robotwin2.prepare')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'screen'
            root.mkdir()
            metadata = dict(run_seed=0, target=1, image_id='sha256:test', tasks=['adjust_bottle'],
                            modes=['demo_clean'], instruction_rule='seed:0,seed:select',
                            runtime_hashes={'old': 'hash'}, source_hashes={'old': 'hash'})
            (root / 'screen_manifest.json').write_text(json.dumps(metadata))
            contract = dict(task='adjust_bottle', mode='demo_clean', run_seed=0, target=1,
                            instruction_type='seen', metadata_sha256='legacy')
            with SeedJournal(root / 'demo_clean/adjust_bottle/screen.sqlite3', contract) as journal:
                journal.start(100000)
                journal.finish(100000, 'valid', 'do it')
            args = ['prepare', '--cache-dir', str(root), '--tasks', 'adjust_bottle',
                    '--modes', 'demo_clean', '--episodes', '1']
            with patch.object(sys, 'argv', args), patch.dict(os.environ, ROBOTWIN_CLIENT_IMAGE_ID='sha256:test'), \
                    patch.object(prepare.subprocess, 'run', side_effect=AssertionError('rescreened')):
                prepare.main()
            cache = json.loads((root / 'prepared_seeds.json').read_text())
            self.assertEqual(cache['tasks']['demo_clean/adjust_bottle'][0]['seed'], 100000)
            self.assertEqual(cache['metadata'], metadata)

    def test_expert_bridge_does_not_import_policy_server_before_policy_is_requested(self):
        result = subprocess.run([sys.executable, '-B', '-c', "\nimport importlib.abc,sys\nclass NoPolicy(importlib.abc.MetaPathFinder):\n    def find_spec(self, fullname, path=None, target=None):\n        if fullname.split('.')[0] in ('deployment', 'juice'):\n            raise AssertionError('expert-only bridge imported the policy stack')\nsys.meta_path.insert(0, NoPolicy())\nimport evaluation.simulation.benchmarks.robotwin2.driver\n"], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_group_order_is_preserved(self):
        self.assertEqual(screen_groups(list(range(9)), lambda n: n * 2, 4), list(range(0, 18, 2)))

    def test_failed_first_wave_does_not_run_the_rest_of_the_benchmark(self):
        calls = []
        barrier = threading.Barrier(4)

        def run_one(n):
            calls.append(n)
            barrier.wait(timeout=5)
            raise RuntimeError('infrastructure failure')
        with self.assertRaises(RuntimeError):
            screen_groups(list(range(100)), run_one, 4)
        self.assertEqual(set(calls), {0, 1, 2, 3})

    def test_public_prepare_dry_run_needs_no_gpu_or_runtime(self):
        result = subprocess.run([sys.executable, '-m', 'evaluation.simulation.benchmarks.robotwin2.run', '--prepare', '--cache-dir', '/tmp/yaoting.huang-labs/uflow/prepare-dry-run-only', '--tasks', 'adjust_bottle', '--modes', 'demo_clean', '--episodes', '1', '--dry-run'], text=True, capture_output=True, check=True)
        self.assertIn('"simulation_started": false', result.stdout)
        self.assertIn('"target_per_group": 1', result.stdout)
