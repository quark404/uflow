"""Simulation plugin entry points and fixed-seed scheduling. Last modified: 2026-11-19."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


class PluginEntrypointsTest(unittest.TestCase):
    def test_robotwin_lists_50_tasks_without_simulator(self):
        result = subprocess.run([sys.executable, '-m', 'evaluation.simulation.benchmarks.robotwin2.run',
                                 '--list-tasks'], check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout)['task_count'], 50)

    def test_local_container_uses_selected_gpu_and_writable_result(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from evaluation.simulation.benchmarks.robotwin2.launcher import launch_container
        with TemporaryDirectory() as directory:
            root = Path(directory)
            seed = root / 'seeds.json'
            seed.write_text('{}')
            args = ['--prepared-seeds', str(seed), '--result-root', str(root / 'result')]
            with patch('evaluation.simulation.benchmarks.robotwin2.launcher.subprocess.check_output',
                       return_value='sha256:example'), patch('evaluation.simulation.benchmarks.robotwin2.launcher.subprocess.run') as run:
                launch_container(args, gpu='0', prepare=False)
            command = run.call_args.args[0]
            self.assertIn('device=0', command)
            self.assertIn('ROBOTWIN_CLIENT_IMAGE_ID=sha256:example', command)
            self.assertEqual(command[-4:], args)

    def test_campaign_workers_use_standard_entrypoint(self):
        from importlib import import_module
        from tempfile import TemporaryDirectory
        worker = import_module('deployment.5090.robotwin2_cluster_test.worker')
        with TemporaryDirectory() as directory:
            work = Path(directory)
            bundle = work / 'screen_inputs/cache'
            bundle.mkdir(parents=True)
            (bundle / 'cache.json').write_text(json.dumps({'metadata': {'run_seed': 0}}))
            job = {'cache': 'cache', 'task': 'adjust_bottle', 'mode': 'demo_clean', 'offset': 7}
            command = worker.client_command(work, work / 'out', 0, job)
        self.assertIn('evaluation.simulation.benchmarks.robotwin2.run', command)
        self.assertEqual(command[command.index('--seed-offset') + 1], '7')

class LiberoRolloutTest(unittest.TestCase):
    def test_rollout_waits_then_stops_on_environment_success(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import numpy as np
        from evaluation.simulation.benchmarks.libero.run import run_episode
        env = SimpleNamespace(reset=Mock(), set_init_state=Mock(return_value={'frame': 0}),
                              step=Mock(side_effect=[({'frame': 1}, 0, False, {}),
                                                     ({'frame': 2}, 0, True, {})]))
        model = SimpleNamespace(reset=Mock(), step=Mock(return_value=np.zeros(7)))
        self.assertEqual(run_episode(env, model, 'state', 'task', 5, 1), (True, 1))
        self.assertEqual(env.step.call_args_list[0].args[0], [0.0] * 6 + [-1.0])
        model.step.assert_called_once_with({'frame': 1}, 'task')


if __name__ == '__main__':
    unittest.main()
