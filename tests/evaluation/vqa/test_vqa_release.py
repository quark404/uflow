"""Released JUICE models and batch script contracts. Last modified: 2026-11-24."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml

from evaluation.vqa.core.runner import check_inputs, load_policy, load_profile


class ReleaseProfileTest(unittest.TestCase):
    def test_release_directory_routes_to_release_adapter_and_validates_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'model'
            model.mkdir()
            (model / 'config.json').write_text(json.dumps({'source': {'weights': 'ema_fast'}}))
            (model / 'model.safetensors').touch()
            config = {'version': 1, 'source_root': folder, 'output_root': folder,
                      't5_dir': folder, 'vision_dir': folder, 'text_head': folder, 'checkpoint': None,
                      'weights': 'ema_fast', 'device': 'cpu', 'batch': 1, 'steps': 16, 'seed': 0, 'cfg_scale': None}
            (root / 'environment.yaml').write_text(yaml.safe_dump(config))
            profile = {'version': 1, 'model': 'juice_release', 'name': 'release', 'environment': 'environment.yaml',
                       'checkpoint': None, 'benchmarks': ['ai2d'], 'probe_root': folder,
                       'image_root': folder, 'inference': {'weights': 'ema_fast', 'device': 'cpu', 'batch': 1,
                                                          'steps': 16, 'seed': 0, 'cfg_scale': None}}
            (root / 'profile.yaml').write_text(yaml.safe_dump(profile))
            (root / 'config.json').touch()
            (root / 'model.safetensors').touch()
            probe = root / 'ai2d'
            probe.mkdir()
            for i in range(4):
                (probe / f'probe_shard{i}.json').touch()
            (probe / 'drops.json').touch()
            loaded = load_profile(root / 'profile.yaml', checkpoint=str(model), result_root=folder)
            check_inputs(loaded)
            with mock.patch('evaluation.vqa.core.release.ReleasePolicy.from_folder') as loader:
                load_policy(loaded, 'cpu')
            loader.assert_called_once_with(str(model), device='cpu', weights='ema_fast', steps=16,
                                           seed=0, text_head=folder, cfg_scale=None)
            loaded['config']['weights'] = 'model'
            with self.assertRaisesRegex(ValueError, 'ema_fast'):
                check_inputs(loaded)

    def test_release_policy_uses_explicit_head_and_seeded_official_sampler(self):
        import torch
        from types import SimpleNamespace
        from PIL import Image
        from evaluation.vqa.core.release import ReleasePolicy

        pipe = mock.Mock()
        pipe.device = torch.device('cpu')
        pipe.defaults = {'answer': {'steps': 16, 'cfg_scale': 3., 'answer_window': 12, 'precision': 'tf32'}}
        pipe.config = {'source': {'weights': 'ema_fast', 'step': 60000}}
        pipe.question_ids.return_value = [1, 2]
        pipe.answer_states.return_value = torch.ones(1, 8, 2)
        head = mock.Mock()
        head.to.return_value.eval.return_value.requires_grad_.return_value = head
        with mock.patch('juice.model.pipeline.JuicePipeline.from_pretrained', return_value=pipe) as load, \
             mock.patch('juice.model.heads.ParallelTextHead.from_folder', return_value=head) as load_head, \
             mock.patch('evaluation.vqa.core.release.decode_text_states', return_value=['blue']) as decode:
            policy = ReleasePolicy.from_folder('/models/base', text_head='/models/sft/head', device='cpu',
                                               weights='ema_fast', steps=16, seed=7, cfg_scale=None)
            policy.generator.manual_seed(11)
            diagnostics = []
            self.assertEqual(policy.answer([Image.new('RGB', (2, 2))], ['Color?'], diagnostics=diagnostics), ['blue'])
        load.assert_called_once_with('/models/base', device='cpu')
        load_head.assert_called_once_with('/models/sft/head')
        self.assertIs(pipe._text_head, head)
        self.assertEqual(pipe.answer_states.call_args.args[2].initial_seed(), 11)
        self.assertEqual(decode.call_args.kwargs['spans'], [2])
        self.assertEqual(policy.vqa_metadata['cfg_scale'], 3.)
        self.assertEqual(policy.vqa_metadata['release_step'], 60000)

    def test_batch_script_runs_release_and_native_dry_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'release').mkdir()
            checkpoint = root / 'native.pt'
            checkpoint.touch()
            result = subprocess.run(['bash', 'evaluation/vqa/scripts/run_batch.sh',
                                     '--checkpoint', str(root / 'release'), '--checkpoint', str(checkpoint),
                                     '--bench', 'ai2d', '--batch', '2', '--result-root', str(root / 'results'),
                                     '--dry-run'],
                                    env={**os.environ, 'PYTHON': sys.executable}, text=True,
                                    capture_output=True, check=True)
            self.assertIn('juice_release', result.stdout)
            self.assertIn(str(checkpoint), result.stdout)
            self.assertEqual(result.stdout.count('result_dir'), 2)
            self.assertFalse((root / 'results').exists())

    def test_batch_script_resolves_relative_paths_from_callers_directory(self):
        script = Path(__file__).resolve().parents[3] / 'evaluation/vqa/scripts/run_batch.sh'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'release model').mkdir()
            result = subprocess.run(
                ['bash', str(script), '--checkpoint', 'release model', '--bench', 'ai2d',
                 '--result-root=relative results', '--probe-root', 'relative probes',
                 '--dry-run'],
                cwd=root, env={**os.environ, 'PYTHON': sys.executable}, text=True,
                capture_output=True, check=True)
            self.assertIn(str(root / 'release model'), result.stdout)
            self.assertIn(str(root / 'relative results'), result.stdout)
            self.assertIn(str(root / 'relative probes'), result.stdout)
            self.assertFalse((root / 'relative results').exists())


if __name__ == '__main__':
    unittest.main()
