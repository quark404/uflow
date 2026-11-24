"""VQA plugin and runner contracts. Last modified: 2026-11-23."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evaluation.vqa.core.registry import get_benchmark, registered_benchmarks


class PluginsTest(unittest.TestCase):
    def test_installed_package_includes_vqa_configs(self):
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib

        root = Path(__file__).resolve().parents[3]
        package_data = tomllib.loads((root / 'pyproject.toml').read_text())['tool']['setuptools']['package-data']
        self.assertIn('configs/*.yaml', package_data['evaluation.vqa'])
        for name in ('environment.yaml', 'uflow.yaml', 'juice_release.yaml'):
            self.assertTrue((root / 'evaluation/vqa/configs' / name).is_file())

    def test_single_track_layout_and_no_runtime_hashing(self):
        root = Path(__file__).resolve().parents[3] / 'evaluation/vqa'
        self.assertTrue((root / 'run.py').is_file())
        for retired in ('run', 'benchmark', 'tests'):
            self.assertFalse((root / retired).exists(), retired)
        for directory in ('core', 'analysis'):
            for path in (root / directory).glob('*.py'):
                self.assertNotIn('hashlib', path.read_text(), str(path))

    def test_all_reference_plugins_register_in_fixed_order(self):
        self.assertEqual(list(registered_benchmarks()), [
            'vqav2_n1000', 'okvqa', 'vizwiz', 'pope', 'mme', 'gqa', 'mmbench', 'ai2d',
            'mmmu', 'scienceqa_img', 'realworldqa'])

    def test_plugin_reads_prepared_probe_and_formats_without_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / 'ai2d'
            directory.mkdir()
            item = {'question_id': 1, 'question': 'Q?\nA. red\nB. blue', 'answer_letter': 'B'}
            (directory / 'probe_shard0.json').write_text(json.dumps({'items': [item]}))
            benchmark = get_benchmark('ai2d')
            loaded = benchmark.load_probes(folder, folder)
            self.assertEqual(loaded, [item])
            self.assertEqual(benchmark.format_prompt(loaded[0]), item['question'])
            result = benchmark.compute_metrics([{'question_id': 1, 'answer': 'B'}],
                                               {'items': [dict(item, n_options=2, options=['red', 'blue'])]})
            self.assertEqual(result['accuracy'], 1)

    def test_plugin_soft_accuracy_uses_ten_annotators(self):
        benchmark = get_benchmark('vqav2_n1000')
        annotations = [{'question_id': 1, 'answer_type': 'other',
                        'answers': [{'answer': x} for x in ['red'] * 3 + ['blue'] * 7]}]
        result = benchmark.compute_metrics([{'question_id': 1, 'answer': 'red'}], {'annotations': annotations})
        self.assertAlmostEqual(result['accuracy'], .9)

    def test_vqav2_short_answer_suffix_is_opt_in_and_not_duplicated(self):
        from juice.model.pipeline import SHORT_ANSWER

        benchmark = get_benchmark('vqav2_n1000')
        plain = 'What color is the car?'
        prompted = f'{plain} {SHORT_ANSWER}'
        for question in (plain, prompted, f'{prompted}\n{SHORT_ANSWER}  '):
            with self.subTest(question=question):
                item = {'question': question}
                self.assertEqual(benchmark.format_prompt(item), plain)
                self.assertEqual(benchmark.format_prompt(item, append_short_answer=True), prompted)
                self.assertEqual(item['question'], question)
        self.assertEqual(get_benchmark('okvqa').format_prompt(
            {'question': prompted}, append_short_answer=True), prompted)
        self.assertEqual(get_benchmark('ai2d').format_prompt(
            {'question': plain}, append_short_answer=True), plain)

    def test_runner_uses_plugin_prompt_without_references(self):
        from PIL import Image
        from evaluation.vqa.core.runner import predict_probe

        with tempfile.TemporaryDirectory() as folder:
            Image.new('RGB', (2, 2)).save(Path(folder) / 'image.png')
            item = {'question_id': 1, 'question': 'Q?', 'answer': 'secret', 'image_file': 'image.png'}
            plugin = mock.Mock()
            plugin.format_prompt.return_value = 'formatted question'
            policy = mock.Mock()
            policy.answer.return_value = ['prediction']
            rows = predict_probe(policy, [item], folder, 1, benchmark=plugin)
            plugin.format_prompt.assert_called_once_with(item, append_short_answer=False)
            self.assertEqual(policy.answer.call_args.args[1], ['formatted question'])
            self.assertEqual(rows, [{'question_id': 1, 'answer': 'prediction'}])

    def test_score_cli_exports_answers_with_diagnostics(self):
        from evaluation.vqa.core.metrics import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'probe_shard0.json').write_text(json.dumps({'items': [
                {'question_id': 1, 'n_options': 2, 'options': ['red', 'blue'], 'answer_letter': 'B'}]}))
            (root / 'drops.json').write_text(json.dumps({'funnel': {'dropped': 1}}))
            answer = root / 'answer.json'
            metadata = {'category': 'vqa', 'bench': 'ai2d'}
            answer.write_text(json.dumps({'meta': metadata,
                                          'rows': [{'question_id': 1, 'answer': 'B'}]}))
            diagnostics = root / 'diagnostics.json'
            diagnostics.write_text(json.dumps({'meta': metadata, 'rows': [
                {'question_id': 1, 'empty_reason': None}]}))
            metrics, jsonl = root / 'metrics.json', root / 'answers.jsonl'
            args = ['score', '--bench', 'ai2d', '--probe-dir', str(root),
                    '--answers', str(answer), '--diagnostics', str(diagnostics),
                    '--out', str(metrics), '--jsonl-out', str(jsonl)]
            with mock.patch.object(sys, 'argv', args), \
                    mock.patch('evaluation.vqa.core.metrics.new_output',
                               side_effect=lambda path: Path(path).open('x')), \
                    mock.patch('builtins.print'):
                main()
            self.assertEqual(json.loads(jsonl.read_text()),
                             {'question_id': 1, 'answer': 'B', 'empty_reason': None})
            scored = json.loads(metrics.read_text())
            self.assertEqual(scored['accuracy_percent'], 100)
            self.assertEqual(scored['full_set_accuracy_percent'], 50)
            diagnostics.write_text(json.dumps({'meta': metadata, 'rows': [
                {'question_id': 1}, {'question_id': 1}]}))
            jsonl.unlink()
            with mock.patch.object(sys, 'argv', args), \
                    mock.patch('evaluation.vqa.core.metrics.new_output',
                               side_effect=lambda path: Path(path).open('x')), \
                    mock.patch('sys.stderr'):
                with self.assertRaises(SystemExit):
                    main()
            self.assertFalse(jsonl.exists())

    def test_cli_weight_override_reaches_the_profile(self):
        from evaluation.vqa.core.runner import load_profile, run_commands
        from evaluation.vqa.core.runner import commands

        profile = load_profile(checkpoint='/models/test.pt', weights='model')
        self.assertEqual(profile['config']['weights'], 'model')
        inference, scoring = run_commands(profile)
        self.assertIn('--diagnostics-out', inference)
        self.assertIn('--diagnostics', scoring)
        self.assertIn('--jsonl-out', scoring)
        legacy_scoring = commands(profile['config'], 'score', ['vqav2_n1000'],
                                  probe_root=profile['probe_root'])[0]
        self.assertNotIn('--diagnostics', legacy_scoring)

    def test_profile_short_answer_option_and_cli_override(self):
        import yaml
        from evaluation.vqa.core.runner import DEFAULT_PROFILE, load_profile, run_commands

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'profile.yaml'
            profile = yaml.safe_load(DEFAULT_PROFILE.read_text())
            profile['environment'] = str(DEFAULT_PROFILE.with_name(profile['environment']))
            profile['inference']['append_short_answer'] = True
            path.write_text(yaml.safe_dump(profile))
            loaded = load_profile(path, checkpoint='model.pt', result_root=folder)
            self.assertIs(loaded['config']['append_short_answer'], True)
            self.assertIn('--append-short-answer', run_commands(loaded)[0])
            overridden = load_profile(path, checkpoint='model.pt', result_root=folder, append_short_answer=False)
            self.assertIs(overridden['config']['append_short_answer'], False)
            self.assertNotIn('--append-short-answer', run_commands(overridden)[0])
            profile['inference']['append_short_answer'] = 'true'
            path.write_text(yaml.safe_dump(profile))
            with self.assertRaisesRegex(ValueError, 'append_short_answer'):
                load_profile(path, checkpoint='model.pt', result_root=folder)


class CliIntegrationTest(unittest.TestCase):
    def test_module_dry_run_uses_single_track_commands_without_creating_results(self):
        import subprocess

        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, '-m', 'evaluation.vqa.run', '--checkpoint', '/missing/model.pt',
                 '--bench', 'vqav2_n1000', '--weights', 'model', '--batch', '2', '--append-short-answer',
                 '--result-root', str(Path(folder) / 'results'), '--dry-run'],
                check=True, capture_output=True, text=True)
            self.assertIn('evaluation.vqa.core.runner', result.stdout)
            self.assertIn('--append-short-answer', result.stdout)
            self.assertIn('evaluation.vqa.core.metrics', result.stdout)
            self.assertNotIn('evaluation.vqa.benchmark.', result.stdout)
            self.assertFalse((Path(folder) / 'results').exists())

    def test_score_module_executes_in_a_subprocess(self):
        import subprocess

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            item = {'question_id': 1, 'n_options': 2, 'options': ['red', 'blue'], 'answer_letter': 'B'}
            (root / 'probe_shard0.json').write_text(json.dumps({'items': [item]}))
            (root / 'drops.json').write_text(json.dumps({'funnel': {'dropped': 0}}))
            answer = root / 'answer.json'
            answer.write_text(json.dumps({'meta': {'category': 'vqa', 'bench': 'ai2d'},
                                          'rows': [{'question_id': 1, 'answer': 'B'}]}))
            result = subprocess.run([sys.executable, '-m', 'evaluation.vqa.core.metrics', '--bench', 'ai2d',
                                     '--probe-dir', str(root), '--answers', str(answer),
                                     '--out', str(root / 'metrics.json')],
                                    check=True, capture_output=True, text=True)
            self.assertIn('AI2D', result.stdout)
            self.assertEqual(json.loads((root / 'metrics.json').read_text())['accuracy'], 1)

    def test_scoring_rejects_duplicate_probe_ids(self):
        from evaluation.vqa.core.metrics import score_files

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'probe_shard0.json').write_text(json.dumps({'items': [{'question_id': 1}, {'question_id': 1}]}))
            answer = root / 'answer.json'
            answer.write_text(json.dumps({'meta': {'category': 'vqa'},
                                          'rows': [{'question_id': 1, 'answer': 'B'}]}))
            with self.assertRaisesRegex(ValueError, 'every probe question'):
                score_files('ai2d', root, [answer])

    def test_full_profile_inference_scoring_and_receipts_on_cpu(self):
        import contextlib
        import io
        import os
        import yaml
        from types import SimpleNamespace
        from PIL import Image
        from evaluation.vqa import run
        from evaluation.vqa.core import metrics, runner

        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ):
            root = Path(folder)
            probe_dir = root / 'probes/ai2d'
            probe_dir.mkdir(parents=True)
            Image.new('RGB', (2, 2)).save(root / 'image.png')
            (probe_dir / 'drops.json').write_text(json.dumps({'funnel': {'dropped': 1}}))
            for i in range(4):
                item = {'question_id': i, 'question': 'Color?', 'image_file': 'image.png',
                        'n_options': 2, 'options': ['red', 'blue'], 'answer_letter': 'B'}
                (probe_dir / f'probe_shard{i}.json').write_text(json.dumps(
                    {'meta': {'bench': 'ai2d', 'shard': i}, 'items': [item]}))
            for filename in ('config.json', 'model.safetensors', 'checkpoint.pt'):
                (root / filename).touch()
            environment = runner.load_config()
            environment.update(t5_dir=str(root), vision_dir=str(root), text_head=str(root))
            (root / 'environment.yaml').write_text(yaml.safe_dump(environment))
            profile = {'version': 1, 'model': 'uflow', 'name': 'test', 'environment': 'environment.yaml',
                       'checkpoint': None, 'benchmarks': ['ai2d'], 'probe_root': str(root / 'probes'),
                       'image_root': str(root), 'inference': {'weights': 'model', 'device': 'cpu', 'batch': 2,
                                                             'steps': 1, 'seed': 0, 'cfg_scale': None}}
            (root / 'profile.yaml').write_text(yaml.safe_dump(profile))

            def answer(images, questions, diagnostics):
                diagnostics.extend({'empty_reason': None} for _ in images)
                return ['B'] * len(images)

            policy = SimpleNamespace(answer=answer, vqa_metadata={'protocol': 'fixture'})

            class Process:
                def __init__(self, command, **kwargs):
                    buffer = io.StringIO()
                    with contextlib.redirect_stdout(buffer), mock.patch.object(sys, 'argv', [command[2], *command[3:]]):
                        if command[2] == 'evaluation.vqa.core.runner':
                            runner.shard_main(command[3:])
                        else:
                            metrics.main()
                    self.stdout = iter(buffer.getvalue().splitlines(keepends=True))

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def wait(self):
                    return 0

            with mock.patch('juice.model.inference.CheckpointPolicy.from_checkpoint', return_value=policy), \
                    mock.patch.object(runner.subprocess, 'Popen', Process), mock.patch('builtins.print'):
                run.main(['--config', str(root / 'profile.yaml'), '--checkpoint', str(root / 'checkpoint.pt'),
                          '--result-root', str(root / 'results')])
            run_root = next((root / 'results/test/checkpoint').iterdir())
            self.assertTrue((run_root / 'COMPLETED.json').is_file())
            self.assertFalse((run_root / 'FAILED.json').exists())
            self.assertEqual(len((run_root / 'answers/ai2d.jsonl').read_text().splitlines()), 4)
            scored = json.loads((run_root / 'metrics/ai2d.json').read_text())
            self.assertEqual(scored['accuracy'], 1)
            self.assertEqual(scored['full_set_accuracy'], .8)
            self.assertTrue(json.loads((run_root / 'summary.json').read_text())['complete'])


if __name__ == '__main__':
    unittest.main()
