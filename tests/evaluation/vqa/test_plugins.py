"""VQA plugin and runner contracts. Last modified: 2026-11-24."""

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

    def test_single_track_layout_and_hashing_only_for_frozen_identity_and_rng(self):
        root = Path(__file__).resolve().parents[3] / 'evaluation/vqa'
        self.assertTrue((root / 'run.py').is_file())
        for retired in ('run', 'benchmark', 'tests'):
            self.assertFalse((root / retired).exists(), retired)
        for directory in ('core', 'analysis'):
            for path in (root / directory).glob('*.py'):
                if path.name != 'manifest.py':
                    self.assertNotIn('hashlib', path.read_text(), str(path))

    def test_all_reference_plugins_register_in_fixed_order(self):
        self.assertEqual(list(registered_benchmarks()), [
            'vqav2_n1000', 'okvqa', 'vizwiz', 'pope', 'mme', 'gqa', 'mmbench', 'ai2d',
            'mmmu', 'scienceqa_img', 'realworldqa', 'robospatial_home', 'whatsup', 'mmstar'])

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
        from evaluation.vqa.core.runner import load_profile

        profile = load_profile(checkpoint='/models/test.pt', weights='model')
        self.assertEqual(profile['config']['weights'], 'model')

    def test_profile_short_answer_option_and_cli_override(self):
        import yaml
        from evaluation.vqa.core.runner import DEFAULT_PROFILE, load_profile

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'profile.yaml'
            profile = yaml.safe_load(DEFAULT_PROFILE.read_text())
            profile['environment'] = str(DEFAULT_PROFILE.with_name(profile['environment']))
            profile['inference']['append_short_answer'] = True
            path.write_text(yaml.safe_dump(profile))
            loaded = load_profile(path, checkpoint='model.pt', result_root=folder)
            self.assertIs(loaded['config']['append_short_answer'], True)
            overridden = load_profile(path, checkpoint='model.pt', result_root=folder, append_short_answer=False)
            self.assertIs(overridden['config']['append_short_answer'], False)
            profile['inference']['append_short_answer'] = 'true'
            path.write_text(yaml.safe_dump(profile))
            with self.assertRaisesRegex(ValueError, 'append_short_answer'):
                load_profile(path, checkpoint='model.pt', result_root=folder)


class CliIntegrationTest(unittest.TestCase):
    def test_module_dry_run_reports_the_plan_without_creating_results(self):
        import subprocess

        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, '-m', 'evaluation.vqa.run', '--checkpoint', '/missing/model.pt',
                 '--bench', 'vqav2_n1000', '--weights', 'model', '--batch', '2', '--append-short-answer',
                 '--result-root', str(Path(folder) / 'results'), '--dry-run'],
                check=True, capture_output=True, text=True)
            plan = json.loads(result.stdout)
            self.assertIs(plan['profile']['config']['append_short_answer'], True)
            self.assertEqual(plan['profile']['config']['rng_mode'], 'per_question_v1')
            self.assertEqual(plan['stage'], 'all')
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

if __name__ == '__main__':
    unittest.main()
