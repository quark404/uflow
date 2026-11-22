"""Static cluster configuration and launcher guards. Last modified: 2026-11-20."""

from __future__ import annotations

import ast
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from deployment.H20.scripts.vqav2_posttrain.submit import job_spec
from deployment.H20.submit.environment import outside_bucket, prepare_environment
from deployment.H20.environment.install_runtime import (
    bootstrap_runtime, export_build_script, main as install_runtime_main, runtime_requirements, runtime_versions,
)
from deployment.H20.submit.submit import main as submit_main

ROOT = Path(__file__).resolve().parents[3]


class ClusterSmokeTests(unittest.TestCase):
    def test_vqav2_posttrain_recipe_and_submission(self):
        from juice.training.config import TrainConfig
        from juice.training.engine import lr_at

        config = TrainConfig.from_yaml(ROOT / "deployment/H20/configs/vqav2_posttrain.yaml")
        config.validate_batch_size(8)
        config.validate_training_monitoring()
        self.assertEqual(config.train_datasets, ["bucket_vqav2_train"])
        self.assertEqual(config.vla_tasks, {"vqa_answer": 1.0})
        self.assertTrue(config.image_text_only_training)
        self.assertEqual((config.num_steps, config.micro_batch_size, config.grad_accum_steps), (15000, 64, 2))
        self.assertEqual((config.learning_rate, config.lr_schedule, config.warmup_steps), (1e-4, "constant", 250))
        self.assertAlmostEqual(lr_at(config, 0), 1.396e-6, delta=1e-12)
        self.assertAlmostEqual(lr_at(config, 249), 1e-4, delta=1e-12)
        self.assertAlmostEqual(lr_at(config, 250), 1e-4, delta=1e-12)
        self.assertAlmostEqual(lr_at(config, 14999), 1e-4, delta=1e-12)
        spec = job_spec("vqa_test", Path("/tmp/operation"))
        self.assertEqual((spec["num_workers"], spec["gpu_per_worker"]), (1, 8))
        self.assertEqual(spec["cpu_per_worker"], 24)
        self.assertEqual(spec["queue_name"], "project-h20-robot-lab-tcloud-bj")
        self.assertIn("deployment/H20/configs/vqav2_posttrain.yaml", spec["python_executable"])
        self.assertNotIn("robotwin", spec["python_executable"])

    def test_bucket_paths_and_symlinks_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            link = root / 'bucket-link'
            link.symlink_to('/horizon-bucket', target_is_directory=True)
            for path in ('/horizon-bucket/output', link / 'output'):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    outside_bucket(path)
            self.assertEqual(outside_bucket(root / 'outputs'), root.resolve() / 'outputs')

    def test_caches_stay_outside_model_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'models'
            source.mkdir()
            environment = {'JUICE_T5_DIR': str(source), 'JUICE_SIGLIP2_DIR': str(source),
                           'HF_HOME': '/horizon-bucket/forbidden-cache'}
            with patch.dict(os.environ, environment, clear=True), patch.object(sys, 'dont_write_bytecode', True), \
                    patch('tempfile.tempdir', None):
                prepare_environment(root / 'outputs')
                self.assertTrue(Path(os.environ['HF_HOME']).is_relative_to(root / 'outputs'))
                self.assertTrue(Path(os.environ['TMPDIR']).is_dir())
                self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
                self.assertEqual(list(source.iterdir()), [])

    def test_long_cluster_output_path_does_not_break_worker_sockets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {'JUICE_T5_DIR': str(root), 'JUICE_SIGLIP2_DIR': str(root)}
            with patch.dict(os.environ, environment, clear=True), patch.object(sys, 'dont_write_bytecode', True), \
                    patch('tempfile.tempdir', str(root / 'previous-cache')):
                prepare_environment(root / ('long-cluster-mount-' * 8) / 'outputs')
                self.assertGreater(len(os.environ['HF_HOME']), 108)
                self.assertEqual(os.environ['TMPDIR'], '/tmp')
                self.assertEqual(tempfile.gettempdir(), '/tmp')
                with tempfile.TemporaryDirectory(prefix='pymp-') as ipc_directory:
                    address = str(Path(ipc_directory) / 'listener-test')
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                        listener.bind(address)

    def test_h20_assets_and_template_entrypoints_are_platform_scoped(self):
        platform = ROOT / 'deployment' / 'H20'
        for filename in ('submit/mixed_h20.py', 'submit/environment.py', 'environment/install_runtime.py',
                         'submit/job_storage.py', 'environment/Dockerfile.h20', 'environment/constraints-h20.txt',
                         'environment/environment.yml'):
            self.assertTrue((platform / filename).is_file())
            self.assertFalse((platform.parent / filename).exists())
        for filename in ('Dockerfile.h20', 'constraints-h20.txt', 'environment.yml', 'install_runtime.py'):
            self.assertFalse((platform / filename).exists())
        self.assertFalse(list(platform.parent.glob('submit_cfg_*.json')))
        for path in (platform / 'configs').glob('submit_cfg_*.json'):
            specification = json.loads(path.read_text())
            executable = specification['python_executable'].split()[0]
            self.assertTrue((ROOT / executable).is_file())
            self.assertEqual((ROOT / executable).parent, platform / 'submit')

    def test_h20_templates_share_the_published_image(self):
        specifications = [json.loads(path.read_text()) for path in (ROOT / 'deployment/H20/configs').glob('submit_cfg_*.json')]
        self.assertEqual(len(specifications), 2)
        images = {specification['docker_image'] for specification in specifications}
        self.assertEqual(len(images), 1)
        image = images.pop()
        self.assertEqual(image, 'docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1')
        dockerfile = (ROOT / 'deployment/H20/environment/Dockerfile.h20').read_text()
        self.assertIn('FROM docker.hobot.cc/dlp/base@sha256:', dockerfile)
        for specification in specifications:
            self.assertFalse(specification['execute'])
            self.assertEqual(specification['env']['JUICE_CLUSTER_IO_CONFIRMED'], '0')

    def test_h20_dockerfile_is_context_free_and_uses_the_runtime_pins(self):
        dockerfile = (ROOT / 'deployment/H20/environment/Dockerfile.h20').read_text()
        for name, pinned in runtime_versions(ROOT / 'deployment/H20/environment/constraints-h20.txt').items():
            self.assertIn(f"'{name}=={pinned}'", dockerfile)
        self.assertNotIn('\nCOPY ', dockerfile)
        self.assertNotIn('\nADD ', dockerfile)
        self.assertNotIn('install_runtime.py', dockerfile)
        self.assertIn('uflow_runtime.pth', dockerfile)
        self.assertIn('assert torch.__version__', dockerfile)

    def test_h20_dockerfile_uses_internal_pip_indexes(self):
        dockerfile = (ROOT / 'deployment/H20/environment/Dockerfile.h20').read_text()
        self.assertIn('python3 -m pip install --user --no-cache-dir', dockerfile)
        self.assertIn('-i https://art-internal.hobot.cc/artifactory/api/pypi/pypi/simple', dockerfile)
        self.assertIn('--extra-index-url https://art-internal.hobot.cc/artifactory/api/pypi/pytorch-virtual/simple', dockerfile)
        self.assertNotIn('--trusted-host', dockerfile)

    def test_backbone_defaults_and_builder_wiring_without_loading_torch(self):
        names = ('hidden_size', 'depth', 'num_heads', 'head_dim')
        defaults = []
        for filename, class_name in (('juice/training/config.py', 'TrainConfig'), ('juice/model/backbone.py', 'MMRiTConfig')):
            definition = ast.parse((ROOT / filename).read_text())
            config_class = next(node for node in definition.body if isinstance(node, ast.ClassDef)
                                and node.name == class_name)
            defaults.append({node.target.id: ast.literal_eval(node.value) for node in config_class.body
                             if isinstance(node, ast.AnnAssign) and node.target.id in names})
        self.assertEqual(defaults[0], defaults[1])
        self.assertEqual(defaults[0], {'hidden_size': 1792, 'depth': 26, 'num_heads': 28, 'head_dim': 64})
        definition = ast.parse((ROOT / 'juice/training/engine.py').read_text())
        builder = next(node for node in definition.body if isinstance(node, ast.FunctionDef)
                       and node.name == 'build_model')
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
                                  builder], type_ignores=[])
        namespace = {'MMRiT': lambda cfg, **kwargs: SimpleNamespace(config=cfg), 'MMRiTConfig': lambda **values: values,
                     'IMAGE_SPACES': {'siglip2': SimpleNamespace(latent_dim=1152)}}
        exec(compile(ast.fix_missing_locations(module), '<model-builder-wiring>', 'exec'), namespace)
        cfg = SimpleNamespace(hidden_size=768, depth=8, num_heads=12, head_dim=64,
                              image_space='siglip2', action_representation='continuous', action_dim=0,
                              action_adapter='continuous', action_hidden_dim=256, action_mode='fixed',
                              action_fields=[], action_layouts={}, mmrit_sdpa_backend='auto',
                              trajectory_checkpoint_every=2, state_film=False, action_vision_gate=False,
                              action_temporal_conv=False, action_objective_injection=False, action_frequency_scales=[],
                              num_objectives=None, use_task_embedding=False)
        model = namespace['build_model'](cfg)
        result = model.config
        self.assertEqual({name: result[name] for name in names}, {name: getattr(cfg, name) for name in names})
        self.assertEqual(result['image_latent_dim'], 1152)
        self.assertEqual(result['action_dim'], 0)
        self.assertEqual(result['state_dim'], 0)
        self.assertFalse(result['state_film'])
        self.assertFalse(result['action_vision_gate'])
        self.assertFalse(result['action_temporal_conv'])
        self.assertFalse(result['action_objective_injection'])
        self.assertEqual(result['action_frequency_scales'], [])
        self.assertEqual(model.trajectory_checkpoint_every, 2)

    def test_h20_submissions_share_runtime_setup(self):
        for path in (ROOT / 'deployment/H20/configs').glob('submit_cfg_*.json'):
            spec = json.loads(path.read_text())
            self.assertIn('export PYTHONUSERBASE=/opt/uflow-runtime', spec['cmd'])
            expected = 'python3 deployment/H20/environment/install_runtime.py --check-only'
            if 'mixed_h20_' in path.name:
                expected += ' --require-tensorboard'
            self.assertEqual(spec['cmd'][-1], expected)
            self.assertNotIn('.python_user', '\n'.join(spec['cmd']))
            self.assertNotIn('pip install', '\n'.join(spec['cmd']))
            self.assertIn('deployment', spec['to_upload'])
            self.assertIn('pyproject.toml', spec['to_upload'])

    def test_submit_rejects_reusing_old_runtime_layout(self):
        manager = Mock()
        manager.list_jobs.return_value = []
        modules = {
            'robo_orchard_jobs.job_submit.aidi.job_config': SimpleNamespace(JobSubmitParamForAIDI=Mock()),
            'robo_orchard_jobs.job_submit.aidi.submitter': SimpleNamespace(AIDIJobSubmitter=Mock()),
            'sdk': SimpleNamespace(manager=lambda: manager, protect_launcher=Mock()),
        }
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules), \
                patch.object(sys, 'path', list(sys.path)), \
                patch.object(sys, 'argv', ['submit', 'langfang', '--directory', temporary, '--reuse-prepared']):
            root = Path(temporary)
            (root / 'training_config.json').write_text('{}')
            old_runtime = root / 'source/deployment/H20/install_runtime.py'
            old_runtime.parent.mkdir(parents=True)
            old_runtime.write_text('old snapshot')
            with self.assertRaisesRegex(RuntimeError, 'old H20 runtime layout'):
                submit_main()
            self.assertEqual(old_runtime.read_text(), 'old snapshot')

    def test_submit_uses_runtime_from_prepared_snapshot(self):
        manager = Mock()
        manager.list_jobs.return_value = []
        job_config = Mock()
        submitter = Mock()
        submitter.return_value.prepare_submission.return_value.sdk_submit_config.command_impl.return_value = \
            SimpleNamespace(job_id='fake', job_name='fake')
        modules = {
            'robo_orchard_jobs.job_submit.aidi.job_config': SimpleNamespace(JobSubmitParamForAIDI=job_config),
            'robo_orchard_jobs.job_submit.aidi.submitter': SimpleNamespace(AIDIJobSubmitter=submitter),
            'sdk': SimpleNamespace(manager=lambda: manager, protect_launcher=Mock()),
        }
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules), \
                patch.object(sys, 'path', list(sys.path)), patch('builtins.print'), \
                patch.object(sys, 'argv', ['submit', 'langfang', '--directory', temporary, '--reuse-prepared']):
            root = Path(temporary)
            (root / 'training_config.json').write_text('{}')
            platform = root / 'source/deployment/H20'
            (platform / 'submit').mkdir(parents=True)
            (platform / 'environment').mkdir()
            (platform / 'environment/install_runtime.py').write_text('')
            submit_main()
            spec = job_config.call_args.kwargs
            self.assertIn('python3 deployment/H20/environment/install_runtime.py --check-only --require-tensorboard',
                          spec['cmd'])
            self.assertIn(str(platform), spec['to_upload'])

    def test_cluster_installer_uses_project_dependencies_and_rejects_local_execution(self):
        requirements = runtime_requirements(ROOT / 'pyproject.toml')
        self.assertIn('torch>=2.8', requirements)
        self.assertIn('torchvision>=0.23', requirements)
        self.assertIn('webdataset>=0.2.100,<1', requirements)
        self.assertIn('tensorboard>=2.21,<2.22', requirements)
        self.assertIn('transformers>=4.46,<5.14', requirements)
        with patch.dict(os.environ, {}, clear=True), patch('deployment.H20.environment.install_runtime.subprocess.run') as install:
            with self.assertRaisesRegex(ValueError, 'confirmed cluster job'):
                install_runtime_main([])
            install.assert_not_called()

    def test_cluster_installer_refreshes_new_user_site_before_version_check(self):
        environment = {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': str(ROOT)}
        expected = runtime_versions(ROOT / 'deployment/H20/environment/constraints-h20.txt')
        with patch.dict(os.environ, environment, clear=True), \
                patch('deployment.H20.environment.install_runtime.subprocess.run') as install, \
                patch('deployment.H20.environment.install_runtime.site.getusersitepackages', return_value='/cluster/user-site'), \
                patch('deployment.H20.environment.install_runtime.site.addsitedir') as add_site, \
                patch('deployment.H20.environment.install_runtime.version', side_effect=expected.__getitem__), \
                patch('deployment.H20.environment.install_runtime.verify_imports') as imports, \
                patch('builtins.print'):
            def checked_imports(require_tensorboard=False):
                self.assertFalse(require_tensorboard)
                install.assert_called_once()
                add_site.assert_called_once_with('/cluster/user-site')
            imports.side_effect = checked_imports
            install_runtime_main([])
            self.assertIn('--user', install.call_args.args[0])
            self.assertIn('--constraint', install.call_args.args[0])
            self.assertIn('transformers==5.13.1', install.call_args.args[0])
            imports.assert_called_once_with(require_tensorboard=False)

    def test_cluster_installer_check_only_never_installs(self):
        expected = runtime_versions(ROOT / 'deployment/H20/environment/constraints-h20.txt')
        environment = {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': str(ROOT)}
        with patch.dict(os.environ, environment, clear=True), \
                patch('deployment.H20.environment.install_runtime.version', side_effect=expected.__getitem__), \
                patch('deployment.H20.environment.install_runtime.verify_imports') as imports, \
                patch('deployment.H20.environment.install_runtime.subprocess.run') as install, \
                patch('builtins.print'):
            install_runtime_main(['--check-only'])
            install.assert_not_called()
            imports.assert_called_once_with(require_tensorboard=False)

    def test_cluster_installer_checks_tensorboard_when_required(self):
        expected = runtime_versions(ROOT / 'deployment/H20/environment/constraints-h20.txt')
        environment = {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': str(ROOT)}
        with patch.dict(os.environ, environment, clear=True), \
                patch('deployment.H20.environment.install_runtime.version', side_effect=expected.__getitem__), \
                patch('deployment.H20.environment.install_runtime.verify_imports') as imports, \
                patch('deployment.H20.environment.install_runtime.subprocess.run') as install, \
                patch('builtins.print'):
            install_runtime_main(['--check-only', '--require-tensorboard'])
            install.assert_not_called()
            imports.assert_called_once_with(require_tensorboard=True)

    def test_cluster_installer_rejects_different_cuda_stack_before_pip(self):
        environment = {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': str(ROOT)}
        with patch.dict(os.environ, environment, clear=True), \
                patch('deployment.H20.environment.install_runtime.version', return_value='unexpected'), \
                patch('deployment.H20.environment.install_runtime.subprocess.run') as install:
            with self.assertRaisesRegex(RuntimeError, 'do not replace CUDA packages'):
                install_runtime_main([])
            install.assert_not_called()

    def test_runtime_constraints_reject_incomplete_and_duplicate_pins(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'constraints.txt'
            for content in ('torch>=2.8', 'torch==2.8\ntorch==2.7', 'torch==2.8'):
                path.write_text(content)
                with self.subTest(content=content), self.assertRaises(ValueError):
                    runtime_versions(path)

    def test_web_script_export_does_not_install_and_embeds_current_inputs(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch.dict(os.environ, {}, clear=True), \
                patch('deployment.H20.environment.install_runtime.subprocess.run') as install, patch('builtins.print'):
            path = Path(temporary) / 'web-build.sh'
            install_runtime_main(['--export-build-script', str(path)])
            script = path.read_text()
            self.assertTrue(script.startswith('#!/bin/sh\nset -eu\n'))
            self.assertIn((ROOT / 'deployment/H20/environment/constraints-h20.txt').read_text().strip(), script)
            self.assertIn((ROOT / 'deployment/H20/environment/install_runtime.py').read_text().strip(), script)
            self.assertIn('install_runtime.py --bootstrap', script)
            self.assertIn('mkdir -p /opt/uflow-build/deployment/H20/environment', script)
            self.assertIn('python /opt/uflow-build/deployment/H20/environment/install_runtime.py --bootstrap', script)
            install.assert_not_called()

    def test_exported_build_script_creates_runtime_tree_and_invokes_bootstrap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = root / 'build.sh'
            export_build_script(ROOT, script)
            fake_python = root / 'python'
            fake_python.write_text('#!/bin/sh\nprintf "%s\\n" "$WORKING_PATH" "$JUICE_CLUSTER_IO_CONFIRMED" "$@" > "$UFLOW_CAPTURE"\n')
            fake_python.chmod(0o755)
            build_root = root / 'build'
            script.write_text(script.read_text().replace('/opt/uflow-build', str(build_root))
                              .replace('/opt/uflow-runtime/bin:$PATH', f'{root}:$PATH'))
            environment = dict(os.environ, UFLOW_CAPTURE=str(root / 'capture'))
            subprocess.run(['sh', '-n', str(script)], check=True, env=environment)
            subprocess.run(['sh', str(script)], check=True, env=environment)
            self.assertEqual((root / 'capture').read_text().splitlines(),
                             [str(build_root), '1',
                              str(build_root / 'deployment/H20/environment/install_runtime.py'), '--bootstrap'])
            self.assertEqual((build_root / 'deployment/H20/environment/constraints-h20.txt').read_text(),
                             (ROOT / 'deployment/H20/environment/constraints-h20.txt').read_text())

    def test_bootstrap_persists_site_path_and_refreshes_import_cache(self):
        expected = runtime_versions(ROOT / 'deployment/H20/environment/constraints-h20.txt')
        with tempfile.TemporaryDirectory() as temporary, \
                patch('deployment.H20.environment.install_runtime.sys.version_info', (3, 10)), \
                patch('deployment.H20.environment.install_runtime.site.getusersitepackages',
                      return_value='/opt/uflow-runtime/lib/python3.10/site-packages'), \
                patch('deployment.H20.environment.install_runtime.site.getsitepackages', return_value=[temporary]), \
                patch('deployment.H20.environment.install_runtime.sys.path', [temporary]), \
                patch('deployment.H20.environment.install_runtime.verify_versions') as verify, \
                patch('deployment.H20.environment.install_runtime.subprocess.run') as execute, \
                patch('deployment.H20.environment.install_runtime.site.addsitedir'), \
                patch('deployment.H20.environment.install_runtime.invalidate_caches') as refresh:
            bootstrap_runtime(expected)
            self.assertIn('sys.path.insert(0', (Path(temporary) / 'uflow_runtime.pth').read_text())
            verify.assert_called_once_with({name: expected[name] for name in ('torch', 'torchvision')})
            self.assertEqual(execute.call_count, 2)
            self.assertIn('nvidia-nccl-cu12==2.27.3', execute.call_args.args[0])
            self.assertNotIn('torch==2.8.0+cu128', execute.call_args.args[0])
            refresh.assert_called_once()

    def test_siglip_uses_public_vision_wrapper_and_pre_norm_hidden_state(self):
        source = ast.parse((ROOT / 'juice/model/representations.py').read_text())
        encoder_class = next(node for node in source.body
                             if isinstance(node, ast.ClassDef) and node.name == 'SigLIP2Encoder')
        for node in encoder_class.body:
            if isinstance(node, ast.FunctionDef):
                node.decorator_list = []
        module = ast.Module(body=[encoder_class], type_ignores=[])
        for local in (Path('/test/model-source'), None):
            with self.subTest(local=local):
                features = SimpleNamespace(shape=(1, 256, 1152))
                vision = Mock(return_value=SimpleNamespace(hidden_states=(None, features)))
                factory = Mock(return_value=vision)
                layer_norm = Mock(return_value='normalized-pre-norm-features')
                namespace = {'nn': SimpleNamespace(Module=object), 'torch': SimpleNamespace(Tensor=object),
                             'ImageSpace': object, '_local_dir': lambda name: local,
                             'F': SimpleNamespace(layer_norm=layer_norm)}
                with patch.dict(sys.modules, {'transformers': SimpleNamespace(
                        SiglipVisionModel=SimpleNamespace(from_pretrained=factory))}):
                    exec(compile(ast.fix_missing_locations(module), '<siglip-wrapper-contract>', 'exec'), namespace)
                    encoder = namespace['SigLIP2Encoder'](SimpleNamespace(
                        encoder_id='test/siglip', encoder_revision='fixed-revision'))
                self.assertIs(encoder.vision, vision)
                if local:
                    factory.assert_called_once_with(str(local), local_files_only=True)
                else:
                    factory.assert_called_once_with('test/siglip', revision='fixed-revision')
                pixels = object()
                self.assertEqual(encoder.forward(pixels), 'normalized-pre-norm-features')
                vision.assert_called_once_with(pixels, output_hidden_states=True)
                layer_norm.assert_called_once_with(features, (1152,), eps=1e-6)

    def test_training_only_destroys_process_groups_it_owns(self):
        source = ast.parse((ROOT / 'juice/training/engine.py').read_text())
        train_function = next(node for node in source.body
                              if isinstance(node, ast.FunctionDef) and node.name == '_train')
        start = next(index for index, node in enumerate(train_function.body) if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == 'distributed' for target in node.targets))
        lifecycle = ast.Module(body=train_function.body[start:start + 3] + [train_function.body[-1]], type_ignores=[])
        for distributed, initialized in ((True, False), (True, True), (False, False)):
            with self.subTest(distributed=distributed, initialized=initialized):
                group = Mock()
                group.is_initialized.return_value = initialized
                environment = {'RANK': '0'} if distributed else {}
                namespace = {'os': SimpleNamespace(environ=environment), 'dist': group,
                             'init_process_group': group.init_process_group}
                exec(compile(ast.fix_missing_locations(lifecycle), '<training-group-lifecycle>', 'exec'), namespace)
                self.assertEqual(group.init_process_group.call_count, int(distributed and not initialized))
                self.assertEqual(group.destroy_process_group.call_count, int(distributed and not initialized))
                self.assertEqual(group.barrier.call_count, int(distributed))

if __name__ == '__main__':
    unittest.main()
