"""Static cluster configuration and launcher guards. Last modified: 2026-11-18."""

from __future__ import annotations

import ast
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from deployment.H20.smoke import check_log, cluster_rank, main, outside_bucket, prepare_environment, smoke_config_path, train_and_resume
from deployment.H20.install_runtime import bootstrap_runtime, main as install_runtime_main, runtime_requirements, runtime_versions

ROOT = Path(__file__).resolve().parents[3]


class ClusterSmokeTests(unittest.TestCase):
    def environment(self, world_size=8):
        return {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': '/cluster/code',
                'WORLD_SIZE': str(world_size), 'LOCAL_WORLD_SIZE': str(world_size),
                'RANK': '3', 'LOCAL_RANK': '3'}

    def test_single_node_four_ranks(self):
        self.assertEqual(cluster_rank(self.environment(4), world_size=4), 3)
        for key, value in [('WORLD_SIZE', '8'), ('WORLD_SIZE', '1'), ('LOCAL_WORLD_SIZE', '2'),
                           ('RANK', '4'), ('LOCAL_RANK', '2'), ('WORKING_PATH', ''),
                           ('JUICE_CLUSTER_IO_CONFIRMED', '0')]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                cluster_rank({**self.environment(4), key: value}, world_size=4)
        with self.assertRaises(ValueError):
            cluster_rank(self.environment(64), world_size=64)

    def test_single_node_eight_ranks(self):
        self.assertEqual(cluster_rank(self.environment()), 3)
        for key, value in [('WORLD_SIZE', '64'), ('WORLD_SIZE', '1'), ('LOCAL_WORLD_SIZE', '4'),
                           ('LOCAL_RANK', '2'), ('RANK', '8'), ('WORKING_PATH', ''),
                           ('JUICE_CLUSTER_IO_CONFIRMED', '0')]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                cluster_rank({**self.environment(), key: value})

    def test_no_accidental_local_launch(self):
        for arguments in (['smoke.py'], ['smoke.py', '--world-size', '4'],
                          ['smoke.py', '--world-size', '8'],
                          ['smoke.py', '--world-size', '8', '--profile', 'small']):
            with self.subTest(arguments=arguments), patch.dict(os.environ, {}, clear=True), \
                    patch.object(sys, 'argv', arguments):
                with self.assertRaisesRegex(ValueError, 'read-only bucket'):
                    main()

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

    def records(self):
        return [{'step': step, 'loss': 1.0, 'loss_img': 0.5, 'loss_txt': 2.0, 'grad_norm': 1.0,
                 'rows_joint': 2.0, 'rows_t2i': 1.0, 'rows_i2t': 1.0} for step in range(1, 23)]

    def check_records(self, records, world_size=8):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'log.jsonl'
            path.write_text(''.join(json.dumps(record) + '\n' for record in records), encoding='utf-8')
            return check_log(path, world_size=world_size)

    def test_success_requires_fresh_and_resumed_steps(self):
        self.assertEqual(self.check_records(self.records())['status'], 'PASS')
        self.assertEqual(self.check_records(self.records())['world_size'], 8)
        self.assertEqual(self.check_records(self.records(), world_size=4)['world_size'], 4)
        with self.assertRaisesRegex(RuntimeError, 'steps 1..22'):
            self.check_records(self.records()[:20])

    def test_nonfinite_metrics_and_missing_objectives_fail(self):
        for key, value in [('loss', float('nan')), ('loss_img', float('inf')),
                           ('grad_norm', float('inf')), ('rows_joint', 0), ('rows_t2i', 0), ('rows_i2t', 0)]:
            records = self.records()
            records[-1][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.check_records(records)

    def test_smoke_and_baseline_configs_use_eight_gpus(self):
        definition = ast.parse((ROOT / 'juice/training/config.py').read_text(encoding='utf-8'))
        config_class = next(node for node in definition.body if isinstance(node, ast.ClassDef)
                            and node.name == 'TrainConfig')
        fields = {node.target.id for node in config_class.body if isinstance(node, ast.AnnAssign)}
        for filename in ('base_vl.yaml', 'base_vl_smoke_8gpu.yaml'):
            cfg = yaml.safe_load((ROOT / 'configs/base' / filename).read_text(encoding='utf-8'))
            self.assertFalse(set(cfg) - fields)
            self.assertEqual(cfg['batch_size'], cfg['micro_batch_size'] * cfg['grad_accum_steps'] * 8)
        self.assertEqual(cfg['num_steps'], 22)
        self.assertEqual(cfg['log_every'], 1)
        self.assertEqual(cfg['ckpt_every'], 20)
        self.assertEqual(cfg['micro_batch_size'], 4)
        self.assertEqual(cfg['train_dataset_samples'], [10000])
        self.assertEqual(cfg['action_dim'], 0)
        self.assertIsNone(cfg['init_from'])
        self.assertFalse(cfg['compile_model'])
        outside_bucket(cfg['output_dir'])

    def test_four_gpu_config_preserves_backbone_and_objectives(self):
        original = yaml.safe_load((ROOT / 'configs/base/base_vl_smoke_8gpu.yaml').read_text())
        cfg = yaml.safe_load((ROOT / 'configs/base/base_vl_smoke_4gpu.yaml').read_text())
        self.assertEqual(cfg['batch_size'], cfg['micro_batch_size'] * cfg['grad_accum_steps'] * 4)
        self.assertEqual(cfg['batch_size'], 16)
        self.assertEqual(cfg['run_name'], 'base_vl_smoke_4gpu')
        for key in original.keys() | cfg.keys():
            if key not in ('run_name', 'batch_size'):
                self.assertEqual(cfg[key], original[key], key)

    def test_four_gpu_submission_uses_langfang_queue(self):
        spec = json.loads((ROOT / 'deployment/H20/configs/submit_cfg_smoke_4gpu.json').read_text())
        self.assertEqual((spec['num_workers'], spec['gpu_per_worker']), (1, 4))
        self.assertEqual(spec['queue_name'], 'project-h20-robot-lab-acloud-langfang')
        self.assertEqual(spec['project_id'], 'horizon-labs')
        self.assertEqual(spec['python_executable'], 'deployment/H20/smoke.py --world-size 4')
        self.assertEqual(spec['python_launcher'], 'torchrun')
        self.assertFalse(spec['execute'])
        self.assertEqual(spec['env']['JUICE_CLUSTER_IO_CONFIRMED'], '0')
        self.assertEqual(spec['wall_time'], 60)
        self.assertEqual(spec['max_retries'], 0)
        self.assertIsNone(spec['output_bucket'])
        original = json.loads((ROOT / 'deployment/H20/configs/submit_cfg_smoke_8gpu.json').read_text())
        self.assertEqual(spec['to_upload'], original['to_upload'])
        self.assertTrue((ROOT / 'deployment/H20/smoke.py').is_file())

    def test_h20_assets_and_template_entrypoints_are_platform_scoped(self):
        platform = ROOT / 'deployment' / 'H20'
        for filename in ('mixed_h20.py', 'smoke.py', 'install_runtime.py', 'job_storage.py',
                         'Dockerfile.h20', 'constraints-h20.txt'):
            self.assertTrue((platform / filename).is_file())
            self.assertFalse((platform.parent / filename).exists())
        self.assertFalse(list(platform.parent.glob('submit_cfg_*.json')))
        for path in (platform / 'configs').glob('submit_cfg_*.json'):
            specification = json.loads(path.read_text())
            executable = specification['python_executable'].split()[0]
            self.assertTrue((ROOT / executable).is_file())
            self.assertEqual((ROOT / executable).parent, platform)

    def test_h20_templates_share_the_published_image(self):
        specifications = [json.loads(path.read_text()) for path in (ROOT / 'deployment/H20/configs').glob('submit_cfg_*.json')]
        self.assertEqual(len(specifications), 4)
        images = {specification['docker_image'] for specification in specifications}
        self.assertEqual(len(images), 1)
        image = images.pop()
        self.assertEqual(image, 'docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1')
        dockerfile = (ROOT / 'deployment/H20/Dockerfile.h20').read_text()
        self.assertIn('FROM docker.hobot.cc/dlp/base@sha256:', dockerfile)
        for specification in specifications:
            self.assertFalse(specification['execute'])
            self.assertEqual(specification['env']['JUICE_CLUSTER_IO_CONFIRMED'], '0')

    def test_h20_dockerfile_is_context_free_and_uses_the_runtime_pins(self):
        dockerfile = (ROOT / 'deployment/H20/Dockerfile.h20').read_text()
        for name, pinned in runtime_versions(ROOT / 'deployment/H20/constraints-h20.txt').items():
            self.assertIn(f"'{name}=={pinned}'", dockerfile)
        self.assertNotIn('\nCOPY ', dockerfile)
        self.assertNotIn('\nADD ', dockerfile)
        self.assertNotIn('install_runtime.py', dockerfile)
        self.assertIn('uflow_runtime.pth', dockerfile)
        self.assertIn('assert torch.__version__', dockerfile)

    def test_h20_dockerfile_uses_internal_pip_indexes(self):
        dockerfile = (ROOT / 'deployment/H20/Dockerfile.h20').read_text()
        self.assertIn('python3 -m pip install --user --no-cache-dir', dockerfile)
        self.assertIn('-i https://art-internal.hobot.cc/artifactory/api/pypi/pypi/simple', dockerfile)
        self.assertIn('--extra-index-url https://art-internal.hobot.cc/artifactory/api/pypi/pytorch-virtual/simple', dockerfile)
        self.assertNotIn('--trusted-host', dockerfile)

    def test_small_profile_is_explicit_and_preserves_training_flow(self):
        self.assertEqual(smoke_config_path(8, 'small'), Path('configs/base/base_vl_smoke_small_8gpu.yaml'))
        self.assertEqual(smoke_config_path(8, 'full'), Path('configs/base/base_vl_smoke_8gpu.yaml'))
        self.assertEqual(smoke_config_path(4, 'full'), Path('configs/base/base_vl_smoke_4gpu.yaml'))
        for world_size, profile in ((4, 'small'), (64, 'full'), (8, 'typo')):
            with self.subTest(world_size=world_size, profile=profile), self.assertRaises(ValueError):
                smoke_config_path(world_size, profile)
        cfg = yaml.safe_load((ROOT / smoke_config_path(8, 'small')).read_text())
        full = yaml.safe_load((ROOT / smoke_config_path(8, 'full')).read_text())
        self.assertEqual({name: cfg[name] for name in ('hidden_size', 'depth', 'num_heads', 'head_dim')},
                         {'hidden_size': 768, 'depth': 8, 'num_heads': 12, 'head_dim': 64})
        self.assertEqual(cfg['run_name'], 'base_vl_smoke_small_8gpu')
        for name in full:
            if name != 'run_name':
                self.assertEqual(cfg[name], full[name], name)
        self.assertEqual(cfg['hidden_size'], cfg['num_heads'] * cfg['head_dim'])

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
                              trajectory_checkpoint_every=2)
        model = namespace['build_model'](cfg)
        result = model.config
        self.assertEqual({name: result[name] for name in names}, {name: getattr(cfg, name) for name in names})
        self.assertEqual(result['image_latent_dim'], 1152)
        self.assertEqual(result['action_dim'], 0)
        self.assertEqual(result['state_dim'], 0)
        self.assertEqual(model.trajectory_checkpoint_every, 2)

    def test_h20_submissions_share_runtime_setup(self):
        for path in (ROOT / 'deployment/H20/configs').glob('submit_cfg_*.json'):
            spec = json.loads(path.read_text())
            self.assertIn('export PYTHONUSERBASE=/opt/uflow-runtime', spec['cmd'])
            expected = 'python3 deployment/H20/install_runtime.py --check-only'
            if 'mixed_h20_' in path.name:
                expected += ' --require-tensorboard'
            self.assertEqual(spec['cmd'][-1], expected)
            self.assertNotIn('.python_user', '\n'.join(spec['cmd']))
            self.assertNotIn('pip install', '\n'.join(spec['cmd']))
            self.assertIn('deployment', spec['to_upload'])
            self.assertIn('pyproject.toml', spec['to_upload'])

    def test_cluster_installer_uses_project_dependencies_and_rejects_local_execution(self):
        requirements = runtime_requirements(ROOT / 'pyproject.toml')
        self.assertIn('torch>=2.8', requirements)
        self.assertIn('torchvision>=0.23', requirements)
        self.assertIn('webdataset>=0.2.100,<1', requirements)
        self.assertIn('tensorboard>=2.21,<2.22', requirements)
        self.assertIn('transformers>=4.46,<5.14', requirements)
        with patch.dict(os.environ, {}, clear=True), patch('deployment.H20.install_runtime.subprocess.run') as install:
            with self.assertRaisesRegex(ValueError, 'confirmed cluster job'):
                install_runtime_main([])
            install.assert_not_called()

    def test_cluster_installer_refreshes_new_user_site_before_version_check(self):
        environment = {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': str(ROOT)}
        expected = runtime_versions(ROOT / 'deployment/H20/constraints-h20.txt')
        with patch.dict(os.environ, environment, clear=True), \
                patch('deployment.H20.install_runtime.subprocess.run') as install, \
                patch('deployment.H20.install_runtime.site.getusersitepackages', return_value='/cluster/user-site'), \
                patch('deployment.H20.install_runtime.site.addsitedir') as add_site, \
                patch('deployment.H20.install_runtime.version', side_effect=expected.__getitem__), \
                patch('deployment.H20.install_runtime.verify_imports') as imports, \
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
        expected = runtime_versions(ROOT / 'deployment/H20/constraints-h20.txt')
        environment = {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': str(ROOT)}
        with patch.dict(os.environ, environment, clear=True), \
                patch('deployment.H20.install_runtime.version', side_effect=expected.__getitem__), \
                patch('deployment.H20.install_runtime.verify_imports') as imports, \
                patch('deployment.H20.install_runtime.subprocess.run') as install, \
                patch('builtins.print'):
            install_runtime_main(['--check-only'])
            install.assert_not_called()
            imports.assert_called_once_with(require_tensorboard=False)

    def test_cluster_installer_checks_tensorboard_when_required(self):
        expected = runtime_versions(ROOT / 'deployment/H20/constraints-h20.txt')
        environment = {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': str(ROOT)}
        with patch.dict(os.environ, environment, clear=True), \
                patch('deployment.H20.install_runtime.version', side_effect=expected.__getitem__), \
                patch('deployment.H20.install_runtime.verify_imports') as imports, \
                patch('deployment.H20.install_runtime.subprocess.run') as install, \
                patch('builtins.print'):
            install_runtime_main(['--check-only', '--require-tensorboard'])
            install.assert_not_called()
            imports.assert_called_once_with(require_tensorboard=True)

    def test_cluster_installer_rejects_different_cuda_stack_before_pip(self):
        environment = {'JUICE_CLUSTER_IO_CONFIRMED': '1', 'WORKING_PATH': str(ROOT)}
        with patch.dict(os.environ, environment, clear=True), \
                patch('deployment.H20.install_runtime.version', return_value='unexpected'), \
                patch('deployment.H20.install_runtime.subprocess.run') as install:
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
                patch('deployment.H20.install_runtime.subprocess.run') as install, patch('builtins.print'):
            path = Path(temporary) / 'web-build.sh'
            install_runtime_main(['--export-build-script', str(path)])
            script = path.read_text()
            self.assertTrue(script.startswith('#!/bin/sh\nset -eu\n'))
            self.assertIn((ROOT / 'deployment/H20/constraints-h20.txt').read_text().strip(), script)
            self.assertIn((ROOT / 'deployment/H20/install_runtime.py').read_text().strip(), script)
            self.assertIn('install_runtime.py --bootstrap', script)
            self.assertIn('mkdir -p /opt/uflow-build/deployment/H20', script)
            self.assertIn('python /opt/uflow-build/deployment/H20/install_runtime.py --bootstrap', script)
            install.assert_not_called()

    def test_bootstrap_persists_site_path_and_refreshes_import_cache(self):
        expected = runtime_versions(ROOT / 'deployment/H20/constraints-h20.txt')
        with tempfile.TemporaryDirectory() as temporary, \
                patch('deployment.H20.install_runtime.sys.version_info', (3, 10)), \
                patch('deployment.H20.install_runtime.site.getusersitepackages',
                      return_value='/opt/uflow-runtime/lib/python3.10/site-packages'), \
                patch('deployment.H20.install_runtime.site.getsitepackages', return_value=[temporary]), \
                patch('deployment.H20.install_runtime.sys.path', [temporary]), \
                patch('deployment.H20.install_runtime.verify_versions') as verify, \
                patch('deployment.H20.install_runtime.subprocess.run') as execute, \
                patch('deployment.H20.install_runtime.site.addsitedir'), \
                patch('deployment.H20.install_runtime.invalidate_caches') as refresh:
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

    def test_smoke_reuses_one_process_group_and_cleans_up_on_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            checkpoint = run_dir / 'checkpoints/checkpoint_000020.pt'
            checkpoint.parent.mkdir()
            checkpoint.write_text('static fixture, not model weights')
            for fail in (False, True):
                with self.subTest(fail=fail):
                    group, cuda = Mock(), Mock()
                    def fake_train(*args, **kwargs):
                        group.init_process_group.assert_called_once_with('nccl')
                        group.destroy_process_group.assert_not_called()
                        if fail:
                            raise RuntimeError('test training failure')

                    training = Mock(side_effect=fake_train)
                    modules = {'torch': SimpleNamespace(distributed=group, cuda=cuda),
                               'juice.training.engine': SimpleNamespace(train=training)}
                    cfg = object()
                    with patch.dict(sys.modules, modules), patch('deployment.H20.smoke.gc.collect'), \
                            patch('builtins.print'):
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, 'test training failure'):
                                train_and_resume(cfg, run_dir, rank=0)
                        else:
                            train_and_resume(cfg, run_dir, rank=0)
                            self.assertEqual(training.call_count, 2)
                            self.assertEqual(training.call_args_list[0].kwargs, {'max_steps': 20})
                            self.assertEqual(training.call_args_list[1].kwargs,
                                             {'resume': str(checkpoint), 'max_steps': 2})
                            cuda.empty_cache.assert_called_once()
                            group.barrier.assert_called_once()
                    group.destroy_process_group.assert_called_once()

    def test_submission_only_uploads_code_and_metadata(self):
        spec = json.loads((ROOT / 'deployment/H20/configs/submit_cfg_smoke_8gpu.json').read_text(encoding='utf-8'))
        self.assertEqual((spec['num_workers'], spec['gpu_per_worker']), (1, 8))
        self.assertIsNone(spec['output_bucket'])
        self.assertFalse(spec['execute'])
        self.assertEqual(spec['wall_time'], 60)
        self.assertEqual(spec['env']['JUICE_CLUSTER_IO_CONFIRMED'], '0')
        self.assertEqual(spec['python_launcher'], 'torchrun')
        self.assertEqual(spec['python_executable'], 'deployment/H20/smoke.py --world-size 8')
        self.assertEqual([path for path in spec['to_upload'] if path.startswith('data')],
                         ['data'])
        for path in spec['to_upload']:
            self.assertFalse(Path(path).is_absolute())
            self.assertTrue((ROOT / path).exists(), path)
        self.assertTrue({'juice', 'scripts', 'configs', 'deployment'}.issubset(spec['to_upload']))
        self.assertIn('test -f data/vqa/datasets.json', spec['cmd'])


if __name__ == '__main__':
    unittest.main()
