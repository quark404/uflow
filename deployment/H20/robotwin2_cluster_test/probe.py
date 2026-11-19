"""Read-only two-GPU RoboTwin environment probe; this is not a benchmark run."""

import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


CHECKPOINT = Path('/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/2026-11-15/robotwin2_serial_0908/mixed_cosine/smoke/checkpoints/checkpoint_015000.pt')
URDF = Path('/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/robotwin/aloha/arx5_description_isaac.pruned.urdf')
REQUIRED_FILES = ('checkpoint', 'training_urdf', 'simulator_driver', 'simulator_assets', 'seed_cache', 'hwm_driver', 'siglip_config', 't5_config')
REQUIRED_IMPORTS = ('torch', 'transformers', 'sapien', 'websockets.asyncio.server', 'deployment.model_server.policy', 'evaluation.simulation.benchmarks.robotwin2.run')


def check_files(paths):
    result = {}
    for name, path in paths.items():
        try:
            with path.open('rb') as stream:
                stream.read(1)
            result[name] = {'readable': True, 'size': path.stat().st_size}
        except OSError:
            result[name] = {'readable': False, 'size': None}
    return result


def blockers(checks):
    failures = [f'missing:{name}' for name in REQUIRED_FILES if not checks['files'][name]['readable']]
    failures += [f'import:{name}' for name in REQUIRED_IMPORTS if not checks['imports'][name]]
    if checks['gpus']['count'] != 2 or not checks['gpus']['cuda_ok']:
        failures.append('two_cuda_gpus')
    if not checks['render']['ok']:
        failures.append('render')
    if not checks['job_data_writable']:
        failures.append('job_data')
    return failures


def main():
    work = Path(os.environ['WORKING_PATH'])
    hwm = work / 'hwm_common'
    files = {
        'checkpoint': CHECKPOINT,
        'training_urdf': URDF,
        'simulator_driver': Path('/opt/RoboTwin/script/eval_policy.py'),
        'simulator_assets': Path('/opt/RoboTwin/assets/objects/objaverse/list.json'),
        'seed_cache': hwm / 'valid_seed_cache.json',
        'hwm_driver': hwm / 'eval_policy_cached.py',
        'siglip_config': Path('/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224/config.json'),
        't5_config': Path('/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small/config.json'),
    }
    imports, errors = {}, {}
    for module in REQUIRED_IMPORTS:
        try:
            importlib.import_module(module)
            imports[module] = True
        except Exception as error:
            imports[module] = False
            errors[module] = f'{type(error).__name__}: {error}'
    gpu = {'count': 0, 'cuda_ok': False, 'devices': []}
    if imports['torch']:
        import torch
        gpu['count'] = torch.cuda.device_count()
        try:
            for i in range(gpu['count']):
                value = torch.tensor([1.0], device=f'cuda:{i}')
                gpu['devices'].append({'index': i, 'name': torch.cuda.get_device_name(i), 'value': value.item()})
            gpu['cuda_ok'] = gpu['count'] == 2
        except Exception as error:
            gpu['error'] = f'{type(error).__name__}: {error}'
    # Use a child process so a Vulkan crash cannot suppress the diagnostic receipt.
    render_cmd = ('import sapien; r=sapien.SapienRenderer(); '
                  'e=sapien.Engine(); e.set_renderer(r); s=e.create_scene(); '
                  'c=s.add_camera("probe", 64, 64, 1.0, 0.1, 10.0); '
                  's.update_render(); c.take_picture(); print("RENDER_OK")')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1')
    sapien = importlib.util.find_spec('sapien')
    if sapien and sapien.origin:
        lib = Path(sapien.origin).parent / 'vulkan_library'
        env['VK_ICD_FILENAMES'] = str(lib / 'nvidia_icd.json')
        env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(lib / '10_nvidia.json')
    with tempfile.TemporaryDirectory(prefix='robotwin-vulkan-') as runtime:
        env['XDG_RUNTIME_DIR'] = runtime
        try:
            process = subprocess.run([sys.executable, '-c', render_cmd], env=env, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            render = {'ok': process.returncode == 0 and 'RENDER_OK' in process.stdout,
                      'exit_code': process.returncode, 'log_tail': process.stdout[-4000:]}
        except subprocess.TimeoutExpired:
            render = {'ok': False, 'exit_code': None, 'log_tail': 'render timed out after 120 seconds'}
    output = Path('/job_data/uflow') / os.environ['UFLOW_ROBOTWIN_PROBE_NAME']
    try:
        output.mkdir(parents=True, exist_ok=False)
        writable = os.access(output, os.W_OK)
    except OSError as error:
        writable = False
        errors['job_data'] = f'{type(error).__name__}: {error}'
    checks = {'files': check_files(files), 'imports': imports, 'import_errors': errors,
              'gpus': gpu, 'render': render, 'job_data_writable': writable}
    report = {'event': 'robotwin2_cluster_probe', 'kind': 'preflight_not_benchmark',
              'checkpoint_path': str(CHECKPOINT), 'image': os.environ['UFLOW_ROBOTWIN_IMAGE'],
              'checks': checks, 'blockers': blockers(checks), 'output': str(output),
              'notes': ['GPU visibility does not prove Vulkan selected GPU 1',
                        '/job_data retention after job termination is not verified']}
    if writable:
        with (output / 'probe.json').open('x') as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 1 if report['blockers'] else 0


if __name__ == '__main__':
    sys.exit(main())
