"""Run the same RoboTwin entry point in the local simulator image."""

import os
from pathlib import Path
import subprocess

from evaluation.outputs import writable_output_path
from evaluation.simulation.benchmarks.robotwin2 import ROBOTWIN_IMAGE

ROOT = Path(__file__).resolve().parents[4]


def launch_container(arguments, *, gpu, prepare):
    path_arg = '--cache-dir' if prepare else '--result-root'
    index = arguments.index(path_arg) + 1
    target = writable_output_path(arguments[index])
    arguments[index] = str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    image_id = subprocess.check_output(['docker', 'image', 'inspect', ROBOTWIN_IMAGE, '--format', '{{.Id}}'],
                                       text=True).strip()
    command = ['docker', 'run', '--rm', '--user', f'{os.getuid()}:{os.getgid()}',
               '--gpus', f'device={gpu}', '--network', 'host', '--shm-size=1g']
    for group in os.getgroups():
        command += ['--group-add', str(group)]
    mounts = [(ROOT, True), (target.parent, False)]
    if not prepare:
        index = arguments.index('--prepared-seeds') + 1
        seeds = Path(arguments[index]).resolve()
        arguments[index] = str(seeds)
        mounts.append((seeds.parent, True))
    urdf = os.environ.get('UFLOW_ROBOTWIN_EEF_URDF')
    if urdf:
        mounts.append((Path(urdf).resolve(), True))
    for path, readonly in mounts:
        command += ['--mount', f'type=bind,src={path},dst={path}' + (',readonly' if readonly else '')]
    environment = {'PYTHONPATH': str(ROOT), 'HOME': '/tmp', 'PYTHONDONTWRITEBYTECODE': '1',
                   'ROBOTWIN_CLIENT_IMAGE_ID': image_id, 'NVIDIA_DRIVER_CAPABILITIES': 'compute,utility,graphics',
                   'OMP_NUM_THREADS': '2' if prepare else '4', 'OPENBLAS_NUM_THREADS': '2' if prepare else '4'}
    if urdf:
        environment['UFLOW_ROBOTWIN_EEF_URDF'] = str(Path(urdf).resolve())
    for key, value in environment.items():
        command += ['--env', f'{key}={value}']
    shell = '''set -eu
SAPIEN_DIR="$(python3 -B -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("sapien").origin).parent)')"
export VK_ICD_FILENAMES="$SAPIEN_DIR/vulkan_library/nvidia_icd.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="$SAPIEN_DIR/vulkan_library/10_nvidia.json"
export XDG_RUNTIME_DIR="$(mktemp -d /tmp/uflow-robotwin-XXXXXX)"
exec python3 -u -B -m evaluation.simulation.benchmarks.robotwin2.run "$@"
'''
    command += ['--workdir', str(ROOT), '--entrypoint', '/bin/bash', ROBOTWIN_IMAGE, '-c', shell, 'robotwin']
    command += (['--prepare'] if prepare else []) + arguments
    subprocess.run(command, check=True)
