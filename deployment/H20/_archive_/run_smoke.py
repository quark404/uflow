"""Run one historical-protocol RoboTwin episode on the allocated H20 node."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

INSTRUCTION = 'Use the right arm to grab the brown bottle head-up.'
URDF = '/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/robotwin/aloha/arx5_description_isaac.pruned.urdf'


def client_command(hwm, result, port):
    return [sys.executable, '-u', '-B', '-m', 'evaluation.simulation.benchmarks.robotwin2.run',
            '--hwm-root', str(hwm), '--result-root', str(result), '--host', '127.0.0.1', '--port', str(port),
            '--tasks', 'adjust_bottle', '--modes', 'demo_clean', '--episodes', '1', '--seed-offset', '0',
            '--seed', '0', '--execute-horizon', '16', '--instruction-type', 'unseen',
            '--instruction', INSTRUCTION, '--save-video', '--trace-actions', '--task-timeout', '3600',
            '--experimental-short-path-fallback']


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        while True:
            block = stream.read(16 * 1024 * 1024)
            if not block:
                break
            sha.update(block)
    return sha.hexdigest()


def main():
    work = Path(os.environ['WORKING_PATH'])
    checkpoint = Path(os.environ['UFLOW_ROBOTWIN_CHECKPOINT'])
    expected_sha = os.environ['UFLOW_ROBOTWIN_CHECKPOINT_SHA256']
    root = Path('/job_data/uflow') / os.environ['UFLOW_ROBOTWIN_RUN_NAME']
    root.mkdir(parents=True, exist_ok=False)
    port = 17660
    service = None
    summary = {'event': 'robotwin2_h20_smoke', 'kind': 'single_episode_not_benchmark',
               'checkpoint': str(checkpoint), 'expected_sha256': expected_sha,
               'output': str(root), 'status': 'running'}
    try:
        actual_sha = digest(checkpoint)
        summary['checkpoint_sha256'] = actual_sha
        if actual_sha != expected_sha:
            raise RuntimeError('cluster checkpoint hash differs from verified publication')
        model_env = dict(os.environ, CUDA_VISIBLE_DEVICES='0')
        command = [sys.executable, '-u', '-B', '-m', 'deployment.model_server.serve',
                   '--checkpoint', str(checkpoint), '--unnorm-key', 'robotwin2_0', '--weights', 'model',
                   '--device', 'cuda', '--steps', '20', '--seed', '0', '--host', '127.0.0.1', '--port', str(port)]
        with (root / 'service.log').open('x') as log:
            service = subprocess.Popen(command, cwd=work, env=model_env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if service.poll() is not None:
                raise RuntimeError(f'policy service exited: {service.returncode}; see service.log')
            with socket.socket() as connection:
                connection.settimeout(0.2)
                if connection.connect_ex(('127.0.0.1', port)) == 0:
                    break
            time.sleep(1)
        else:
            raise RuntimeError('policy service did not become ready in 900 seconds')
        print('POLICY_READY', flush=True)
        sapien = importlib.util.find_spec('sapien')
        lib = Path(sapien.origin).parent / 'vulkan_library'
        with tempfile.TemporaryDirectory(prefix='robotwin-vulkan-') as runtime:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', XDG_RUNTIME_DIR=runtime,
                       VK_ICD_FILENAMES=str(lib / 'nvidia_icd.json'),
                       __EGL_VENDOR_LIBRARY_FILENAMES=str(lib / '10_nvidia.json'),
                       UFLOW_ROBOTWIN_EEF_URDF=URDF, ROBOTWIN_EPISODE_MAX_RETRIES='0',
                       ROBOTWIN_CACHED_SEED_MAX_RETRIES='0')
            with (root / 'client.log').open('x') as log:
                result = subprocess.run(client_command(work / 'hwm', root / 'evaluation', port), cwd=work,
                                        env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3900)
        if result.returncode:
            raise RuntimeError(f'simulation exited {result.returncode}; see client.log and evaluation/ status')
        metrics = json.loads((root / 'evaluation/metrics.json').read_text())
        summary.update(status='complete', episodes=metrics['overall']['episodes'],
                       successes=metrics['overall']['successes'],
                       note='A completed simulation is not necessarily a task success or benchmark result')
        return_code = 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        summary.update(status='execution_error', error=f'{type(error).__name__}: {error}')
        return_code = 1
    finally:
        if service is not None and service.poll() is None:
            service.terminate()
            try:
                service.wait(timeout=30)
            except subprocess.TimeoutExpired:
                service.kill()
                service.wait()
        with (root / 'smoke_summary.json').open('x') as stream:
            json.dump(summary, stream, indent=2)
        print(json.dumps(summary), flush=True)
    return return_code


if __name__ == '__main__':
    sys.exit(main())
