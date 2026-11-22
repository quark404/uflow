"""Evaluate one GPU's five shards of the fixed 50-task RoboTwin suite."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time

from run_smoke import URDF, digest
from run_parallel5 import check_render_device, sample_gpu, stop_group


def partition(plan, gpu, worker):
    owner = gpu * 5 + worker
    return [{'mode': job['mode'], 'task': job['task'], 'offset': i, 'seed': seed}
            for job in plan for i, seed in enumerate(job['seeds']) if i % 10 == owner]


def client_command(hwm, result, port, job):
    return [sys.executable, '-u', '-B', '-m', 'evaluation.simulation.benchmarks.robotwin2.run',
            '--hwm-root', str(hwm), '--result-root', str(result), '--host', '127.0.0.1', '--port', str(port),
            '--tasks', job['task'], '--modes', job['mode'], '--episodes', '1',
            '--seed-offset', str(job['offset']), '--seed', '0', '--execute-horizon', '16',
            '--instruction-type', 'auto', '--task-timeout', '3600', '--experimental-short-path-fallback']


def worker_counts(rows):
    done = [row for row in rows if row['status'] == 'complete']
    return {'attempted': len(rows), 'completed': len(done), 'successes': sum(row['success'] for row in done),
            'execution_errors': len(rows) - len(done)}


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def wait_for_checkpoint(marker, checkpoint, status_path):
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        try:
            record = json.loads(marker.read_text())
            sha = record['target_sha256']
            if (record['target'] != str(checkpoint) or record['source_sha256'] != sha
                    or len(sha) != 64 or int(sha, 16) < 0 or checkpoint.stat().st_size != record['bytes']):
                raise RuntimeError('invalid published checkpoint receipt')
            write_json(status_path, {'status': 'checking_checkpoint_hash', 'sha256': sha})
            if digest(checkpoint) != sha:
                raise RuntimeError('cluster checkpoint digest mismatch')
            return sha
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            time.sleep(20)
    raise RuntimeError('timed out waiting for verified checkpoint publication')


def validate_result(result, job, checkpoint):
    def load(name):
        return json.loads((result / name).read_text())
    status, metrics, manifest, metadata = (load(name) for name in
        ('status.json', 'metrics.json', 'manifest.json', 'policy_metadata.json'))
    expected = {'mode': job['mode'], 'task': job['task'], 'seeds': [job['seed']]}
    if (status.get('status') != 'complete' or status.get('episodes') != 1
            or metrics['overall']['episodes'] != 1 or metrics['overall']['successes'] not in (0, 1)
            or manifest['plan'] != [expected] or manifest['seed_offset'] != job['offset']
            or metadata.get('checkpoint') != str(checkpoint) or metadata.get('weight_variant') != 'model'
            or metadata.get('action_num_inference_steps') != 20
            or metadata.get('default_unnorm_key') != 'robotwin2_0'):
        raise RuntimeError('episode receipts do not match seed or policy')
    return bool(metrics['overall']['successes'])


def evaluate_worker(worker, jobs, work, root, checkpoint, barrier, lib):
    output = root / f'worker_{worker}'
    output.mkdir()
    port = 17660 + worker
    service = client = None
    rows = []
    start = time.monotonic()
    status = {'status': 'starting', 'planned': len(jobs)}
    try:
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', port))
        command = [sys.executable, '-u', '-B', '-m', 'deployment.model_server.serve',
                   '--checkpoint', str(checkpoint), '--unnorm-key', 'robotwin2_0', '--weights', 'model',
                   '--device', 'cuda', '--steps', '20', '--seed', '0', '--host', '127.0.0.1', '--port', str(port)]
        with (output / 'service.log').open('x') as log:
            service = subprocess.Popen(command, cwd=work, env=os.environ.copy(), stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if service.poll() is not None:
                raise RuntimeError(f'policy service exited {service.returncode}; see service.log')
            with socket.socket() as connection:
                connection.settimeout(0.2)
                if connection.connect_ex(('127.0.0.1', port)) == 0:
                    break
            time.sleep(1)
        else:
            raise RuntimeError('policy service readiness timed out')
        barrier.wait(timeout=1200)
        with tempfile.TemporaryDirectory(prefix=f'robotwin-vulkan-worker-{worker}-') as runtime:
            env = dict(os.environ, XDG_RUNTIME_DIR=runtime, VK_ICD_FILENAMES=str(lib / 'nvidia_icd.json'),
                       __EGL_VENDOR_LIBRARY_FILENAMES=str(lib / '10_nvidia.json'),
                       UFLOW_ROBOTWIN_EEF_URDF=URDF, ROBOTWIN_EPISODE_MAX_RETRIES='0',
                       ROBOTWIN_CACHED_SEED_MAX_RETRIES='0')
            with (output / 'attempts.jsonl').open('x') as attempts:
                for number, job in enumerate(jobs):
                    if service.poll() is not None:
                        raise RuntimeError(f'policy service exited {service.returncode} after {len(rows)} attempts')
                    label = f"{job['mode']}__{job['task']}__{job['offset']:03d}"
                    result = output / 'episodes' / label
                    result.parent.mkdir(exist_ok=True)
                    row = {**job, 'status': 'execution_error', 'success': None}
                    began = time.monotonic()
                    try:
                        with (output / f'{label}.log').open('x') as log:
                            client = subprocess.Popen(client_command(work / 'hwm', result, port, job),
                                                      cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                      start_new_session=True)
                            code = client.wait(timeout=3900)
                        if code:
                            raise RuntimeError(f'client exited {code}; see {label}.log')
                        row.update(status='complete', success=validate_result(result, job, checkpoint))
                    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
                        row['error'] = f'{type(error).__name__}: {error}'
                    finally:
                        stop_group(client)
                        client = None
                    row['seconds'] = round(time.monotonic() - began, 3)
                    rows.append(row)
                    attempts.write(json.dumps(row) + '\n')
                    attempts.flush()
                    status = {'status': 'running', 'planned': len(jobs), **worker_counts(rows),
                              'next_index': number + 1, 'elapsed_seconds': round(time.monotonic() - start, 3)}
                    write_json(output / 'worker_status.json', status)
        status = {**status, 'status': 'complete' if not worker_counts(rows)['execution_errors'] else 'execution_error'}
    except Exception as error:
        barrier.abort()
        status = {'status': 'execution_error', 'planned': len(jobs), **worker_counts(rows),
                  'error': f'{type(error).__name__}: {error}'}
    finally:
        stop_group(client)
        stop_group(service)
        status['elapsed_seconds'] = round(time.monotonic() - start, 3)
        write_json(output / 'worker_status.json', status)
    return status


def main():
    work = Path(os.environ['WORKING_PATH'])
    root = Path('/job_data/uflow') / os.environ['UFLOW_ROBOTWIN_RUN_NAME']
    root.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(os.environ['UFLOW_ROBOTWIN_CHECKPOINT'])
    marker = Path(os.environ['UFLOW_ROBOTWIN_VERIFIED_MARKER'])
    gpu = int(os.environ['UFLOW_ROBOTWIN_GPU_SHARD'])
    state_path = root / 'gpu_status.json'
    status = {'status': 'waiting_for_verified_checkpoint', 'gpu_shard': gpu, 'workers': 5}
    write_json(state_path, status)
    try:
        sha = wait_for_checkpoint(marker, checkpoint, state_path)
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f'expected one allocated CUDA device, got {torch.cuda.device_count()}')
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, 'uuid', None)
        if not uuid:
            raise RuntimeError('CUDA GPU UUID unavailable; cannot verify render allocation')
        sapien = importlib.util.find_spec('sapien')
        lib = Path(sapien.origin).parent / 'vulkan_library'
        render = check_render_device(lib, uuid)
        from evaluation.simulation.benchmarks.robotwin2.run import build_plan, validate_task_selection
        HWM_CLIENT = Path("examples/simBenchmarks/Robotwin/eval_horizon/common")
        cache = json.loads((work / 'hwm' / HWM_CLIENT / 'valid_seed_cache.json').read_text())
        modes = ['demo_clean', 'demo_randomized']
        plan = build_plan(cache, ['all'], modes, 100, 0)
        validate_task_selection(plan, ['all'], modes)
        shards = [partition(plan, gpu, worker) for worker in range(5)]
        if len(plan) != 100 or any(len(shard) != 1000 for shard in shards):
            raise RuntimeError('fixed 50x100x2 task plan does not produce 1000 episodes per worker')
        plan_record = {'gpu_shard': gpu, 'planned': 5000, 'workers': 5, 'checkpoint': str(checkpoint),
                       'checkpoint_sha256': sha, 'gpu_uuid': str(uuid), 'gpu_name': props.name,
                       'render_device': render, 'task_plan': plan,
                       'assignment': 'cache offset mod 10 = gpu_shard*5 + worker',
                       'instruction_type': 'auto', 'fixed_instruction': False, 'weights': 'model',
                       'steps': 20, 'horizon': 16, 'unnorm_key': 'robotwin2_0',
                       'experimental_short_path_fallback': True, 'video': False, 'trace_actions': False,
                       'failure_policy': 'no retry or seed replacement; execution error recorded separately',
                       'training_domain': 'unknown', 'kind': 'full_suite_experimental_fallback'}
        write_json(root / 'plan.json', plan_record)
        barrier = threading.Barrier(5)
        samples = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(evaluate_worker, i, shards[i], work, root, checkpoint, barrier, lib)
                       for i in range(5)]
            while not all(future.done() for future in futures):
                sample = sample_gpu(uuid)
                if sample:
                    samples.append(sample)
                progress = []
                for i in range(5):
                    path = root / f'worker_{i}/worker_status.json'
                    if path.exists():
                        progress.append(json.loads(path.read_text()))
                write_json(state_path, {'status': 'running', 'gpu_shard': gpu, 'workers': progress,
                                        'gpu_peak_used_mib': max((s['used_mib'] for s in samples), default=None)})
                time.sleep(10)
            statuses = [future.result() for future in futures]
        status = {'status': 'complete' if all(item['status'] == 'complete' for item in statuses) else 'execution_error',
                  'gpu_shard': gpu, 'planned': 5000, 'checkpoint_sha256': sha, 'workers': statuses,
                  'gpu_peak_used_mib': max((s['used_mib'] for s in samples), default=None)}
        write_json(root / 'gpu_samples.json', samples)
    except Exception as error:
        status = {'status': 'execution_error', 'gpu_shard': gpu, 'error': f'{type(error).__name__}: {error}'}
    write_json(state_path, status)
    print(json.dumps(status), flush=True)
    return 0 if status['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
