"""One allocated GPU: one policy and isolated simulation clients and receipts."""

from concurrent.futures import ThreadPoolExecutor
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

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = 'robotwin2_cluster_test'

from . import config, runtime
def load_plan(work, expected):
    plan_file = work / 'robotwin2_cluster_test/plan.json'
    plan = json.loads(plan_file.read_text())
    if plan['plan_id'] != expected:
        raise RuntimeError('plan identity mismatch')
    return plan


def policy_ready(port, checkpoint, expected_key='robotwin2_0'):
    """Use a real handshake; TCP-only probes create misleading server errors."""
    from deployment.model_server.protocol import PolicyConnection

    try:
        connection = PolicyConnection('127.0.0.1', port, timeout=2)
    except (OSError, TimeoutError):
        return False
    try:
        metadata = connection.metadata
        key = metadata.get('default_unnorm_key')
        if (metadata.get('checkpoint') != str(checkpoint)
                or metadata.get('weight_variant') != 'model'
                or metadata.get('action_num_inference_steps') != 20
                or not key or (expected_key is not None and key != expected_key)):
            raise ValueError('shared policy metadata does not match the evaluation contract')
        return key
    finally:
        connection.close()


def client_command(work, result, worker, job, unnorm_key='robotwin2_0'):
    bundle = work / 'screen_inputs' / job['cache']
    cache = json.loads((bundle / 'cache.json').read_text())
    command = [sys.executable, '-u', '-B', '-m', 'evaluation.simulation.benchmarks.robotwin2.run',
            '--prepared-seeds', str(bundle / 'cache.json'),
            '--result-root', str(result),
            '--host', '127.0.0.1', '--port', str(config.BASE_PORT + worker),
            '--tasks', job['task'], '--modes', job['mode'], '--episodes', '1',
            '--seed-offset', str(job['offset']), '--seed', str(cache['metadata']['run_seed']),
            '--execute-horizon', '16', '--instruction-type', 'auto', '--task-timeout', str(config.TASK_TIMEOUT_SECONDS),
            '--experimental-short-path-fallback']
    if unnorm_key == 'robotwin2_clean_2500':
        command += ['--train-domain', 'clean']
    return command


def invalid_setup(result, job):
    """Only proven unstable initialization can be replaced automatically."""
    path = result / job['mode'] / job['task'] / 'client.log'
    if not path.exists():
        return False
    log = path.read_text(errors='replace')
    return ('UnStableError: Objects is unstable in seed(' in log
            and 'setup_demo' in log and '[EPISODE_START]' in log
            and not any(line.startswith(('step:', '[EPISODE_DONE]'))
                        for line in log.splitlines()))


def evaluate_worker(index, jobs, work, root, checkpoint, barrier, lib, service, unnorm_key='robotwin2_0'):
    output = root / f'worker_{index}'
    output.mkdir()
    rows = []
    client = None
    try:
        runtime.write_json(output / 'worker_status.json', {'status': 'ready', 'planned': len(jobs)})
        barrier.wait(timeout=1200)
        with tempfile.TemporaryDirectory(prefix=f'robotwin-worker-{index}-') as xdg:
            environment = dict(os.environ, XDG_RUNTIME_DIR=xdg,
                               WARP_CACHE_PATH=str(Path(xdg) / 'warp'),
                               TORCH_EXTENSIONS_DIR=str(Path(xdg) / 'torch'),
                               XDG_CACHE_HOME=str(Path(xdg) / 'cache'),
                               VK_ICD_FILENAMES=str(lib / 'nvidia_icd.json'),
                               __EGL_VENDOR_LIBRARY_FILENAMES=str(lib / '10_nvidia.json'),
                               UFLOW_ROBOTWIN_EEF_URDF=config.URDF,
                               ROBOTWIN_EPISODE_MAX_RETRIES='0', ROBOTWIN_CACHED_SEED_MAX_RETRIES='0')
            with (output / 'attempts.jsonl').open('x') as receipts:
                for job in jobs:
                    if service.poll() is not None:
                        raise RuntimeError('shared policy exited; refusing to run further scenes')
                    label = f"{job['mode']}__{job['task']}__{job['seed']}"
                    result = output / 'episodes' / label
                    result.parent.mkdir(exist_ok=True)
                    row = dict(job, status='execution_error', success=None)
                    began = time.monotonic()
                    try:
                        env = dict(environment, PYTHONPATH=str(work))
                        with (output / f'{label}.log').open('x') as log:
                            client = subprocess.Popen(client_command(work, result, index, job, unnorm_key), cwd=work,
                                                      env=env, stdout=log, stderr=subprocess.STDOUT,
                                                      start_new_session=True)
                            runtime.write_json(output / 'worker_status.json',
                                               dict(status='running_episode', planned=len(jobs),
                                                    attempted=len(rows), current=job))
                            code = client.wait(timeout=config.TASK_TIMEOUT_SECONDS + 300)
                        if code:
                            if invalid_setup(result, job):
                                row.update(status='invalid_seed', error='unstable policy scene initialization')
                            else:
                                raise RuntimeError(f'simulation exited {code}; inspect {label}.log and client.log')
                        else:
                            row.update(status='complete', success=runtime.validate_result(
                                result, job, checkpoint, unnorm_key))
                    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
                        row['error'] = f'{type(error).__name__}: {error}'
                    finally:
                        runtime.stop_group(client)
                        client = None
                    row['seconds'] = round(time.monotonic() - began, 3)
                    rows.append(row)
                    receipts.write(json.dumps(row) + '\n')
                    receipts.flush()
                    os.fsync(receipts.fileno())
                    runtime.write_json(output / 'worker_status.json',
                                       dict(status='running', planned=len(jobs), attempted=len(rows)))
                    # Preserve the remaining suffix for a fixed runner. Do not
                    # keep spending GPU time on an unknown systemic error.
                    if row['status'] == 'execution_error':
                        break
        state = {'status': 'complete' if len(rows) == len(jobs) and
                 not any(row['status'] == 'execution_error' for row in rows) else 'blocked',
                 'planned': len(jobs), 'attempted': len(rows)}
    except Exception as error:
        barrier.abort()
        state = dict(status='execution_error', planned=len(jobs), attempted=len(rows),
                     error=f'{type(error).__name__}: {error}')
    finally:
        runtime.stop_group(client)
    runtime.write_json(output / 'worker_status.json', state)
    return state


def main():
    work = Path(os.environ['WORKING_PATH'])
    root = Path('/job_data/uflow') / os.environ['UFLOW_ROBOTWIN_RUN_NAME']
    root.mkdir(parents=True, exist_ok=False)
    state_file = root / 'gpu_status.json'
    service = None
    try:
        runtime.write_json(state_file, {'status': 'checking_inputs'})
        plan_id = os.environ['UFLOW_ROBOTWIN_PLAN_ID']
        plan = load_plan(work, plan_id)
        gpu = int(os.environ['UFLOW_ROBOTWIN_GPU_SHARD'])
        workers = plan.get('workers_per_gpu', 4)
        shards = plan['shards'][gpu*workers:(gpu+1)*workers]
        if len(shards) != workers or not any(shards):
            raise ValueError('empty or invalid GPU shard')
        checkpoint = Path(plan['checkpoint'])
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError('expected exactly one allocated GPU')
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, 'uuid', None)
        if plan.get('gpu_family', '5090') not in props.name or not uuid:
            raise RuntimeError('allocated GPU does not match the planned family or lacks UUID')
        lib = Path(importlib.util.find_spec('sapien').origin).parent / 'vulkan_library'
        render = runtime.check_render_device(lib, uuid)
        runtime.write_json(root / 'plan.json',
                           dict(plan_id=plan_id, gpu_shard=gpu, shards=shards,
                                checkpoint=plan['checkpoint'], gpu_name=props.name,
                                render_device=render, expert_repeated=False))
        for port in range(config.BASE_PORT, config.BASE_PORT+workers):
            with socket.socket() as connection:
                connection.bind(('127.0.0.1', port))
        runtime.write_json(state_file, {'status': 'starting_policy'})
        policy_command = [sys.executable, '-u', '-B', '-m', 'robotwin2_cluster_test.policy',
                          '--checkpoint', str(checkpoint), '--workers', str(workers)]
        if plan.get('unnorm_key') is not None:
            policy_command += ['--unnorm-key', plan['unnorm_key']]
        with (root / 'service.log').open('x') as log:
            service = subprocess.Popen(policy_command,
                                       cwd=work, env=os.environ.copy(),
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+1200
        while time.monotonic() < deadline:
            if service.poll() is not None:
                raise RuntimeError('shared policy exited; see service.log')
            keys = [policy_ready(port, checkpoint, plan.get('unnorm_key', 'robotwin2_0'))
                    for port in range(config.BASE_PORT, config.BASE_PORT+workers)]
            if all(keys) and len(set(keys)) == 1:
                break
            time.sleep(1)
        else:
            raise RuntimeError('shared policy readiness timed out')
        unnorm_key = keys[0]
        runtime.write_json(state_file, {'status': 'running', 'gpu_shard': gpu, 'unnorm_key': unnorm_key})
        barrier = threading.Barrier(workers)
        samples = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(evaluate_worker, i, shard, work, root, checkpoint, barrier, lib, service,
                                   unnorm_key)
                       for i, shard in enumerate(shards)]
            while not all(future.done() for future in futures):
                sample = runtime.sample_gpu(uuid)
                if sample is not None:
                    samples.append(sample)
                runtime.write_json(state_file, dict(
                    status='running', gpu_shard=gpu, gpu_samples=len(samples),
                    gpu_peak_used_mib=max((s['used_mib'] for s in samples), default=None)))
                time.sleep(5)
            states = [future.result() for future in futures]
        runtime.write_json(root / 'gpu_samples.json', samples)
        state = {'status': 'complete' if all(s['status']=='complete' for s in states) else 'execution_error',
                 'workers': states, 'gpu_peak_used_mib': max((s['used_mib'] for s in samples), default=None)}
    except Exception as error:
        state = dict(status='execution_error', error=f'{type(error).__name__}: {error}')
    finally:
        runtime.stop_group(service)
    runtime.write_json(state_file, state)
    print(json.dumps(state), flush=True)
    return 0 if state['status']=='complete' else 1


if __name__ == '__main__':
    sys.exit(main())
