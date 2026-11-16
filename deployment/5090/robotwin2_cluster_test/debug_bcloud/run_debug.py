"""Reproduce selected AIDC failures on one debug GPU, without touching benchmark outputs."""

import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from debug_plan import build_cases, CONTROL_INSTRUCTION, NORMALIZED_INSTRUCTION
import run_cluster_full as full
from run_parallel5 import check_render_device, stop_group
from run_smoke import digest
from settings import BASE_PORT, WORKERS_PER_GPU


def main():
    work = Path(os.environ['WORKING_PATH'])
    checkpoint = Path(os.environ['UFLOW_ROBOTWIN_CHECKPOINT'])
    expected = os.environ['UFLOW_ROBOTWIN_CHECKPOINT_SHA256']
    root = Path('/job_data/uflow') / os.environ['UFLOW_ROBOTWIN_RUN_NAME']
    root.mkdir(parents=True, exist_ok=False)
    state = root / 'debug_status.json'
    service = None
    result = {'status': 'starting', 'kind': 'isolated_failure_diagnosis_not_benchmark'}
    full.write_json(state, result)
    try:
        sha = digest(checkpoint)
        if sha != expected:
            raise RuntimeError('checkpoint checksum mismatch')
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError('expected one allocated CUDA GPU')
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, 'uuid', None)
        if '5090' not in props.name or not uuid:
            raise RuntimeError('cannot confirm allocated 5090 GPU UUID')
        lib = Path(importlib.util.find_spec('sapien').origin).parent / 'vulkan_library'
        render = check_render_device(lib, uuid)
        cache = json.loads((work / 'hwm/examples/simBenchmarks/Robotwin/eval_horizon/common/valid_seed_cache.json').read_text())
        shards = build_cases(cache)
        full.write_json(root / 'plan.json', {'cases': shards, 'checkpoint_sha256': sha, 'gpu_name': props.name,
            'render_device': render, 'phases': ['parallel4', 'serial1', 'text_original', 'text_normalized'],
            'note': 'Repeat failed cases for diagnosis only; do not merge these receipts with the benchmark.'})
        cmd = [sys.executable, '-u', '-B', str(work / 'robotwin2_cluster_test/shared_policy.py'),
               '--checkpoint', str(checkpoint)]
        with (root / 'service.log').open('x') as log:
            service = subprocess.Popen(cmd, cwd=work, env=os.environ.copy(), stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if service.poll() is not None:
                raise RuntimeError(f'policy service exited {service.returncode}')
            ready = []
            for port in range(BASE_PORT, BASE_PORT + WORKERS_PER_GPU):
                with socket.socket() as connection:
                    connection.settimeout(0.2)
                    ready.append(connection.connect_ex(('127.0.0.1', port)) == 0)
            if all(ready):
                break
            time.sleep(1)
        else:
            raise RuntimeError('shared policy startup timed out')
        result.update(status='running', phase='parallel4', checkpoint_sha256=sha, gpu_name=props.name)
        full.write_json(state, result)
        parallel = root / 'parallel4'
        parallel.mkdir()
        parallel_summary = full.run_workers(shards, work, parallel, checkpoint, lib, service,
                                            parallel / 'gpu_status.json', 0, sha, uuid)
        result.update(phase='serial1', parallel_status=parallel_summary['status'])
        full.write_json(state, result)
        serial = root / 'serial1'
        serial.mkdir()
        serial_status = []
        for i, jobs in enumerate(shards):
            result['serial_worker'] = i
            full.write_json(state, result)
            serial_status.append(full.evaluate_worker(i, jobs, work, serial, checkpoint,
                                                       threading.Barrier(1), lib, service))
        result['serial_status'] = [s['status'] for s in serial_status]
        text_case = [job for job in shards[2] if job['task'] == 'click_bell']
        original_command = full.client_command
        for phase, instruction in [('text_original', CONTROL_INSTRUCTION),
                                   ('text_normalized', NORMALIZED_INSTRUCTION)]:
            result['phase'] = phase
            full.write_json(state, result)
            full.client_command = lambda hwm, out, port, job, text=instruction: (
                original_command(hwm, out, port, job) + ['--instruction', text])
            phase_root = root / phase
            phase_root.mkdir()
            phase_status = full.evaluate_worker(0, text_case, work, phase_root, checkpoint,
                                                threading.Barrier(1), lib, service)
            result[phase + '_status'] = phase_status['status']
        result.update(status='diagnosis_finished', phase='finished',
                      note='Execution errors are observations, not a passing repair or benchmark score.')
    except Exception as error:
        result.update(status='debug_execution_error', error=f'{type(error).__name__}: {error}')
    finally:
        stop_group(service)
        full.write_json(state, result)
        print(json.dumps(result), flush=True)
    return 0 if result['status'] == 'diagnosis_finished' else 1


if __name__ == '__main__':
    sys.exit(main())
