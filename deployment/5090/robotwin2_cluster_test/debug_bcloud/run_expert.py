"""Compare cached seed expert validity with four simultaneous and one serial simulator."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from debug_plan import build_cases
from run_parallel5 import check_render_device, stop_group
from run_cluster_full import write_json


def run_one(work, root, lib, job):
    label = f"{job['task']}__{job['seed']}"
    result = root / label
    output = root / f'{label}.log'
    command = [sys.executable, '-u', '-B', '-m', 'evaluation.simulation.scripts.run_robotwin',
               '--runtime', '/opt/RoboTwin', '--driver', str(work / 'robotwin2_cluster_test/debug_bcloud/expert_driver.py'),
               '--result-root', str(result), '--', '--config', str(work / 'evaluation/simulation/configs/robotwin2.yaml'),
               '--policy_ckpt_path', 'served-remotely', '--overrides', '--task_name', job['task'],
               '--task_config', job['mode'], '--ckpt_setting', 'juice', '--seed', '0', '--policy_name', 'uflow',
               '--host', '127.0.0.1', '--port', '17660', '--instruction_type', 'seen', '--execute_horizon', '16']
    proc = None
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='robotwin-expert-vulkan-') as runtime:
        env = dict(os.environ, XDG_RUNTIME_DIR=runtime, VK_ICD_FILENAMES=str(lib / 'nvidia_icd.json'),
                   __EGL_VENDOR_LIBRARY_FILENAMES=str(lib / '10_nvidia.json'),
                   ROBOTWIN_DISABLE_EVAL_VIDEO='1', ROBOTWIN_TEST_NUM='1',
                   UFLOW_DEBUG_EXPERT_SEED=str(job['seed']))
        try:
            with output.open('x') as log:
                proc = subprocess.Popen(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                code = proc.wait(timeout=900)
        except (OSError, subprocess.SubprocessError) as error:
            return {**job, 'status': 'process_error', 'error': type(error).__name__}
        finally:
            stop_group(proc)
    marker = None
    for line in output.read_text().splitlines():
        if line.startswith('EXPERT_RESULT '):
            marker = json.loads(line[len('EXPERT_RESULT '):])
        elif line.startswith('EXPERT_EXCEPTION '):
            marker = json.loads(line[len('EXPERT_EXCEPTION '):])
            marker['exception'] = True
    return {**job, 'returncode': code, 'expert': marker, 'seconds': round(time.monotonic() - began, 3)}


def main():
    work = Path(os.environ['WORKING_PATH'])
    root = Path('/job_data/uflow') / os.environ['UFLOW_ROBOTWIN_RUN_NAME']
    root.mkdir(parents=True, exist_ok=False)
    status = root / 'expert_status.json'
    state = {'status': 'starting', 'kind': 'expert_only_diagnosis_not_benchmark'}
    write_json(status, state)
    try:
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError('expected one allocated CUDA GPU')
        props = torch.cuda.get_device_properties(0)
        if '5090' not in props.name or not getattr(props, 'uuid', None):
            raise RuntimeError('cannot confirm allocated 5090 GPU UUID')
        lib = Path(importlib.util.find_spec('sapien').origin).parent / 'vulkan_library'
        render = check_render_device(lib, props.uuid)
        cache = json.loads((work / 'hwm/examples/simBenchmarks/Robotwin/eval_horizon/common/valid_seed_cache.json').read_text())
        shards = build_cases(cache)
        cases = shards[0] + shards[1]
        write_json(root / 'plan.json', {'cases': cases, 'gpu_name': props.name, 'render_device': render,
                                      'phases': ['parallel4', 'serial1'], 'checkpoint_loaded': False})
        state.update(status='running', phase='parallel4', gpu_name=props.name)
        write_json(status, state)
        parallel = root / 'parallel4'
        parallel.mkdir()
        with ThreadPoolExecutor(max_workers=4) as pool:
            parallel_results = list(pool.map(lambda job: run_one(work, parallel, lib, job), cases))
        write_json(root / 'parallel_results.json', parallel_results)
        state.update(phase='serial1', parallel_results=parallel_results)
        write_json(status, state)
        serial = root / 'serial1'
        serial.mkdir()
        serial_results = []
        for job in cases:
            serial_results.append(run_one(work, serial, lib, job))
            state['serial_results'] = serial_results
            write_json(status, state)
        state.update(status='diagnosis_finished', phase='finished')
    except Exception as error:
        state.update(status='debug_execution_error', error=f'{type(error).__name__}: {error}')
    write_json(status, state)
    print(json.dumps(state), flush=True)
    return 0 if state['status'] == 'diagnosis_finished' else 1


if __name__ == '__main__':
    sys.exit(main())
