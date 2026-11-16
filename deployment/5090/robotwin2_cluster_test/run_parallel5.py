"""Run five isolated historical-protocol episodes concurrently on one allocated H20."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

from run_smoke import INSTRUCTION, URDF, client_command as single_command, digest


def make_plan(seeds):
    seeds = list(seeds[:5])
    if len(seeds) != 5 or len(set(seeds)) != 5 or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError('five distinct cached integer seeds required')
    return [{'offset': index, 'seed': seed, 'port': 17660 + index} for index, seed in enumerate(seeds)]


def client_command(hwm, result, port, offset):
    command = single_command(hwm, result, port)
    command[command.index('--seed-offset') + 1] = str(offset)
    return command


def smoke_ok(summary, status, metrics, manifest, metadata, receipt):
    return (summary.get('status') == 'complete' and summary.get('episodes') == 1
            and summary.get('checkpoint_sha256') == receipt['checkpoint_sha256']
            and status.get('status') == 'complete' and status.get('episodes') == 1
            and metrics.get('overall', {}).get('episodes') == 1
            and metrics.get('overall', {}).get('successes') in (0, 1)
            and manifest.get('plan') == [{'task': 'adjust_bottle', 'mode': 'demo_clean', 'seeds': [100001]}]
            and metadata.get('checkpoint') == receipt['checkpoint']
            and metadata.get('weight_variant') == 'model'
            and metadata.get('action_num_inference_steps') == 20
            and metadata.get('default_unnorm_key') == 'robotwin2_0')


def canonical_pci(value):
    match = re.fullmatch(r'([0-9a-fA-F]+):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])', value or '')
    return tuple(int(part, 16) for part in match.groups()) if match else None


def render_matches(devices):
    cuda = canonical_pci(devices.get('cuda_pci'))
    render = canonical_pci(devices.get('render_pci'))
    return cuda is not None and cuda == render


def smi_uuid(uuid):
    value = str(uuid)
    return value if value.startswith('GPU-') else 'GPU-' + value


def check_render_device(lib, uuid):
    code = (
        'import json,sapien; '
        'r=sapien.SapienRenderer(); e=sapien.Engine(); e.set_renderer(r); s=e.create_scene(); '
        'print(json.dumps({"cuda_pci":sapien.Device("cuda:0").pci_string,'
        '"render_pci":s.render_system.device.pci_string}))'
    )
    with tempfile.TemporaryDirectory(prefix='robotwin-vulkan-check-') as runtime:
        env = dict(os.environ, XDG_RUNTIME_DIR=runtime, VK_ICD_FILENAMES=str(lib / 'nvidia_icd.json'),
                   __EGL_VENDOR_LIBRARY_FILENAMES=str(lib / '10_nvidia.json'))
        output = subprocess.check_output([sys.executable, '-c', code], env=env, text=True,
                                         stderr=subprocess.DEVNULL, timeout=120)
    devices = json.loads(output.strip().splitlines()[-1])
    allocated_pci = subprocess.check_output(
        ['nvidia-smi', '-i', smi_uuid(uuid), '--query-gpu=pci.bus_id', '--format=csv,noheader'],
        text=True, timeout=10).strip()
    if not render_matches(devices) or canonical_pci(allocated_pci) != canonical_pci(devices['cuda_pci']):
        raise RuntimeError('default SAPIEN Vulkan device does not match the allocated CUDA GPU')
    return {**devices, 'allocated_pci': allocated_pci}


def summarize(rows):
    completed = [row for row in rows if row['status'] == 'complete']
    events = sorted([(row['client_start'], 1) for row in rows if row.get('client_start') is not None]
                    + [(row['client_end'], -1) for row in rows if row.get('client_end') is not None],
                    key=lambda event: (event[0], event[1]))
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(current, peak)
    return {'planned': 5, 'completed': len(completed), 'execution_errors': len(rows) - len(completed),
            'successes': sum(row['success'] for row in completed), 'peak_parallel_clients': peak,
            'five_parallel_passed': len(completed) == 5 and peak == 5, 'workers': rows}


def stop_group(process):
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def read_json(path):
    return json.loads(path.read_text())


def worker(plan, work, root, checkpoint, barrier, lib):
    output = root / f"worker_{plan['offset']}"
    output.mkdir()
    row = {**plan, 'status': 'execution_error', 'success': None,
           'client_start': None, 'client_end': None}
    service = client = None
    began = time.monotonic()
    try:
        command = [sys.executable, '-u', '-B', '-m', 'deployment.model_server.serve',
                   '--checkpoint', str(checkpoint), '--unnorm-key', 'robotwin2_0', '--weights', 'model',
                   '--device', 'cuda', '--steps', '20', '--seed', '0', '--host', '127.0.0.1',
                   '--port', str(plan['port'])]
        # Preserve the platform's GPU mask. All five model and simulator processes use the one allocation.
        with (output / 'service.log').open('x') as log:
            service = subprocess.Popen(command, cwd=work, env=os.environ.copy(), stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if service.poll() is not None:
                raise RuntimeError(f'policy service exited {service.returncode}; see service.log')
            with socket.socket() as connection:
                connection.settimeout(0.2)
                if connection.connect_ex(('127.0.0.1', plan['port'])) == 0:
                    break
            time.sleep(1)
        else:
            raise RuntimeError('policy service readiness timed out')
        barrier.wait(timeout=1200)
        with tempfile.TemporaryDirectory(prefix=f"robotwin-vulkan-{plan['offset']}-") as runtime:
            env = dict(os.environ, XDG_RUNTIME_DIR=runtime,
                       VK_ICD_FILENAMES=str(lib / 'nvidia_icd.json'),
                       __EGL_VENDOR_LIBRARY_FILENAMES=str(lib / '10_nvidia.json'),
                       UFLOW_ROBOTWIN_EEF_URDF=URDF, ROBOTWIN_EPISODE_MAX_RETRIES='0',
                       ROBOTWIN_CACHED_SEED_MAX_RETRIES='0')
            with (output / 'client.log').open('x') as log:
                client = subprocess.Popen(client_command(work / 'hwm', output / 'evaluation', plan['port'], plan['offset']),
                                          cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
                row['client_start'] = time.monotonic()
                try:
                    exit_code = client.wait(timeout=3900)
                finally:
                    row['client_end'] = time.monotonic()
                if exit_code:
                    raise RuntimeError(f'simulation exited {exit_code}; see client.log and evaluation status')
        result = output / 'evaluation'
        status = read_json(result / 'status.json')
        metrics = read_json(result / 'metrics.json')
        manifest = read_json(result / 'manifest.json')
        metadata = read_json(result / 'policy_metadata.json')
        expected = {'task': 'adjust_bottle', 'mode': 'demo_clean', 'seeds': [plan['seed']]}
        if (status.get('status') != 'complete' or status.get('episodes') != 1
                or metrics['overall']['episodes'] != 1 or metrics['overall']['successes'] not in (0, 1)
                or manifest['plan'] != [expected] or manifest['seed_offset'] != plan['offset']
                or metadata.get('checkpoint') != str(checkpoint) or metadata.get('weight_variant') != 'model'
                or metadata.get('action_num_inference_steps') != 20
                or metadata.get('default_unnorm_key') != 'robotwin2_0'):
            raise RuntimeError('worker receipts do not match planned seed or model configuration')
        row.update(status='complete', success=bool(metrics['overall']['successes']))
    except Exception as error:
        barrier.abort()
        row['error'] = f'{type(error).__name__}: {error}'
    finally:
        stop_group(client)
        stop_group(service)
        row['elapsed_seconds'] = round(time.monotonic() - began, 3)
        (output / 'worker_summary.json').write_text(json.dumps(row, indent=2) + '\n')
    return row


def sample_gpu(uuid):
    if not uuid:
        return None
    try:
        result = subprocess.check_output(['nvidia-smi', '-i', smi_uuid(uuid),
            '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
            text=True, timeout=5).strip().split(',')
        used, total, utilization = map(lambda value: int(value.strip()), result)
        return {'seconds': time.monotonic(), 'used_mib': used, 'total_mib': total, 'utilization_percent': utilization}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    work = Path(os.environ['WORKING_PATH'])
    checkpoint = Path(os.environ['UFLOW_ROBOTWIN_CHECKPOINT'])
    expected_sha = os.environ['UFLOW_ROBOTWIN_CHECKPOINT_SHA256']
    root = Path('/job_data/uflow') / os.environ['UFLOW_ROBOTWIN_RUN_NAME']
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    summary = {'kind': 'five_parallel_smoke_not_benchmark', 'status': 'execution_error',
               'checkpoint': str(checkpoint), 'checkpoint_sha256': expected_sha}
    try:
        if digest(checkpoint) != expected_sha:
            raise RuntimeError('cluster checkpoint hash differs from verified publication')
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}")
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, 'uuid', None)
        if not uuid:
            raise RuntimeError('CUDA GPU UUID unavailable; cannot verify render device allocation')
        summary.update(gpu_name=props.name, gpu_uuid=str(uuid) if uuid else None,
                       cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                       nvidia_visible_devices=os.environ.get('NVIDIA_VISIBLE_DEVICES'))
        cache = read_json(work / 'hwm/examples/simBenchmarks/Robotwin/eval_horizon/common/valid_seed_cache.json')
        seeds = cache['tasks']['demo_clean/adjust_bottle']
        plan = make_plan(seeds if isinstance(seeds, list) else seeds['seeds'])
        for item in plan:
            with socket.socket() as listener:
                listener.bind(('127.0.0.1', item['port']))
        (root / 'plan.json').write_text(json.dumps({'plan': plan, 'instruction': INSTRUCTION,
            'checkpoint_sha256': expected_sha, 'no_retry': True}, indent=2) + '\n')
        sapien = importlib.util.find_spec('sapien')
        lib = Path(sapien.origin).parent / 'vulkan_library'
        summary['render_device'] = check_render_device(lib, uuid)
        barrier = threading.Barrier(5)
        samples = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(worker, item, work, root, checkpoint, barrier, lib) for item in plan]
            while not all(future.done() for future in futures):
                sample = sample_gpu(uuid)
                if sample is not None:
                    samples.append(sample)
                time.sleep(5)
            rows = [future.result() for future in futures]
        report = summarize(rows)
        summary.update(report, status='complete' if report['five_parallel_passed'] else 'execution_error',
                       gpu_samples=len(samples), gpu_peak_used_mib=max((s['used_mib'] for s in samples), default=None),
                       gpu_total_mib=samples[0]['total_mib'] if samples else None,
                       note='SAPIEN default render GPU was checked by PCI before workers; not a benchmark score')
        (root / 'gpu_samples.json').write_text(json.dumps(samples) + '\n')
    except Exception as error:
        summary['error'] = f'{type(error).__name__}: {error}'
    summary['elapsed_seconds'] = round(time.monotonic() - started, 3)
    (root / 'parallel5_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    return 0 if summary['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
