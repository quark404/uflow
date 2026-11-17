"""Process lifetime, Vulkan allocation checks and atomic local receipts."""

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

from .campaign import digest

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




def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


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
