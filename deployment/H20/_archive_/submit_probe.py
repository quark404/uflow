"""Submit one isolated H20 RoboTwin preflight, not a full evaluation."""

import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
QUEUE = 'project-h20-robot-lab-acloud-langfang'
CLUSTER = 'acloud-langfang'
PREFIX = 'uflow_robotwin2_h20_probe_'
IMAGE = 'docker.hobot.cc/imagesys/starvla-robotwin:20260806'
IMAGE_DIGEST = 'sha256:f58de300dab4a844e9001beaa19ed39d852012188f4b90ca4b312c8606c95207'
HWM_COMMON = Path('/home/users/yaoting.huang-labs/hwm/examples/simBenchmarks/Robotwin/eval_horizon/common')
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc', '.result', '.git', '*.local.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path, help='new private directory outside the repository')
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.is_relative_to(ROOT) or directory.is_relative_to('/horizon-bucket'):
        parser.error('submission directory must be outside the repository and bucket')
    sys.path.insert(0, str(ROOT / 'deployment/5090/submit'))
    from sdk import manager, protect_launcher
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    active = manager().list_jobs(cluster=CLUSTER, queue=QUEUE, history=False, limit=200)
    if any((job.job_name or '').startswith(PREFIX) for job in active):
        raise RuntimeError('A matching active preflight exists; inspect it instead of resubmitting')
    image = json.loads(subprocess.check_output(['docker', 'manifest', 'inspect', '--verbose', IMAGE], text=True))
    if image['Descriptor']['digest'] != IMAGE_DIGEST:
        raise RuntimeError('RoboTwin image tag no longer matches the verified digest')
    name = PREFIX + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + secrets.token_hex(3)
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    source = directory / 'source'
    source.mkdir(mode=0o700)
    for relative, target in [('juice', 'juice'), ('evaluation/simulation', 'evaluation/simulation'),
                             ('deployment/model_server', 'model_server'),
                             ('deployment/H20/robotwin2_cluster_test', 'robotwin2_cluster_test')]:
        dest = source / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / relative, dest, ignore=IGNORE)
    shutil.copy2(ROOT / 'evaluation/__init__.py', source / 'evaluation/__init__.py')
    shutil.copy2(ROOT / 'evaluation/outputs.py', source / 'evaluation/outputs.py')
    (source / 'hwm_common').mkdir()
    for file in ('valid_seed_cache.json', 'eval_policy_cached.py'):
        shutil.copy2(HWM_COMMON / file, source / 'hwm_common' / file)
    spec = {
        'job_name': name, 'workspace_folder': str(directory / 'upload'), 'clear_workspace': False,
        'docker_image': IMAGE, 'input_bucket': 'robot_lab,robot_lab2', 'output_bucket': None,
        'num_workers': 1, 'gpu_per_worker': 2, 'cpu_per_worker': 24, 'cpu_mem_ratio': 8,
        'wall_time': 30, 'max_retries': 0, 'execute': False, 'project_id': 'horizon-labs',
        'queue_name': QUEUE, 'job_password': secrets.token_urlsafe(24),
        'env': {'UFLOW_ROBOTWIN_PROBE_NAME': name, 'UFLOW_ROBOTWIN_IMAGE': IMAGE,
                'NVIDIA_DRIVER_CAPABILITIES': 'compute,utility,graphics',
                'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
                'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
                'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
        'cmd': ['set -e', 'cd "${WORKING_PATH}"', 'mkdir deployment', 'mv model_server deployment/',
                'export PYTHONPATH="${WORKING_PATH}:${PYTHONPATH:-}"'],
        'python_launcher': 'python3', 'python_executable': 'robotwin2_cluster_test/probe.py',
        'to_upload': [str(source / item) for item in
                      ('juice', 'evaluation', 'model_server', 'hwm_common', 'robotwin2_cluster_test')],
    }
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / 'submit.local.json'))
    protect_launcher(directory / 'upload/ssh_launcher.py')
    (directory / 'submit_started.json').write_text(json.dumps({'name': name, 'queue': QUEUE}) + '\n')
    job = plan.sdk_submit_config.command_impl()
    receipt = {'job_id': job.job_id, 'job_name': job.job_name, 'queue': QUEUE, 'cluster': CLUSTER,
               'nodes': 1, 'gpus': 2, 'image': IMAGE, 'image_digest_at_submit': IMAGE_DIGEST, 'wall_time_minutes': 30,
               'output': f'/job_data/uflow/{name}', 'source': str(source),
               'kind': 'preflight_not_benchmark'}
    (directory / 'accepted_job.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    main()
