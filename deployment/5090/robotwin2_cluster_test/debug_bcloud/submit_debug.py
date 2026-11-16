"""Submit isolated RoboTwin reproduction to the explicitly requested bcloud debug queue."""

import argparse
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
QUEUE = 'project-5090-robot-lab-debug-bcloud-bj'
CLUSTER = 'bcloud-bj-zone1'
IMAGE = 'docker.hobot.cc/imagesys/starvla-robotwin:20260806'
IMAGE_DIGEST = 'sha256:f58de300dab4a844e9001beaa19ed39d852012188f4b90ca4b312c8606c95207'
CHECKPOINT = '/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/robotwin2-cosine15k-20261116-1938/checkpoint_015000.pt'
SHA = '4601f22da5bc074809cda7624584c199f18ea933dbbf5245c7b805d807b24c90'
PREFIX = 'uflow_robotwin2_debug_bcloud_'
EXPERT_PREFIX = 'uflow_robotwin2_expert_bcloud_'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--expert-only', action='store_true',
                        help='compare expert validity only, without reading checkpoint or policy')
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.exists() or directory.is_relative_to(ROOT) or directory.is_relative_to('/horizon-bucket'):
        parser.error('directory must be a new private path outside repo and bucket')
    baseline = args.baseline.resolve()
    sys.path.insert(0, str(ROOT / 'deployment/5090'))
    from submit_job import manager, protect_launcher
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
    api = manager()
    prefix = EXPERT_PREFIX if args.expert_only else PREFIX
    if any((j.job_name or '').startswith(prefix)
           for j in api.list_jobs(cluster=CLUSTER, queue=QUEUE, history=False, limit=200)):
        raise RuntimeError('a debug reproduction is active; inspect before retry')
    manifest = json.loads(subprocess.check_output(['docker', 'manifest', 'inspect', '--verbose', IMAGE], text=True))
    if manifest['Descriptor']['digest'] != IMAGE_DIGEST:
        raise RuntimeError('unexpected image digest')
    source = baseline / 'source'
    for relative, expected in json.loads((baseline / 'snapshot_identity.json').read_text()).items():
        if hashlib.sha256((source / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'baseline snapshot checksum mismatch: {relative}')
    if json.loads((baseline / 'resume_manifest.json').read_text())['checkpoint_sha256'] != SHA:
        raise RuntimeError('baseline checkpoint mismatch')
    directory.mkdir(parents=True, mode=0o700)
    copied = directory / 'source'
    shutil.copytree(source, copied, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.local.json'))
    shutil.copytree(HERE, copied / 'robotwin2_cluster_test/debug_bcloud',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'test_*.py'))
    name = prefix + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + secrets.token_hex(3)
    spec = {'job_name': name, 'workspace_folder': str(directory / 'upload'), 'clear_workspace': False,
            'docker_image': IMAGE, 'input_bucket': 'robot_lab,robot_lab2', 'output_bucket': None,
            'num_workers': 1, 'gpu_per_worker': 1, 'cpu_per_worker': 12, 'cpu_mem_ratio': 8,
            'wall_time': 240, 'max_retries': 0, 'execute': False, 'project_id': 'horizon-labs',
            'queue_name': QUEUE, 'job_password': secrets.token_urlsafe(24),
            'env': {'UFLOW_ROBOTWIN_RUN_NAME': name, 'UFLOW_ROBOTWIN_CHECKPOINT': CHECKPOINT,
                    'UFLOW_ROBOTWIN_CHECKPOINT_SHA256': SHA,
                    'NVIDIA_DRIVER_CAPABILITIES': 'compute,utility,graphics',
                    'ROBOTWIN_CLIENT_IMAGE_ID': 'sha256:b7fc247bce01098be4f0909fffdc6b106d0806e4fbb03b1720723933a60dad3e',
                    'JUICE_T5_DIR': '/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small',
                    'JUICE_SIGLIP2_DIR': '/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224',
                    'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false',
                    'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
                    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
            'cmd': ['set -e', 'unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY',
                    'cd "${WORKING_PATH}"', 'mkdir deployment', 'mv model_server deployment/',
                    'mkdir -p hwm/examples/simBenchmarks/Robotwin/eval_horizon',
                    'mv hwm_common hwm/examples/simBenchmarks/Robotwin/eval_horizon/common',
                    'export PYTHONPATH="${WORKING_PATH}:${PYTHONPATH:-}"'],
            'python_launcher': 'python3',
            'python_executable': ('robotwin2_cluster_test/debug_bcloud/run_expert.py' if args.expert_only
                                  else 'robotwin2_cluster_test/debug_bcloud/run_debug.py'),
            'to_upload': [str(copied / item) for item in
                          ('juice', 'evaluation', 'model_server', 'hwm_common', 'robotwin2_cluster_test')]}
    submission = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / 'submit.local.json'))
    protect_launcher(directory / 'upload/ssh_launcher.py')
    (directory / 'submit_started.json').write_text(json.dumps({'name': name, 'queue': QUEUE}) + '\n')
    job = submission.sdk_submit_config.command_impl()
    receipt = {'job_id': job.job_id, 'job_name': job.job_name, 'queue': QUEUE, 'cluster': CLUSTER,
               'gpu': 1, 'parallel': 4, 'checkpoint_sha256': SHA, 'baseline': str(baseline),
               'image_digest': IMAGE_DIGEST, 'output': f'/job_data/uflow/{name}',
               'kind': ('expert_only_diagnosis_not_benchmark' if args.expert_only
                        else 'isolated_failure_diagnosis_not_benchmark')}
    (directory / 'accepted_job.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    main()
