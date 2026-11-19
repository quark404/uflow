"""Submit one H20 RoboTwin episode after the checkpoint publication is verified."""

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

from submit_probe import ROOT, QUEUE, CLUSTER, IMAGE, IMAGE_DIGEST, HWM_COMMON, IGNORE
from probe import CHECKPOINT

PREFIX = 'uflow_robotwin2_h20_smoke_'
BUCKET = Path('/horizon-bucket/robot_lab/users/yaoting.huang-labs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--checkpoint-receipt', required=True, type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.is_relative_to(ROOT) or directory.is_relative_to('/horizon-bucket'):
        parser.error('submission directory must be outside the repository and bucket')
    record = json.loads(args.checkpoint_receipt.read_text())
    checkpoint = Path(record['target']).resolve()
    sha = record['target_sha256']
    if (record['source'] != str(CHECKPOINT) or record['source_sha256'] != sha
            or len(sha) != 64 or not checkpoint.is_relative_to(BUCKET.resolve())
            or checkpoint.name != CHECKPOINT.name or checkpoint.stat().st_size != record['bytes']):
        raise ValueError('require the verified historical checkpoint published under the user bucket')
    sys.path.insert(0, str(ROOT / 'deployment/5090/submit'))
    from sdk import manager, protect_launcher
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    active = manager().list_jobs(cluster=CLUSTER, queue=QUEUE, history=False, limit=200)
    if any((job.job_name or '').startswith(PREFIX) for job in active):
        raise RuntimeError('A matching active smoke exists; inspect it instead of resubmitting')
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
        'wall_time': 90, 'max_retries': 0, 'execute': False, 'project_id': 'horizon-labs',
        'queue_name': QUEUE, 'job_password': secrets.token_urlsafe(24),
        'env': {'UFLOW_ROBOTWIN_RUN_NAME': name, 'UFLOW_ROBOTWIN_CHECKPOINT': str(checkpoint),
                'UFLOW_ROBOTWIN_CHECKPOINT_SHA256': sha, 'NVIDIA_DRIVER_CAPABILITIES': 'compute,utility,graphics',
                'ROBOTWIN_CLIENT_IMAGE_ID': 'sha256:b7fc247bce01098be4f0909fffdc6b106d0806e4fbb03b1720723933a60dad3e',
                'JUICE_T5_DIR': '/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small',
                'JUICE_SIGLIP2_DIR': '/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224',
                'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false',
                'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
                'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
        'cmd': ['set -e', 'cd "${WORKING_PATH}"', 'mkdir deployment', 'mv model_server deployment/',
                'mkdir -p hwm/examples/simBenchmarks/Robotwin/eval_horizon',
                'mv hwm_common hwm/examples/simBenchmarks/Robotwin/eval_horizon/common',
                'export PYTHONPATH="${WORKING_PATH}:${PYTHONPATH:-}"'],
        'python_launcher': 'python3', 'python_executable': 'robotwin2_cluster_test/run_smoke.py',
        'to_upload': [str(source / item) for item in
                      ('juice', 'evaluation', 'model_server', 'hwm_common', 'robotwin2_cluster_test')],
    }
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / 'submit.local.json'))
    protect_launcher(directory / 'upload/ssh_launcher.py')
    (directory / 'submit_started.json').write_text(json.dumps({'name': name, 'queue': QUEUE}) + '\n')
    job = plan.sdk_submit_config.command_impl()
    receipt = {'job_id': job.job_id, 'job_name': job.job_name, 'queue': QUEUE, 'cluster': CLUSTER,
               'nodes': 1, 'gpus': 2, 'image': IMAGE, 'image_digest_at_submit': IMAGE_DIGEST,
               'wall_time_minutes': 90, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha,
               'output': f'/job_data/uflow/{name}', 'source': str(source),
               'kind': 'single_episode_not_benchmark'}
    (directory / 'accepted_job.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    main()
