"""Submit one five-way, one-GPU smoke only after the single-episode smoke passed."""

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

from submit_probe import ROOT, QUEUE, CLUSTER, IMAGE, IMAGE_DIGEST, IGNORE
from run_parallel5 import smoke_ok

PREFIX = 'uflow_robotwin2_h20_parallel5_'
FILES = ('smoke_summary.json', 'evaluation/status.json', 'evaluation/metrics.json',
         'evaluation/manifest.json', 'evaluation/policy_metadata.json')


def fetch_smoke(api, receipt):
    import requests
    job = api.get_job(receipt['job_id'])
    base = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
    run_name = Path(receipt['output']).name
    results = []
    for relative in FILES:
        response = requests.get(f'{base}/uflow/{run_name}/{relative}', timeout=30)
        if response.status_code != 200 or 'json' not in response.headers.get('content-type', ''):
            return job.status, None
        results.append(response.json())
    return job.status, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--smoke-receipt', required=True, type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.is_relative_to(ROOT) or directory.is_relative_to('/horizon-bucket'):
        parser.error('submission directory must be outside the repository and bucket')
    receipt = json.loads(args.smoke_receipt.read_text())
    sys.path.insert(0, str(ROOT / 'deployment/5090/submit'))
    from sdk import manager, protect_launcher
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    api = manager()
    _, outputs = fetch_smoke(api, receipt)
    if outputs is None or not smoke_ok(*outputs, receipt):
        raise RuntimeError('single-episode execution or checkpoint/policy receipt not verified')
    active = api.list_jobs(cluster=CLUSTER, queue=QUEUE, history=False, limit=200)
    if any((job.job_name or '').startswith(PREFIX) for job in active):
        raise RuntimeError('an active five-way smoke exists; inspect before retrying')
    image = json.loads(subprocess.check_output(['docker', 'manifest', 'inspect', '--verbose', IMAGE], text=True))
    if image['Descriptor']['digest'] != IMAGE_DIGEST:
        raise RuntimeError('RoboTwin image tag no longer matches verified digest')
    name = PREFIX + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + secrets.token_hex(3)
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    source = directory / 'source'
    # Copy the completed smoke's private snapshot, preserving exactly its model and simulation code.
    shutil.copytree(Path(receipt['source']), source, ignore=IGNORE)
    shutil.copy2(Path(__file__).with_name('run_parallel5.py'), source / 'robotwin2_cluster_test/run_parallel5.py')
    spec = {
        'job_name': name, 'workspace_folder': str(directory / 'upload'), 'clear_workspace': False,
        'docker_image': IMAGE, 'input_bucket': 'robot_lab,robot_lab2', 'output_bucket': None,
        'num_workers': 1, 'gpu_per_worker': 1, 'cpu_per_worker': 24, 'cpu_mem_ratio': 8,
        'wall_time': 120, 'max_retries': 0, 'execute': False, 'project_id': 'horizon-labs',
        'queue_name': QUEUE, 'job_password': secrets.token_urlsafe(24),
        'env': {'UFLOW_ROBOTWIN_RUN_NAME': name, 'UFLOW_ROBOTWIN_CHECKPOINT': receipt['checkpoint'],
                'UFLOW_ROBOTWIN_CHECKPOINT_SHA256': receipt['checkpoint_sha256'],
                'NVIDIA_DRIVER_CAPABILITIES': 'compute,utility,graphics',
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
        'python_launcher': 'python3', 'python_executable': 'robotwin2_cluster_test/run_parallel5.py',
        'to_upload': [str(source / item) for item in
                      ('juice', 'evaluation', 'model_server', 'hwm_common', 'robotwin2_cluster_test')],
    }
    submission = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / 'submit.local.json'))
    protect_launcher(directory / 'upload/ssh_launcher.py')
    (directory / 'submit_started.json').write_text(json.dumps({'name': name, 'queue': QUEUE}) + '\n')
    job = submission.sdk_submit_config.command_impl()
    accepted = {'job_id': job.job_id, 'job_name': job.job_name, 'queue': QUEUE, 'cluster': CLUSTER,
                'nodes': 1, 'gpus': 1, 'parallel_per_gpu': 5, 'image': IMAGE,
                'image_digest_at_submit': IMAGE_DIGEST, 'wall_time_minutes': 120,
                'checkpoint': receipt['checkpoint'], 'checkpoint_sha256': receipt['checkpoint_sha256'],
                'output': f'/job_data/uflow/{name}', 'source': str(source),
                'parent_smoke_job_id': receipt['job_id'], 'kind': 'five_parallel_smoke_not_benchmark'}
    (directory / 'accepted_job.json').write_text(json.dumps(accepted, indent=2) + '\n')
    print(json.dumps(accepted), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    main()
