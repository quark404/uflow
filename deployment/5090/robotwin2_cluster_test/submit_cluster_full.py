"""Submit eight AIDC 5090 RoboTwin jobs, four simulations per GPU."""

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

from settings import ROOT, QUEUE, CLUSTER, IMAGE, IMAGE_DIGEST, IGNORE, GPU_COUNT, WORKERS_PER_GPU

PREFIX = 'uflow_robotwin2_5090_aidc_1000_'
OLD_PREFIX = 'uflow_robotwin2_5090_aidc_full10_'
CHECKPOINT = '/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/robotwin2-cosine15k-20261116-1938/checkpoint_015000.pt'
MARKER = '/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/robotwin2-cosine15k-20261116-1938/verified-publication.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--resume-submission', required=True, type=Path)
    parser.add_argument('--switch-capture', required=True, type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.is_relative_to(ROOT) or directory.is_relative_to('/horizon-bucket'):
        parser.error('submission directory must be outside repository and bucket')
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'deployment/5090'))
    from submit_job import manager, protect_launcher
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
    import requests
    from resume_cluster_full import audit_error_attempts, reconcile, load_snapshots
    from run_cluster_full import validate_plan, partition
    from evaluation.simulation.scripts.robotwin2_suite import build_plan, validate_task_selection

    api = manager()
    active = api.list_jobs(cluster=CLUSTER, queue=QUEUE, history=False, limit=200)
    if any((job.job_name or '').startswith((PREFIX, OLD_PREFIX)) for job in active):
        raise RuntimeError('an active full-suite job exists; inspect before retrying')
    image = json.loads(subprocess.check_output(['docker', 'manifest', 'inspect', '--verbose', IMAGE], text=True))
    if image['Descriptor']['digest'] != IMAGE_DIGEST:
        raise RuntimeError('RoboTwin image tag no longer matches verified digest')
    old = args.resume_submission.resolve()
    old_source = old / 'source'
    plan = json.loads((old / 'planned_episodes.json').read_text())
    validate_plan(plan)
    identities = json.loads((old / 'snapshot_identity.json').read_text())
    for relative, expected_hash in identities.items():
        if hashlib.sha256((old_source / relative).read_bytes()).hexdigest() != expected_hash:
            raise RuntimeError(f'previous frozen source differs from its receipt: {relative}')
    cache = json.loads((old_source / 'hwm_common/valid_seed_cache.json').read_text())
    modes = ['demo_clean', 'demo_randomized']
    if build_plan(cache, ['all'], modes, 10, 0) != plan:
        raise RuntimeError('previous fixed seed plan differs from frozen cache')
    validate_task_selection(plan, ['all'], modes)
    checkpoint_hashes = set()
    output_bases = []
    for gpu in range(GPU_COUNT):
        receipt = json.loads((old / f'gpu{gpu}/accepted_job.json').read_text())
        if (receipt['gpu_shard'] != gpu or receipt['parallel_per_gpu'] != 5
                or receipt['checkpoint'] != CHECKPOINT or receipt['queue'] != QUEUE
                or receipt['image_digest_at_submit'] != IMAGE_DIGEST):
            raise RuntimeError('previous job receipt does not match the requested continuation')
        job = api.get_job(receipt['job_id'])
        if str(job.status).lower() not in ('stopped', 'failed', 'succeeded', 'success', 'cancelled', 'canceled'):
            raise RuntimeError('previous jobs must all be terminal before resuming')
        base = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
        name = Path(receipt['output']).name
        output_bases.append(f'{base}/uflow/{name}')
        response = requests.get(f'{base}/uflow/{name}/plan.json', timeout=30)
        response.raise_for_status()
        old_plan = response.json()
        if old_plan['task_plan'] != plan or old_plan['checkpoint'] != CHECKPOINT:
            raise RuntimeError('previous runtime plan or checkpoint does not match')
        checkpoint_hashes.add(old_plan['checkpoint_sha256'])
    if len(checkpoint_hashes) != 1:
        raise RuntimeError('previous jobs did not use the same verified checkpoint')
    checkpoint_sha = checkpoint_hashes.pop()
    snapshots = load_snapshots(args.switch_capture.resolve())
    completed = reconcile(plan, snapshots)

    def fetch_error_log(gpu, worker, row, kind):
        label = f"{row['mode']}__{row['task']}__{row['offset']:03d}"
        prefix = f'{output_bases[gpu]}/worker_{worker}'
        relative = (f"episodes/{label}/{row['mode']}/{row['task']}/client.log"
                    if kind == 'native' else f'{label}.log')
        response = requests.get(f'{prefix}/{relative}', timeout=30)
        return response.status_code, response.text

    errors_audited = audit_error_attempts(snapshots, fetch_error_log)
    selected = [job for gpu in range(GPU_COUNT) for worker in range(WORKERS_PER_GPU)
                for job in partition(plan, gpu, worker, completed)]
    previous_ids = {(row['mode'], row['task'], row['seed']) for row in completed}
    pending_ids = {(row['mode'], row['task'], row['seed']) for row in selected}
    if (len(previous_ids) != len(completed) or len(pending_ids) != len(selected)
            or previous_ids & pending_ids or len(previous_ids) + len(pending_ids) != 1000):
        raise RuntimeError('continuation must cover the original 1000 distinct episodes exactly once')
    print(json.dumps({'preflight': 'ok', 'previous_completed': len(completed), 'pending': len(selected),
                      'previous_errors_audited': errors_audited,
                      'per_gpu': [sum(len(partition(plan, gpu, worker, completed))
                                      for worker in range(WORKERS_PER_GPU)) for gpu in range(GPU_COUNT)],
                      'workers_per_gpu': WORKERS_PER_GPU, 'checkpoint_sha256': checkpoint_sha}), flush=True)
    if args.preflight_only:
        return
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    source = directory / 'source'
    source.mkdir(mode=0o700)
    for name in ('juice', 'evaluation', 'model_server', 'hwm_common'):
        shutil.copytree(old_source / name, source / name, ignore=IGNORE)
    shutil.copytree(ROOT / 'deployment/5090/robotwin2_cluster_test',
                    source / 'robotwin2_cluster_test', ignore=IGNORE)
    resume = {'checkpoint': CHECKPOINT, 'checkpoint_sha256': checkpoint_sha, 'completed': completed,
              'previous_submission': str(old), 'switch_capture': str(args.switch_capture.resolve())}
    (source / 'robotwin2_cluster_test/resume.json').write_text(json.dumps(resume, indent=2) + '\n')
    (directory / 'planned_episodes.json').write_text(json.dumps(plan, indent=2) + '\n')
    (directory / 'resume_manifest.json').write_text(json.dumps({
        'previous_completed': len(completed), 'pending': len(selected),
        'checkpoint_sha256': checkpoint_sha, 'previous_submission': str(old)}, indent=2) + '\n')
    identities = {}
    for path in (source / 'evaluation/simulation/scripts/robotwin2_suite.py',
                 source / 'robotwin2_cluster_test/run_cluster_full.py',
                 source / 'robotwin2_cluster_test/shared_policy.py',
                 source / 'robotwin2_cluster_test/settings.py',
                 source / 'robotwin2_cluster_test/resume.json',
                 source / 'robotwin2_cluster_test/run_parallel5.py',
                 source / 'hwm_common/valid_seed_cache.json'):
        identities[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / 'snapshot_identity.json').write_text(json.dumps(identities, indent=2) + '\n')
    run_tag = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + secrets.token_hex(3)
    for gpu in range(GPU_COUNT):
        name = f'{PREFIX}{run_tag}_gpu{gpu}'
        slot = directory / f'gpu{gpu}'
        slot.mkdir(mode=0o700)
        spec = {
            'job_name': name, 'workspace_folder': str(slot / 'upload'), 'clear_workspace': False,
            'docker_image': IMAGE, 'input_bucket': 'robot_lab,robot_lab2', 'output_bucket': None,
            'num_workers': 1, 'gpu_per_worker': 1, 'cpu_per_worker': 12, 'cpu_mem_ratio': 8,
            'wall_time': 10080, 'max_retries': 0, 'execute': False, 'project_id': 'horizon-labs',
            'queue_name': QUEUE, 'job_password': secrets.token_urlsafe(24),
            'env': {'UFLOW_ROBOTWIN_RUN_NAME': name, 'UFLOW_ROBOTWIN_CHECKPOINT': CHECKPOINT,
                    'UFLOW_ROBOTWIN_VERIFIED_MARKER': MARKER, 'UFLOW_ROBOTWIN_GPU_SHARD': str(gpu),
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
            'python_launcher': 'python3', 'python_executable': 'robotwin2_cluster_test/run_cluster_full.py',
            'to_upload': [str(source / item) for item in
                          ('juice', 'evaluation', 'model_server', 'hwm_common', 'robotwin2_cluster_test')],
        }
        submission = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(slot / 'submit.local.json'))
        protect_launcher(slot / 'upload/ssh_launcher.py')
        (slot / 'submit_started.json').write_text(json.dumps({'name': name, 'queue': QUEUE}) + '\n')
        job = submission.sdk_submit_config.command_impl()
        accepted = {'job_id': job.job_id, 'job_name': job.job_name, 'queue': QUEUE, 'cluster': CLUSTER,
                    'gpu_shard': gpu, 'nodes': 1, 'gpus': 1, 'parallel_per_gpu': WORKERS_PER_GPU,
                    'planned_episodes': sum(len(partition(plan, gpu, worker, completed))
                                            for worker in range(WORKERS_PER_GPU)),
                    'image': IMAGE, 'image_digest_at_submit': IMAGE_DIGEST,
                    'wall_time_minutes': 10080, 'checkpoint': CHECKPOINT, 'verified_marker': MARKER,
                    'output': f'/job_data/uflow/{name}', 'source': str(source),
                    'kind': 'full_suite_experimental_fallback'}
        (slot / 'accepted_job.json').write_text(json.dumps(accepted, indent=2) + '\n')
        print(json.dumps(accepted), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    main()
