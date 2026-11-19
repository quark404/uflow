"""AIDI submission and receipt reconciliation; no simulation scoring logic."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys

from . import config, history
from .campaign import digest, distribute, inventory
from .runtime import write_json


def manager():
    sys.path.insert(0, str(config.ROOT / 'deployment/5090'))
    from submit_job import manager as make_manager
    return make_manager()


def check_jobs(api, directory):
    """Audit complete platform pages, not only the first page of recent jobs."""
    from robo_orchard_jobs.job_manager.aidi.models import normalize_job_summary
    known = {json.loads(p.read_text())['job_id']
             for p in directory.glob('round-*/gpu*/accepted_job.json')}
    archived = set()
    foreign = {}
    directories = {model['directory'] for model in config.MODELS.values()}
    directories.update((config.DATA / 'robotwin2-campaigns').glob('*'))
    for campaign_dir in directories:
        for path in campaign_dir.glob('round-*/gpu*/accepted_job.json'):
            receipt = json.loads(path.read_text())
            if campaign_dir != directory:
                foreign[receipt['job_id']] = (path, receipt)
            audit = path.parent / 'audited.json'
            if audit.exists():
                record = json.loads(audit.read_text())
                if record == dict(job_id=receipt['job_id'], terminal=True):
                    archived.add(receipt['job_id'])
    user = api.rest_fallback.get_current_user()
    if not user:
        raise RuntimeError('cannot identify platform user')
    for queue, (cluster, _) in config.QUEUES.items():
        rows, total, page = [], None, 1
        while total is None or len(rows) < total:
            response = api.rest_fallback.list_jobs(
                limit=200, user_name=user, cluster=cluster, current=page,
                page_size=200, sort_by='create_time', order='desc')
            if (not isinstance(response, dict) or type(response.get('total')) is not int
                    or (total is not None and total != response['total'])):
                raise RuntimeError('unstable or incomplete platform listing; retry the audit')
            total = response['total']
            if not response['list'] and len(rows) < total:
                raise RuntimeError('truncated platform listing')
            rows.extend(response['list'])
            page += 1
        if len(rows) != total:
            raise RuntimeError('platform listing size mismatch')
        for raw in rows:
            job = normalize_job_summary(raw, cluster=cluster, source='rest')
            if job.queue_name != queue:
                continue
            name, active = job.job_name or '', str(job.status).lower() not in config.TERMINAL
            if (name.startswith(config.JOB_PREFIX) and job.job_id not in known
                    and (active or job.job_id not in archived)):
                if job.job_id in foreign:
                    path, receipt = foreign[job.job_id]
                    plan_file = path.parents[1] / 'source/robotwin2_cluster_test/plan.json'
                    if plan_file.exists() and receipt.get('job_name') == name:
                        plan = json.loads(plan_file.read_text())
                        if (receipt.get('plan_sha256') == digest(plan_file)
                                and receipt.get('gpu_shard') == int(path.parent.name.removeprefix('gpu'))
                                and plan['checkpoint'] != config.CHECKPOINT):
                            continue
                raise RuntimeError(f'unowned campaign job requires reconciliation: {job.job_id}')
            if active and name.startswith(('uflow_robotwin2_auto_', 'uflow_robotwin2_retry50_',
                                          'uflow_robotwin2_prepared_', 'uflow_robotwin2_5090_aidc_')):
                raise RuntimeError(f'previous benchmark still active: {job.job_id}')


def append_receipts(path, remote):
    complete = remote[:remote.rfind(b'\n')+1]
    for line in complete.splitlines():
        if not isinstance(json.loads(line), dict):
            raise ValueError('invalid episode receipt')
    previous = path.read_bytes() if path.exists() else b''
    if len(complete) < len(previous):
        if not previous.startswith(complete):
            raise ValueError('remote receipts changed')
        return
    if not complete.startswith(previous):
        raise ValueError('remote receipts changed')
    with path.open('ab') as out:
        out.write(complete[len(previous):])
        out.flush()
        os.fsync(out.fileno())


def remote_root(api, receipt):
    base = api.rest_fallback.get_job_log_payload(receipt['job_id'])['output'].rstrip('/')
    # SDK appends an ID suffix to the platform job name, not to the app's
    # UFLOW_ROBOTWIN_RUN_NAME. Output must follow the submitted app path.
    return f"{base}/uflow/{Path(receipt['output']).name}"


def audit_suffix(remote, worker, jobs):
    for job in jobs:
        label = f"{job['mode']}__{job['task']}__{job['seed']}"
        prefix = f'worker_{worker}'
        paths = (f'{prefix}/{label}.log', f'{prefix}/episodes/{label}/status.json',
                 f"{prefix}/episodes/{label}/{job['mode']}/{job['task']}/client.log")
        if any(history.get(remote, path, True) is not None for path in paths):
            raise RuntimeError(f'interrupted simulation needs reconciliation: {label}')


def audit_worker_suffix(remote, worker, jobs, rows, plan):
    """A finished blocked worker stops after its recorded error."""
    status = history.get(remote, f'worker_{worker}/worker_status.json', True)
    if status is not None and rows:
        state = status.json()
        same_worker = plan.get('source_hashes', {}).get('robotwin2_cluster_test/worker.py') == digest(
            Path(__file__).parent / 'worker.py')
        if (same_worker and state.get('status') == 'blocked' and state.get('planned') == len(jobs)
                and state.get('attempted') == len(rows) and rows[-1]['status'] == 'execution_error'):
            return
    audit_suffix(remote, worker, jobs[len(rows):])


def known_pre_rollout_key_error(row, text):
    return (row['status'] == 'execution_error'
            and 'evaluation/simulation/benchmark/robotwin2.py' in text
            and 'ValueError: select an explicit RoboTwin unnorm_key from server metadata' in text
            and '[EPISODE_START]' not in text and '[EPISODE_DONE]' not in text
            and not any(line.startswith('step:') for line in text.splitlines()))


def known_success_state_error(row, text):
    """Only the three audited pre-motion fields are a resolved evaluator bug."""
    fields = {'put_object_cabinet': {'origin_z', 'arm_tag'},
              'place_object_scale': {'arm_tag'}, 'open_laptop': {'arm_tag'}}
    task = row['task']
    if (row['status'] != 'execution_error' or task not in fields
            or '[EPISODE_DONE]' in text
            or not re.search(rf'^\[EPISODE_START\] episode=1/1 seed={row["seed"]} source=cached ',
                             text, re.MULTILINE)
            or not re.search(rf'File "/opt/RoboTwin/envs/{task}\.py", line \d+, in check_success', text)):
        return None
    match = re.search(rf"^AttributeError: '{task}' object has no attribute '(\w+)'$", text, re.MULTILINE)
    return match[1] if match and match[1] in fields[task] else None


def known_compiler_cache_error(row, text):
    """Shared Warp PCH deletion during setup, not any CUDA compilation failure."""
    return (row['status'] == 'execution_error'
            and not any(line.startswith(('step:', '[EPISODE_DONE]')) for line in text.splitlines())
            and bool(re.search(rf'^\[EPISODE_START\] episode=1/1 seed={row["seed"]} source=cached ',
                               text, re.MULTILINE))
            and 'Warp NVRTC compilation error 6: NVRTC_ERROR_COMPILATION' in text
            and bool(re.search(r'error while deleting file "[^"\n]+\.pch": No such file or directory', text))
            and all(f'in {name}' in text for name in ('setup_demo', 'load_robot', 'set_planner'))
            and 'Exception: CUDA kernel build failed with error code 6' in text)


def retire_known_error(ledger, batch, worker, position, row, native, plan, slot):
    field = known_success_state_error(row, native.text)
    evaluator = 'evaluation/simulation/robotwin2/policy.py'
    manifest = plan.get('source_hashes', {})
    if field is not None:
        current = digest(config.ROOT / evaluator)
        # Both are real frozen layouts; the old worker ran its screening
        # bundle's policy driver, while the new one runs the current evaluator.
        originals = [manifest[key] for path in
                     ('evaluation/simulation/scripts/robotwin2_prepared_driver.py', evaluator)
                     if (key := f"screen_inputs/{row['cache']}/{path}") in manifest]
        if (len(originals) != 1 or originals[0] == current
                or plan.get('evaluation_protocol') == 'prepared-success-state-v1'):
            return
        evidence = dict(fix='prepared-success-state-v1', field=field,
                        evaluator_sha256=current, original_evaluator_sha256=originals[0])
    elif known_compiler_cache_error(row, native.text):
        current = digest(Path(__file__).parent / 'worker.py')
        original = manifest.get('robotwin2_cluster_test/worker.py')
        if (not original or original == current
                or plan.get('compiler_cache_protocol') == 'isolated-compiler-cache-v1'):
            return
        evidence = dict(fix='isolated-compiler-cache-v1', worker_sha256=current,
                        original_worker_sha256=original)
    elif known_pre_rollout_key_error(row, native.text):
        import yaml
        path = config.ROOT / 'evaluation/simulation/configs/robotwin2.yaml'
        current = digest(path)
        original = manifest.get('evaluation/simulation/configs/robotwin2.yaml')
        if (plan.get('unnorm_key', 'robotwin2_0') is not None or not original or original == current
                or yaml.safe_load(path.read_text()).get('unnorm_key') is not None):
            return
        evidence = dict(fix='native-unnorm-key-v1', config_sha256=current,
                        original_config_sha256=original)
    else:
        return
    evidence['native_sha256'] = hashlib.sha256(native.text.encode()).hexdigest()
    path = slot / f'worker_{worker}_error_{position}.log'
    if path.exists():
        if path.read_text() != native.text:
            raise ValueError('recorded failure evidence changed')
    else:
        with path.open('x') as out:
            out.write(native.text)
    ledger.resolve_error(batch, worker, position, evidence)


def resolve_audited_errors(api, receipt, ledger, batch, shards, plan, slot):
    """An older controller may have archived the job before a fix was verified."""
    remote = None
    for worker in range(len(shards)):
        for assignment in ledger.assigned(batch, worker):
            if assignment['state'] != 'execution_error' or assignment['receipt'] is None:
                continue
            row = json.loads(assignment['receipt'])
            if row['status'] != 'execution_error':
                continue
            if remote is None:
                remote = remote_root(api, receipt)
            label = f"{row['mode']}__{row['task']}__{row['seed']}"
            native = history.get(remote,
                f"worker_{worker}/episodes/{label}/{row['mode']}/{row['task']}/client.log", True)
            if native is not None:
                if '[EPISODE_DONE]' in native.text:
                    raise RuntimeError('completion marker conflicts with error receipt')
                retire_known_error(ledger, batch, worker, assignment['position'], row, native, plan, slot)


def sync(api, directory, ledger):
    active = 0
    for round_dir in sorted(directory.glob('round-*')):
        plan_file = round_dir / 'source/robotwin2_cluster_test/plan.json'
        plan = json.loads(plan_file.read_text())
        plan_sha = digest(plan_file)
        for gpu in range(plan['gpus']):
            slot = round_dir / f'gpu{gpu}'
            accepted = slot / 'accepted_job.json'
            if not accepted.exists():
                raise RuntimeError(f'incomplete submission requires reconciliation: {slot.name}')
            receipt = json.loads(accepted.read_text())
            if (receipt['plan_sha256'] != plan_sha or receipt['gpu_shard'] != gpu
                    or receipt['checkpoint_sha256'] != config.CHECKPOINT_SHA256
                    or receipt['queue'] not in config.QUEUES
                    or receipt['image_digest'] != config.IMAGE_DIGEST):
                raise ValueError('submission receipt identity mismatch')
            batch = f'{round_dir.name}/gpu{gpu}'
            workers = plan.get('workers_per_gpu', 4)
            shards = plan['shards'][gpu*workers:(gpu+1)*workers]
            if (slot / 'audited.json').exists():
                resolve_audited_errors(api, receipt, ledger, batch, shards, plan, slot)
                continue
            job = api.get_job(receipt['job_id'])
            if job.job_name != receipt['job_name']:
                raise ValueError('platform job name mismatch')
            terminal = str(job.status).lower() in config.TERMINAL
            if not terminal:
                active += 1
            remote = remote_root(api, receipt)
            runtime = history.get(remote, 'plan.json', True)
            state = history.get(remote, 'gpu_status.json', True)
            if state is not None:
                write_json(slot / 'runtime_status.json', state.json())
            if runtime is None:
                if not terminal:
                    continue
                if (str(job.status).lower() in ('stopped', 'cancelled', 'canceled')
                        and getattr(job, 'start_time', 'unknown') is None and state is None):
                    for worker, jobs in enumerate(shards):
                        audit_suffix(remote, worker, jobs)
                        ledger.release(batch, worker, [])
                else:
                    raise RuntimeError(f'job failed before simulation startup; inspect job {job.job_id}')
            else:
                runtime = runtime.json()
                if (runtime['plan_sha256'] != plan_sha or runtime['gpu_shard'] != gpu
                        or runtime['shards'] != shards
                        or runtime['checkpoint_sha256'] != config.CHECKPOINT_SHA256
                        or runtime['expert_repeated'] is not False):
                    raise ValueError('runtime plan identity mismatch')
                if terminal and state is not None and state.json().get('error'):
                    raise RuntimeError(f'GPU runtime failed; inspect job {job.job_id}')
                for worker, jobs in enumerate(shards):
                    response = history.get(remote, f'worker_{worker}/attempts.jsonl', True)
                    local = slot / f'worker_{worker}.jsonl'
                    if response is not None:
                        append_receipts(local, response.content)
                    rows = [json.loads(line) for line in local.read_text().splitlines()] if local.exists() else []
                    ledger.record(batch, worker, rows)
                    if terminal:
                        errors = []
                        for position, row in enumerate(rows):
                            if row['status'] != 'complete':
                                label = f"{row['mode']}__{row['task']}__{row['seed']}"
                                native = history.get(
                                    remote, f"worker_{worker}/episodes/{label}/{row['mode']}/{row['task']}/client.log",
                                    True)
                                if native is not None and '[EPISODE_DONE]' in native.text:
                                    raise RuntimeError('completion marker conflicts with error receipt')
                                if row['status'] == 'invalid_seed':
                                    if (native is None
                                            or 'UnStableError: Objects is unstable in seed(' not in native.text
                                            or 'setup_demo' not in native.text
                                            or any(line.startswith('step:') for line in native.text.splitlines())):
                                        raise RuntimeError('invalid-seed receipt lacks initialization evidence')
                                elif native is not None:
                                    errors.append((position, row, native))
                        audit_worker_suffix(remote, worker, jobs, rows, plan)
                        ledger.release(batch, worker, rows)
                        for position, row, native in errors:
                            retire_known_error(ledger, batch, worker, position, row, native, plan, slot)
            if terminal:
                write_json(slot / 'audited.json', {'job_id': job.job_id, 'terminal': True})
    return active


def freeze(directory, jobs, gpus, workers_per_gpu=4, gpu_family='5090'):
    tag = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(4)
    round_dir = directory / ('round-' + tag)
    source = round_dir / 'source'
    source.mkdir(parents=True, mode=0o700)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.result', '.git', '*.local.json', 'tests')
    for name in ('juice', 'evaluation'):
        shutil.copytree(config.ROOT / name, source / name, ignore=ignore)
    shutil.copytree(config.ROOT / 'deployment/model_server', source / 'deployment/model_server', ignore=ignore)
    shutil.copy2(config.ROOT / 'deployment/__init__.py', source / 'deployment/__init__.py')
    # Upload only the maintained package, never retired debug/submit scripts.
    target = source / 'robotwin2_cluster_test'
    target.mkdir()
    for name in ('__init__.py', 'config.py', 'campaign.py', 'runtime.py', 'worker.py', 'policy.py'):
        shutil.copy2(Path(__file__).parent / name, target / name)
    for key in {row['cache'] for row in jobs}:
        shutil.copytree(directory / 'inputs' / key, source / 'screen_inputs' / key, ignore=ignore)
    plan = dict(shards=distribute(jobs, gpus, workers_per_gpu), gpus=gpus,
                workers_per_gpu=workers_per_gpu, gpu_family=gpu_family, checkpoint=config.CHECKPOINT,
                checkpoint_sha256=config.CHECKPOINT_SHA256, image_digest=config.IMAGE_DIGEST,
                weights='model', steps=20, unnorm_key=config.UNNORM_KEY, horizon=16,
                short_path_fallback=True, evaluation_protocol='prepared-success-state-v1',
                compiler_cache_protocol='isolated-compiler-cache-v1',
                source_hashes=inventory(source))
    write_json(target / 'plan.json', plan)
    return round_dir, plan


def submit(api, directory, ledger, queue, gpus, jobs):
    sys.path.insert(0, str(config.ROOT / 'deployment/5090'))
    from submit_job import protect_launcher
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    image = json.loads(subprocess.check_output(
        ['docker', 'manifest', 'inspect', '--verbose', config.IMAGE], text=True))
    if image['Descriptor']['digest'] != config.IMAGE_DIGEST:
        raise ValueError('registry image digest differs from the screened image')
    workers = config.WORKERS_BY_QUEUE[queue]
    count = min(gpus, (len(jobs)+workers-1)//workers)
    gpu_family = 'H20' if queue == 'project-h20-robot-lab-acloud-langfang' else '5090'
    round_dir, plan = freeze(directory, jobs, count, workers, gpu_family)
    source = round_dir / 'source'
    sha = digest(source / 'robotwin2_cluster_test/plan.json')
    cluster, wall_time = config.QUEUES[queue]
    for gpu in range(count):
        slot = round_dir / f'gpu{gpu}'
        slot.mkdir()
        name = config.JOB_PREFIX + round_dir.name.removeprefix('round-').replace('-', '_') + f'_gpu{gpu}'
        ledger.reserve(f'{round_dir.name}/gpu{gpu}', plan['shards'][gpu*workers:(gpu+1)*workers])
        spec = dict(job_name=name, workspace_folder=str(slot / 'upload'), clear_workspace=False,
                    docker_image=config.IMAGE, input_bucket='robot_lab,robot_lab2', output_bucket=None,
                    num_workers=1, gpu_per_worker=1, cpu_per_worker=12, cpu_mem_ratio=8,
                    wall_time=wall_time, max_retries=0, execute=False, project_id='horizon-labs',
                    queue_name=queue, job_password=secrets.token_urlsafe(24),
                    env={'UFLOW_ROBOTWIN_RUN_NAME': name, 'UFLOW_ROBOTWIN_PLAN_SHA256': sha,
                         'UFLOW_ROBOTWIN_GPU_SHARD': str(gpu),
                         'ROBOTWIN_CLIENT_IMAGE_ID': config.IMAGE_ID,
                         'NVIDIA_DRIVER_CAPABILITIES': 'compute,utility,graphics',
                         'JUICE_T5_DIR': '/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small',
                         'JUICE_SIGLIP2_DIR': '/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224',
                         'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
                         'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
                         'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
                    cmd=['set -e', 'unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY',
                         'cd "${WORKING_PATH}"', 'export PYTHONPATH="${WORKING_PATH}:${PYTHONPATH:-}"'],
                    python_launcher='python3', python_executable='robotwin2_cluster_test/worker.py',
                    to_upload=[str(source / p) for p in
                               ('juice', 'evaluation', 'deployment', 'robotwin2_cluster_test', 'screen_inputs')])
        submission = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(slot / 'submit.local.json'))
        protect_launcher(slot / 'upload/ssh_launcher.py')
        write_json(slot / 'submit_started.json', {'name': name, 'queue': queue, 'plan_sha256': sha})
        job = submission.sdk_submit_config.command_impl()
        receipt = dict(job_id=job.job_id, job_name=job.job_name, queue=queue, cluster=cluster,
                       gpu_shard=gpu, plan_sha256=sha, checkpoint_sha256=config.CHECKPOINT_SHA256,
                       image_digest=config.IMAGE_DIGEST, workers_per_gpu=workers,
                       output=f'/job_data/uflow/{name}')
        write_json(slot / 'accepted_job.json', receipt)
        print(json.dumps({'submitted_job': job.job_id, 'queue': queue, 'gpu_shard': gpu,
                          'episodes': sum(map(len, plan['shards'][gpu*workers:(gpu+1)*workers]))}), flush=True)
