"""Read-only import of the historical 1,000-episode campaign and its retries."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import requests

from .config import (SUBMISSIONS, BASELINE, FIRST_RETRY, IMAGE_DIGEST,
                     CHECKPOINT, CHECKPOINT_SHA256 as SHA, QUEUES, TERMINAL)
from .campaign import distribute

EPISODES_PER_TASK_MODE = 10
WORKERS = 4
GPU_COUNT = 8
WORKERS_PER_GPU = 4
AUTO_PREFIX = 'robotwin2-auto-resume-'
JOB_PREFIX = 'uflow_robotwin2_auto_'

def validate_initial_receipts(plan, rows):
    expected = {(job['mode'], job['task'], offset): seed
                for job in plan for offset, seed in enumerate(job['seeds'])}
    if len(expected) != sum(len(job['seeds']) for job in plan):
        raise ValueError('duplicate planned episode')
    seen = {}
    for row in rows:
        key = (row['mode'], row['task'], row['offset'])
        if key in seen or key not in expected or row['seed'] != expected[key]:
            raise ValueError('duplicate, unplanned or mismatched episode')
        if not (row['status'] == 'complete' and type(row['success']) is bool
                or row['status'] == 'execution_error' and row['success'] is None):
            raise ValueError('invalid result status')
        seen[key] = row
    if set(seen) != set(expected):
        raise ValueError('original results are incomplete')


def summarize(plan, rows, workers_per_gpu=WORKERS_PER_GPU, previous_completed=()):
    flattened = [(job['mode'], job['task'], offset, seed) for job in plan
                 for offset, seed in enumerate(job['seeds'])]
    expected = {(mode, task, offset): (seed, index)
                for index, (mode, task, offset, seed) in enumerate(flattened)}
    if len(expected) != len(flattened) or len({(m, t, s) for m, t, _, s in flattened}) != len(flattened):
        raise ValueError('duplicate task/mode/seed in plan')
    received = {}
    for row, topology in [(row, 5) for row in previous_completed] + [(row, workers_per_gpu) for row in rows]:
        key = (row['mode'], row['task'], row['offset'])
        if key in received or key not in expected or row['seed'] != expected[key][0]:
            raise ValueError('duplicate or unplanned episode receipt')
        if (not 0 <= row['gpu_shard'] < GPU_COUNT or not 0 <= row['worker'] < topology
                or expected[key][1] % (GPU_COUNT * topology) != row['gpu_shard'] * topology + row['worker']):
            raise ValueError('episode receipt came from the wrong worker shard')
        if (row['status'] == 'complete' and type(row['success']) is not bool
                or row['status'] == 'execution_error' and row['success'] is not None
                or row['status'] not in ('complete', 'execution_error')):
            raise ValueError('invalid episode execution status')
        received[key] = row
    if any(row['status'] != 'complete' for row in previous_completed):
        raise ValueError('previous results must be completed episodes')

    def counts(keys):
        attempts = [received[key] for key in keys if key in received]
        completed = [row for row in attempts if row['status'] == 'complete']
        successes = sum(row['success'] for row in completed)
        errors = len(attempts) - len(completed)
        missing = len(keys) - len(attempts)
        return {'planned': len(keys), 'attempted': len(attempts), 'completed': len(completed),
                'successes': successes, 'execution_errors': errors, 'missing': missing,
                'success_rate': successes / len(keys) if keys and not errors and not missing else None}

    groups = {f"{job['mode']}/{job['task']}": counts([(job['mode'], job['task'], offset)
                                                      for offset in range(len(job['seeds']))]) for job in plan}
    overall = counts(list(expected))
    return {**{key: value for key, value in overall.items() if key != 'success_rate'},
            'overall_success_rate': overall['success_rate'], 'tasks': groups,
            'kind': 'full_suite_experimental_fallback',
            'note': 'Scores are null until every planned episode completed without execution errors.'}


def flatten_plan(plan):
    return [{'mode': job['mode'], 'task': job['task'], 'offset': i, 'seed': seed}
            for job in plan for i, seed in enumerate(job['seeds'])]


def partition(plan, gpu, worker, completed=()):
    owner = gpu * WORKERS_PER_GPU + worker
    excluded = {(row['mode'], row['task'], row['seed']) for row in completed}
    return [job for index, job in enumerate(flatten_plan(plan))
            if index % (GPU_COUNT * WORKERS_PER_GPU) == owner
            and (job['mode'], job['task'], job['seed']) not in excluded]


def validate_plan(plan):
    rows = flatten_plan(plan)
    identities = {(row['mode'], row['task'], row['seed']) for row in rows}
    groups = {(job['mode'], job['task']) for job in plan}
    if (len(plan) != 100 or len(groups) != 100 or len(rows) != 1000 or len(identities) != 1000
            or any(len(job['seeds']) != EPISODES_PER_TASK_MODE for job in plan)
            or any(len(partition(plan, gpu, worker)) not in (31, 32)
                   for gpu in range(GPU_COUNT) for worker in range(WORKERS_PER_GPU))):
        raise ValueError('expected 1000 distinct task/mode/seed episodes across 32 balanced shards')


def identity(row):
    return (row['mode'], row['task'], row['offset'], row['seed'])


def reconcile(plan, initial, rounds):
    """Reject ambiguous, duplicate, incomplete or wrongly-owned receipts."""
    validate_initial_receipts(plan, initial)
    results = {identity(row): row for row in initial}
    reserved = set()
    for assignments, worker_rows, active_jobs in rounds:
        if len(assignments) != len(worker_rows):
            raise ValueError('worker count mismatch')
        claimed = set()
        for jobs, rows in zip(assignments, worker_rows):
            ids = [identity(job) for job in jobs]
            row_ids = [identity(row) for row in rows]
            if len(set(ids)) != len(ids) or set(ids) & claimed:
                raise ValueError('duplicate assignment')
            claimed.update(ids)
            if row_ids != ids:
                raise ValueError('missing, duplicate, reordered or wrong-owner receipt')
            for key, row in zip(ids, rows):
                if key not in results or results[key]['status'] != 'execution_error' or key in reserved:
                    raise ValueError('assignment is unplanned or already complete')
                if not (row['status'] == 'complete' and type(row['success']) is bool
                        or row['status'] == 'execution_error' and row['success'] is None):
                    raise ValueError('invalid result')
                results[key] = row
        for job in active_jobs:
            key = identity(job)
            if key not in results or results[key]['status'] != 'execution_error' or key in reserved or key in claimed:
                raise ValueError('active assignment is duplicate, unplanned or already complete')
            reserved.add(key)
    pending = [{k: row[k] for k in ('mode', 'task', 'offset', 'seed')}
               for key, row in results.items() if row['status'] == 'execution_error' and key not in reserved]
    completed = [row for row in results.values() if row['status'] == 'complete']
    return {'planned': len(results), 'completed': len(completed),
            'successes': sum(row['success'] for row in completed),
            'execution_errors': len(pending) + len(reserved), 'reserved': len(reserved)}, pending


def get(root, path, optional=False):
    for attempt in range(3):
        try:
            response = requests.get(f'{root}/{path}', timeout=30)
            if optional and response.status_code == 404:
                return None
            response.raise_for_status()
            return response
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as error:
            if (isinstance(error, requests.HTTPError)
                    and error.response.status_code != 429 and error.response.status_code < 500):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def audit_error(root, worker, job):
    label = f"{job['mode']}__{job['task']}__{job['offset']:03d}"
    prefix = f'worker_{worker}'
    native = get(root, f"{prefix}/episodes/{label}/{job['mode']}/{job['task']}/client.log", True)
    if native is not None:
        if any(line.startswith('[EPISODE_DONE]') for line in native.text.splitlines()):
            raise RuntimeError(f'completion marker requires manual reconciliation: {label}')
    else:
        launcher = get(root, f'{prefix}/{label}.log', True)
        if launcher is None or any(line.startswith('[1/1]') for line in launcher.text.splitlines()):
            raise RuntimeError(f'cannot confirm error episode was not completed: {label}')


def recorded_worker(root, worker, jobs):
    """Keep recorded prefix; accept an unstarted suffix only with absent output evidence."""
    if not jobs:
        return []
    prefix = f'worker_{worker}'
    state = get(root, f'{prefix}/worker_status.json').json()
    if state['planned'] != len(jobs):
        raise RuntimeError('worker plan mismatch')
    attempts = get(root, f'{prefix}/attempts.jsonl', True)
    rows = [json.loads(line) for line in attempts.text.splitlines() if line] if attempts else []
    if ([identity(row) for row in rows] != [identity(job) for job in jobs[:len(rows)]]
            or state.get('attempted', 0) > len(rows)):
        raise RuntimeError('ambiguous worker receipt ordering')
    for job in jobs[len(rows):]:
        label = f"{job['mode']}__{job['task']}__{job['offset']:03d}"
        paths = (f'{prefix}/{label}.log',
                 f"{prefix}/episodes/{label}/{job['mode']}/{job['task']}/client.log",
                 f'{prefix}/episodes/{label}/status.json')
        if any(get(root, path, True) is not None for path in paths):
            raise RuntimeError(f'interrupted episode requires manual reconciliation: {label}')
    return rows


def never_started(job, root, shards):
    """Reclaim stopped queued jobs only when the platform and all output agree."""
    if (str(job.status).lower() not in ('stopped', 'cancelled', 'canceled')
            or not hasattr(job, 'start_time') or job.start_time is not None):
        raise RuntimeError(f'job has no runtime plan but cannot prove it never started: {job.job_id}')
    paths = ['gpu_status.json']
    for worker, jobs in enumerate(shards):
        paths.extend((f'worker_{worker}/worker_status.json', f'worker_{worker}/attempts.jsonl'))
        for item in jobs:
            label = f"{item['mode']}__{item['task']}__{item['offset']:03d}"
            paths.extend((f'worker_{worker}/{label}.log',
                          f"worker_{worker}/episodes/{label}/{item['mode']}/{item['task']}/client.log",
                          f'worker_{worker}/episodes/{label}/status.json'))
    with ThreadPoolExecutor(max_workers=12) as pool:
        found = list(pool.map(lambda path: get(root, path, True), paths))
    if any(response is not None for response in found):
        raise RuntimeError('stopped job has application output; manual reconciliation required')
    return True


def load_round(api, directory, legacy=False):
    retry_file = directory / 'source/robotwin2_cluster_test/debug_bcloud/retry-plan.json'
    data = retry_file.read_bytes()
    retry = json.loads(data)
    count = 2 if legacy else retry['gpu_count']
    if retry['baseline'] != str(BASELINE):
        raise RuntimeError('retry baseline mismatch')
    source = directory / 'source'
    for relative, expected in json.loads((BASELINE / 'snapshot_identity.json').read_text()).items():
        if hashlib.sha256((source / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'retry frozen source mismatch: {relative}')
    if not legacy:
        manifest = json.loads((directory / 'manifest.json').read_text())
        if (manifest['retry_plan_sha256'] != hashlib.sha256(data).hexdigest()
                or manifest['gpu_count'] != count or manifest['workers_per_gpu'] != WORKERS
                or manifest['checkpoint_sha256'] != SHA):
            raise RuntimeError('retry manifest mismatch')
        for name, sha in manifest['sources'].items():
            if hashlib.sha256((retry_file.parent / name).read_bytes()).hexdigest() != sha:
                raise RuntimeError(f'retry runner checksum mismatch: {name}')
    assignments = distribute(retry['episodes'], count)
    rows_by_worker = [[] for _ in assignments]
    actual = [[] for _ in assignments]
    reserved = []
    errors = []
    for gpu in range(count):
        slot = directory / f'gpu{gpu}'
        started = slot / 'submit_started.json'
        receipt_path = slot / 'accepted_job.json'
        if not receipt_path.exists():
            if started.exists():
                raise RuntimeError(f'ambiguous submission requires reconciliation: {directory.name}/gpu{gpu}')
            continue  # never submitted, remains pending
        receipt = json.loads(receipt_path.read_text())
        if (receipt['gpu_shard'] != gpu or receipt['retry_plan_sha256'] != hashlib.sha256(data).hexdigest()
                or receipt['checkpoint_sha256'] != SHA or receipt['image_digest'] != IMAGE_DIGEST
                or receipt['parallel'] != WORKERS):
            raise RuntimeError('retry submission identity mismatch')
        job = api.get_job(receipt['job_id'])
        if str(job.status).lower() not in TERMINAL:
            expected = assignments[gpu * WORKERS:(gpu + 1) * WORKERS]
            reserved.extend(item for shard in expected for item in shard)
            print(json.dumps({'active_job': job.job_id, 'status': str(job.status),
                              'reserved_episodes': sum(map(len, expected))}), flush=True)
            continue
        base = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
        root = f"{base}/uflow/{Path(receipt['output']).name}"
        expected = assignments[gpu * WORKERS:(gpu + 1) * WORKERS]
        plan_response = get(root, 'plan.json', True)
        if plan_response is None:
            never_started(job, root, expected)
            print(json.dumps({'stopped_before_start': job.job_id, 'released': sum(map(len, expected))}), flush=True)
            continue
        runtime = plan_response.json()
        if (runtime['gpu_shard'] != gpu or runtime['shards'] != expected
                or runtime['checkpoint_sha256'] != SHA or runtime['checkpoint'] != CHECKPOINT
                or runtime['weights'] != 'model' or runtime['steps'] != 20
                or runtime['horizon'] != 16 or runtime['instruction_type'] != 'auto'
                or runtime['unnorm_key'] != 'robotwin2_0'
                or runtime['experimental_short_path_fallback'] is not True):
            raise RuntimeError('runtime plan/checkpoint mismatch')
        get(root, 'gpu_status.json').json()
        for worker in range(WORKERS):
            index = gpu * WORKERS + worker
            rows = recorded_worker(root, worker, expected[worker])
            actual[index], rows_by_worker[index] = expected[worker][:len(rows)], rows
            errors.extend((root, worker, row) for row in rows if row['status'] == 'execution_error')
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda item: audit_error(*item), errors))
    return actual, rows_by_worker, reserved


def validate_baseline(api):
    from evaluation.simulation.benchmarks.robotwin2.run import build_plan, validate_task_selection
    source = BASELINE / 'source'
    for relative, expected in json.loads((BASELINE / 'snapshot_identity.json').read_text()).items():
        if hashlib.sha256((source / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'frozen source checksum mismatch: {relative}')
    if json.loads((BASELINE / 'resume_manifest.json').read_text())['checkpoint_sha256'] != SHA:
        raise RuntimeError('baseline checkpoint mismatch')
    plan = json.loads((BASELINE / 'planned_episodes.json').read_text())
    cache = json.loads((source / 'hwm_common/valid_seed_cache.json').read_text())
    modes = ['demo_clean', 'demo_randomized']
    if plan != build_plan(cache, ['all'], modes, 10, 0):
        raise RuntimeError('frozen seed cache mismatch')
    validate_task_selection(plan, ['all'], modes)
    validate_plan(plan)
    previous = json.loads((source / 'robotwin2_cluster_test/resume.json').read_text())['completed']
    roots = []
    for gpu in range(8):
        receipt = json.loads((BASELINE / f'gpu{gpu}/accepted_job.json').read_text())
        if (receipt['gpu_shard'] != gpu or receipt['parallel_per_gpu'] != 4
                or receipt['checkpoint'] != CHECKPOINT or receipt['image_digest_at_submit'] != IMAGE_DIGEST):
            raise RuntimeError('baseline receipt mismatch')
        job = api.get_job(receipt['job_id'])
        if str(job.status).lower() not in TERMINAL:
            raise RuntimeError(f'baseline job still active: {job.job_id}')
        base = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
        root = f"{base}/uflow/{Path(receipt['output']).name}"
        runtime = get(root, 'plan.json').json()
        status = get(root, 'gpu_status.json').json()
        if runtime['task_plan'] != plan or runtime['checkpoint_sha256'] != SHA:
            raise RuntimeError('baseline runtime plan or checkpoint mismatch')
        if len(status['workers']) != WORKERS or any(w['planned'] != w['attempted'] for w in status['workers']):
            raise RuntimeError('baseline workers have unattempted episodes')
        roots.append(root)
    def fetch(pair):
        gpu, worker = pair
        return [{**json.loads(line), 'gpu_shard': gpu, 'worker': worker}
                for line in get(roots[gpu], f'worker_{worker}/attempts.jsonl').text.splitlines() if line]
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = [row for part in pool.map(fetch, ((g, w) for g in range(8) for w in range(WORKERS))) for row in part]
    summary = summarize(plan, rows, workers_per_gpu=WORKERS, previous_completed=previous)
    if (summary['planned'], summary['completed'], summary['execution_errors'], summary['missing']) != (1000, 950, 50, 0):
        raise RuntimeError('baseline differs from audited 950/50')
    errors = [(roots[r['gpu_shard']], r['worker'], r) for r in rows if r['status'] == 'execution_error']
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda item: audit_error(*item), errors))
    return plan, previous + rows


def check_platform(api):
    from robo_orchard_jobs.job_manager.aidi.models import normalize_job_summary
    histories = {}
    known_ids = {json.loads(path.read_text())['job_id']
                 for directory in [FIRST_RETRY, *SUBMISSIONS.glob(AUTO_PREFIX + '*')]
                 for path in directory.glob('gpu*/accepted_job.json')}
    user = api.rest_fallback.get_current_user()
    if not user:
        raise RuntimeError('cannot identify platform user')
    for queue, (cluster, _) in QUEUES.items():
        # manager.list_jobs only reads one underlying page, so page before
        # filtering by queue; otherwise an old active job can be missed.
        raw = []
        total = None
        page = 1
        while total is None or len(raw) < total:
            response = api.rest_fallback.list_jobs(
                limit=200, user_name=user, cluster=cluster, current=page,
                page_size=200, sort_by='create_time', order='desc')
            if not isinstance(response, dict) or not isinstance(response.get('total'), int):
                raise RuntimeError('platform did not provide a complete paginated job list')
            if total is not None and total != response['total']:
                raise RuntimeError('platform job list changed during audit; retry')
            total = response['total']
            items = response['list']
            if not items and len(raw) < total:
                raise RuntimeError('platform job list is truncated')
            raw.extend(items)
            page += 1
        if len(raw) != total:
            raise RuntimeError('platform job list size mismatch')
        jobs = [normalize_job_summary(item, cluster=cluster, source='rest') for item in raw]
        jobs = [job for job in jobs if job.queue_name == queue]
        relevant = ('uflow_robotwin2_auto_', 'uflow_robotwin2_retry50_bcloud_',
                    'uflow_robotwin2_5090_aidc_1000_', 'uflow_robotwin2_5090_aidc_full10_')
        for job in jobs:
            if ((job.job_name or '').startswith(relevant) and str(job.status).lower() not in TERMINAL
                    and job.job_id not in known_ids):
                raise RuntimeError(f'benchmark job still active: {job.job_id} ({job.status})')
        histories[queue] = jobs
    for jobs in histories.values():
        for job in jobs:
            if (job.job_name or '').startswith(JOB_PREFIX) and job.job_id not in known_ids:
                raise RuntimeError(f'unknown automatic benchmark job requires reconciliation: {job.job_id}')
    # The two earlier failed submission calls never produced a local receipt. Refuse
    # to ignore one if the complete platform listing contains its exact name prefix.
    for directory in sorted(SUBMISSIONS.glob('robotwin2-retry50-bcloud-*')):
        if directory == FIRST_RETRY:
            continue
        for started in directory.glob('gpu*/submit_started.json'):
            if (started.parent / 'accepted_job.json').exists():
                raise RuntimeError(f'unknown legacy retry batch: {directory.name}')
            record = json.loads(started.read_text())
            jobs = histories[record['queue']]
            if any((job.job_name or '').startswith(record['name'] + '_') or job.job_name == record['name']
                   for job in jobs):
                raise RuntimeError(f'previous ambiguous submission exists on platform: {record["name"]}')


def audit(api):
    """No submissions and no historical writes; return the final receipt per seed."""
    check_platform(api)
    plan, initial = validate_baseline(api)
    paths = [FIRST_RETRY] + sorted(SUBMISSIONS.glob(AUTO_PREFIX + '*'))
    rounds = [load_round(api, path, legacy=path == FIRST_RETRY) for path in paths]
    summary, pending = reconcile(plan, initial, rounds)
    if summary['reserved']:
        raise RuntimeError('historical evaluations are still in flight')
    final = {identity(row): row for row in initial}
    for assignments, worker_rows, active in rounds:
        for rows in worker_rows:
            for row in rows:
                final[identity(row)] = row
    result = {'summary': summary, 'pending': pending, 'rows': list(final.values()),
              'baseline': str(BASELINE), 'rounds': list(map(str, paths))}
    return result
