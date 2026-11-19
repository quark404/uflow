"""One-time expert seed screening and deterministic fixed-seed sharding."""

import fcntl
import json
from pathlib import Path
import sqlite3


class SeedJournal:
    """One durable candidate stream; incomplete checks require reconciliation."""

    def __init__(self, path, contract):
        self.path, self.contract = Path(path), contract
        self.lock = self.connection = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(self.path.suffix + '.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.connection = sqlite3.connect(self.path)
            self.connection.execute('PRAGMA synchronous=FULL')
            self.connection.execute('CREATE TABLE IF NOT EXISTS metadata (contract TEXT NOT NULL)')
            self.connection.execute('CREATE TABLE IF NOT EXISTS candidates '
                                    '(seed INTEGER PRIMARY KEY, status TEXT NOT NULL, value TEXT)')
            encoded = json.dumps(self.contract, sort_keys=True, separators=(',', ':'), allow_nan=False)
            previous = self.connection.execute('SELECT contract FROM metadata').fetchall()
            if not previous:
                self.connection.execute('INSERT INTO metadata VALUES (?)', (encoded,))
                self.connection.commit()
            elif previous != [(encoded,)]:
                # Old journals included a metadata hash; the manifest is
                # checked separately at the screening entry point.
                old = json.loads(previous[0][0])
                old.pop('metadata_sha256', None)
                if old != self.contract:
                    raise ValueError('seed screening contract mismatch')
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def rows(self):
        return [{'seed': seed, 'status': status, 'value': value} for seed, status, value in
                self.connection.execute('SELECT seed, status, value FROM candidates ORDER BY seed')]

    def start(self, seed):
        self.connection.execute("INSERT INTO candidates VALUES (?, 'started', NULL)", (seed,))
        self.connection.commit()

    def finish(self, seed, status, value):
        self.connection.execute('UPDATE candidates SET status=?, value=? WHERE seed=?', (status, value, seed))
        self.connection.commit()


def screen(journal, assess, *, max_candidates):
    contract = journal.contract
    seed, target = contract['run_seed'], contract['target']
    if (type(seed) is not int or seed < 0 or type(target) is not int or target <= 0
            or type(max_candidates) is not int or max_candidates < target):
        raise ValueError('invalid seed screening parameters')
    rows = journal.rows()
    start = 100000 * (seed + 1)
    statuses = {'started', 'error', 'valid', 'rejected_expert', 'rejected_setup'}
    if (any(row['seed'] != start + index or row['status'] not in statuses
            or (row['status'] == 'valid' and (not isinstance(row['value'], str) or not row['value']))
            for index, row in enumerate(rows)) or sum(r['status'] == 'valid' for r in rows) > target):
        raise ValueError('invalid screening journal')
    if any(row['status'] in ('started', 'error') for row in rows):
        raise RuntimeError('incomplete screening candidate requires manual reconciliation')
    valid = sum(row['status'] == 'valid' for row in rows)
    while valid < target:
        if len(rows) >= max_candidates:
            raise RuntimeError('candidate limit reached before target')
        now = start + len(rows)
        journal.start(now)
        try:
            status, value = assess(now)
            if status not in ('valid', 'rejected_expert', 'rejected_setup') or not isinstance(value, str) or not value:
                raise ValueError('invalid screening result')
            journal.finish(now, status, value)
        except BaseException as error:
            journal.finish(now, 'error', f'{type(error).__name__}: {error}')
            raise
        rows = journal.rows()
        print('[SEED_SCREEN] ' + json.dumps(rows[-1], ensure_ascii=False), flush=True)
        valid += status == 'valid'
    return rows


def make_cache(metadata, journals):
    keys = [f'{mode}/{task}' for mode in metadata['modes'] for task in metadata['tasks']]
    if len(set(keys)) != len(keys) or set(journals) != set(keys):
        raise ValueError('screening task/mode set mismatch')
    tasks = {}
    for key in keys:
        if any(row['status'] in ('started', 'error') for row in journals[key]):
            raise ValueError(f'incomplete screening: {key}')
        accepted = [row for row in journals[key] if row['status'] == 'valid']
        if len(accepted) != metadata['target']:
            raise ValueError(f'incomplete screening: {key}')
        seeds = [row['seed'] for row in accepted]
        if seeds != sorted(set(seeds)) or any(not row['value'] for row in accepted):
            raise ValueError(f'invalid screening results: {key}')
        tasks[key] = [{'seed': row['seed'], 'instruction': row['value']} for row in accepted]
    return {'format': 'uflow_robotwin2_prepared_seeds_v1', 'metadata': metadata, 'tasks': tasks}


def plan_shards(cache, *, gpus, workers=4, completed=(), episodes=None):
    if (type(gpus) is not int or gpus <= 0 or type(workers) is not int or workers <= 0
            or cache.get('format') != 'uflow_robotwin2_prepared_seeds_v1'):
        raise ValueError('invalid cache format or GPU/worker count')
    metadata = cache['metadata']
    if episodes is None:
        episodes = metadata['target']
    if type(episodes) is not int or not 1 <= episodes <= metadata['target']:
        raise ValueError('invalid episodes per task/mode')
    expected_keys = {f'{mode}/{task}' for mode in metadata['modes'] for task in metadata['tasks']}
    if set(cache['tasks']) != expected_keys:
        raise ValueError('cache task/mode set mismatch')
    all_jobs = []
    for key in sorted(expected_keys):
        mode, task = key.split('/', 1)
        entries = cache['tasks'][key]
        seeds = [item['seed'] for item in entries]
        if (len(entries) != metadata['target'] or seeds != sorted(set(seeds))
                or any(type(item['seed']) is not int or item['seed'] < 0
                       or not isinstance(item['instruction'], str)
                       or not item['instruction'] for item in entries)):
            raise ValueError(f'invalid prepared cache entry: {key}')
        all_jobs.extend({'mode': mode, 'task': task, 'seed': item['seed'], 'offset': index,
                         'instruction': item['instruction']} for index, item in enumerate(entries[:episodes]))
    identities = {(j['mode'], j['task'], j['seed']) for j in all_jobs}
    completed = list(completed)
    if len(completed) != len(set(completed)) or not set(completed) <= identities:
        raise ValueError('invalid completed episode identities')
    done = set(completed)
    pending = [job for job in all_jobs if (job['mode'], job['task'], job['seed']) not in done]
    shards = [[] for _ in range(gpus * workers)]
    for index, job in enumerate(pending):
        gpu = index % gpus
        worker = (index // gpus) % workers
        shards[gpu * workers + worker].append(job)
    return shards
