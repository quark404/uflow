"""Pure accounting: completed failures count, execution errors do not."""

import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import tempfile

from .config import IMAGE_ID, WORKERS_PER_GPU


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(16 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def identity(row):
    return row['mode'], row['task'], row['seed']


def distribute(jobs, gpus, workers_per_gpu=WORKERS_PER_GPU):
    if type(gpus) is not int or gpus <= 0:
        raise ValueError('positive GPU count required')
    shards = [[] for _ in range(gpus * workers_per_gpu)]
    for i, job in enumerate(jobs):
        shards[(i % gpus) * workers_per_gpu + (i // gpus) % workers_per_gpu].append(job)
    return shards


def import_cache(ledger, directory, cache_path):
    """Validate fixed episodes at import and reuse an existing identical copy."""
    from evaluation.simulation.benchmarks.robotwin2.seeds import plan_shards

    cache_path = Path(cache_path)
    cache_bytes = cache_path.read_bytes()
    cache = json.loads(cache_bytes)
    if cache['metadata']['image_id'] != IMAGE_ID:
        raise ValueError('cache simulator image does not match the pinned evaluator')
    rows = [r for s in plan_shards(cache, gpus=1) for r in s]
    inputs = directory / 'inputs'
    inputs.mkdir(exist_ok=True)
    target = next((path.parent for path in inputs.glob('*/cache.json')
                   if path.read_bytes() == cache_bytes), None)
    if target is None:
        target = inputs / secrets.token_hex(16)
        with tempfile.TemporaryDirectory(prefix='.staging-', dir=inputs) as staging:
            staging = Path(staging)
            (staging / 'cache.json').write_bytes(cache_bytes)
            staging.rename(target)
    key = target.name
    ledger.add_candidates([dict(row, cache=key) for row in sorted(
        rows, key=lambda row: (row['mode'], row['task'], row['offset']))])
    return key


class Ledger:
    """Only controller owns this SQLite file; cluster workers return receipts."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS groups (
                mode TEXT, task TEXT, target INTEGER NOT NULL, PRIMARY KEY(mode,task));
            CREATE TABLE IF NOT EXISTS candidates (
                mode TEXT, task TEXT, seed INTEGER, state TEXT NOT NULL,
                success INTEGER, data TEXT NOT NULL, PRIMARY KEY(mode,task,seed));
            CREATE TABLE IF NOT EXISTS assignments (
                batch TEXT, worker INTEGER, position INTEGER, mode TEXT, task TEXT, seed INTEGER,
                receipt TEXT, PRIMARY KEY(batch,worker,position));
            CREATE TABLE IF NOT EXISTS resolutions (
                batch TEXT, worker INTEGER, position INTEGER, receipt TEXT NOT NULL, evidence TEXT NOT NULL,
                PRIMARY KEY(batch,worker,position));
        ''')

    def close(self):
        self.db.close()

    def initialize(self, groups, checkpoint_identity, *, target):
        """A new model owns quotas, never another model's completed receipts."""
        groups = sorted(groups)
        if not groups or len(set(groups)) != len(groups) or type(target) is not int or target <= 0:
            raise ValueError('invalid new campaign groups')
        identity = encoded(dict(groups=groups, checkpoint=checkpoint_identity))
        old = self.db.execute("SELECT value FROM metadata WHERE key='initialization'").fetchone()
        if old is not None:
            if old['value'] != identity:
                raise ValueError('new campaign checkpoint or group identity changed')
            return
        if self.db.execute('SELECT 1 FROM metadata').fetchone() or self.db.execute('SELECT 1 FROM groups').fetchone():
            raise ValueError('new checkpoint cannot inherit a legacy campaign')
        with self.db:
            self.db.executemany('INSERT INTO groups VALUES (?,?,?)', [(*group, target) for group in groups])
            self.db.execute("INSERT INTO metadata VALUES ('initialization',?)", (identity,))

    def import_history(self, rows, history_hash, *, target):
        if self.db.execute("SELECT 1 FROM metadata WHERE key='initialization'").fetchone():
            raise ValueError('new checkpoint campaign cannot import legacy model results')
        old = self.db.execute("SELECT value FROM metadata WHERE key='history'").fetchone()
        if old is not None:
            if old['value'] != history_hash:
                raise ValueError('historical results changed')
            return
        ids = [identity(row) for row in rows]
        if len(set(ids)) != len(ids) or not rows or type(target) is not int or target <= 0:
            raise ValueError('invalid historical result set')
        with self.db:
            for row in rows:
                complete = row['status'] == 'complete'
                if not ((complete and type(row['success']) is bool) or
                        (row['status'] == 'execution_error' and row['success'] is None)):
                    raise ValueError('invalid historical receipt')
                self.db.execute('INSERT OR IGNORE INTO groups VALUES (?,?,?)',
                                (row['mode'], row['task'], target))
                self.db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
                                (*identity(row), 'complete' if complete else 'history_error',
                                 row['success'], encoded(row)))
            self.db.execute("INSERT INTO metadata VALUES ('history',?)", (history_hash,))
            if any(r['count'] > target for r in self.db.execute(
                    "SELECT count(*) AS count FROM candidates WHERE state='complete' GROUP BY mode,task")):
                raise ValueError('historical completed count exceeds target')

    def set_target(self, target):
        current = self.db.execute('SELECT max(target) FROM groups').fetchone()[0]
        if type(target) is not int or current is None or target < current:
            raise ValueError('target must not decrease')
        with self.db:
            self.db.execute('UPDATE groups SET target=?', (target,))

    def add_candidates(self, rows):
        with self.db:
            for row in rows:
                if self.db.execute('SELECT 1 FROM groups WHERE mode=? AND task=?',
                                   identity(row)[:2]).fetchone() is None:
                    raise ValueError('candidate group is outside campaign')
                old = self.db.execute('SELECT * FROM candidates WHERE mode=? AND task=? AND seed=?',
                                      identity(row)).fetchone()
                if old:
                    # Previously attempted historical seeds may occur in a new
                    # screened cache, but must never become eligible again.
                    if old['state'] != 'history_error' and 'cache' in json.loads(old['data']):
                        previous = json.loads(old['data'])
                        if previous['cache'] == row['cache'] and old['data'] != encoded(row):
                            raise ValueError('screened candidate identity changed')
                    continue
                self.db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
                                (*identity(row), 'new', None, encoded(row)))

    def _groups(self):
        for group in self.db.execute('SELECT * FROM groups ORDER BY mode,task').fetchall():
            rows = self.db.execute('SELECT * FROM candidates WHERE mode=? AND task=? ORDER BY rowid',
                                   (group['mode'], group['task'])).fetchall()
            yield group, rows

    def pending(self):
        result = []
        for group, rows in self._groups():
            if any(r['state'] == 'execution_error' for r in rows):
                continue  # unknown errors require a fix, not endless replacement
            needed = group['target'] - sum(r['state'] in ('complete', 'reserved') for r in rows)
            result.extend([json.loads(r['data']) for r in rows if r['state'] == 'new'][:max(0, needed)])
        return result

    def reserve(self, batch, shards):
        eligible = {identity(row): row for row in self.pending()}
        planned = [r for s in shards for r in s]
        if (len({identity(r) for r in planned}) != len(planned)
                or any(eligible.get(identity(r)) != r for r in planned)):
            raise ValueError('duplicate or ineligible assignment')
        with self.db:
            for worker, shard in enumerate(shards):
                for position, row in enumerate(shard):
                    self.db.execute('INSERT INTO assignments VALUES (?,?,?,?,?,?,NULL)',
                                    (batch, worker, position, *identity(row)))
                    self.db.execute("UPDATE candidates SET state='reserved' WHERE mode=? AND task=? AND seed=?",
                                    identity(row))

    def assigned(self, batch, worker):
        return self.db.execute('SELECT a.*,c.data,c.state FROM assignments a JOIN candidates c '
                               'USING(mode,task,seed) WHERE batch=? AND worker=? ORDER BY position',
                               (batch, worker)).fetchall()

    def is_resolved(self, batch, worker, position):
        return self.db.execute('SELECT 1 FROM resolutions WHERE batch=? AND worker=? AND position=?',
                               (batch, worker, position)).fetchone() is not None

    def record(self, batch, worker, receipts):
        assigned = self.assigned(batch, worker)
        if len(receipts) > len(assigned):
            raise ValueError('too many worker receipts')
        with self.db:
            for slot, receipt in zip(assigned, receipts):
                job = json.loads(slot['data'])
                if any(receipt.get(k) != v for k, v in job.items()):
                    raise ValueError('wrong-owner or mismatched receipt')
                status, success = receipt['status'], receipt['success']
                if not ((status == 'complete' and type(success) is bool) or
                        (status in ('execution_error', 'invalid_seed') and success is None)):
                    raise ValueError('invalid result status')
                value = encoded(receipt)
                if slot['receipt'] is not None:
                    if slot['receipt'] != value:
                        raise ValueError('worker receipt changed')
                    continue
                self.db.execute('UPDATE assignments SET receipt=? WHERE batch=? AND worker=? AND position=?',
                                (value, batch, worker, slot['position']))
                self.db.execute('UPDATE candidates SET state=?,success=? WHERE mode=? AND task=? AND seed=?',
                                (status, success, *identity(receipt)))

    def release(self, batch, worker, recorded):
        assigned = self.assigned(batch, worker)
        if any(s['receipt'] is not None and json.loads(s['receipt']) != {'status': 'unstarted'}
               for s in assigned[len(recorded):]):
            raise ValueError('cannot release a recorded attempt')
        self.record(batch, worker, recorded)
        with self.db:
            for slot in assigned[len(recorded):]:
                if slot['receipt'] is not None:
                    continue
                self.db.execute("UPDATE assignments SET receipt=? WHERE batch=? AND worker=? AND position=?",
                                (encoded({'status': 'unstarted'}), batch, worker, slot['position']))
                self.db.execute("UPDATE candidates SET state='new' WHERE mode=? AND task=? AND seed=?",
                                (slot['mode'], slot['task'], slot['seed']))

    def resolve_error(self, batch, worker, position, evidence):
        """Resolve a proven code error without losing its original receipt."""
        if evidence.get('fix') not in {
                'prepared-success-state-v1', 'isolated-compiler-cache-v1', 'native-unnorm-key-v1',
                'topp-upstream-handler-v1', 'episode-timeout-v1', 'partial-ik-transition-v2'}:
            raise ValueError('verified fix evidence required')
        slot = self.db.execute('SELECT * FROM assignments WHERE batch=? AND worker=? AND position=?',
                               (batch, worker, position)).fetchone()
        if slot is None or slot['receipt'] is None or json.loads(slot['receipt'])['status'] != 'execution_error':
            raise ValueError('only a recorded execution error can be retired')
        previous = self.db.execute('SELECT evidence FROM resolutions WHERE batch=? AND worker=? AND position=?',
                                   (batch, worker, position)).fetchone()
        if previous:
            if previous['evidence'] != encoded(evidence):
                raise ValueError('error resolution evidence changed')
            return
        with self.db:
            self.db.execute('INSERT INTO resolutions VALUES (?,?,?,?,?)',
                            (batch, worker, position, slot['receipt'], encoded(evidence)))
            state = ('new' if evidence['fix'] in
                     ('native-unnorm-key-v1', 'topp-upstream-handler-v1', 'episode-timeout-v1',
                      'partial-ik-transition-v2')
                     else 'retired_error')
            self.db.execute("UPDATE candidates SET state=? "
                            "WHERE mode=? AND task=? AND seed=?",
                            (state, slot['mode'], slot['task'], slot['seed']))

    def report(self):
        groups = {}
        for group, rows in self._groups():
            complete = [r for r in rows if r['state'] == 'complete']
            n, successes = len(complete), sum(r['success'] for r in complete)
            reserved = sum(r['state'] == 'reserved' for r in rows)
            blocked = sum(r['state'] == 'execution_error' for r in rows)
            available = sum(r['state'] == 'new' for r in rows)
            groups[f"{group['mode']}/{group['task']}"] = {
                'target': group['target'], 'completed': n, 'successes': successes,
                'reserved': reserved, 'blocked': blocked,
                'invalid_seeds': sum(r['state'] == 'invalid_seed' for r in rows),
                'retired_errors': sum(r['state'] == 'retired_error' for r in rows),
                'needs_screening': max(0, group['target']-n-reserved-blocked-available),
                'success_rate': successes / n if n == group['target'] else None}
        counters = ('completed', 'successes', 'reserved', 'blocked', 'invalid_seeds',
                    'retired_errors', 'needs_screening')
        total = {k: sum(g[k] for g in groups.values()) for k in counters}
        modes = {}
        for mode in sorted({key.split('/')[0] for key in groups}):
            rows = [row for key, row in groups.items() if key.split('/')[0] == mode]
            counts = {key: sum(row[key] for row in rows) for key in counters}
            target = sum(row['target'] for row in rows)
            modes[mode] = dict(**counts, planned=target,
                               success_rate=counts['successes'] / target
                               if counts['completed'] == target else None)
        planned = sum(g['target'] for g in groups.values())
        cohorts = {}
        for row in self.db.execute("SELECT data,success FROM candidates WHERE state='complete'"):
            cohort = 'prepared_cached' if 'cache' in json.loads(row['data']) else 'legacy_online_expert'
            counts = cohorts.setdefault(cohort, {'completed': 0, 'successes': 0})
            counts['completed'] += 1
            counts['successes'] += row['success']
        return {**total, 'planned': planned,
                'success_rate': total['successes'] / planned if planned and total['completed'] == planned else None,
                'groups': groups, 'modes': modes, 'cohorts': cohorts,
                'protocol_note': 'Legacy online-expert and prepared cached-instruction cohorts are tracked separately; '
                                 'the combined rate is an operational completion metric, not an official leaderboard score.'}
