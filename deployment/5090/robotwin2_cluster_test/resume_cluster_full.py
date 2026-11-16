"""Reconcile stopped five-worker receipts before a four-worker continuation."""

import json

from summarize_cluster_full import summarize


def audit_error_attempts(snapshots, fetch):
    checked = 0
    for snapshot in snapshots:
        for row in snapshot['after']['attempts']:
            if row['status'] != 'execution_error':
                continue
            code, native = fetch(snapshot['gpu_shard'], snapshot['worker'], row, 'native')
            if code == 200:
                if any(line.startswith('[EPISODE_DONE]') for line in native.splitlines()):
                    raise ValueError('error attempt has a completed native episode; manual reconciliation required')
            elif code == 404:
                outer_code, outer = fetch(snapshot['gpu_shard'], snapshot['worker'], row, 'outer')
                if outer_code != 200 or any(line.startswith('[1/1]') for line in outer.splitlines()):
                    raise ValueError('cannot confirm whether error attempt completed')
            else:
                raise ValueError('cannot read error attempt native log')
            checked += 1
    return checked


def reconcile(plan, snapshots):
    rows = []
    current_rows = []
    for snapshot in snapshots:
        before, after = snapshot['before'], snapshot['after']
        prior, final = before['attempts'], after['attempts']
        if final[:len(prior)] != prior:
            raise ValueError('stopped job receipts do not extend the before-stop snapshot')
        status = after['status']
        if status.get('attempted', 0) > len(final):
            raise ValueError('stopped job has missing attempt receipts')
        owner = {'gpu_shard': snapshot['gpu_shard'], 'worker': snapshot['worker']}
        rows.extend({**row, **owner} for row in final)
        if status['status'] == 'running_episode':
            current = status['current']
            matching = [row for row in final
                        if all(row[k] == current[k] for k in ('mode', 'task', 'offset', 'seed'))]
            if after['native_http'] != 200:
                raise ValueError('cannot confirm whether interrupted episode completed')
            done = any(line.startswith('[EPISODE_DONE]') for line in after['native_markers'])
            if done and not any(row['status'] == 'complete' for row in matching):
                raise ValueError('interrupted episode has an unrecorded completion; manual reconciliation required')
            if not matching:
                current_rows.append({**current, **owner, 'status': 'execution_error', 'success': None})
    summarize(plan, rows + current_rows, workers_per_gpu=5)
    return [row for row in rows if row['status'] == 'complete']


def load_snapshots(path):
    snapshots = []
    for gpu in range(8):
        for worker in range(5):
            name = f'gpu{gpu}_worker{worker}.json'
            snapshots.append({'gpu_shard': gpu, 'worker': worker,
                              'before': json.loads((path / 'before_stop' / name).read_text()),
                              'after': json.loads((path / 'after_stop' / name).read_text())})
    return snapshots
