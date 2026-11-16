"""Capture append-only episode receipts from the eight 5090 jobs in a private JFS directory."""

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

from settings import ROOT


def write_status(path, **values):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, indent=2) + '\n')
    os.replace(temporary, path)


def append_receipts(path, remote):
    complete = remote[:remote.rfind(b'\n') + 1]
    for line in complete.splitlines():
        if not isinstance(json.loads(line), dict):
            raise ValueError('invalid episode receipt')
    existing = path.read_bytes() if path.exists() else b''
    if len(complete) < len(existing):
        if not existing.startswith(complete):
            raise ValueError('remote receipts changed; refusing to overwrite or append')
        return 0  # Snapshot may be temporarily incomplete; never truncate local receipts.
    if not complete.startswith(existing):
        raise ValueError('remote receipts changed; refusing to overwrite or append')
    addition = complete[len(existing):]
    if addition:
        with path.open('ab') as stream:
            stream.write(addition)
            stream.flush()
    return len(addition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True)
    args = parser.parse_args()
    capture = args.capture.resolve()
    if capture.is_relative_to(ROOT) or capture.is_relative_to('/horizon-bucket'):
        parser.error('capture must be a new private directory outside the repo and bucket')
    capture.mkdir(mode=0o700, parents=True, exist_ok=False)
    receipts = [json.loads((args.submission / f'gpu{gpu}/accepted_job.json').read_text()) for gpu in range(8)]
    sys.path.insert(0, str(ROOT / 'deployment/5090'))
    from submit_job import manager
    import requests
    api = manager()
    deadline = time.monotonic() + 8 * 86400
    terminal_count = 0
    while time.monotonic() < deadline:
        details = []
        terminal = 0
        for gpu, receipt in enumerate(receipts):
            item = {'gpu_shard': gpu, 'job_id': receipt['job_id'], 'job_status': None, 'bytes_captured': 0}
            try:
                job = api.get_job(receipt['job_id'])
                item['job_status'] = job.status
                if str(job.status).lower() in ('succeeded', 'success', 'failed', 'stopped', 'cancelled', 'canceled'):
                    terminal += 1
                base = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
                name = Path(receipt['output']).name
                response = requests.get(f'{base}/uflow/{name}/gpu_status.json', timeout=15)
                if response.status_code == 200 and 'json' in response.headers.get('content-type', ''):
                    item['gpu_status'] = response.json()
                for worker in range(receipt['parallel_per_gpu']):
                    response = requests.get(f'{base}/uflow/{name}/worker_{worker}/attempts.jsonl', timeout=15)
                    if response.status_code == 200:
                        item['bytes_captured'] += append_receipts(capture / f'gpu{gpu}_worker{worker}.jsonl',
                                                                  response.content)
            except ValueError as error:
                write_status(capture / 'capture-status.json', status='receipt_conflict', gpu_shard=gpu,
                             error=type(error).__name__)
                return 1
            except Exception as error:
                item['read_error'] = type(error).__name__
            details.append(item)
        write_status(capture / 'capture-status.json', status='monitoring', updated_at=time.time(), jobs=details)
        terminal_count = terminal_count + 1 if terminal == len(receipts) else 0
        if terminal_count >= 2:
            write_status(capture / 'capture-status.json', status='jobs_terminal', updated_at=time.time(), jobs=details)
            return 0
        time.sleep(120)
    write_status(capture / 'capture-status.json', status='timed_out', updated_at=time.time())
    return 1


if __name__ == '__main__':
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    sys.exit(main())
