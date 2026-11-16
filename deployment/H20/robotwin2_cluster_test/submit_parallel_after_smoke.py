"""Wait for a verified one-episode smoke, then submit at most one five-way smoke."""

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

from submit_probe import ROOT
from submit_parallel5 import fetch_smoke
from run_parallel5 import smoke_ok
from submit_after_copy import write_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-receipt', required=True, type=Path)
    parser.add_argument('--first-watcher-status', required=True, type=Path)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--status', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'deployment/5090'))
    from submit_job import manager
    api = manager()
    deadline = time.monotonic() + 4 * 3600
    write_status(args.status, status='waiting_for_single_smoke')
    while time.monotonic() < deadline:
        first = json.loads(args.first_watcher_status.read_text())
        if first['status'] in ('copy_failed_or_exited_without_verified_receipt', 'timed_out_waiting_for_verified_checkpoint',
                               'submit_failed', 'submit_response_unparsed'):
            write_status(args.status, status='blocked_by_first_watcher', first_status=first['status'])
            return 1
        if args.smoke_receipt.is_file():
            receipt = json.loads(args.smoke_receipt.read_text())
            try:
                job_status, outputs = fetch_smoke(api, receipt)
            except Exception as error:
                write_status(args.status, status='waiting_for_single_smoke', transient_error=type(error).__name__)
                time.sleep(45)
                continue
            if outputs is not None:
                if smoke_ok(*outputs, receipt):
                    break
                write_status(args.status, status='single_smoke_receipts_mismatch', job_status=str(job_status))
                return 1
            # A failed job may still be uploading its receipt. Give it a minute before stopping.
            if str(job_status).lower() in ('failed', 'stopped', 'cancelled', 'canceled'):
                time.sleep(60)
                try:
                    _, outputs = fetch_smoke(api, receipt)
                except Exception:
                    outputs = None
                if outputs is None or not smoke_ok(*outputs, receipt):
                    write_status(args.status, status='single_smoke_failed', job_status=str(job_status))
                    return 1
                break
        time.sleep(45)
    else:
        write_status(args.status, status='timed_out_waiting_for_single_smoke')
        return 1
    command = [sys.executable, '-B', str(Path(__file__).with_name('submit_parallel5.py')),
               '--directory', str(args.directory), '--smoke-receipt', str(args.smoke_receipt)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for key in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(key, None)
    write_status(args.status, status='submitting_parallel5')
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        write_status(args.status, status='submit_failed', exit_code=result.returncode,
                     note='check active jobs and submission directory before retrying')
        return 1
    try:
        accepted = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        write_status(args.status, status='submit_response_unparsed',
                     note='check active jobs and submission directory before retrying')
        return 1
    write_status(args.status, status='submitted', job_id=accepted['job_id'], output=accepted['output'],
                 submission_directory=str(args.directory))
    return 0


if __name__ == '__main__':
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    sys.exit(main())
