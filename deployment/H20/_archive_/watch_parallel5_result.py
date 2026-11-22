"""Persist the safe five-way JSON outcome to a private directory as soon as it appears."""

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

from submit_probe import ROOT
from submit_after_copy import write_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--submit-status', required=True, type=Path)
    parser.add_argument('--status', required=True, type=Path)
    parser.add_argument('--result', required=True, type=Path)
    args = parser.parse_args()
    if args.result.exists():
        raise FileExistsError('result receipt already exists; inspect it first')
    sys.path.insert(0, str(ROOT / 'deployment/5090/submit'))
    from sdk import manager
    import requests
    api = manager()
    deadline = time.monotonic() + 7 * 3600
    terminal_since = None
    write_status(args.status, status='waiting_for_parallel_submission')
    while time.monotonic() < deadline:
        submit = json.loads(args.submit_status.read_text())
        if submit['status'] in ('blocked_by_first_watcher', 'single_smoke_receipts_mismatch',
                                'single_smoke_failed', 'timed_out_waiting_for_single_smoke',
                                'submit_failed', 'submit_response_unparsed'):
            write_status(args.status, status='parallel_not_submitted', submit_status=submit['status'])
            return 1
        if args.receipt.is_file():
            receipt = json.loads(args.receipt.read_text())
            try:
                job = api.get_job(receipt['job_id'])
                output = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
                run_name = Path(receipt['output']).name
                response = requests.get(f'{output}/uflow/{run_name}/parallel5_summary.json', timeout=30)
                if response.status_code == 200 and 'json' in response.headers.get('content-type', ''):
                    summary = response.json()
                    if (summary.get('kind') != 'five_parallel_smoke_not_benchmark'
                            or summary.get('checkpoint_sha256') != receipt['checkpoint_sha256']):
                        write_status(args.status, status='result_receipt_mismatch', job_id=job.job_id)
                        return 1
                    with args.result.open('x') as result:
                        json.dump({'job_id': job.job_id, 'job_status_at_read': job.status,
                                   'summary': summary}, result, indent=2)
                        result.write('\n')
                    write_status(args.status, status='result_captured', job_id=job.job_id,
                                 result=str(args.result), outcome=summary.get('status'),
                                 five_parallel_passed=summary.get('five_parallel_passed', False))
                    return 0
                if str(job.status).lower() in ('failed', 'stopped', 'cancelled', 'canceled', 'succeeded', 'success'):
                    if terminal_since is None:
                        terminal_since = time.monotonic()
                    if time.monotonic() - terminal_since > 180:
                        write_status(args.status, status='terminal_without_summary', job_id=job.job_id,
                                     job_status=str(job.status))
                        return 1
                write_status(args.status, status='waiting_for_parallel_result', job_id=job.job_id,
                             job_status=str(job.status))
            except Exception as error:
                write_status(args.status, status='waiting_for_parallel_result', job_id=receipt['job_id'],
                             transient_error=type(error).__name__)
        time.sleep(45)
    write_status(args.status, status='timed_out_waiting_for_parallel_result')
    return 1


if __name__ == '__main__':
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    sys.exit(main())
