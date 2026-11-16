"""Read five-way smoke job status and its safe JSON receipts, never shell logs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    sys.path.insert(0, str(ROOT / 'deployment/5090'))
    from submit_job import manager
    import requests

    api = manager()
    job = api.get_job(receipt['job_id'])
    base = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
    run_name = Path(receipt['output']).name
    paths = ['plan.json', 'parallel5_summary.json'] + [f'worker_{i}/worker_summary.json' for i in range(5)]
    outputs = {}
    for relative in paths:
        response = requests.get(f'{base}/uflow/{run_name}/{relative}', timeout=30)
        outputs[relative] = (response.json() if response.status_code == 200
                             and 'json' in response.headers.get('content-type', '') else None)
    print(json.dumps({'job_id': job.job_id, 'job_status': job.status, 'receipts': outputs}, indent=2))


if __name__ == '__main__':
    main()
