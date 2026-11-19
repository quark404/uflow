"""Read an H20 smoke job's status and safe JSON receipts, never shell logs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
FILES = ('smoke_summary.json', 'evaluation/status.json', 'evaluation/metrics.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    sys.path.insert(0, str(ROOT / 'deployment/5090/submit'))
    from sdk import manager
    import requests

    api = manager()
    job = api.get_job(receipt['job_id'])
    base = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
    run_name = Path(receipt['output']).name
    results = {}
    for relative in FILES:
        url = f'{base}/uflow/{run_name}/{relative}'
        response = requests.get(url, timeout=30)
        if response.status_code == 200 and 'json' in response.headers.get('content-type', ''):
            results[relative] = response.json()
        else:
            results[relative] = None
    print(json.dumps({'job_id': job.job_id, 'job_status': job.status, 'receipts': results}, indent=2))


if __name__ == '__main__':
    main()
