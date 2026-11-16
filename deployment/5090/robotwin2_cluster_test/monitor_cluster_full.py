"""Read 5090 suite jobs and their safe per-worker status JSON, never shell logs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'deployment/5090'))
    from submit_job import manager
    import requests
    api = manager()
    report = []
    for gpu in range(8):
        receipt = json.loads((args.directory / f'gpu{gpu}/accepted_job.json').read_text())
        job = api.get_job(receipt['job_id'])
        item = {'gpu_shard': gpu, 'job_id': job.job_id, 'job_status': job.status,
                'resources': job.resource_summary, 'gpu_status': None, 'workers': []}
        try:
            base = api.rest_fallback.get_job_log_payload(job.job_id)['output'].rstrip('/')
            name = Path(receipt['output']).name
            for relative in ['gpu_status.json'] + [f'worker_{worker}/worker_status.json'
                                                    for worker in range(receipt['parallel_per_gpu'])]:
                response = requests.get(f'{base}/uflow/{name}/{relative}', timeout=15)
                value = (response.json() if response.status_code == 200
                         and 'json' in response.headers.get('content-type', '') else None)
                if relative == 'gpu_status.json':
                    item['gpu_status'] = value
                else:
                    item['workers'].append(value)
        except Exception as error:
            item['read_error'] = type(error).__name__
        report.append(item)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
