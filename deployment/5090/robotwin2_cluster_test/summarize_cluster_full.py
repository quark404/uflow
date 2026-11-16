"""Summarize captured 5090 receipts without scoring missing or errored episodes."""

import argparse
import json
from pathlib import Path

from settings import GPU_COUNT, WORKERS_PER_GPU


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', required=True, type=Path)
    parser.add_argument('--capture', required=True, type=Path)
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(args.submission / 'source'))
    from evaluation.simulation.scripts.robotwin2_suite import build_plan, validate_task_selection
    cache = json.loads((args.submission / 'source/hwm_common/valid_seed_cache.json').read_text())
    modes = ['demo_clean', 'demo_randomized']
    plan = build_plan(cache, ['all'], modes, 10, 0)
    validate_task_selection(plan, ['all'], modes)
    rows = []
    receipts = [json.loads((args.submission / f'gpu{gpu}/accepted_job.json').read_text())
                for gpu in range(GPU_COUNT)]
    parallel = {receipt['parallel_per_gpu'] for receipt in receipts}
    if len(parallel) != 1:
        raise ValueError('submission has inconsistent worker topology')
    workers_per_gpu = parallel.pop()
    for gpu in range(GPU_COUNT):
        for worker in range(workers_per_gpu):
            path = args.capture / f'gpu{gpu}_worker{worker}.jsonl'
            if path.exists():
                rows.extend({**json.loads(line), 'gpu_shard': gpu, 'worker': worker}
                            for line in path.read_text().splitlines())
    previous = (json.loads((args.submission / 'source/robotwin2_cluster_test/resume.json').read_text())['completed']
                if workers_per_gpu == WORKERS_PER_GPU else [])
    print(json.dumps(summarize(plan, rows, workers_per_gpu, previous), indent=2))


if __name__ == '__main__':
    main()
