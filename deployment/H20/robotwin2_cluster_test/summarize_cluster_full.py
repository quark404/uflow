"""Summarize captured H20 receipts without scoring missing or errored episodes."""

import argparse
import json
from pathlib import Path


def summarize(plan, rows):
    expected = {(job['mode'], job['task'], offset): seed for job in plan
                for offset, seed in enumerate(job['seeds'])}
    received = {}
    for row in rows:
        key = (row['mode'], row['task'], row['offset'])
        if key in received or key not in expected or row['seed'] != expected[key]:
            raise ValueError('duplicate or unplanned episode receipt')
        if row['offset'] % 10 != row['gpu_shard'] * 5 + row['worker']:
            raise ValueError('episode receipt came from the wrong worker shard')
        if (row['status'] == 'complete' and type(row['success']) is not bool
                or row['status'] == 'execution_error' and row['success'] is not None
                or row['status'] not in ('complete', 'execution_error')):
            raise ValueError('invalid episode execution status')
        received[key] = row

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
    from evaluation.simulation.benchmarks.robotwin2.run import build_plan, validate_task_selection
    cache = json.loads((args.submission / 'source/hwm_common/valid_seed_cache.json').read_text())
    modes = ['demo_clean', 'demo_randomized']
    plan = build_plan(cache, ['all'], modes, 100, 0)
    validate_task_selection(plan, ['all'], modes)
    rows = []
    for gpu in range(2):
        for worker in range(5):
            path = args.capture / f'gpu{gpu}_worker{worker}.jsonl'
            if path.exists():
                rows.extend({**json.loads(line), 'gpu_shard': gpu, 'worker': worker}
                            for line in path.read_text().splitlines())
    print(json.dumps(summarize(plan, rows), indent=2))


if __name__ == '__main__':
    main()
