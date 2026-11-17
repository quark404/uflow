"""Screen and freeze a reusable RoboTwin seed/instruction cache without a policy."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from evaluation.outputs import writable_output_path
from evaluation.simulation.robotwin2.seeds import SeedJournal, make_cache, plan_shards
from evaluation.simulation.scripts.robotwin2_suite import ROBOTWIN_TASKS, instruction_split

HERE = Path(__file__).resolve().parent


def screen_groups(pairs, run_one, parallel):
    """Bound the queue: after an unknown error, do not start all remaining tasks."""
    results = [None] * len(pairs)
    remaining = iter(enumerate(pairs))
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        pending = {}
        for _ in range(min(parallel, len(pairs))):
            index, pair = next(remaining)
            pending[pool.submit(run_one, pair)] = index
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Inspect the entire completed wave before scheduling anything new.
            finished = [(future, future.result()) for future in done]
            for future, result in finished:
                results[pending.pop(future)] = result
            for _ in finished:
                item = next(remaining, None)
                if item is not None:
                    index, pair = item
                    pending[pool.submit(run_one, pair)] = index
    return results


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def fingerprint(runtime, tasks, modes):
    paths = ['script/eval_policy.py', 'envs/_base_task.py', 'task_config/_camera_config.yml',
             'task_config/_embodiment_config.yml', 'task_config/_eval_step_limit.yml',
             'description/utils/generate_episode_instructions.py']
    paths += [f'envs/{task}.py' for task in tasks]
    paths += [f'description/task_instruction/{task}.json' for task in tasks]
    paths += [f'task_config/{mode}.yml' for mode in modes]
    return {path: digest(runtime / path) for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True, help='new writable directory for one frozen seed cache')
    parser.add_argument('--runtime', default='/opt/RoboTwin')
    parser.add_argument('--tasks', nargs='+', default=['all'])
    parser.add_argument('--modes', nargs='+', choices=('demo_clean', 'demo_randomized'),
                        default=['demo_clean', 'demo_randomized'])
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0, help='candidate starts at 100000 * (1 + seed)')
    parser.add_argument('--max-candidates', type=int)
    parser.add_argument('--parallel', type=int, default=1, help='local independent simulator processes')
    parser.add_argument('--task-timeout', type=int, default=172800)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    tasks = list(ROBOTWIN_TASKS) if args.tasks == ['all'] else args.tasks
    maximum = args.max_candidates if args.max_candidates is not None else args.episodes * 50
    if (not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(ROBOTWIN_TASKS)
            or len(set(args.modes)) != len(args.modes) or args.seed < 0 or args.episodes <= 0
            or maximum < args.episodes or args.parallel <= 0 or args.task_timeout <= 0):
        parser.error('invalid task, mode, seed, episode, candidate, parallel or timeout parameters')
    root = writable_output_path(args.cache_dir)
    runtime = Path(args.runtime).resolve()
    if args.dry_run:
        print(json.dumps({'simulation_started': False, 'cache_dir': str(root), 'tasks': tasks,
                          'modes': args.modes, 'target_per_group': args.episodes,
                          'candidate_start': 100000 * (1 + args.seed), 'parallel': args.parallel}, indent=2))
        return
    image_id = os.environ.get('ROBOTWIN_CLIENT_IMAGE_ID')
    if not image_id or not image_id.startswith('sha256:'):
        raise ValueError('ROBOTWIN_CLIENT_IMAGE_ID must identify the immutable simulator image')
    source = [HERE / 'prepare.py', HERE / 'expert.py', HERE / 'seeds.py',
              HERE.parent / 'scripts/robotwin2_smoke_driver.py', HERE.parent / 'scripts/run_robotwin.py']
    metadata = {'run_seed': args.seed, 'target': args.episodes, 'image_id': image_id,
                'tasks': tasks, 'modes': args.modes, 'runtime_hashes': fingerprint(runtime, tasks, args.modes),
                'source_layout': 'simulation-relative-v1',
                'source_hashes': {str(p.relative_to(HERE.parent)): digest(p) for p in source},
                'instruction_rule': 'seed:0,seed:select'}
    encoded = json.dumps(metadata, sort_keys=True, separators=(',', ':'), allow_nan=False)
    metadata_sha = hashlib.sha256(encoded.encode()).hexdigest()
    if root.exists():
        if not (root / 'screen_manifest.json').is_file():
            raise ValueError('screening directory must be new or an existing screening run')
    else:
        root.mkdir(parents=True, exist_ok=False)
    with (root / '.screen.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / 'screen_manifest.json'
        if manifest.exists():
            if json.loads(manifest.read_text()) != metadata:
                raise ValueError('screening directory contract changed; use a new cache directory')
        else:
            if any(path.name != '.screen.lock' for path in root.iterdir()):
                raise ValueError('screening directory must be empty or an existing screening run')
            with manifest.open('x') as out:
                out.write(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
        final = root / 'prepared_seeds.json'
        if final.exists():
            cache = json.loads(final.read_text())
            if cache['metadata'] != metadata:
                raise ValueError('frozen cache metadata mismatch')
            plan_shards(cache, gpus=1)
            print(json.dumps({'status': 'already_prepared', 'cache': str(final), 'sha256': digest(final)}))
            return

        def run_one(pair):
            mode, task = pair
            task_root = root / mode / task
            task_root.mkdir(parents=True, exist_ok=True)
            contract = {'task': task, 'mode': mode, 'run_seed': args.seed, 'target': args.episodes,
                        'instruction_type': instruction_split(mode, 'auto'), 'metadata_sha256': metadata_sha}
            ledger_path = task_root / 'screen.sqlite3'
            with SeedJournal(ledger_path, contract) as journal:
                rows = journal.rows()
                if sum(row['status'] == 'valid' for row in rows) == args.episodes:
                    if any(row['status'] in ('started', 'error') for row in rows):
                        raise RuntimeError(f'{mode}/{task}: screening needs reconciliation')
                    return rows
            attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=task_root))
            command = [sys.executable, '-u', '-B', '-m', 'evaluation.simulation.scripts.run_robotwin',
                       '--runtime', str(runtime), '--driver', str(HERE / 'expert.py'),
                       '--result-root', str(attempt / 'native'), '--',
                       '--config', str(HERE.parent / 'configs/robotwin2.yaml'), '--policy_ckpt_path', 'unused',
                       '--overrides', '--task_name', task, '--task_config', mode, '--ckpt_setting', 'seed_screen',
                       '--seed', str(args.seed), '--policy_name', 'uflow',
                       '--instruction_type', instruction_split(mode, 'auto')]
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', ROBOTWIN_TEST_NUM=str(args.episodes),
                       ROBOTWIN_DISABLE_EVAL_VIDEO='1', UFLOW_ROBOTWIN_MAX_CANDIDATES=str(maximum),
                       UFLOW_ROBOTWIN_SCREEN_JOURNAL=str(ledger_path),
                       UFLOW_ROBOTWIN_SCREEN_CONTRACT=json.dumps(contract, sort_keys=True))
            with tempfile.TemporaryDirectory(prefix='uflow-robotwin-screen-') as xdg:
                env.update(XDG_RUNTIME_DIR=xdg, WARP_CACHE_PATH=str(Path(xdg) / 'warp'),
                           TORCH_EXTENSIONS_DIR=str(Path(xdg) / 'torch'),
                           XDG_CACHE_HOME=str(Path(xdg) / 'cache'))
                with (attempt / 'client.log').open('x') as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=args.task_timeout, check=True)
            with SeedJournal(ledger_path, contract) as journal:
                return journal.rows()

        pairs = [(mode, task) for mode in args.modes for task in tasks]
        screened = screen_groups(pairs, run_one, args.parallel)
        cache = make_cache(metadata, {f'{mode}/{task}': rows for (mode, task), rows in zip(pairs, screened)})
        with final.open('x') as output:
            json.dump(cache, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write('\n')
            output.flush()
            os.fsync(output.fileno())
        print(json.dumps({'status': 'prepared', 'cache': str(final), 'sha256': digest(final),
                          'task_modes': len(pairs), 'seeds': len(pairs) * args.episodes}))


if __name__ == '__main__':
    main()
