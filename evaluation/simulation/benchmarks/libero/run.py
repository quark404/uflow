"""Run LIBERO's fixed initial states against a UFlow model server."""

import argparse
import json
from pathlib import Path
import time

from evaluation.outputs import writable_output_path
from evaluation.simulation.core.metrics import summarize_episodes
from .adapter import ModelClient


MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300,
             'libero_10': 520, 'libero_90': 400}


def run_episode(env, model, initial_state, instruction, max_steps, wait_steps):
    model.reset()
    env.reset()
    observation = env.set_init_state(initial_state)
    for _ in range(wait_steps):
        observation, _, _, _ = env.step([0.0] * 6 + [-1.0])
    for step in range(1, max_steps + 1):
        observation, _, done, _ = env.step(model.step(observation, instruction).tolist())
        if done:
            return True, step
    return False, max_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=tuple(MAX_STEPS), default='libero_goal')
    parser.add_argument('--unnorm-key', required=True)
    parser.add_argument('--result-root', required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5694)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--wait-steps', type=int, default=10)
    args = parser.parse_args()
    if args.episodes < 1 or args.wait_steps < 0:
        parser.error('episodes must be positive and wait steps nonnegative')
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    initial_states = [suite.get_task_init_states(i) for i in range(suite.n_tasks)]
    if any(len(states) < args.episodes for states in initial_states):
        parser.error('episode count exceeds available fixed initial states')
    root = writable_output_path(args.result_root)
    root.mkdir(parents=True, exist_ok=False)
    model = ModelClient(args.host, args.port, unnorm_key=args.unnorm_key)
    rows = []
    try:
        with (root / 'manifest.json').open('x') as out:
            json.dump({**vars(args), 'policy_metadata': model.client.metadata}, out, indent=2)
        with (root / 'episodes.jsonl').open('x') as out:
            for task_id in range(suite.n_tasks):
                task = suite.get_task(task_id)
                bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
                env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
                env.seed(args.seed)
                try:
                    for episode in range(args.episodes):
                        start = time.monotonic()
                        success, steps = run_episode(env, model, initial_states[task_id][episode], task.language,
                                                     MAX_STEPS[args.suite], args.wait_steps)
                        row = {'category': 'simulation', 'benchmark': 'libero', 'mode': args.suite,
                               'task': str(task_id), 'episode': episode, 'seed': args.seed,
                               'success': success, 'steps': steps, 'elapsed_seconds': time.monotonic() - start}
                        rows.append(row)
                        out.write(json.dumps(row) + '\n')
                        out.flush()
                finally:
                    env.close()
        report = summarize_episodes(rows, expected_episodes=suite.n_tasks * args.episodes)
        with (root / 'summary.json').open('x') as out:
            json.dump(report, out, indent=2)
    finally:
        model.close()


if __name__ == '__main__':
    main()
